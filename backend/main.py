"""Offline video-analysis API. Run: python -m backend.main

Bind to loopback only. The API intentionally accepts media IDs, not arbitrary paths.
The inference implementation is imported lazily so that the UI starts before a
model is installed; an unavailable model produces a visible failed job.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import platform
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Callable, Literal

import cv2
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
import psutil

from .media_config import CAPPING_URL, CREDIT_FIELDS, capping_original, without_sample_metadata

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".webm", ".ogv", ".ogg", ".mov", ".avi", ".mkv"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


class LineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: tuple[float, float] = (0.5, 0.12)
    b: tuple[float, float] = (0.5, 0.90)
    direction: Literal[-1, 1] = -1
    hysteresis: float = Field(default=0.012, ge=0, le=0.25)

    @model_validator(mode="after")
    def geometry(self):
        if any(not math.isfinite(v) or v < 0 or v > 1 for v in (*self.a, *self.b)):
            raise ValueError("Line endpoints must be finite normalized coordinates.")
        if math.dist(self.a, self.b) < 0.005:
            raise ValueError("The measurement line must have nonzero length.")
        return self


class TrackingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    max_lost_s: float = Field(default=0.8, ge=0.05, le=15)
    min_hits: int = Field(default=2, ge=1, le=30)
    high_threshold: float = Field(default=0.45, ge=0.01, le=1)
    low_threshold: float = Field(default=0.10, ge=0.0, le=1)
    max_center_distance: float = Field(default=60, ge=1, le=1000)


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    line: LineConfig = Field(default_factory=LineConfig)
    detection_threshold: float = Field(default=0.35, ge=0.01, le=1)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    input_size: int = Field(default=640, ge=64, le=1920)

    @model_validator(mode="after")
    def geometry(self):
        x, y, w, h = self.roi
        if any(not math.isfinite(v) for v in self.roi):
            raise ValueError("ROI values must be finite.")
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1.000001 or y + h > 1.000001:
            raise ValueError("ROI must be a nonempty rectangle inside the image.")
        return self


class JobRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")
    detector_mode: Literal["overflow", "standard", "opencv", "yolox", "yolox_finetuned", "standard_v2", "overflow_v2", "yolox_v2", "yolox_adaptive_v2", "tiny5k", "tiny5k_features"] = "tiny5k"
    config: AnalysisConfig = Field(default_factory=AnalysisConfig)


def _safe_path(path: Path, parent: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise HTTPException(400, "Invalid file path.")
    return resolved


def _media_metadata(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Video could not be decoded.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video contains no decodable frames or valid frame rate.")
        return {"width": width, "height": height, "fps": fps, "frame_count": frame_count,
                "duration": frame_count / fps if frame_count > 0 else None}
    finally:
        cap.release()


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def create_app(project_root: Path = ROOT, processor_factory: Callable | None = None,
               max_upload_bytes: int = MAX_UPLOAD_BYTES) -> FastAPI:
    root = Path(project_root).resolve()
    raw_dir, upload_dir, run_dir = root / "data/raw", root / "data/uploads", root / "data/runs"
    for directory in (raw_dir, upload_dir, run_dir):
        directory.mkdir(parents=True, exist_ok=True)
    media: dict[str, dict] = {}
    jobs: dict[str, dict] = {}
    lock = threading.RLock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bottle-inference")
    process = psutil.Process()
    process.cpu_percent()
    psutil.cpu_percent()

    @asynccontextmanager
    async def lifespan(app):
        yield
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Bottle Line Counter", version="0.3.0", lifespan=lifespan)
    app.state.jobs = jobs

    @app.middleware("http")
    async def local_browser_guard(request: Request, call_next):
        # Refuse browser cross-origin writes, including DNS-rebinding requests.
        # Explicit local binding is also enforced by the command-line entry point.
        host = request.headers.get("host", "").split(":")[0].strip("[]")
        if host not in {"localhost", "127.0.0.1", "testserver", "::1"}:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Use http://127.0.0.1:8000 for this local application."}, status_code=403)
        origin = request.headers.get("origin")
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
            from urllib.parse import urlsplit
            if urlsplit(origin).netloc != request.headers.get("host"):
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "Cross-origin writes are disabled."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    def recommended_config(path: Path, uploaded: bool = False):
        # Uploaded names never inherit attribution or model choices from samples.
        if uploaded:
            return None
        config_path = root / "configs" / "v3" / f"{path.stem}_primary.json"
        if not config_path.is_file():
            config_path = root / "configs" / "v2" / f"{path.stem}_primary.json"
        if not config_path.is_file():
            config_path = root / "configs" / f"{path.stem}.json"
        if config_path.is_file():
            try:
                recommendation = AnalysisConfig.model_validate(
                    json.loads(config_path.read_text(encoding="utf-8"))
                ).model_dump(mode="json")
                if recommendation.get("source_url") == CAPPING_URL and not capping_original(path):
                    return None
                return recommendation
            except (OSError, ValueError, TypeError):
                LOGGER.warning("Ignoring invalid per-video config: %s", config_path.name)
        return None

    def register(path: Path, uploaded: bool = False, original_name: str | None = None):
        rel = path.relative_to(root).as_posix()
        media_id = hashlib.sha256(rel.encode()).hexdigest()[:20]
        with lock:
            if media_id not in media:
                try:
                    metadata = _media_metadata(path)
                except ValueError:
                    return None
                media[media_id] = {"id": media_id, "name": original_name or path.name, "path": path,
                                   "uploaded": uploaded, **metadata}
            item = dict(media[media_id])
        item.pop("path")
        item["url"] = f"/api/media/{media_id}"
        recommendation = recommended_config(path, uploaded)
        if recommendation is not None:
            item["recommended_config"] = recommendation
        return item

    def scan_samples():
        samples = []
        for path in sorted(raw_dir.rglob("*")):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in VIDEO_SUFFIXES:
                if path.resolve().is_relative_to(raw_dir.resolve()):
                    item = register(path)
                    if item:
                        samples.append(item)
        return samples

    def get_media(media_id):
        with lock:
            item = media.get(media_id)
        if item is None:
            scan_samples()
            with lock:
                item = media.get(media_id)
        if item is None:
            raise HTTPException(404, "Video not found.")
        return item

    def public_job(job):
        return {key: value for key, value in job.items() if key not in {"result", "directory", "future"}}

    def run_job(job_id, request, source):
        with lock:
            job = jobs[job_id]
            job.update(status="running", started_at=time.time(), progress=0.0)
        config = without_sample_metadata(request.config.model_dump(mode="json"))
        config["detector_mode"] = request.detector_mode
        directory = job["directory"]

        def progress_callback(value=None, **kwargs):
            payload = value if isinstance(value, dict) else ({"progress": value} if isinstance(value, (float, int)) else {})
            payload.update(kwargs)
            with lock:
                for key in ("progress", "frame_index", "timestamp", "total", "status_text"):
                    if key in payload:
                        val = payload[key]
                        if key == "progress":
                            val = min(1.0, max(0.0, float(val)))
                        job[key] = val

        try:
            # The browser may have changed sources since the previous analysis.
            source_config = recommended_config(source["path"], source.get("uploaded", False)) or {}
            for key in CREDIT_FIELDS:
                value = source_config.get(key)
                if isinstance(value, str) and value.strip():
                    config[key] = value
            factory = processor_factory
            if factory is None:
                from src.inference.pipeline import VideoProcessor
                factory = VideoProcessor
            processor = factory(config=config, detector_mode=request.detector_mode, model_path=None)
            result = processor.process_video(str(source["path"]), str(directory), progress_callback=progress_callback)
            if not isinstance(result, dict):
                raise TypeError("Inference pipeline must return a result dictionary.")
            result = json.loads(json.dumps(result, default=_json_default, allow_nan=False))
            result.setdefault("config", config)
            result.setdefault("detector_mode", request.detector_mode)
            result.setdefault("metadata", {})
            result["metadata"] = {**{key: source.get(key) for key in ("width", "height", "fps", "duration", "frame_count")},
                                  **result["metadata"]}
            result["source_name"] = source["name"]
            result["source_url"] = f"/api/media/{source['id']}"
            result["job_id"] = job_id
            result.setdefault("frames", [])
            result.setdefault("events", [])
            output_video = result.get("output_video")
            if output_video:
                candidate = Path(output_video)
                if not candidate.is_absolute():
                    candidate = directory / candidate
                candidate = _safe_path(candidate, directory)
                if candidate.is_file():
                    result["output_video"] = candidate.relative_to(directory).as_posix()
                    result["output_video_url"] = f"/api/jobs/{job_id}/video"
                else:
                    result["output_video"] = None
            (directory / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            keys = ["event_index", "timestamp", "track_id", "direction", "x", "y"]
            all_keys = {key for event in result["events"] for key in event}
            keys += sorted(all_keys - set(keys))
            with (directory / "events.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
                writer.writeheader()
                for index, event in enumerate(result["events"], 1):
                    writer.writerow({"event_index": index, **event})
            with lock:
                job.update(status="completed", progress=1.0, finished_at=time.time(), result=result,
                           result_url=f"/api/jobs/{job_id}/results", elapsed_seconds=time.time() - job["started_at"])
        except Exception as exc:
            LOGGER.exception("Video analysis failed")
            with lock:
                job.update(status="failed", finished_at=time.time(), error=f"{type(exc).__name__}: {exc}")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "offline": True, "version": "0.3.0"}

    @app.get("/api/config")
    def default_config():
        path = root / "configs/v3/default.json"
        if not path.is_file():path = root / "configs/v2/default.json"
        if not path.is_file():path = root / "configs/default.json"
        default = AnalysisConfig().model_dump(mode="json")
        if path.is_file():
            try:
                default = AnalysisConfig.model_validate(json.loads(path.read_text(encoding="utf-8"))).model_dump(mode="json")
            except (ValueError, TypeError):
                LOGGER.warning("Ignoring invalid configs/default.json")
        if default.get("source_url") == CAPPING_URL:
            default = without_sample_metadata(default, reset_geometry=True)
        names = {
            "tiny5k": "Tiny5K / CNN",
            "tiny5k_features": "Tiny5K / HOG・色特徴",
            "standard_v2": "小型CNN v2 / FPN",
            "overflow_v2": "整数オーバーフロー v2 / FPN",
            "yolox_adaptive_v2": "YOLOX v2 / 形状対応・追加学習",
            "overflow": "Overflow v1 / 比較用",
            "standard": "Standard CNN / 学習済み",
            "yolox": "YOLOX-s / ONNX",
            "yolox_finetuned": "YOLOX-s / ボトル適応",
            "opencv": "OpenCV / 背景差分",
        }
        enabled = default.get("enabled_modes", list(names))
        modes = []
        for key, name in names.items():
            if key not in enabled:
                continue
            option = {"id": key, "name": name}
            model = default.get("model_paths", {}).get(key)
            if model and key in {"tiny5k", "tiny5k_features"}:
                model_path = root / model
                option["available"] = model_path.is_file()
                if option["available"]:
                    option["model_file_bytes"] = model_path.stat().st_size
            modes.append(option)
        return {"config": default, "modes": modes, "max_upload_bytes": max_upload_bytes}

    @app.get("/api/samples")
    def samples():
        return {"videos": scan_samples()}

    @app.get("/api/media/{media_id}")
    def serve_media(media_id: str):
        source = get_media(media_id)
        return FileResponse(source["path"], media_type=mimetypes.guess_type(source["path"])[0] or "application/octet-stream")

    @app.post("/api/upload", status_code=201)
    async def upload(file: UploadFile = File(...)):
        filename = Path((file.filename or "video").replace("\\", "/")).name
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise HTTPException(415, "Use an MP4, WebM, OGV, MOV, AVI or MKV video.")
        destination = upload_dir / f"{uuid.uuid4().hex}{suffix}"
        size = 0
        try:
            with destination.open("xb") as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise HTTPException(413, f"Video exceeds the {max_upload_bytes // (1024 * 1024)} MiB upload limit.")
                    output.write(chunk)
            if size == 0:
                raise HTTPException(400, "Uploaded video is empty.")
            item = register(destination, uploaded=True, original_name=filename)
            if item is None:
                raise HTTPException(422, "The uploaded file is not a decodable video.")
            return item
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.post("/api/jobs", status_code=202)
    def create_job(request: JobRequest):
        source = get_media(request.video_id)
        with lock:
            if any(job["status"] in {"queued", "running"} for job in jobs.values()):
                raise HTTPException(409, "An analysis is already running. Wait for it to finish.")
            job_id = uuid.uuid4().hex
            directory = run_dir / job_id
            directory.mkdir()
            job = {"id": job_id, "status": "queued", "progress": 0.0, "created_at": time.time(),
                   "video_id": request.video_id, "source_name": source["name"],
                   "detector_mode": request.detector_mode, "directory": directory}
            jobs[job_id] = job
            job["future"] = executor.submit(run_job, job_id, request, source)
            return public_job(job)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        with lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(404, "Job not found.")
            return public_job(job)

    def completed_job(job_id):
        with lock:
            job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        if job["status"] != "completed":
            raise HTTPException(409, "Analysis has not completed.")
        return job

    @app.get("/api/jobs/{job_id}/results")
    def results(job_id: str):
        job = completed_job(job_id)
        return FileResponse(job["directory"] / "results.json", media_type="application/json")

    @app.get("/api/jobs/{job_id}/export/{kind}")
    def export(job_id: str, kind: Literal["json", "csv"]):
        job = completed_job(job_id)
        name = "results.json" if kind == "json" else "events.csv"
        return FileResponse(job["directory"] / name, filename=f"bottle-{job_id[:8]}-{name}",
                            media_type="application/json" if kind == "json" else "text/csv")

    @app.get("/api/jobs/{job_id}/video")
    def video(job_id: str):
        job = completed_job(job_id)
        name = job["result"].get("output_video")
        if not name:
            raise HTTPException(404, "No annotated video was produced by this pipeline.")
        path = _safe_path(job["directory"] / name, job["directory"])
        if not path.is_file():
            raise HTTPException(404, "Annotated video is unavailable.")
        return FileResponse(path, media_type="video/mp4", filename=f"bottle-{job_id[:8]}.mp4")

    @app.get("/api/system")
    def system_metrics():
        return {"cpu_percent": psutil.cpu_percent(), "process_cpu_percent": process.cpu_percent(),
                "memory_mb": process.memory_info().rss / 1024 ** 2, "gpu_percent": None,
                "gpu_status": "not_instrumented", "logical_cpus": psutil.cpu_count(),
                "processor": platform.processor() or platform.machine(), "platform": platform.system(),
                "timestamp": time.time()}

    frontend = root / "frontend"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=int(os.environ.get("BOTTLE_PORT", "8000")), reload=False)
