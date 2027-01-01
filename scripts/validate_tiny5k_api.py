#!/usr/bin/env python3
"""Exercise the actual v3 API processor and exports, without a fake detector."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from backend.main import create_app


def main():
    destination = ROOT / 'demo/v3/primary'
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    cfg = json.loads((ROOT / 'configs/v3/capping_primary.json').read_text())
    selected = json.loads((ROOT / 'configs/v3/primary_model.json').read_text())['selected']
    app = create_app(ROOT)
    with TestClient(app) as client:
        config_response = client.get('/api/config')
        assert config_response.status_code == 200
        assert config_response.json()['config']['detector_mode'] == cfg['detector_mode']
        modes = [row['id'] for row in config_response.json()['modes']]
        assert modes == ['tiny5k', 'tiny5k_features', 'opencv']
        sample = next(row for row in client.get('/api/samples').json()['videos'] if row['name'] == 'capping.webm')
        response = client.post('/api/jobs', json={'video_id': sample['id'], 'detector_mode': cfg['detector_mode'], 'config': cfg})
        assert response.status_code == 202, response.text
        job_id = response.json()['id']
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            job = client.get(f'/api/jobs/{job_id}').json()
            if job['status'] in ('completed', 'failed'):
                break
            time.sleep(.2)
        assert job['status'] == 'completed', job
        results_response = client.get(f'/api/jobs/{job_id}/results')
        result = results_response.json()
        assert result['metadata']['processed_frames'] == 517
        assert result['metadata']['model_file_bytes'] == selected['model_bytes'] <= 5000
        assert result['metadata']['model_sha256'] == selected['model_sha256']
        assert result['total_count'] == 4 and len(result['events']) == 4
        exports = {}
        for kind in ('csv', 'json'):
            exported = client.get(f'/api/jobs/{job_id}/export/{kind}')
            assert exported.status_code == 200
            name = 'events.csv' if kind == 'csv' else 'results.json'
            (destination / name).write_bytes(exported.content)
            exports[kind] = {'bytes': len(exported.content), 'sha256': hashlib.sha256(exported.content).hexdigest()}
        csv_rows = list(csv.DictReader(io.StringIO((destination / 'events.csv').read_text(encoding='utf-8-sig'))))
        assert len(csv_rows) == 4
        exported_video = client.get(f'/api/jobs/{job_id}/video')
        assert exported_video.status_code == 200
        (destination / 'annotated.mp4').write_bytes(exported_video.content)
        exports['mp4'] = {'bytes': len(exported_video.content), 'sha256': hashlib.sha256(exported_video.content).hexdigest()}
        job_path = app.state.jobs[job_id]['directory']
        shutil.copyfile(job_path / 'ffmpeg.log', destination / 'ffmpeg.log')
    report = {
        'status': 'passed', 'real_processor': True, 'mock_detector_used': False,
        'transport': 'FastAPI/Starlette TestClient with the actual background video-processing job',
        'browser_ui_tested': False, 'physical_smartphone_tested': False,
        'configuration_endpoint_status': config_response.status_code,
        'exposed_modes': modes, 'job_status': job['status'],
        'processed_frames': len(result['frames']), 'total_count': result['total_count'],
        'events': len(result['events']), 'csv_rows': len(csv_rows),
        'model_bytes': result['metadata']['model_file_bytes'], 'model_sha256': result['metadata']['model_sha256'],
        'exports': exports, 'output_directory': str(destination.relative_to(ROOT)),
    }
    (ROOT / 'reports/v3/api_smoke.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
