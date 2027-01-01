#!/usr/bin/env python3
"""Render a portrait H.264 phone preview from the actual frozen API result."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scripts.generate_demo import text


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='demo/v3/primary/results.json')
    parser.add_argument('--output', default='demo/v3/bottle-line-counter-5kb-mobile.mp4')
    args = parser.parse_args()
    result_path = ROOT / args.results
    result = json.loads(result_path.read_text())
    source = ROOT / 'data/raw/capping.webm'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != result['metadata']['source_sha256']:
        raise ValueError('Original video does not match the result')
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model_bytes = result['metadata']['model_file_bytes']
    base = Image.new('RGB', (1080, 1920), (12, 20, 29))
    draw = ImageDraw.Draw(base)
    draw.rectangle((0, 0, 1080, 7), fill=(52, 220, 174))
    text(base, (42, 35), f'{model_bytes:,} BYTES', 76, bold=True)
    text(base, (46, 130), 'BOTTLE COUNTING / CPU / OFFLINE', 25, (140, 172, 193))
    text(base, (46, 176), 'Same-recording adaptation demo', 24, (232, 193, 104))
    text(base, (42, 222), 'DETECTION + TRACKING', 27, bold=True)
    for x in (42, 554):
        draw.rounded_rectangle((x, 854, x + 484, 1026), 16, fill=(23, 36, 49))
    text(base, (66, 870), 'COUNTED PRODUCTS', 23, (144, 173, 194))
    text(base, (578, 870), 'CPU INFERENCE / FPS', 23, (144, 173, 194))
    text(base, (42, 1056), 'ORIGINAL FOOTAGE', 27, bold=True)
    text(base, (42, 1690), result['model_name'], 28, bold=True)
    text(base, (42, 1731), 'Model file only; runtime and RAM are larger.', 23, (144, 173, 194))
    text(base, (42, 1780), 'Source: Work With Sounds / La Fonderie', 23)
    text(base, (42, 1813), 'CC BY 3.0 | Audio removed; resized and annotated', 21, (158, 182, 199))
    text(base, (42, 1849), 'commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm', 18, (142, 166, 185))
    text(base, (42, 1876), 'creativecommons.org/licenses/by/3.0/', 18, (142, 166, 185))
    text(base, (42, 1900), 'Four passages in one clip do not establish production accuracy.', 16, (232, 193, 104))
    fps = result['metadata']['fps']
    capture = cv2.VideoCapture(str(source))
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(fps), '-i', 'pipe:0',
               '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '20',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    poster = None
    rendered = 0
    try:
        for record in result['frames']:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError('Video ended before the frozen results')
            processed = frame.copy()
            for track in record['tracks']:
                if not track.get('observed', True):
                    continue
                color = (92, 224, 150) if track.get('counted') else (245, 191, 69)
                x1, y1, x2, y2 = [round(value) for value in track['bbox']]
                cv2.rectangle(processed, (x1, y1), (x2, y2), color, 4)
                cv2.putText(processed, f'ID {track["id"]} | {track["score"]:.2f}',
                            (max(0, x1), max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
            line = result['config']['line']
            a = np.asarray(line['a']) * [frame.shape[1], frame.shape[0]]
            b = np.asarray(line['b']) * [frame.shape[1], frame.shape[0]]
            cv2.line(processed, tuple(a.astype(int)), tuple(b.astype(int)), (29, 225, 249), 5)
            delta = b-a
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta) * line['direction']
            mid = (a+b)/2
            cv2.arrowedLine(processed, tuple((mid-normal*70).astype(int)), tuple((mid+normal*70).astype(int)), (29, 225, 249), 4, tipLength=.25)
            image = base.copy()
            for y, video_frame in ((270, processed), (1100, frame)):
                resized = cv2.resize(video_frame, (996, 560), interpolation=cv2.INTER_AREA)
                image.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (42, y))
            text(image, (66, 910), f'{record["total"]:04d}', 76, (76, 225, 175), True)
            text(image, (578, 910), f'{record["metrics"]["inference_fps"]:.1f}', 76, bold=True)
            text(image, (890, 1058), f'{record["timestamp"]:.2f}s', 24, (144, 173, 194))
            encoder.stdin.write(image.tobytes())
            if record['timestamp'] >= 12 and poster is None:
                poster = image.copy()
            rendered += 1
    finally:
        capture.release()
        encoder.stdin.close()
        encoder.wait(timeout=60)
    if encoder.returncode:
        raise RuntimeError('Mobile H.264 encoding failed')
    if poster is not None:
        poster.save(output.with_suffix('.png'))
    metadata = {
        'file': str(output.relative_to(ROOT)), 'bytes': output.stat().st_size,
        'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'model_bytes': model_bytes, 'model_sha256': result['metadata']['model_sha256'],
        'source_sha256': digest, 'result_sha256': hashlib.sha256(result_path.read_bytes()).hexdigest(),
        'frames': rendered, 'fps': fps, 'width': 1080, 'height': 1920,
        'audio': False, 'codec': 'H.264', 'license': 'CC-BY-3.0',
        'source_credit': result['config']['source_credit'],
        'scope': 'Phone-format playback of real CPU inference; not browser or phone inference',
    }
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
