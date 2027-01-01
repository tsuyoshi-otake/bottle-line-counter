"""Compose a silent, phone-sized replay from two-core ESP Emulator observations."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

from verify import associations, events, frames, require, TIMING, parsed


W, H = 1080, 1440
CAM_Y, CAM_H = 158, 608
DARK, LIGHT, PALE, RULE = '#0b191f', '#f6fcfa', '#b5c7cc', '#30464e'
GREEN, CYAN, YELLOW = '#7bf5be', '#5edaff', '#ffda50'
FONTS = {
    'jp': '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    'reg': '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    'mono': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    'bold': '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
}
SOURCE = 'eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088'


@lru_cache(None)
def font(size, name):
    return ImageFont.truetype(FONTS[name], size)


def observations(uart, baseline):
    log = uart.read_text()
    require('model_bytes=4422 input=512x192 frames=104 stride=5 source_fps=25 workers=2' in log,
            'Expected the 4,422-byte model and a two-worker run')
    match = re.search(r'ESP32 series emulator.*?v([0-9.]+)', log)
    version = (' ' + match[1]) if match else ''
    det, crosses = frames(log), events(log)
    require('P4_RUN_FINISHED' in log and
            f'RESULT frames=104 core0_groups=1352 core1_groups=1352 count={len(crosses)}' in log,
            'Incomplete two-worker replay')
    times = {}
    for i, read, infer, track, _ in parsed(log, TIMING):
        require(i not in times and read > 0 and infer > 0, f'Invalid timing at {i}')
        times[i] = read + infer + track
    require(list(times) == list(det) == list(range(0, 517, 5)), 'Missing sampled images')
    tracks = associations(log, det, crosses)
    old = json.loads(baseline.read_text())['by_workers']['2']['guest_total_fps']
    new = len(times) * 1e6 / sum(times.values())
    require(old > 0 and new > 0, 'Invalid throughput')
    return det, crosses, times, tracks, version, old, new


def draw(frame, bgr, session):
    det, crosses, times, tracks, version, old, new = session
    confirmed = [c for c in crosses if c[1] <= frame]
    flash = bool(confirmed and frame - confirmed[-1][1] < 15)
    page = Image.new('RGB', (W, H), DARK)
    d = ImageDraw.Draw(page)

    def text(x, y, value, size, color=LIGHT, mode='jp', align='l'):
        shape = font(size, mode)
        # Use the same ink baseline for all samples, including lining figures.
        reference = '国' if mode in ('jp', 'reg') else '0'
        _, top, _, bottom = shape.getbbox(reference, anchor='ls')
        d.text((x, round(y-(top+bottom)/2)), value, font=shape, fill=color, anchor=align+'s')

    # Header
    d.rounded_rectangle((38, 26, 67, 55), 5, fill=GREEN)
    d.line((44, 47, 51, 40, 56, 45, 63, 35), fill=DARK, width=4)
    text(85, 41, 'ESP32-P4', 34, GREEN, 'bold')
    text(275, 41, '/  2コア', 30, GREEN)
    text(1040, 41, 'ESP EMULATOR' + version, 29, PALE, 'mono', 'r')
    size = 63
    text(36, 105, '4,422バイト', size, GREEN)
    text(36+round(font(size, 'jp').getlength('4,422バイト')), 105, 'のAIでボトルを数える', size)

    # Draw on the full field of view. No horizontal crop or bottom overlay.
    resized = cv2.resize(bgr, (W, CAM_H), interpolation=cv2.INTER_AREA)
    page.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (0, CAM_Y))
    sx, sy = W / 1920, CAM_H / 1080
    line = round(652.8 * sx)
    top, bottom = CAM_Y + round(270*sy), CAM_Y + round(972*sy)
    paint = GREEN if flash else YELLOW
    d.line((line, CAM_Y+74, line, top), fill=DARK, width=4)
    for y in range(CAM_Y+74, top, 14):
        d.line((line, y, line, y+8), fill=paint, width=4)
    d.line((line, top, line, bottom), fill=DARK, width=9)
    d.line((line, top, line, bottom), fill=paint, width=5)
    for y in (top, bottom):
        d.line((line-11, y, line+11, y), fill=DARK, width=8)
        d.line((line-9, y, line+9, y), fill=paint, width=4)
    d.rounded_rectangle((line-93, CAM_Y+22, line+93, CAM_Y+79), 8, fill=paint)
    text(line, CAM_Y+50, '← 計測線', 33, DARK, 'jp', 'm')
    d.rounded_rectangle((836, CAM_Y+22, 1045, CAM_Y+79), 8, fill=DARK)
    text(940, CAM_Y+50, f'{frame/25:05.2f} s', 33, LIGHT, 'bold', 'm')

    for index, (x, y, w, h, score) in enumerate(det[frame]):
        tid, done = tracks[frame][index]
        if not tid:
            continue
        x, y = x*sx/10, CAM_Y + y*sy/10
        w, h = w*sx/10, h*sy/10
        l, t, r, b = round(x-w/2), round(y-h/2), round(x+w/2), round(y+h/2)
        color = GREEN if done else CYAN
        d.rectangle((l-1, t-1, r+1, b+1), outline=DARK, width=5)
        d.rectangle((l, t, r, b), outline=color, width=3)
        for xx, dx in ((l, 1), (r, -1)):
            for yy, dy in ((t, 1), (b, -1)):
                d.line((xx+dx*15, yy, xx, yy, xx, yy+dy*15), fill=color, width=6)
        d.ellipse((x-8, y-8, x+8, y+8), fill=color, outline=DARK, width=3)
        mid = min(max(round(x), 35), W-36)
        d.rounded_rectangle((mid-30, t-38, mid+30, t), 5, fill=color, outline=DARK, width=2)
        text(mid, t-19, f'#{tid:02d}', 26, DARK, 'bold', 'm')
        d.rounded_rectangle((mid-30, b, mid+30, b+32), 4, fill=DARK)
        text(mid, b+16, f'{score/100:.0f}%', 23, color, 'bold', 'm')

    # Source clock. The 5 Hz replay holds each sample until the next observation.
    bar = CAM_Y + CAM_H
    d.rectangle((0, bar, W, bar+6), fill=RULE)
    d.rectangle((0, bar, round((W-1)*frame/515), bar+6), fill=GREEN)
    d.rectangle((0, bar+7, W, 928), fill='#142a32')
    d.rectangle((0, bar+7, 294, 928), fill=GREEN if flash else '#203d45')
    fg = DARK if flash else GREEN
    text(34, 848, f'{len(confirmed):02d}', 111, fg, 'bold')
    text(187, 818, '通過', 36, fg)
    text(187, 876, '本数', 36, fg)
    if not confirmed:
        text(339, 824, '中心が計測線を越え、左へ進むと加算', 37)
        text(337, 882, '右から左に通過したとき、同じIDは一度だけカウント', 28, PALE, 'reg')
    else:
        text(332, 825, '通過ID', 30, PALE)
        text(332, 879, '時刻', 30, PALE)
        for j, (tid, _, stamp, *_) in enumerate(confirmed[-4:]):
            xx = 522 + j*150
            fg = GREEN if j == min(3, len(confirmed)-1) else LIGHT
            text(xx, 824, f'#{tid:02d}', 40, fg, 'bold', 'm')
            text(xx, 878, f'{stamp/1000:.3f}s', 29, fg, 'mono', 'm')

    # Both measurements cover flash read through detection and counting.
    text(40, 979, '読み込みから計数までの速度', 39)
    text(1040, 979, '2コア・仮想時間での比較', 30, PALE, 'jp', 'r')
    for y, label, val, color in ((1056, '従来版', old, PALE), (1132, '最適化後', new, GREEN)):
        text(39, y, label, 34, color)
        d.rounded_rectangle((196, y-13, 510, y+13), 6, fill=RULE)
        d.rounded_rectangle((196, y-13, 196+round(314*val/max(old, new)), y+13), 6, fill=color)
        text(720, y, f'{val:.2f}', 53, color, 'bold', 'r')
        text(733, y+5, 'FPS', 26, color, 'bold')
    d.line((816, 1023, 816, 1165), fill=RULE, width=2)
    text(940, 1052, '速度比', 31, PALE, 'jp', 'm')
    text(936, 1123, f'{new/old:.2f}倍', 61, GREEN, 'jp', 'm')
    d.line((38, 1190, 1042, 1190), fill=RULE, width=2)
    text(39, 1232, 'この画像の処理時間', 30, PALE)
    text(345, 1232, f'{times[frame]/1000:.3f} ms', 32, LIGHT, 'bold')
    text(1040, 1232, '実機の速度は未測定', 31, YELLOW, 'jp', 'r')
    text(39, 1282, '実写から毎秒5枚を抽出し、104枚の処理結果を元の時間軸で再生', 28, PALE, 'reg')
    d.rectangle((0, 1324, W, H), fill='#142a32')
    text(40, 1348, 'Capping machine in action    ·    Work With Sounds / La Fonderie', 22, LIGHT, 'reg')
    text(40, 1383, 'commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm', 22, PALE, 'mono')
    text(40, 1416, 'CC BY 3.0   /   creativecommons.org/licenses/by/3.0/   /   Sampled, resized, annotated', 21, PALE, 'reg')
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('uart', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path,
                        default=Path(__file__).resolve().parent/'evidence/v0.1.0/summary.json',
                        help='Original dual-core summary.json')
    args = parser.parse_args()
    session = observations(args.uart, args.baseline)
    source = args.repo/'data/raw/capping.webm'
    require(hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE, 'Unexpected source footage')
    vid = cv2.VideoCapture(str(source))
    require(vid.isOpened(), 'Cannot decode source')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
           '-video_size', f'{W}x{H}', '-framerate', '5', '-i', '-', '-an', '-vf', 'fps=25',
           '-frames:v', '517', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'fast',
           '-crf', '18', '-threads', '3', '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for i in range(517):
                ok, image = vid.read()
                require(ok, f'Decode error at frame {i}')
                if i not in session[0]:
                    continue
                picture = draw(i, image, session)
                if i in (0, 255, 370):
                    picture.save(args.output.with_name(f'preview-{i}.png'))
                proc.stdin.write(picture.tobytes())
        finally:
            vid.release()
            proc.stdin.close()
    require(proc.returncode == 0, 'Video encoder failed')
    old, new = session[-2:]
    print(f'Guest FPS {old:.4f} -> {new:.4f} ({new/old:.4f}x)')


if __name__ == '__main__':
    main()
