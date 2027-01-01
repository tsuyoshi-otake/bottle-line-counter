# SPDX-License-Identifier: MIT
"""Render observed UART detections on the source timeline. No inference or synthetic tracks here."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import subprocess

from evaluate import parse_log, ROOT, digest, EVENT_GT
import cv2
from PIL import Image, ImageDraw, ImageFont

D=Path(__file__).resolve().parent
INK='#0b161e'
BG='#10252e'
LINE='#293d47'
WHITE='#f4f9fa'
MUTED='#b0c4cc'
BLUE='#72caff'
MINT='#75f0b2'
GOLD='#ffdc72'
fonts={'jp':'opentype/noto/NotoSansCJK-Bold.ttc','reg':'opentype/noto/NotoSansCJK-Regular.ttc',
       'num':'truetype/dejavu/DejaVuSansMono-Bold.ttf','mono':'truetype/dejavu/DejaVuSansMono.ttf'}


@lru_cache(None)
def face(key,h):
    return ImageFont.truetype('/usr/share/fonts/'+fonts[key],h)


def draw(src,idx,stats,streams):
    page=Image.new('RGB',(1080,1920),INK)
    d=ImageDraw.Draw(page)
    def text(x,y,s,size,c=WHITE,key='jp',anchor='l'):
        font=face(key,size)
        ref='漢字' if key=='jp' or key=='reg' else '098'
        _,a,_,b=font.getbbox(ref,anchor='ls')
        d.text((x,round(y-(a+b)/2)),s,c,font,anchor=anchor+'s')
    d.rounded_rectangle((28,27,56,55),6,fill=MINT)
    text(73,42,'ESP32-S3   /   2 CORES',31,MINT,'num')
    text(1052,42,'ESP EMULATOR  1.7.0',27,MUTED,'mono','r')
    text(24,110,'同じボトルを、2つの方式で数える',56)
    frame=cv2.resize(src,(1024,576),interpolation=cv2.INTER_AREA)
    frame=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    for k,(algo,title,hue) in enumerate((('dense4','Dense4   /   CNN',BLUE),('hl','Heuristic Learning   /   整数のみ',MINT))):
        y=237+662*k
        stream=streams[k]
        count=sum(1 for v in stream['events'] if v['frame_index']<=idx)
        flash=any(0<=idx-v['frame_index']<10 for v in stream['events'])
        d.rounded_rectangle((28,y-72,35,y-21),3,fill=hue)
        text(52,y-46,title,37,hue)
        text(907,y-46,'通過',32,MUTED,'jp','r')
        text(1050,y-48,f'{count:02d}',66,MINT if flash else WHITE,'num','r')
        page.paste(frame,(28,y))
        sc=1024/1920
        gate=round(28+652.8*sc)
        d.line((gate,y+95,gate,y+518),fill=INK,width=10)
        d.line((gate,y+95,gate,y+518),fill=MINT if flash else GOLD,width=5)
        d.rounded_rectangle((gate-93,y+29,gate+93,y+91),6,fill=MINT if flash else GOLD)
        text(gate,y+57,'←  計測線',32,INK,'jp','m')
        d.rounded_rectangle((821,y+24,1035,y+79),5,fill=INK)
        text(928,y+52,f'{idx/25:05.2f} s',32,WHITE,'num','m')
        done={v['track_id'] for v in stream['events'] if v['frame_index']<=idx}
        for track in stream['frames'][idx//5]['tracks']:
            a,b,c,e=track['bbox']
            a,b,c,e=round(28+a*sc),round(y+b*sc),round(28+c*sc),round(y+e*sc)
            col=GOLD if track['id'] in done else hue
            d.rectangle((a-1,b-1,c+1,e+1),outline=INK,width=6)
            d.rectangle((a,b,c,e),outline=col,width=4)
            x=(a+c)//2
            mid=(b+e)//2
            d.ellipse((x-8,mid-8,x+8,mid+8),fill=col,outline=INK,width=3)
            d.rounded_rectangle((x-31,b-36,x+31,b+2),4,fill=col)
            text(x,b-17,f"#{track['id']:02d}",26,INK,'num','m')
    d.rectangle((28,1498,1052,1750),fill=BG)
    text(51,1534,'読込から計数までの仮想時間',32)
    text(1026,1534,'2コア平均  /  1枚',27,MUTED,'jp','r')
    for x,header,col in [(50,'対象',MUTED),(433,'Dense4',BLUE),(759,'HL',MINT),(1026,'速度比',MUTED)]:
        text(x,1595,header,29,col,'jp','l' if x==50 else 'r')
    d.line((52,1621,1026,1621),fill=LINE,width=3)
    for yy,chip in [(1658,'s3'),(1717,'p4')]:
        r=stats[chip]
        text(50,yy,'ESP32-'+chip.upper(),32,WHITE,'num')
        for name,x,color in [('dense4',433,BLUE),('hl',759,MINT)]:
            text(x,yy,"%.3f ms"%(r[name]['2']['mean_us']/1000),33,color,'num','r')
        text(1026,yy,"%.1f 倍"%r['speedups']['2'],36,WHITE,'jp','r')
    text(29,1786,'実機速度は未測定  /  毎秒5枚の推論結果を元の時間軸で再生',29,GOLD)
    text(30,1834,'Capping machine in action   /   Work With Sounds · La Fonderie',22,WHITE,'reg')
    text(30,1865,'commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm',22,MUTED,'mono')
    text(30,1895,'CC BY 3.0    creativecommons.org/licenses/by/3.0/    Sampled, resized, annotated',20,MUTED,'reg')
    return page


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    dest=parser.parse_args().output
    video=ROOT/'data/raw/capping.webm'
    assert digest(video)==json.loads(EVENT_GT.read_text())['source_sha256']
    stats=json.loads((D/'evidence/timing.json').read_text())
    streams=[parse_log(x/'run-02-2core.txt') for x in
             (D.parent/'esp32s3/evidence',D/'evidence/s3')]
    cap=cv2.VideoCapture(str(video))
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920',
         '-r','5','-i','-','-vf','fps=25','-frames:v','517','-an','-c:v','libx264','-threads','4',
         '-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for i in range(517):
            ok,bgr=cap.read()
            assert ok
            if i%5==0:
                enc.stdin.write(draw(bgr,i,stats,streams).tobytes())
        enc.stdin.close()
    cap.release()
    if enc.returncode:
        raise SystemExit(enc.returncode)


if __name__=='__main__':
    main()
