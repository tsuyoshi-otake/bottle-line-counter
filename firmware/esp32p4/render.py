"""Render only recorded ESP Emulator observations, on the original video timeline."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import cv2
from PIL import Image,ImageDraw,ImageFont
from verify import events,frames

p=argparse.ArgumentParser()
p.add_argument("repo",type=Path)
p.add_argument("uart",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
log=args.uart.read_text()
assert "RESULT frames=104 core0_groups=1352 core1_groups=1352" in log
det=frames(log)
ev=events(log)
assert list(det)==list(range(0,517,5))
vid=cv2.VideoCapture(str(args.repo/'data/raw/capping.webm'))
assert vid.isOpened()

@lru_cache(None)
def face(size,mode):
    file={'jp':'/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
          'reg':'/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
          'mono':'/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
          'bold':'/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'}[mode]
    return ImageFont.truetype(file,size)
ink='#f3f8ff'; muted='#b3c6d5'; mint='#54efbf'; yellow='#ffdc4d'; bg='#0b1622'; rule='#2c4253'
def draw(i,bgr):
    im=Image.new("RGB",(1080,1350),bg)
    d=ImageDraw.Draw(im)
    def t(x,y,txt,size,color=ink,mode='jp',anchor='lm'):
        d.text((x,y),txt,font=face(size,mode),fill=color,anchor=anchor)
    d.rectangle((0,0,1080,7),fill=mint)
    t(38,49,'ESP32-P4  /  ESP-EMU 1.7.0',32,mint,'bold')
    t(1042,49,'RISC-V  ×  2 CORES',28,muted,'mono','rm')
    t(36,121,'4,422バイトのAIでボトルを数える',58)
    t(40,181,'エミュレーターの推論結果を、元映像の時刻に合わせて再生',27,muted,'reg')
    y0=220
    im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(bgr,(1080,608),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)),(0,y0))
    rows=[e for e in ev if e[1]<=i]
    sx=1080/1920; sy=608/1080
    for x,y,w,h,score in det[i]:
        if score<3500: continue
        x*=sx/10; y=y0+y*sy/10; w*=sx/10;h*=sy/10
        c='#46e0ff'
        d.rectangle((x-w/2-1,y-h/2-1,x+w/2+1,y+h/2+1),outline='#0d2940',width=6)
        d.rectangle((x-w/2,y-h/2,x+w/2,y+h/2),outline=c,width=4)
        d.ellipse((x-6,y-6,x+6,y+6),fill=c,outline=bg,width=2)
        x1=x-w/2
        d.rectangle((x1,y-h/2-35,x1+66,y-h/2),fill=bg)
        t(x1+33,y-h/2-17,f'{score/100:.0f}%',22,c,'bold','mm')
    lx=round(652.8*sx)
    d.line((lx,y0+100,lx,y0+552),fill=bg,width=8)
    d.line((lx,y0+100,lx,y0+552),fill=yellow,width=4)
    d.rounded_rectangle((lx-91,y0+45,lx+91,y0+101),radius=5,fill=yellow)
    t(lx,y0+72,'← 計測線',31,bg,'jp','mm')
    d.rectangle((0,y0+608,1080,y0+611),fill=rule)
    d.rectangle((0,y0+608,1080*i/515,y0+611),fill=mint)
    t(42,875,'通過本数',34,muted)
    t(39,982,f'{len(rows):02d}',120,mint,'bold')
    t(42,1081,f'FRAME  {i:03d}',28,ink,'mono')
    t(42,1123,f'{i/25:05.2f} s',28,muted,'mono')
    d.line((276,867,276,1144),fill=rule,width=2)
    t(315,875,'追跡ID',27,muted)
    t(566,875,'通過時刻',27,muted,'jp','mm')
    t(835,875,'確定時刻',27,muted,'jp','mm')
    t(1034,875,'本数',27,muted,'jp','rm')
    for j in range(4):
        yy=935+58*j
        d.line((310,yy-28,1042,yy-28),fill=rule,width=1)
        if j>=len(rows): continue
        tid,frame,ts,confirmed,_,cnt=rows[j]
        col=mint if i-frame<=10 else ink
        t(315,yy,f'#{tid:02d}',34,col,'bold')
        t(566,yy,f'{ts/1000:06.3f} s',31,col,'mono','mm')
        t(835,yy,f'{confirmed/1000:05.2f} s',31,col,'mono','mm')
        t(1034,yy,f'{cnt}',34,col,'bold','rm')
    d.rectangle((0,1160,1079,1217),fill='#162a39')
    t(38,1188,'実写映像を毎秒5枚抽出  /  104枚を入力  /  実機の速度は未測定',27,ink,'jp')
    t(38,1244,'Capping machine in action  ·  Work With Sounds / La Fonderie',22,muted,'reg')
    t(38,1284,'commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm',21,muted,'mono')
    t(38,1322,'CC BY 3.0  ·  creativecommons.org/licenses/by/3.0/  ·  Sampled, resized, annotated',20,muted,'reg')
    return im

proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1080x1350',
 '-framerate','5','-i','-','-an','-vf','fps=25','-frames:v','517','-pix_fmt','yuv420p','-c:v','libx264','-preset','fast','-crf','18',
 '-threads','4','-movflags','+faststart',str(args.output)],stdin=subprocess.PIPE)
try:
    for i in range(517):
        ok,image=vid.read()
        assert ok
        if i not in det: continue
        im=draw(i,image)
        if i in (0,255,370): im.save(args.output.with_name(f'preview-{i}.png'))
        proc.stdin.write(im.tobytes())
finally:
    vid.release()
    proc.stdin.close()
assert proc.wait()==0
