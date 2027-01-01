# SPDX-License-Identifier: MIT
"""Recompute matched comparisons from individual raw serial logs; never infer missing timings."""
import argparse
from pathlib import Path
import math
import csv
import json
from io import StringIO
import re
import statistics
from evaluate import INDICES, compare, digest, parse_log, require

HERE=Path(__file__).resolve().parent
PATTERN=re.compile(r'^TIME frame=(\d+) map_us=(\d+) core_us=(\d+) total_us=(\d+) cpu0_cycles=(\d+)$',re.M)
BASE=re.compile(r'^TIME frame=(\d+) read_us=(\d+) infer_us=(\d+) track_us=(\d+) cpu0_infer_cycles=(\d+)$',re.M)


def collect(inp):
    meta=json.loads((inp/'runs.json').read_text())
    result={}
    for r in meta['runs']:
        file=inp/r['log']
        require(digest(file)==r['log_sha256'],str(file))
        result[file]=r
    return meta,result


def validate(path):
    for line in (HERE/'evidence/frozen.sha256').read_text().splitlines():
        sha,file=line.split()
        require(digest(HERE/file)==sha,'Frozen file changed: '+file)
    host=parse_log(HERE/'evidence/host.txt')
    report={'measurement':'esp_timer_get_time; mean of mapping through count including unmap. '
                           'Excludes logging, boot, model loading, video decoding and ROI preparation. '
                           'No claim about camera/physical board FPS. Dense4 uses the matched ABBA reference, '
                           'with a new byte-identical two-worker run on each chip.'}
    out=StringIO()
    tab=csv.writer(out,lineterminator='\n')
    tab.writerow(('chip','algorithm','trial','workers','frame','mapping_us','detect_and_track_us','total_us','cpu0_inference_cycles'))
    for chip in ['s3','p4']:
        src=path/chip
        size=json.loads((src/'size.json').read_text())
        require(size['integer_only'] and size['passed'] and not size['forbidden_symbols'],'audit')
        for f in size['source_files']:
            require(digest(HERE/f['name'])==f['sha256'],'Code differs from audit')
        require(size['source_bytes']<=5000 and size['flash_bytes']<=5000,'5KB limit')
        dense=HERE.parent/('esp32'+chip)/'evidence'
        ref,old=collect(dense)
        hl,new=collect(src)
        fresh,recheck=collect(HERE/f'evidence/recheck-{chip}')
        for key in ['emulator_sha256','source_tensor_sha256']:
            require(hl[key]==ref[key]==fresh[key],'Changed inputs or emulator')
        require(fresh['runs'][0]['image_sha256']==ref['runs'][1]['image_sha256'],'Dense4 image changed')
        require(next(iter(recheck)).read_bytes()==(dense/ref['runs'][1]['log']).read_bytes(),'Dense4 replay changed')
        data=report[chip]={'flash_bytes':size['flash_bytes'],'source_bytes':size['source_bytes'],
                           'bss_bytes':size['bss_bytes'],'app_bytes':hl['app_bytes']}
        for algo,runs in (('dense4',old),('hl',new)):
            stat=data[algo]={}
            require([r['workers'] for r in runs.values()]==[1,2,2,1],'Expected ABBA trials')
            for workers in (1,2):
                times=[]
                proc=[]
                for seq,(file,trial) in enumerate(runs.items(),1):
                    if trial['workers']!=workers: continue
                    text=file.read_text()
                    stream=parse_log(file)
                    if algo=='hl':
                        require(stream==host,'Changed HL result at '+str(file))
                        lines = text.splitlines()
                        start = f'HL chip=esp32{chip} workers={workers} input=512x192 frames=104 stride=5 source_fps=25'
                        require(lines.count(start) == 1 and lines.count('HL_RUN_FINISHED') == 1,
                                f'Expected one firmware header and completion line in {file}')
                    else:
                        require(stream==parse_log(dense/ref['runs'][1]['log']),'Changed Dense4 track output')
                    rows=(PATTERN if algo=='hl' else BASE).findall(text)
                    require([int(r[0]) for r in rows]==INDICES,'Missing measurements')
                    proc.append(trial['host_wall_ns'])
                    for item in rows:
                        i,m,t,u,c=map(int,item)
                        if algo=='dense4':
                            t+=u  # include the tracker, identical end-to-end timing boundary
                            u=m+t
                        require(m+t==u and min(t,m,c)>0,'Invalid timing')
                        times.append(u)
                        tab.writerow((chip,algo,seq,workers,i,m,t,u,c))
                stat[str(workers)]=dict(n=len(times),mean_us=statistics.mean(times),
                                        p95_us=sorted(times)[math.ceil(95*len(times)/100)-1],
                                        max_us=max(times),simulated_fps=1e6/ statistics.mean(times),
                                        host_mean_process_s=statistics.mean(proc)/1e9)
        data['speedups']={w:data['dense4'][w]['mean_us']/data['hl'][w]['mean_us'] for w in ('1','2')}
    return report,out.getvalue()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=HERE/'evidence')
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    stats,table=validate(a.dir)
    scores=compare({c:a.dir/c/'run-02-2core.txt' for c in ['s3','p4']})
    require(all(scores['same_outputs_between_chips'].values()),'Cross-chip mismatch')
    for name,value in [('timing.json',stats),('accuracy.json',scores),('timing.csv',table)]:
        content=value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        if a.write:
            (a.dir/name).write_text(content)
        else:
            require((a.dir/name).read_text()==content,'Mismatch: '+name)
    for c in ['s3','p4']:
        print(c,stats[c]['hl']['2'],stats[c]['speedups'])
    print('PASS: 1,664 timed frames, all worker assignments checked. Additional Dense4 replays byte-identical.')
