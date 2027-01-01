# SPDX-License-Identifier: MIT
"""Replay the exact Dense4 inputs via the esp-emu CLI in ABBA order."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parent
digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(chip, target):
    board='esp32'+chip
    b=ROOT/('build-'+chip)
    exe=shutil.which('esp-emu')
    if not exe:
        raise SystemExit('Put esp-emu v1.7.0 on PATH')
    ref=json.loads((ROOT.parent/board/'evidence/runs.json').read_text())
    assert digest(exe)==ref['emulator_sha256'], 'Use the same Linux x86_64 emulator binary as the reference'
    dual=(b/'replay-2.bin').read_bytes()
    assert len(dual)==33554432 and dual[-4:]==b'\x02\0\0\0'
    assert (b/'replay-1.bin').read_bytes()==dual[:-4]+b'\x01\0\0\0'
    assert hashlib.sha256(dual[1048576:1048576+30670864]).hexdigest()==ref['source_tensor_sha256']
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(b/'size.json',target/'size.json')
    meta=dict(chip=board,workers='CNN/scan workers; OS boots two cores',order='1221',
              emulator=ref['emulator_version'],emulator_sha256=digest(exe),
              source_tensor_sha256=ref['source_tensor_sha256'],
              app_sha256=digest(b/'bottle_hl.bin'),app_bytes=(b/'bottle_hl.bin').stat().st_size,
              host=platform.machine(),runs=[])
    for seq,w in enumerate([1,2,2,1],1):
        name=f'run-{seq:02}-{w}core.txt'
        image=b/f'replay-{w}.bin'
        cmd=['esp-emu','--chip',board,'--firmware',str(image.relative_to(ROOT)),
             '--psram-size','8M' if chip=='s3' else '32M','--timeout','3600s',
             '--exit-on','HL_RUN_FINISHED','--fail-text','Rebooting...']
        with (target/name).open('wb') as out:
            t=time.perf_counter_ns()
            # Pin emulator verbosity so diagnostics do not repeat the exit marker.
            subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                           env={**os.environ, 'RUST_LOG': 'warn'},
                           stdin=subprocess.DEVNULL,timeout=180,check=True)
            ns=time.perf_counter_ns()-t
        assert (target/name).read_bytes().splitlines().count(b'HL_RUN_FINISHED') == 1
        meta['runs'].append(dict(log=name,workers=w,command=cmd,host_wall_ns=ns,
                                 log_sha256=digest(target/name),image_sha256=digest(image)))
        print(name,ns,flush=True)
    (target/'runs.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('chip',choices=['s3','p4'])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.chip,a.out)
