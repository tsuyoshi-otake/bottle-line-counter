# SPDX-License-Identifier: MIT
"""Restore byte-identical emulator-only images and verify all constituent hashes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
MEDIA=BASE.parents[1]/"replay-data"


def checked(path,data,expected):
    if sha256(data).hexdigest()!=expected:
        raise ValueError(f'Wrong bytes for {path}')
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError(f'Use a fresh extraction. Different file at {path}')
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:
            f.write(data)


def restore(chip,algorithm):
    dense=BASE.parent/('esp32'+chip)
    path=dense if algorithm=='dense4' else BASE
    out=path/('build' if algorithm=='dense4' else 'build-'+chip)
    folder=dense/'evidence' if algorithm=='dense4' else BASE/'evidence'/chip
    meta=json.loads((folder/'runs.json').read_text())
    frames=(MEDIA/'frames.bin').read_bytes()
    checked(dense/'frames.bin',frames,meta['source_tensor_sha256'])
    prefix=(MEDIA/f'{algorithm}-{chip}.prefix').read_bytes()
    if len(prefix)!=1048576 or len(frames)!=30670864:
        raise ValueError('Bad length')
    app=prefix[65536:65536+meta['app_bytes']]
    checked(out/('bottle_'+(chip if algorithm=='dense4' else 'hl')+'.bin'),app,meta['app_sha256'])
    if algorithm=='dense4':
        checked(dense/'main/dense4.bin',(MEDIA/'dense4.bin').read_bytes(),meta['model_sha256'])
    else:
        checked(out/'size.json',(folder/'size.json').read_bytes(),sha256((folder/'size.json').read_bytes()).hexdigest())
    for n in (1,2):
        image=(prefix+frames).ljust(33554428,b'\xff')+n.to_bytes(4,'little')
        digests={r['image_sha256'] for r in meta['runs'] if r['workers']==n}
        if len(digests)!=1:raise ValueError('Conflicting image hashes')
        checked(out/f'replay-{n}.bin',image,digests.pop())
    print(chip,algorithm,'verified both 32 MiB flash images')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chip',choices=['s3','p4'])
    p.add_argument('--algorithm',choices=['hl','dense4'])
    a=p.parse_args()
    for chip in ([a.chip] if a.chip else ['s3','p4']):
        for model in ([a.algorithm] if a.algorithm else ['hl','dense4']):
            restore(chip,model)
