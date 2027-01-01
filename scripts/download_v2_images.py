#!/usr/bin/env python3
"""Acquire or verify the 14 pinned Commons stills used in v2 data work.

Source/source-only-test selection is pinned in separate JSON manifests. This
script never runs a detector or trains a model. It does not obtain the blocked
Fovel YouTube video. License details accompany each source record.
"""
from pathlib import Path
import argparse,hashlib,json,tempfile,urllib.request,urllib.parse,os

ROOT=Path(__file__).resolve().parents[1]
MANIFESTS=[ROOT/'reports/v2/data/fresh_stills_sources.json',ROOT/'reports/v2/data/training_candidates_sources.json']

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true',help='No network access; require every pinned image to exist and match.')
    args=p.parse_args();records=[]
    for manifest in MANIFESTS:records.extend(json.loads(manifest.read_text())['sources'])
    for r in records:
        target=(ROOT/r['path']).resolve()
        if not target.is_relative_to(ROOT):raise ValueError('Path escapes project root')
        if not target.exists():
            if args.verify_only:raise FileNotFoundError(target)
            parsed=urllib.parse.urlsplit(r['direct_url'])
            if parsed.scheme!='https' or parsed.hostname!='upload.wikimedia.org':raise ValueError('Unexpected source host')
            target.parent.mkdir(parents=True,exist_ok=True)
            req=urllib.request.Request(r['direct_url'],headers={'User-Agent':'BottleLineCounterResearch/2.0 (public Commons image acquisition)'})
            fd,tmp=tempfile.mkstemp(prefix=target.name+'.',dir=target.parent)
            try:
                with os.fdopen(fd,'wb') as f,urllib.request.urlopen(req,timeout=45) as response:
                    for block in iter(lambda:response.read(1024*1024),b''):f.write(block)
                if sha256(Path(tmp))!=r['sha256']:raise ValueError(f"SHA-256 mismatch: {r['id']}")
                os.replace(tmp,target)
            finally:
                if Path(tmp).exists():Path(tmp).unlink()
        if sha256(target)!=r['sha256']:raise ValueError(f"SHA-256 mismatch: {r['id']}")
        if target.stat().st_size!=r['size_bytes']:raise ValueError(f"Size mismatch: {r['id']}")
    print(json.dumps({'verified_images':len(records),'network_permitted':not args.verify_only,'all_pinned_hashes_match':True}))

if __name__=='__main__':main()
