"""Checksummed, allowlisted-by-manifest material acquisition, never used at inference."""
from pathlib import Path
import hashlib,json,urllib.request

ROOT=Path(__file__).resolve().parents[1]


def download_record(record,verify_only=False):
    path=(ROOT/record['path']).resolve()
    if ROOT.resolve() not in path.parents:raise ValueError('Manifest path leaves project')
    expected=record.get('sha256')
    if not expected or len(expected)!=64:raise ValueError(f'No verified SHA256: {record["path"]}')
    if path.is_file():
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual==expected:return {'path':record['path'],'status':'verified_existing','sha256':actual}
        raise ValueError(f'Existing hash mismatch; refusing to overwrite {record["path"]}')
    if verify_only:return {'path':record['path'],'status':'missing'}
    if record.get('acquisition_approved') is not True:raise ValueError('Material has not passed provenance review')
    url=record.get('download_url')
    if not url or not url.startswith('https://'):raise ValueError('No HTTPS acquisition URL')
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.partial')
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'BottleLineCounter/0.1 (licensed research materials)'})
        hasher=hashlib.sha256()
        with urllib.request.urlopen(request,timeout=45) as response,temporary.open('wb') as f:
            while chunk:=response.read(1024*1024):f.write(chunk);hasher.update(chunk)
        if hasher.hexdigest()!=expected:raise ValueError(f'Download hash mismatch: {record["path"]}')
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()
    return {'path':record['path'],'status':'downloaded_verified','sha256':expected}


def run(kind):
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');p.add_argument('--id',action='append');args=p.parse_args()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    for item in manifest['files']:
        if item.get('kind')==kind and item.get('download_url') and (not args.id or item.get('source_id') in args.id):
            print(json.dumps(download_record(item,args.verify_only)),flush=True)
