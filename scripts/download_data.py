"""Download and verify selected FRD3D release packages."""
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BASE='https://github.com/709159800/PLQ-DS3D/releases/download/frd3d-v1.0/'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('datasets'))
    parser.add_argument('--group',choices=['npy','raw','all'],default='npy')
    args=parser.parse_args()
    manifest=json.load(urllib.request.urlopen(BASE+'download_manifest.json'))
    if not manifest.get('complete'):raise SystemExit('The dataset release is not complete yet.')
    cache=args.output/'.downloads';cache.mkdir(parents=True,exist_ok=True)
    for record in manifest['assets']:
        name=record['name']
        if args.group=='npy' and '_Raw_' in name:continue
        if args.group=='raw' and '_NPY_' in name:continue
        path=cache/name
        if not path.exists():
            partial=path.with_suffix('.partial')
            print('Downloading',name,flush=True)
            urllib.request.urlretrieve(BASE+name,partial)
            os.replace(partial,path)
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        if path.stat().st_size!=record['size'] or h.hexdigest()!=record['sha256']:
            raise SystemExit(f'Checksum mismatch: {path}; remove that cached package and retry.')
        if path.name.endswith('.tar.xz'):
            with tarfile.open(path,'r:xz') as tar:
                for item in tar.getmembers():
                    target=(args.output/item.name).resolve()
                    if not (item.isfile() or item.isdir()) or not target.is_relative_to(args.output.resolve()):
                        raise ValueError('Unsafe archive member')
                tar.extractall(args.output,filter='data')
        else:
            with zipfile.ZipFile(path) as z:
                for item in z.infolist():
                    target=(args.output/item.filename).resolve()
                    if not target.is_relative_to(args.output.resolve()):raise ValueError('Unsafe archive path')
                z.extractall(args.output)
        print('Verified and extracted',name,flush=True)

if __name__=='__main__':main()
