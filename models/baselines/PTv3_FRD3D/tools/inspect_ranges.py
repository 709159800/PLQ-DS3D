import json
from pathlib import Path
import numpy as np

root=Path(r"__BASELINES_ROOT__/PTv3_FRD3D")
cfg=json.loads((root/'configs'/'frd3d_ptv3m1_rpe128.json').read_text(encoding='utf-8'))
manifest=root/cfg['train_manifest']
for line in manifest.read_text(encoding='utf-8-sig').splitlines()[:10]:
    if not line.strip(): continue
    p=Path(cfg['train_cache_root'])/line.strip().replace('\\','/')
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    print(line,'shape',a.shape,'xyz min',a[:,:3].min(0),'max',a[:,:3].max(0),'mean',a[:,:3].mean(0),'I',a[:,3].min(),a[:,3].max())
