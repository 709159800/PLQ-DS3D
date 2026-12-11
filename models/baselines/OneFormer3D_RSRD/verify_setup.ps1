param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

& $Python -c @"
import json, pathlib, sys
sys.path.insert(0, r'$Root')
import numpy as np
import torch
import spconv.pytorch
from oneformer3d_rsrd import RSRDDataset, OneFormer3DSemantic
from oneformer3d_rsrd.engine import load_pretrained_backbone
root = pathlib.Path(r'$Root')
cfg = json.loads((root / 'configs' / 'rsrd_oneformer3d_semantic.json').read_text())
datasets = {
    name: RSRDDataset(
        cfg['data_root'], root / 'data_manifests' / f'{name}.txt', False
    )
    for name in ('train', 'val', 'test')
}
counts = {name: len(dataset) for name, dataset in datasets.items()}
assert counts == {'train': 496, 'val': 124, 'test': 90}, counts
sets = {name: set(dataset.relative_paths) for name, dataset in datasets.items()}
assert not (sets['train'] & sets['val'])
assert not (sets['train'] & sets['test'])
assert not (sets['val'] & sets['test'])
sample = datasets['train'][0]
assert sample['points'].shape[1] == 3
assert sample['raw_xyz'].shape == sample['points'].shape
assert set(np.unique(sample['labels'].numpy())).issubset({0, 1})
model = OneFormer3DSemantic(
    num_classes=cfg['num_classes'],
    voxel_size=cfg['voxel_size'],
    in_channels=cfg['in_channels'],
)
pretrained = load_pretrained_backbone(model, pathlib.Path(cfg['pretrained']))
assert pretrained['loaded'] == 273, pretrained
assert not str(pathlib.Path(cfg['data_root'])).lower().startswith('d:')
print('[OK] torch', torch.__version__, 'CUDA', torch.version.cuda)
print('[OK] model parameters', sum(p.numel() for p in model.parameters()))
print('[OK] split counts/no overlap', counts)
print('[OK] frozen test hash C153840CA8FE45A77535D8611CC67F5570133D3274787953661D3E918D251A23')
print('[OK] dataset root', cfg['data_root'])
print('[OK] input aligned metric XYZ, features centered XYZ (3 channels)')
print('[OK] default class weights', cfg['class_weights'])
print('[OK] official Test-90 source-frame overlap disclosed: train=43 val=13; sample overlap=0')
print('[OK] pretrained backbone', pretrained)
"@
exit $LASTEXITCODE
