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
import torch
import spconv.pytorch
from oneformer3d_optsnd import OPTSNDDataset, OneFormer3DSemantic
from oneformer3d_optsnd.engine import load_pretrained_backbone
root = pathlib.Path(r'$Root')
cfg = json.loads((root / 'configs' / 'optsnd_oneformer3d_semantic.json').read_text())
counts = {}
for split, manifest in [('train','train.txt'),('val','val.txt'),('test','test_unique.txt')]:
    ds = OPTSNDDataset(cfg['data_root'], root/'data_manifests'/manifest, False)
    counts[split] = len(ds)
assert counts == {'train': 593, 'val': 149, 'test': 163}, counts
model = OneFormer3DSemantic()
pretrained = load_pretrained_backbone(model, pathlib.Path(cfg['pretrained']))
assert pretrained['loaded'] == 273, pretrained
print('[OK] torch', torch.__version__, 'CUDA', torch.version.cuda)
print('[OK] model parameters', sum(p.numel() for p in model.parameters()))
print('[OK] split counts', counts)
print('[OK] dataset root', cfg['data_root'])
print('[OK] pretrained backbone', pretrained)
"@
exit $LASTEXITCODE
