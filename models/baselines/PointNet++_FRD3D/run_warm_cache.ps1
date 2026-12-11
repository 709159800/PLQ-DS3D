$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnet2_env.ps1"
& $script:PointNet2Python "$PSScriptRoot\tools\warm_frd3d_train_cache.py" `
    --cache-root "__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1"
if ($LASTEXITCODE -ne 0) { throw "FRD3D cache warmup failed with exit code $LASTEXITCODE." }
