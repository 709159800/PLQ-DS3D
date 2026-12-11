$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnext_env.ps1"
Set-Location -LiteralPath $script:PointNeXtProject
& $script:PointNeXtPython "$PSScriptRoot\tools\warm_frd3d_train_cache.py"
if ($LASTEXITCODE -ne 0) { throw "FRD3D cache warmup failed with exit code $LASTEXITCODE." }
