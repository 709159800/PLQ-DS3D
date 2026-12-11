param([switch]$Force)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnext_env.ps1"
Set-Location -LiteralPath $script:PointNeXtProject
$arguments = @("$PSScriptRoot\tools\build_frd3d_train_cache.py")
if ($Force) { $arguments += "--force" }
& $script:PointNeXtPython @arguments
if ($LASTEXITCODE -ne 0) { throw "FRD3D train cache build failed with exit code $LASTEXITCODE." }
