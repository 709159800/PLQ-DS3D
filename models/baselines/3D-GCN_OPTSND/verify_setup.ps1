param([int]$Gpu = 0)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:CUDA_VISIBLE_DEVICES = "$Gpu"
& "__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe" (Join-Path $Root "tools\verify_setup.py")
exit $LASTEXITCODE
