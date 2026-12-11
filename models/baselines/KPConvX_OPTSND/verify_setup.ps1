$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:PYTHONPATH = "$ProjectRoot;$ProjectRoot\libs"
$env:TORCH_CUDA_ARCH_LIST = "12.0"
Set-Location -LiteralPath $ProjectRoot
& $Python "$ProjectRoot\tools\verify_setup.py"
exit $LASTEXITCODE
