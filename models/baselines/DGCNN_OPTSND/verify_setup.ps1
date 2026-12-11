param(
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

& $Python (Join-Path $Root "tools\verify_setup.py") --gpu "$Gpu"
exit $LASTEXITCODE

