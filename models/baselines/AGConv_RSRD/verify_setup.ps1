param(
    [int]$Gpu = 0,
    [switch]$SkipGpu
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @((Join-Path $Root "tools\verify_setup.py"), "--gpu", "$Gpu")
if ($SkipGpu) {
    $Arguments += "--skip-gpu"
}
& $Python @Arguments
exit $LASTEXITCODE
