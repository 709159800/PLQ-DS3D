param(
    [int]$Gpu = 0,
    [switch]$Forward
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @(
    (Join-Path $Root "tools\verify_setup.py"),
    "--gpu", "$Gpu"
)
if ($Forward) {
    $Arguments += "--forward"
}
& $Python @Arguments
exit $LASTEXITCODE
