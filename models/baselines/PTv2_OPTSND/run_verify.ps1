param(
    [int]$Gpu = 0,
    [int]$Points = 4096,
    [switch]$RealCloud
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @(
    (Join-Path $ProjectRoot "tools\verify_setup.py"),
    "--gpu", $Gpu,
    "--points", $Points
)
if ($RealCloud) {
    $Arguments += "--real-cloud"
}
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
