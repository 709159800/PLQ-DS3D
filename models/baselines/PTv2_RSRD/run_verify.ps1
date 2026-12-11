param(
    [int]$Gpu = 0,
    [int]$Points = 4096,
    [switch]$RealCloud,
    [int]$BatchSize = 5,
    [int]$PointMax = 100000,
    [switch]$EnableCheckpointing
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @(
    (Join-Path $ProjectRoot "tools\verify_setup.py"),
    "--gpu", $Gpu,
    "--points", $Points,
    "--batch-size", $BatchSize,
    "--point-max", $PointMax
)
if ($RealCloud) {
    $Arguments += "--real-cloud"
}
if ($EnableCheckpointing) {
    $Arguments += "--enable-checkpointing"
}
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
