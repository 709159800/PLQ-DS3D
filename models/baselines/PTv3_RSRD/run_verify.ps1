param(
    [int]$Gpu = 0,
    [int]$Points = 4096,
    [switch]$RealCloud,
    [int]$BatchSize = 5,
    [int]$PointMax = 100000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "__BASELINES_ROOT__/shared_sources/spconv;__BASELINES_ROOT__/shared_sources/cumm;$ProjectRoot"
$Arguments = @(
    (Join-Path $ProjectRoot "tools\verify_setup.py"),
    "--gpu", $Gpu,
    "--points", $Points,
    "--batch-size", $BatchSize,
    "--point-max", $PointMax
)
if ($RealCloud) { $Arguments += "--real-cloud" }
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
