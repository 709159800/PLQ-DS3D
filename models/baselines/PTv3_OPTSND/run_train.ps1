param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 1,
    [int]$AccumSteps = 5,
    [int]$Epochs = 100,
    [int]$Loop = 4,
    [string]$Resume = "",
    [switch]$SafeResume,
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0,
    [int]$MemoryReportInterval = 0,
    [double]$BaseMaxLR = 0.002,
    [double]$BlockMaxLR = 0.0002,
    [switch]$FreezeBNStats
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

foreach ($Required in @($Python, $SpconvSource, $CummSource)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required runtime path not found: $Required"
    }
}

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_optsnd_ptv3.py"),
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--epochs", $Epochs,
    "--loop", $Loop,
    "--memory-report-interval", $MemoryReportInterval,
    "--base-max-lr", $BaseMaxLR,
    "--block-max-lr", $BlockMaxLR
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
if ($SafeResume) {
    if (-not $Resume) {
        throw "-SafeResume requires -Resume <checkpoint>."
    }
    $Arguments += "--safe-resume"
}
if ($FreezeBNStats) {
    $Arguments += "--freeze-bn-stats"
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($DisableAmp) {
    $Arguments += "--disable-amp"
}
if ($TrainLimit -gt 0) {
    $Arguments += @("--train-limit", $TrainLimit)
}
if ($ValLimit -gt 0) {
    $Arguments += @("--val-limit", $ValLimit)
}

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
