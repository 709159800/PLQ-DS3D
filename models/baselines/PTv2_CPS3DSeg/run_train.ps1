param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 1,
    [int]$AccumSteps = 5,
    [int]$Epochs = 100,
    [int]$Loop = 3,
    [string]$Resume = "",
    [string]$RunDir = "",
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [switch]$EnableCheckpointing,
    [switch]$DisableCheckpointing,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0,
    [int]$MemoryReportInterval = 0,
    [int]$CacheCleanupInterval = 25,
    [double]$CacheCleanupThreshold = 0.75
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}
if ($EnableCheckpointing -and $DisableCheckpointing) {
    throw "EnableCheckpointing and DisableCheckpointing cannot be used together."
}

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_cps3dseg_ptv2.py"),
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--epochs", $Epochs,
    "--loop", $Loop,
    "--memory-report-interval", $MemoryReportInterval,
    "--cache-cleanup-interval", $CacheCleanupInterval,
    "--cache-cleanup-threshold", $CacheCleanupThreshold
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
if ($RunDir) {
    $Arguments += @("--run-dir", $RunDir)
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($DisableAmp) {
    $Arguments += "--disable-amp"
}
if (-not $DisableCheckpointing) {
    $Arguments += "--enable-checkpointing"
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
