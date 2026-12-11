param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 4,
    [int]$AccumSteps = 6,
    [int]$EvalBatchSize = 1,
    [int]$Epochs = 100,
    [int]$ValInterval = 1,
    [int]$CacheCleanupInterval = 100,
    [double]$CacheThresholdPercent = 75.0,
    [string]$Resume = "",
    [switch]$NoClassWeight,
    [switch]$SkipPreflight
)

$ErrorActionPreference = "Stop"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if ($Workers -ne 0) {
    throw "DGCNN_FRD3D requires -Workers 0 for grouped memory-mapped cloud loading."
}
if (-not $SkipPreflight) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "run_preflight.ps1") -Gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "DGCNN_FRD3D preflight failed with exit code $LASTEXITCODE."
    }
}
$Arguments = @(
    (Join-Path $Root "tools\train_frd3d_dgcnn.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--accum-steps", "$AccumSteps",
    "--eval-batch-size", "$EvalBatchSize",
    "--epochs", "$Epochs",
    "--val-interval", "$ValInterval",
    "--cache-cleanup-interval", "$CacheCleanupInterval",
    "--cache-threshold-percent", "$CacheThresholdPercent"
)
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
else {
    $Arguments += "--use-class-weight"
}
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "DGCNN_FRD3D training failed with exit code $LASTEXITCODE."
}
