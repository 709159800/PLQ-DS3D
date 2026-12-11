param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 1,
    [int]$Epochs = 100,
    [int]$Loop = 8,
    [string]$Resume = "",
    [switch]$UseClassWeight,
    [switch]$NoClassWeight,
    [switch]$AllowUnsafeBatch
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Python environment not found: $Python"
}
if ($BatchSize -gt 8 -and -not $AllowUnsafeBatch) {
    throw "BatchSize $BatchSize exceeds the configured CPS3DSeg limit 8. Use -AllowUnsafeBatch only after a separate memory check."
}
if ($UseClassWeight -and $NoClassWeight) {
    throw "UseClassWeight and NoClassWeight cannot be enabled together."
}
$PointOps = Join-Path $Root "official_source\pointops_cuda.cp312-win_amd64.pyd"
if (-not (Test-Path -LiteralPath $PointOps -PathType Leaf)) {
    throw "Exact CUDA-KNN extension not found: $PointOps"
}
$env:POINTNAT_KNN_BACKEND = "pointops"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"

$Arguments = @(
    (Join-Path $Root "tools\train_cps3dseg_pointnat.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--accum-steps", "$AccumSteps",
    "--epochs", "$Epochs",
    "--loop", "$Loop"
)
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
if ($UseClassWeight) {
    $Arguments += "--use-class-weight"
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}

& $Python @Arguments
exit $LASTEXITCODE
