param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 15,
    [int]$Epochs = 100,
    [int]$Loop = 15,
    [int]$CacheCleanupInterval = 5,
    [double]$CacheThresholdPercent = 75,
    [string]$Resume = "",
    [switch]$NoClassWeight
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Shared Python environment not found: $Python" }
$PointOps = Join-Path $Root "official_source\pointops_cuda.cp312-win_amd64.pyd"
if (-not (Test-Path -LiteralPath $PointOps -PathType Leaf)) { throw "PointOps CUDA extension not found: $PointOps" }
$env:POINTNAT_KNN_BACKEND = "pointops"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"
$env:PYTHONUNBUFFERED = "1"
& $Python (Join-Path $Root "tools\preflight_frd3d.py")
if ($LASTEXITCODE -ne 0) { throw "PointNAT_FRD3D preflight failed with exit code $LASTEXITCODE" }
$Arguments = @(
    (Join-Path $Root "tools\train_frd3d_pointnat.py"),
    "--gpu", "$Gpu", "--workers", "$Workers", "--batch-size", "$BatchSize",
    "--epochs", "$Epochs", "--loop", "$Loop",
    "--cache-cleanup-interval", "$CacheCleanupInterval",
    "--cache-threshold-percent", "$CacheThresholdPercent"
)
if ($NoClassWeight) { $Arguments += "--no-class-weight" }
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
    $Arguments += @("--resume", $Resume)
}
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "PointNAT_FRD3D training failed with exit code $LASTEXITCODE" }
