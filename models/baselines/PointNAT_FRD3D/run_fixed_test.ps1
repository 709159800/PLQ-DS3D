param(
    [string]$Checkpoint = "__BASELINES_ROOT__/PointNAT_FRD3D/log/frd3d/PointNAT-Official100-Voxel001-Loop15-B15-Weighted-20260817-124231/checkpoint/latest.pth",
    [int]$Gpu = 0,
    [int]$EvalBatchSize = 15,
    [int]$Limit = 0,
    [string]$OutDir = "",
    [switch]$SaveProbabilities,
    [switch]$NoVisuals
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}

$env:POINTNAT_KNN_BACKEND = "pointops"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"
$env:PYTHONUNBUFFERED = "1"

$Arguments = @(
    (Join-Path $Root "tools\evaluate_frd3d_fixed.py"),
    "--checkpoint", $Checkpoint,
    "--gpu", "$Gpu",
    "--eval-batch-size", "$EvalBatchSize",
    "--limit", "$Limit"
)
if ($OutDir) {
    $Arguments += @("--out-dir", $OutDir)
}
if ($SaveProbabilities) {
    $Arguments += "--save-probabilities"
}
if ($NoVisuals) {
    $Arguments += "--no-visuals"
}

& $Python @Arguments
exit $LASTEXITCODE
