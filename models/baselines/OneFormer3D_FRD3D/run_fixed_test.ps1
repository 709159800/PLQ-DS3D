param(
    [int]$Gpu = 0,
    [string]$Checkpoint = "",
    [int]$Coverage = 1,
    [int]$EvalBatch = 8,
    [switch]$NoVisuals,
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if ($Coverage -ne 1) {
    throw "The fixed FRD3D comparison protocol requires Coverage=1."
}
if (-not $AllowConcurrent) {
    $OtherPython = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($OtherPython.Count -gt 0) {
        $Ids = ($OtherPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python process(es) already running (PID: $Ids). Finish the other GPU job first, or explicitly use -AllowConcurrent."
    }
}
if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $Best = Get-ChildItem -LiteralPath (Join-Path $Root "log\frd3d") -Recurse -File -Filter "best_val_miou.pth" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -eq $Best) {
        throw "No best_val_miou.pth found under $Root\log\frd3d."
    }
    $Checkpoint = $Best.FullName
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.70,max_split_size_mb:256"

$CacheMarker = "__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/test/cache_complete.json"
if (-not (Test-Path -LiteralPath $CacheMarker -PathType Leaf)) {
    Write-Host "[FRD3D] First fixed test: building shared deterministic Test-152 voxel/inverse cache..." -ForegroundColor Cyan
    & $Python "__BASELINES_ROOT__/AGConv_FRD3D/tools/build_eval_cache.py" --split test
    if ($LASTEXITCODE -ne 0) {
        throw "FRD3D fixed Test-152 cache build failed with exit code $LASTEXITCODE."
    }
}

$Arguments = @(
    (Join-Path $Root "tools\evaluate_frd3d_fixed.py"),
    "--checkpoint", $Checkpoint,
    "--gpu", "$Gpu",
    "--coverage", "$Coverage",
    "--eval-batch", "$EvalBatch"
)
if ($NoVisuals) {
    $Arguments += "--no-visuals"
}
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "OneFormer3D_FRD3D fixed Test-152 evaluation failed with exit code $LASTEXITCODE."
}
