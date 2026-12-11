param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchNum = 3,
    [int]$CacheCleanupInterval = 1,
    [double]$CacheThresholdPercent = 75,
    [string]$Resume = "",
    [ValidateSet("hybrid50", "official_potential")]
    [string]$SamplingMode = "hybrid50",
    [switch]$NoClassWeight,
    [int]$MaxEpochs = 200
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if ($Workers -ne 0) { throw "AGConv_FRD3D uses deterministic potential state; Workers must be 0." }
& $Python (Join-Path $Root "tools\preflight_frd3d.py")
if ($LASTEXITCODE -ne 0) { throw "AGConv_FRD3D preflight failed with exit code $LASTEXITCODE" }
$ValMarker = Join-Path $Root "data_cache\voxel001_v1\val\cache_complete.json"
if (-not (Test-Path -LiteralPath $ValMarker -PathType Leaf)) {
    Write-Host "[FRD3D] First run: building the independent complete Val-151 voxel/inverse cache..." -ForegroundColor Cyan
    & $Python (Join-Path $Root "tools\build_eval_cache.py") --split val
    if ($LASTEXITCODE -ne 0) { throw "FRD3D Val-151 cache build failed with exit code $LASTEXITCODE" }
}
$Arguments = @(
    (Join-Path $Root "tools\train_frd3d_agconv.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-num", "$BatchNum",
    "--cache-cleanup-interval", "$CacheCleanupInterval",
    "--cache-threshold-percent", "$CacheThresholdPercent",
    "--sampling-mode", $SamplingMode,
    "--max-epochs", "$MaxEpochs",
    "--full-val-interval", "10"
)
if ($NoClassWeight) { $Arguments += "--no-class-weight" } else { $Arguments += "--class-weight" }
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
    $Arguments += @("--resume", $Resume)
}
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "AGConv_FRD3D training failed with exit code $LASTEXITCODE" }
