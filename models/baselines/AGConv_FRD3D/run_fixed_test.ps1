param(
    [Parameter(Mandatory=$true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [switch]$NoPly
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
$TestMarker = Join-Path $Root "data_cache\voxel001_v1\test\cache_complete.json"
if (-not (Test-Path -LiteralPath $TestMarker -PathType Leaf)) {
    Write-Host "[FRD3D] First fixed test: building the independent complete Test-152 voxel/inverse cache..." -ForegroundColor Cyan
    & $Python (Join-Path $Root "tools\build_eval_cache.py") --split test
    if ($LASTEXITCODE -ne 0) { throw "FRD3D Test-152 cache build failed with exit code $LASTEXITCODE" }
}
$Arguments = @((Join-Path $Root "tools\evaluate_frd3d_fixed.py"), "--checkpoint", $Checkpoint, "--gpu", "$Gpu")
if ($NoPly) { $Arguments += "--no-ply" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "AGConv_FRD3D fixed test failed with exit code $LASTEXITCODE" }

