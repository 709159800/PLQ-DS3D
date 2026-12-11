param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 1,
    [int]$Loop = 15,
    [int]$Epochs = 100,
    [string]$Resume = "",
    [switch]$SkipCacheWarmup,
    [ValidateSet("mild", "none")][string]$ClassWeightMode = "mild",
    [ValidateSet("hybrid50", "official_random")][string]$SamplingMode = "hybrid50"
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnet2_env.ps1"
Set-Location -LiteralPath $script:PointNet2Project

$required = @(
    "$PSScriptRoot\metadata\luminance_stats.json",
    "$PSScriptRoot\metadata\class_weights.json",
    "$PSScriptRoot\data_splits\FRD3D_fixed_v1\test_fixed_152.txt",
    "__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1/cache_complete.json"
)
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required FRD3D artifact not found: $path" }
}
if (-not $SkipCacheWarmup) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_warm_cache.ps1"
    if ($LASTEXITCODE -ne 0) { throw "FRD3D cache warmup failed." }
}

$Arguments = @(
    "$PSScriptRoot\tools\train_frd3d.py",
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--accum-steps", "$AccumSteps",
    "--loop", "$Loop",
    "--epochs", "$Epochs",
    "--class-weight-mode", $ClassWeightMode,
    "--sampling-mode", $SamplingMode
)
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Resume checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
& $script:PointNet2Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "PointNet++_FRD3D training failed with exit code $LASTEXITCODE." }
