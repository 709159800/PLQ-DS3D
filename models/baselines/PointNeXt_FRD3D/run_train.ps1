param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [int]$BatchSize = 21,
    [int]$AccumSteps = 1,
    [int]$Loop = 15,
    [string]$Resume = "",
    [switch]$SkipCacheWarmup,
    [ValidateSet("mild", "none")][string]$ClassWeightMode = "mild",
    [ValidateSet("hybrid50", "official_random")][string]$SamplingMode = "hybrid50"
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnext_env.ps1"
Set-Location -LiteralPath $script:PointNeXtProject

if (-not (Test-Path -LiteralPath "$PSScriptRoot\metadata\luminance_stats.json")) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_preflight.ps1" -Gpu $Gpu
    if ($LASTEXITCODE -ne 0) { throw "Preflight failed." }
}

$cacheMarker = "$PSScriptRoot\cache\train_voxel001_v1\cache_complete.json"
if (-not (Test-Path -LiteralPath $cacheMarker)) {
    Write-Host "[FRD3D] Building the one-time 0.01 mm training cache..."
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_build_cache.ps1"
    if ($LASTEXITCODE -ne 0) { throw "Training cache build failed." }
}

if (-not $SkipCacheWarmup) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_warm_cache.ps1"
    if ($LASTEXITCODE -ne 0) { throw "Training cache warmup failed." }
}

$Arguments = @(
    "$PSScriptRoot\tools\train_frd3d.py",
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--accum-steps", "$AccumSteps",
    "--loop", "$Loop",
    "--class-weight-mode", $ClassWeightMode,
    "--sampling-mode", $SamplingMode
)
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Resume checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
& $script:PointNeXtPython @Arguments
if ($LASTEXITCODE -ne 0) { throw "PointNeXt_FRD3D training failed with exit code $LASTEXITCODE." }
