param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [switch]$SkipCacheWarmup,
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnext_env.ps1"
Set-Location -LiteralPath $script:PointNeXtProject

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

if ([string]::IsNullOrWhiteSpace($Resume)) {
    $latest = Get-ChildItem -LiteralPath "$PSScriptRoot\log\frd3d" -Recurse -Filter "latest.pth" -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $latest) { throw "No latest.pth found under $PSScriptRoot\log\frd3d" }
    $Resume = $latest.FullName
}
Write-Host "[FRD3D] Resume: $Resume"
& $script:PointNeXtPython "$PSScriptRoot\tools\train_frd3d.py" `
    --gpu $Gpu --workers $Workers --resume $Resume
if ($LASTEXITCODE -ne 0) { throw "PointNeXt_FRD3D resume failed with exit code $LASTEXITCODE." }
