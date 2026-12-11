param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [int]$BatchSize = 0,
    [int]$AccumSteps = 1,
    [int]$Loop = 15,
    [int]$Epochs = 100,
    [string]$Resume = "",
    [switch]$SkipCacheWarmup
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnet2_env.ps1"
if ([string]::IsNullOrWhiteSpace($Resume)) {
    $candidate = Get-ChildItem -LiteralPath "$PSScriptRoot\log\frd3d" -Filter latest.pth -File -Recurse |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $candidate) { throw "No latest.pth checkpoint was found under $PSScriptRoot\log\frd3d" }
    $Resume = $candidate.FullName
}
$Resume = [System.IO.Path]::GetFullPath($Resume)
if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Resume checkpoint not found: $Resume" }
if ($BatchSize -le 0) {
    $benchmarkPath = "$PSScriptRoot\metadata\batch_benchmark.json"
    if (Test-Path -LiteralPath $benchmarkPath -PathType Leaf) {
        $benchmark = Get-Content -LiteralPath $benchmarkPath -Raw | ConvertFrom-Json
        $BatchSize = [int]$benchmark.fastest_batch_size
    }
    else {
        $BatchSize = 8
    }
}
if (-not $SkipCacheWarmup) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_warm_cache.ps1"
    if ($LASTEXITCODE -ne 0) { throw "FRD3D cache warmup failed." }
}
& $script:PointNet2Python "$PSScriptRoot\tools\train_frd3d.py" `
    --gpu $Gpu --workers $Workers --batch-size $BatchSize --accum-steps $AccumSteps `
    --loop $Loop --epochs $Epochs --resume $Resume
if ($LASTEXITCODE -ne 0) { throw "PointNet++_FRD3D resume failed with exit code $LASTEXITCODE." }
