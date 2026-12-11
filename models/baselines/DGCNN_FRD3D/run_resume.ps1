param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 4,
    [int]$AccumSteps = 6,
    [int]$EvalBatchSize = 1,
    [int]$Epochs = 100,
    [int]$ValInterval = 1,
    [int]$CacheCleanupInterval = 100,
    [double]$CacheThresholdPercent = 75.0,
    [string]$Checkpoint = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Checkpoint) {
    $Latest = Get-ChildItem -LiteralPath (Join-Path $Root "log\frd3d") -Recurse -Filter "latest.pth" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $Latest) {
        throw "No latest.pth found under $(Join-Path $Root 'log\frd3d')."
    }
    $Checkpoint = $Latest.FullName
}
Write-Host "[FRD3D] Resume checkpoint: $Checkpoint"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "run_train.ps1") `
    -Gpu $Gpu -Workers $Workers -BatchSize $BatchSize -AccumSteps $AccumSteps `
    -EvalBatchSize $EvalBatchSize -Epochs $Epochs -ValInterval $ValInterval `
    -CacheCleanupInterval $CacheCleanupInterval -CacheThresholdPercent $CacheThresholdPercent `
    -Resume $Checkpoint -SkipPreflight
exit $LASTEXITCODE
