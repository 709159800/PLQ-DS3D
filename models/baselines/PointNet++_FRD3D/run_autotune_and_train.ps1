param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [int]$Loop = 15,
    [int]$Epochs = 100,
    [switch]$AllowConcurrent
)
$ErrorActionPreference = "Stop"

if (-not $AllowConcurrent) {
    $python = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($python.Count -gt 0) {
        $ids = ($python | Select-Object -ExpandProperty Id) -join ", "
        throw "Python process(es) are already running (PID: $ids). Finish the existing GPU job first, or explicitly pass -AllowConcurrent."
    }
}

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_warm_cache.ps1"
if ($LASTEXITCODE -ne 0) { throw "FRD3D cache warmup failed." }

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_benchmark_batches.ps1" `
    -Gpu $Gpu -Workers $Workers
if ($LASTEXITCODE -ne 0) { throw "PointNet++ batch autotune failed." }

$benchmark = Get-Content -LiteralPath "$PSScriptRoot\metadata\batch_benchmark.json" -Raw | ConvertFrom-Json
$batch = [int]$benchmark.fastest_batch_size
Write-Host "[FRD3D] Autotune selected physical batch $batch. Starting formal training."
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_train.ps1" `
    -Gpu $Gpu -Workers $Workers -BatchSize $batch -AccumSteps 1 -Loop $Loop -Epochs $Epochs -SkipCacheWarmup
if ($LASTEXITCODE -ne 0) { throw "PointNet++_FRD3D formal training failed." }
