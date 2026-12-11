param(
    [int]$Gpu = 0,
    [int]$Epochs = 100,
    [int]$Workers = 0
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Resume = Join-Path $ProjectRoot 'log\frd3d\PTv3m1-RPE128-FRD3D-Voxel001-Loop12-P100K-B3A4-Weighted-20260911-131744\checkpoint\latest.pth'
$RunDir = Split-Path -Parent (Split-Path -Parent $Resume)
if (!(Test-Path -LiteralPath $Resume)) { throw "Resume checkpoint not found: $Resume" }
& (Join-Path $ProjectRoot 'run_train.ps1') `
  -Gpu $Gpu -Workers $Workers -BatchSize 2 -AccumSteps 6 -Loop 12 `
  -Epochs $Epochs -ValInterval 1 -ValBatchSize 2 `
  -Resume $Resume -RunDir $RunDir `
  -CacheCleanupInterval 1 -CacheCleanupThreshold 0.70 `
  -ValCacheCleanupInterval 1 -ValCacheCleanupThreshold 0.70 `
  -MaxNonfiniteSkips 5 -MaxNonfiniteSkipRate 0.02 `
  -ResumeLrScale 0.10 -Scheduler onecycle -NonfiniteRetries 2 `
  -FreezeBN -ResetNormStats -PreserveResumeEpoch
if ($LASTEXITCODE -ne 0) { throw "PTv3 stable resume failed with exit code $LASTEXITCODE." }
