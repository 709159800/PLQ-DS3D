param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 3,
    [int]$AccumSteps = 4,
    [int]$Loop = 12,
    [int]$Epochs = 100,
    [int]$ValInterval = 1,
    [int]$ValBatchSize = 3,
    [string]$Resume = "",
    [string]$RunDir = "",
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [switch]$SkipValidation,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0,
    [int]$CacheCleanupInterval = 5,
    [double]$CacheCleanupThreshold = 0.75,
    [int]$ValCacheCleanupInterval = 5,
    [double]$ValCacheCleanupThreshold = 0.75,
    [int]$MaxNonfiniteSkips = 5,
    [double]$MaxNonfiniteSkipRate = 0.02,
    [double]$ResumeLrScale = 0.2,
    [ValidateSet("onecycle", "multistep")]
    [string]$Scheduler = "onecycle",
    [int]$NonfiniteRetries = 2,
    [switch]$ResetNormStats,
    [switch]$FreezeBN,
    [switch]$ResetOptimizer
    ,[switch]$PreserveResumeEpoch
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.70,max_split_size_mb:256"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

foreach ($Required in @($Python, $SpconvSource, $CummSource)) {
    if (-not (Test-Path -LiteralPath $Required)) { throw "Required runtime path not found: $Required" }
}

$Arguments = @(
    "$ProjectRoot\tools\train_frd3d_ptv3.py",
    "--config", "$ProjectRoot\configs\frd3d_ptv3m1_rpe128.json",
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--loop", $Loop,
    "--epochs", $Epochs,
    "--val-interval", $ValInterval,
    "--val-batch-size", $ValBatchSize,
    "--cache-cleanup-interval", $CacheCleanupInterval,
    "--cache-cleanup-threshold", $CacheCleanupThreshold,
    "--val-cache-cleanup-interval", $ValCacheCleanupInterval,
    "--val-cache-cleanup-threshold", $ValCacheCleanupThreshold,
    "--max-nonfinite-skips", $MaxNonfiniteSkips,
    "--max-nonfinite-skip-rate", $MaxNonfiniteSkipRate,
    "--resume-lr-scale", $ResumeLrScale,
    "--scheduler", $Scheduler,
    "--nonfinite-retries", $NonfiniteRetries
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($RunDir) { $Arguments += @("--run-dir", $RunDir) }
if ($NoClassWeight) { $Arguments += "--no-class-weight" } else { $Arguments += "--use-class-weight" }
if ($DisableAmp) { $Arguments += "--disable-amp" }
if ($SkipValidation) { $Arguments += "--skip-validation" }
if ($ResetNormStats) { $Arguments += "--reset-norm-stats" }
if ($FreezeBN) { $Arguments += "--freeze-bn" }
if ($ResetOptimizer) { $Arguments += "--reset-optimizer" }
if ($PreserveResumeEpoch) { $Arguments += "--preserve-resume-epoch" }
if ($TrainLimit -gt 0) { $Arguments += @("--train-limit", $TrainLimit) }
if ($ValLimit -gt 0) { $Arguments += @("--val-limit", $ValLimit) }

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "PTv3_FRD3D training failed with exit code $LASTEXITCODE." }
