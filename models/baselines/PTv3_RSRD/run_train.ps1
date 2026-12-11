param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 5,
    [int]$AccumSteps = 1,
    [int]$Epochs = 100,
    [int]$Loop = 5,
    [string]$Resume = "",
    [string]$RunDir = "",
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0,
    [int]$MemoryReportInterval = 0,
    [switch]$EpochOnlyOutput,
    [int]$NonfiniteRetries = 2,
    [int]$MaxNonfiniteSkips = 5,
    [double]$MaxNonfiniteSkipRate = 0.02,
    [double]$ResumeLrScale = 0.1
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
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

foreach ($Required in @($Python, $SpconvSource, $CummSource)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required runtime path not found: $Required"
    }
}

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_rsrd_ptv3.py"),
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--epochs", $Epochs,
    "--loop", $Loop,
    "--memory-report-interval", $MemoryReportInterval,
    "--nonfinite-retries", $NonfiniteRetries,
    "--max-nonfinite-skips", $MaxNonfiniteSkips,
    "--max-nonfinite-skip-rate", $MaxNonfiniteSkipRate,
    "--resume-lr-scale", $ResumeLrScale
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($RunDir) { $Arguments += @("--run-dir", $RunDir) }
if ($NoClassWeight) { $Arguments += "--no-class-weight" }
if ($DisableAmp) { $Arguments += "--disable-amp" }
if ($TrainLimit -gt 0) { $Arguments += @("--train-limit", $TrainLimit) }
if ($ValLimit -gt 0) { $Arguments += @("--val-limit", $ValLimit) }
if ($EpochOnlyOutput) { $Arguments += "--epoch-only-output" }

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
