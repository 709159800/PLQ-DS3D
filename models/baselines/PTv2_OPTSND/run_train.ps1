param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 2,
    [int]$AccumSteps = 6,
    [int]$Epochs = 100,
    [int]$Loop = 10,
    [string]$Resume = "",
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [switch]$EnableCheckpointing,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_optsnd_ptv2.py"),
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--epochs", $Epochs,
    "--loop", $Loop
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($DisableAmp) {
    $Arguments += "--disable-amp"
}
if ($EnableCheckpointing) {
    $Arguments += "--enable-checkpointing"
}
if ($TrainLimit -gt 0) {
    $Arguments += @("--train-limit", $TrainLimit)
}
if ($ValLimit -gt 0) {
    $Arguments += @("--val-limit", $ValLimit)
}

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
