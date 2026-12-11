param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 3,
    [int]$EvalBatchSize = 8,
    [int]$Epochs = 100,
    [string]$Resume = "",
    [switch]$NoClassWeight
)

$ErrorActionPreference = "Stop"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

$Arguments = @(
    (Join-Path $Root "tools\train_optsnd_dgcnn.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--accum-steps", "$AccumSteps",
    "--eval-batch-size", "$EvalBatchSize",
    "--epochs", "$Epochs"
)
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
else {
    $Arguments += "--use-class-weight"
}

& $Python @Arguments
exit $LASTEXITCODE
