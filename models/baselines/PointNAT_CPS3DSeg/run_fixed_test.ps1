param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [string]$OutDir = "",
    [switch]$NoPly,
    [switch]$NoProbabilities
)

$ErrorActionPreference = "Stop"
$env:POINTNAT_KNN_BACKEND = "pointops"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}

$Arguments = @(
    (Join-Path $Root "tools\evaluate_cps3dseg_fixed.py"),
    "--checkpoint", $Checkpoint,
    "--gpu", "$Gpu"
)
if ($OutDir) {
    $Arguments += @("--out-dir", $OutDir)
}
if ($NoPly) {
    $Arguments += "--no-ply"
}
if ($NoProbabilities) {
    $Arguments += "--no-probabilities"
}

& $Python @Arguments
exit $LASTEXITCODE
