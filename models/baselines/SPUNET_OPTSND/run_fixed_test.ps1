param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$OutDir = "",
    [int]$Gpu = 0,
    [switch]$NoPly,
    [switch]$NoProbabilities
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Checkpoint not found: $Checkpoint"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @(
    (Join-Path $ProjectRoot "tools\evaluate_optsnd_fixed.py"),
    "--config", (Join-Path $ProjectRoot "configs\optsnd_spunet_v1m1.yaml"),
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
