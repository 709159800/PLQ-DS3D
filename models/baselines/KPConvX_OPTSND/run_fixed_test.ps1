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

$env:PYTHONPATH = "$ProjectRoot;$ProjectRoot\libs"
$env:TORCH_CUDA_ARCH_LIST = "12.0"
Set-Location -LiteralPath $ProjectRoot

$Arguments = @(
    (Join-Path $ProjectRoot "tools\evaluate_optsnd_fixed.py"),
    "--config", (Join-Path $ProjectRoot "configs\optsnd_kpconvx_l.yaml"),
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
