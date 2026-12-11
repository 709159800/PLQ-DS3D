param(
    [switch]$UseClassWeight,
    [switch]$NoClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$DataRoot = "__PUBLIC_DATA_ROOT__/OPT-SND"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $DataRoot -PathType Container)) {
    throw "OPT-SND dataset not found: $DataRoot"
}
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
    throw "Resume checkpoint not found: $Resume"
}
if ($UseClassWeight -and $NoClassWeight) {
    throw "UseClassWeight and NoClassWeight cannot be specified together."
}
if ($UseClassWeight) {
    throw "The official-logic OPT-SND protocol is unweighted. Remove -UseClassWeight."
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_optsnd_oacnns.py"),
    "--config", (Join-Path $ProjectRoot "configs\optsnd_oacnns_v1m1.yaml"),
    "--gpu", "$Gpu"
)
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
