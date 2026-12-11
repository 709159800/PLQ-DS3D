param(
    [switch]$UseClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath "__PUBLIC_DATA_ROOT__/OPT-SND")) {
    throw "OPT-SND dataset not found: __PUBLIC_DATA_ROOT__/OPT-SND"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_optsnd_spunet.py"),
    "--config", (Join-Path $ProjectRoot "configs\optsnd_spunet_v1m1.yaml"),
    "--gpu", "$Gpu"
)
if ($UseClassWeight) {
    $Arguments += "--use-class-weight"
}
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
