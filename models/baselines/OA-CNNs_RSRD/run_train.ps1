param(
    [switch]$UseClassWeight,
    [switch]$NoClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = Join-Path $ProjectRoot "configs\rsrd_oacnns_v1m1_z.yaml"
$EntryPoint = Join-Path $ProjectRoot "tools\train_rsrd_oacnns.py"
$DataRoot = Join-Path $ProjectRoot "data\rsrd_official90_v1"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $DataRoot -PathType Container)) {
    throw "Project-local RSRD data not found: $DataRoot"
}
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
    throw "Resume checkpoint not found: $Resume"
}
if ($UseClassWeight -and $NoClassWeight) {
    throw "UseClassWeight and NoClassWeight cannot be specified together."
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @($EntryPoint, "--config", $Config, "--gpu", "$Gpu")
if ($UseClassWeight) {
    $Arguments += "--use-class-weight"
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
