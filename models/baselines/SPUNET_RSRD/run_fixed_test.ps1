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
$Config = Join-Path $ProjectRoot "configs\rsrd_spunet_v1m1_z.yaml"
$EntryPoint = Join-Path $ProjectRoot "tools\evaluate_rsrd_fixed.py"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Pointcept/SpConv environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @(
    $EntryPoint,
    "--config", $Config,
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
