param(
    [int]$Gpu = 0,
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = Join-Path $ProjectRoot "configs\cps3dseg_spunet_v1m1_z.yaml"
$EntryPoint = Join-Path $ProjectRoot "tools\train_cps3dseg_spunet.py"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Pointcept/SpConv environment not found: $Python"
}
if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot "data\cps3dseg_z_v2"))) {
    throw "Project-local CPS3D-Seg data not found"
}
if ($Resume -and -not (Test-Path -LiteralPath $Resume)) {
    throw "Resume checkpoint not found: $Resume"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"

$Arguments = @($EntryPoint, "--config", $Config, "--gpu", "$Gpu")
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
