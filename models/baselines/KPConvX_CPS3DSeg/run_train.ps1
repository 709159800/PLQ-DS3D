param(
    [int]$Gpu = 0,
    [int]$Workers = 2,
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = Join-Path $ProjectRoot "configs\cps3dseg_kpconvx_l_z.yaml"
$EntryPoint = Join-Path $ProjectRoot "tools\train_cps3dseg_kpconvx.py"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Pointcept/KPConvX environment not found: $Python"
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
$AllocatorConfig = "garbage_collection_threshold:0.65"
$env:PYTORCH_ALLOC_CONF = $AllocatorConfig
$env:PYTORCH_CUDA_ALLOC_CONF = $AllocatorConfig

$Arguments = @(
    $EntryPoint,
    "--config", $Config,
    "--gpu", "$Gpu",
    "--workers", "$Workers"
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
