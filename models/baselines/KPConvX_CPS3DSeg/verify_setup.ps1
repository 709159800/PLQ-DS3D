param(
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$EntryPoint = Join-Path $ProjectRoot "tools\verify_setup.py"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Pointcept/KPConvX environment not found: $Python"
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$AllocatorConfig = "garbage_collection_threshold:0.65"
$env:PYTORCH_ALLOC_CONF = $AllocatorConfig
$env:PYTORCH_CUDA_ALLOC_CONF = $AllocatorConfig

& $Python $EntryPoint
exit $LASTEXITCODE
