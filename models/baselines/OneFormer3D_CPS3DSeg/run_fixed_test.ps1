param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1,
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
if ($Coverage -ne 1) {
    throw "The fixed comparison protocol requires Coverage=1."
}
if (-not $AllowConcurrent) {
    $OtherPython = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($OtherPython.Count -gt 0) {
        $Ids = ($OtherPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python process(es) already running (PID: $Ids). Finish the other GPU job first, or explicitly use -AllowConcurrent."
    }
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"

& $Python (Join-Path $Root "tools\evaluate_cps3dseg_oneformer3d.py") `
    --checkpoint $Checkpoint `
    --gpu $Gpu `
    --coverage $Coverage
exit $LASTEXITCODE
