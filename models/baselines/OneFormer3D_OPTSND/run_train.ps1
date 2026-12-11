param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 2,
    [ValidateSet("fp32", "bf16", "fp16")]
    [string]$Precision = "fp32",
    [string]$Resume = "",
    [switch]$UseClassWeight,
    [switch]$NoClassWeight,
    [switch]$Preflight,
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Weights = "__BASELINES_ROOT__/shared_weights/oneformer3d/instance-only-oneformer3d_1xb2_scannet-and-structured3d.pth"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath "__PUBLIC_DATA_ROOT__/OPT-SND" -PathType Container)) {
    throw "OPT-SND dataset not found: __PUBLIC_DATA_ROOT__/OPT-SND"
}
if (-not $Preflight -and -not $Resume -and -not (Test-Path -LiteralPath $Weights -PathType Leaf)) {
    throw "Official pretrained checkpoint is missing. Run download_pretrained.ps1 once."
}
if ($UseClassWeight -and $NoClassWeight) {
    throw "UseClassWeight and NoClassWeight cannot be enabled together."
}
if ($Resume -eq "latest") {
    $Latest = Get-ChildItem -LiteralPath (Join-Path $Root "log\optsnd") -Recurse -Filter "latest.pth" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $Latest) {
        throw "No latest.pth checkpoint was found."
    }
    $Resume = $Latest.FullName
}
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
    throw "Checkpoint not found: $Resume"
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

$Arguments = @(
    (Join-Path $Root "tools\train_optsnd_oneformer3d.py"),
    "--config", (Join-Path $Root "configs\optsnd_oneformer3d_semantic.json"),
    "--gpu", "$Gpu",
    "--workers", "$Workers",
    "--batch-size", "$BatchSize",
    "--precision", "$Precision"
)
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}
if ($UseClassWeight) {
    $Arguments += "--use-class-weight"
}
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
}
if ($Preflight) {
    $Arguments += "--preflight"
}

& $Python @Arguments
exit $LASTEXITCODE
