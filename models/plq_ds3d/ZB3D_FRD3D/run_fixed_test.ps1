param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1,
    [int]$MaxSamples = 0,
    [string]$OutputDir = "",
    [switch]$NoVisuals,
    [switch]$SkipLanguageGeneration,
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$Script = Join-Path $ProjectRoot "tools\evaluate_fixed_test.py"
$Config = Join-Path $ProjectRoot "configs\joint_training.yaml"

if ($Coverage -ne 1) {
    throw "ZB3D-FRD3D fixed comparison protocol requires Coverage=1."
}
foreach ($Required in @($Python, $SpconvSource, $CummSource, $Script, $Config, $Checkpoint)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required fixed-test path not found: $Required"
    }
}
if (-not $AllowConcurrent) {
    $OtherPython = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($OtherPython.Count -gt 0) {
        $Ids = ($OtherPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python process(es) already running (PID: $Ids). Finish the other GPU job first."
    }
}

$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.70,max_split_size_mb:256"

$CacheMarker = "__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/test/cache_complete.json"
if (-not (Test-Path -LiteralPath $CacheMarker -PathType Leaf)) {
    Write-Host "[ZB3D TEST] First run: building shared deterministic Test-152 voxel/inverse cache..." -ForegroundColor Cyan
    & $Python "__BASELINES_ROOT__/AGConv_FRD3D/tools/build_eval_cache.py" --split test
    if ($LASTEXITCODE -ne 0) {
        throw "FRD3D fixed Test-152 cache build failed with exit code $LASTEXITCODE."
    }
}

$Arguments = @(
    $Script,
    "--config", $Config,
    "--checkpoint", $Checkpoint,
    "--gpu", "$Gpu",
    "--coverage", "$Coverage"
)
if ($MaxSamples -gt 0) { $Arguments += @("--max-samples", "$MaxSamples") }
if ($OutputDir) { $Arguments += @("--output-dir", $OutputDir) }
if ($NoVisuals) { $Arguments += "--no-visuals" }
if ($SkipLanguageGeneration) { $Arguments += "--skip-language-generation" }

Write-Host "ZB3D_FRD3D fixed complete Test-152: GPU=$Gpu Checkpoint=$Checkpoint"
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D_FRD3D fixed Test-152 failed with exit code $LASTEXITCODE."
}
