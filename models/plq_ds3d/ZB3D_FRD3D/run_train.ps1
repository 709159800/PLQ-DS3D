param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 2,
    [int]$AccumSteps = 4,
    [string]$Resume = "",
    [switch]$Preflight,
    [int]$PreflightSamples = 1,
    [switch]$SkipValidation,
    [int]$Epochs = 0,
    [int]$MaxTrainSamples = 0,
    [string]$ConfigPath = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = if ($ConfigPath) { $ConfigPath } else { Join-Path $Root "configs\joint_training.yaml" }

if ($BatchSize -notin @(1, 2, 4, 8)) {
    throw "ZB3D_FRD3D supports Physical Batch 1, 2, 4 or 8."
}
$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.70,max_split_size_mb:256"

$arguments = @(
    (Join-Path $Root "tools\train_joint.py"),
    "--config", $Config,
    "--gpu", 0,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps
)
if ($Epochs -gt 0) { $arguments += @("--epochs", $Epochs) }
if ($MaxTrainSamples -gt 0) { $arguments += @("--max-train-samples", $MaxTrainSamples) }
if ($Resume) { $arguments += @("--resume", $Resume) }
if ($Preflight) { $arguments += @("--preflight", "--preflight-samples", $PreflightSamples) }
if ($SkipValidation) { $arguments += "--skip-validation" }

Write-Host "[ZB3D-FRD3D] GPU=$Gpu Workers=$Workers PhysicalBatch=$BatchSize AccumSteps=$AccumSteps EffectiveBatch=$($BatchSize*$AccumSteps)"
Write-Host "[ZB3D-FRD3D] Config=$Config"
Write-Host "[ZB3D-FRD3D] Cache cleanup check interval=4 physical microbatches (conditional process-local release)"
& $Python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D_FRD3D training failed with exit code $LASTEXITCODE."
}
