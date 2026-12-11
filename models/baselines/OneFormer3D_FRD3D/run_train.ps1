param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 1,
    [string]$Resume = "",
    [switch]$Preflight,
    [switch]$NoClassWeight
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = Join-Path $Root "configs\frd3d_oneformer3d_semantic.json"
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "backend:native,garbage_collection_threshold:0.75,max_split_size_mb:256"

$arguments = @(
    (Join-Path $Root "tools\train_frd3d_oneformer3d.py"),
    "--config", $Config,
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps
)
if ($Resume) { $arguments += @("--resume", $Resume) }
if ($Preflight) { $arguments += "--preflight" }
if ($NoClassWeight) { $arguments += "--no-class-weight" }

& $Python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "OneFormer3D_FRD3D training failed with exit code $LASTEXITCODE."
}
