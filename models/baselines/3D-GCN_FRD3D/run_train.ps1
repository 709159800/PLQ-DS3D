param(
    [int]$Gpu = 0,
    [int]$BatchSize = 12,
    [int]$Workers = 2,
    [switch]$NoClassWeight,
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Data = "__FRD3D_ROOT__/PointCloud_NPY"
$Cache = "__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Data -PathType Container)) { throw "FRD3D data not found: $Data" }
if (-not (Test-Path -LiteralPath $Cache -PathType Container)) { throw "FRD3D 0.01-mm cache not found: $Cache" }
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
if ($BatchSize -lt 1) { throw "BatchSize must be positive" }
$Arguments = @(
    (Join-Path $Root "tools\train_frd3d_3dgcn.py"),
    "--config", (Join-Path $Root "configs\frd3d_3dgcn.yaml"),
    "--gpu", "$Gpu",
    "--batch-size", "$BatchSize",
    "--workers", "$Workers"
)
if ($NoClassWeight) { $Arguments += "--no-class-weight" }
if ($Resume) { $Arguments += @("--resume", $Resume) }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "3D-GCN_FRD3D training failed with exit code $LASTEXITCODE." }
