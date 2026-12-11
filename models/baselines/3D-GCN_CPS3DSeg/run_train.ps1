param(
    [string]$Resume = "",
    [int]$Gpu = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Data = "__PUBLIC_DATA_ROOT__/CPS3D-Seg/PointNeXt_CPS3Dseg_z"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Data -PathType Container)) { throw "CPS3D-Seg data not found: $Data" }
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
$Arguments = @(
    (Join-Path $Root "tools\train_cps3dseg_3dgcn.py"),
    "--config", (Join-Path $Root "configs\cps3dseg_3dgcn.yaml"),
    "--gpu", "$Gpu"
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
& $Python @Arguments
exit $LASTEXITCODE
