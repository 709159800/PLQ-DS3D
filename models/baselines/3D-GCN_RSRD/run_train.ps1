param(
    [switch]$UseClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SourceData = "__PUBLIC_DATA_ROOT__/RSRD/rsrd_segmentation"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $SourceData -PathType Container)) { throw "RSRD source data not found: $SourceData" }
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
$Arguments = @(
    (Join-Path $Root "tools\train_rsrd_3dgcn.py"),
    "--config", (Join-Path $Root "configs\rsrd_3dgcn.yaml"),
    "--gpu", "$Gpu"
)
if ($UseClassWeight) { $Arguments += "--use-class-weight" }
if ($Resume) { $Arguments += @("--resume", $Resume) }
& $Python @Arguments
exit $LASTEXITCODE
