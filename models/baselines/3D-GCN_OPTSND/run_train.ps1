param(
    [switch]$UseClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath "__PUBLIC_DATA_ROOT__/OPT-SND" -PathType Container)) { throw "OPT-SND data not found" }
if ($Resume -and -not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
$Arguments = @(
    (Join-Path $Root "tools\train_optsnd_3dgcn.py"),
    "--config", (Join-Path $Root "configs\optsnd_3dgcn.yaml"),
    "--gpu", "$Gpu"
)
if ($UseClassWeight) { $Arguments += "--use-class-weight" }
if ($Resume) { $Arguments += @("--resume", $Resume) }
& $Python @Arguments
exit $LASTEXITCODE
