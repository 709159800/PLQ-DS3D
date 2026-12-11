param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [string]$OutDir = "",
    [int]$Gpu = 0,
    [switch]$NoPly,
    [switch]$NoProbabilities
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
$Arguments = @(
    (Join-Path $Root "tools\evaluate_optsnd_fixed.py"),
    "--config", (Join-Path $Root "configs\optsnd_3dgcn.yaml"),
    "--checkpoint", $Checkpoint, "--gpu", "$Gpu"
)
if ($OutDir) { $Arguments += @("--out-dir", $OutDir) }
if ($NoPly) { $Arguments += "--no-ply" }
if ($NoProbabilities) { $Arguments += "--no-probabilities" }
& $Python @Arguments
exit $LASTEXITCODE
