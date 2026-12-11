param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [string]$SampleId = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
$Arguments = @(
    (Join-Path $Root "tools\evaluate_cps3dseg_fixed.py"),
    "--config", (Join-Path $Root "configs\cps3dseg_3dgcn.yaml"),
    "--checkpoint", $Checkpoint,
    "--gpu", "$Gpu"
)
if ($SampleId) { $Arguments += @("--sample-id", $SampleId) }
& $Python @Arguments
exit $LASTEXITCODE
