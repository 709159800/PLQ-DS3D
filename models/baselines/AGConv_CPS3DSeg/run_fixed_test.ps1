param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
& $Python (Join-Path $Root "tools\evaluate_cps3dseg_fixed.py") `
    --checkpoint $Checkpoint `
    --gpu "$Gpu" `
    --coverage "$Coverage"
exit $LASTEXITCODE
