param(
    [int]$Gpu = 0,
    [int]$Workers = 4,
    [switch]$NoClassWeight,
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @(
    (Join-Path $Root "tools\train_rsrd_agconv.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers"
)
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
} else {
    $Arguments += "--class-weight"
}
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Checkpoint not found: $Resume"
    }
    $Arguments += @("--resume", $Resume)
}
& $Python @Arguments
exit $LASTEXITCODE
