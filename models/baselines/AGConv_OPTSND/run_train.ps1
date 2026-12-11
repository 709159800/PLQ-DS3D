param(
    [int]$Gpu = 0,
    [int]$Workers = 4,
    [switch]$UseClassWeight,
    [switch]$NoClassWeight,
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Arguments = @(
    (Join-Path $Root "tools\train_optsnd_agconv.py"),
    "--gpu", "$Gpu",
    "--workers", "$Workers"
)
if ($UseClassWeight -and $NoClassWeight) { throw "UseClassWeight and NoClassWeight cannot be used together." }
if ($NoClassWeight) {
    $Arguments += "--no-class-weight"
} else {
    $Arguments += "--class-weight"
}
if ($Resume) {
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) { throw "Checkpoint not found: $Resume" }
    $Arguments += @("--resume", $Resume)
}
& $Python @Arguments
exit $LASTEXITCODE
