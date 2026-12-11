param(
    [switch]$UseClassWeight,
    [string]$Resume = "",
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Shared Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath "__PUBLIC_DATA_ROOT__/OPT-SND")) {
    throw "OPT-SND dataset not found: __PUBLIC_DATA_ROOT__/OPT-SND"
}
if (-not (Test-Path -LiteralPath "$ProjectRoot\libs\pointops\_C.cp311-win_amd64.pyd")) {
    throw "KPConvX pointops extension is missing. Run scripts\build_pointops.cmd first."
}

$env:PYTHONPATH = "$ProjectRoot;$ProjectRoot\libs"
$env:TORCH_CUDA_ARCH_LIST = "12.0"
Set-Location -LiteralPath $ProjectRoot

$Arguments = @(
    (Join-Path $ProjectRoot "tools\train_optsnd_kpconvx.py"),
    "--config", (Join-Path $ProjectRoot "configs\optsnd_kpconvx_l.yaml"),
    "--gpu", "$Gpu"
)
if ($UseClassWeight) {
    $Arguments += "--use-class-weight"
}
if ($Resume) {
    $Arguments += @("--resume", $Resume)
}

& $Python @Arguments
exit $LASTEXITCODE
