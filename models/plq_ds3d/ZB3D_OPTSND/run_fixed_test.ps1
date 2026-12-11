param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1,
    [int]$MaxSamples = 0,
    [string]$OutputDir = "",
    [switch]$NoVisuals,
    [switch]$SkipLanguageGeneration,
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$Script = Join-Path $ProjectRoot "tools\evaluate_fixed_test.py"
$Config = Join-Path $ProjectRoot "configs\joint_training.yaml"

foreach ($Required in @($Python, $SpconvSource, $CummSource, $Script, $Config, $Checkpoint)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required ZB3D fixed-test path not found: $Required"
    }
}

if (-not $AllowConcurrent) {
    $OtherPython = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($OtherPython.Count -gt 0) {
        $Ids = ($OtherPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python process(es) already running (PID: $Ids). Stop training first, or explicitly use -AllowConcurrent."
    }
}

$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

$Arguments = @(
    $Script,
    "--config", $Config,
    "--checkpoint", $Checkpoint,
    "--gpu", $Gpu,
    "--coverage", $Coverage
)
if ($MaxSamples -gt 0) { $Arguments += @("--max-samples", $MaxSamples) }
if ($OutputDir) { $Arguments += @("--output-dir", $OutputDir) }
if ($NoVisuals) { $Arguments += "--no-visuals" }
if ($SkipLanguageGeneration) { $Arguments += "--skip-language-generation" }

Write-Host "ZB3D OPT-SND fixed complete test: GPU=$Gpu Coverage=$Coverage Checkpoint=$Checkpoint"
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D fixed test failed with exit code $LASTEXITCODE"
}
