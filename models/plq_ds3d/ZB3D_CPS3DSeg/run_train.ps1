param(
    [int]$Gpu = 0,
    [int]$Epochs = 0,
    [string]$Resume = "",
    [int]$MaxTrainSamples = 0,
    [int]$MaxValSamples = 0,
    [switch]$SkipValidation,
    [switch]$OfficialQueryOnly,
    [switch]$Preflight,
    [int]$PreflightSamples = 4
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$Script = Join-Path $ProjectRoot "tools\train_joint.py"
$Config = Join-Path $ProjectRoot "configs\joint_training.yaml"

foreach ($Required in @($Python, $SpconvSource, $CummSource, $Script, $Config)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required ZB3D_CPS3DSeg training path not found: $Required"
    }
}

$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

$Arguments = @($Script, "--config", $Config, "--gpu", $Gpu)
if ($Epochs -gt 0) { $Arguments += @("--epochs", $Epochs) }
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($MaxTrainSamples -gt 0) { $Arguments += @("--max-train-samples", $MaxTrainSamples) }
if ($MaxValSamples -gt 0) { $Arguments += @("--max-val-samples", $MaxValSamples) }
if ($SkipValidation) { $Arguments += "--skip-validation" }
if ($OfficialQueryOnly) { $Arguments += "--official-query-only" }
if ($Preflight) { $Arguments += "--preflight" }
if ($PreflightSamples -gt 0) { $Arguments += @("--preflight-samples", $PreflightSamples) }

$EpochDisplay = if ($Epochs -gt 0) { $Epochs } else { "config" }
Write-Host "ZB3D_CPS3DSeg training: GPU=$Gpu Epochs=$EpochDisplay Resume=$([bool]$Resume) LanguageQuery=$(-not $OfficialQueryOnly) Preflight=$Preflight"
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D_CPS3DSeg training failed with exit code $LASTEXITCODE"
}
