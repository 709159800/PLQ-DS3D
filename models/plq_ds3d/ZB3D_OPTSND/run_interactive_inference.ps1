param(
    [string]$InputCloud = "",
    [string]$SegmentationCheckpoint = "__PLQ_ROOT__/ZB3D_OPTSND/log/joint/ZB3D-OPTSND-LanguageQuery-LoRA-20260810-115042/checkpoint/best_val_miou.pth",
    [string]$LanguageCheckpoint = "__PLQ_ROOT__/ZB3D_OPTSND/log/joint/ZB3D-OPTSND-LanguageQuery-LoRA-20260810-115042/checkpoint/latest.pth",
    [int]$Gpu = 0,
    [string]$OutputDir = "",
    [string]$InitialQuestion = "What defect categories are present?",
    [switch]$AllowConcurrent
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$SpconvSource = "__BASELINES_ROOT__/shared_sources/spconv"
$CummSource = "__BASELINES_ROOT__/shared_sources/cumm"
$Script = Join-Path $ProjectRoot "tools\interactive_inference.py"

if ([string]::IsNullOrWhiteSpace($InputCloud)) {
    Write-Host "ZB3D accepts a processed 3D point cloud in .npz or .npy format."
    Write-Host "Expected columns: x, y, z, nx, ny, nz [, label]. The optional label is ignored."
    $InputCloud = Read-Host "Paste the input point-cloud path"
}
$InputCloud = $InputCloud.Trim().Trim('"')
if ([string]::IsNullOrWhiteSpace($InputCloud)) {
    throw "No input point-cloud path was provided."
}

foreach ($Required in @($Python, $SpconvSource, $CummSource, $Script, $InputCloud, $SegmentationCheckpoint, $LanguageCheckpoint)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required ZB3D interactive-inference path not found: $Required"
    }
}
if (-not $AllowConcurrent) {
    $OtherPython = @(Get-Process python -ErrorAction SilentlyContinue)
    if ($OtherPython.Count -gt 0) {
        $Ids = ($OtherPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python process(es) already running (PID: $Ids). Stop the other GPU job first."
    }
}

$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$SpconvSource;$CummSource;$ProjectRoot"
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

$Arguments = @(
    $Script,
    "--input-cloud", $InputCloud,
    "--segmentation-checkpoint", $SegmentationCheckpoint,
    "--language-checkpoint", $LanguageCheckpoint,
    "--gpu", $Gpu,
    "--initial-question", $InitialQuestion
)
if ($OutputDir) { $Arguments += @("--output-dir", $OutputDir) }

Write-Host "ZB3D dual-checkpoint interactive inference: GPU=$Gpu Input=$InputCloud"
Write-Host "  Segmentation: $SegmentationCheckpoint"
Write-Host "  Language:     $LanguageCheckpoint"
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D interactive inference failed with exit code $LASTEXITCODE"
}
