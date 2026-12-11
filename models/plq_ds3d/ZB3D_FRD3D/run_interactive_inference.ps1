param(
    [string]$InputCloud = "",
    [string]$SegmentationCheckpoint = "__PLQ_ROOT__/ZB3D_FRD3D/log/joint/ZB3D-FRD3D-V2-LanguageQuery-LoRA-20260819-183342/checkpoint/best_val_miou.pth",
    [string]$LanguageCheckpoint = "__PLQ_ROOT__/ZB3D_FRD3D/log/joint/ZB3D-FRD3D-V2-LanguageQuery-LoRA-20260819-183342/checkpoint/best_val_language_score.pth",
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
    Write-Host "ZB3D-FRD3D accepts a processed FRD3D point cloud in .npy format."
    Write-Host "Expected columns: x, y, z, luminance [, label]. The optional label is ignored."
    $InputCloud = Read-Host "Paste the input point-cloud path"
}
$InputCloud = $InputCloud.Trim().Trim('"')
if ([string]::IsNullOrWhiteSpace($InputCloud)) {
    throw "No input point-cloud path was provided."
}

foreach ($Required in @($Python, $SpconvSource, $CummSource, $Script, $InputCloud, $SegmentationCheckpoint, $LanguageCheckpoint)) {
    if (-not (Test-Path -LiteralPath $Required)) {
        throw "Required ZB3D-FRD3D interactive-inference path not found: $Required"
    }
}
if (-not $AllowConcurrent) {
    # Do not reject harmless CPU-only/background Python processes.  On Windows,
    # nvidia-smi may also list desktop graphics processes, so require both:
    # (1) the process is Python and (2) its PID is present on the selected GPU.
    $PythonProcesses = @(Get-Process -Name python, pythonw -ErrorAction SilentlyContinue)
    $GpuProcessIds = @()
    try {
        $GpuRows = @(& nvidia-smi -i $Gpu --query-compute-apps=pid --format=csv,noheader,nounits 2>$null)
        foreach ($GpuRow in $GpuRows) {
            $GpuPidText = ([string]$GpuRow).Trim()
            if ($GpuPidText -match '^\d+$') {
                $GpuProcessIds += [int]$GpuPidText
            }
        }
    }
    catch {
        Write-Warning "Unable to query NVIDIA GPU processes; continuing without the concurrency guard."
    }

    $OtherGpuPython = @($PythonProcesses | Where-Object { $GpuProcessIds -contains $_.Id })
    if ($OtherGpuPython.Count -gt 0) {
        $Ids = ($OtherGpuPython | ForEach-Object { $_.Id }) -join ", "
        throw "Python GPU process(es) already using GPU $Gpu (PID: $Ids). Finish or stop that GPU job first, then rerun this command."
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

Write-Host "ZB3D-FRD3D dual-checkpoint interactive inference: GPU=$Gpu Input=$InputCloud"
Write-Host "  Segmentation: $SegmentationCheckpoint"
Write-Host "  Language:     $LanguageCheckpoint"
Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "ZB3D-FRD3D interactive inference failed with exit code $LASTEXITCODE"
}
