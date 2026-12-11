param(
    [string]$Checkpoint = "",
    [int]$Gpu = 0,
    [int]$Limit = 0,
    [int]$FragmentPointMax = 100000,
    [int]$PhysicalBatch = 3,
    [switch]$NoPly,
    [switch]$NoProbabilities,
    [switch]$NoPreviews,
    [switch]$DisableAmp
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

if (-not $Checkpoint) {
    $Candidate = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "smoke_test\checkpoint") -Filter "best_val_miou.pth" -File | Select-Object -First 1
    if (-not $Candidate) {
        $Candidate = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "log\frd3d") -Filter "best_val_miou.pth" -File -Recurse | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    }
    if (-not $Candidate) { throw "No best_val_miou.pth found. Pass -Checkpoint explicitly." }
    $Checkpoint = $Candidate.FullName
}

$Arguments = @(
    (Join-Path $ProjectRoot "tools\evaluate_frd3d_fixed.py"),
    "--checkpoint", $Checkpoint,
    "--gpu", $Gpu,
    "--fragment-point-max", $FragmentPointMax,
    "--physical-batch", $PhysicalBatch
)
if ($Limit -gt 0) { $Arguments += @("--limit", $Limit) }
if ($NoPly) { $Arguments += "--no-ply" }
if ($NoProbabilities) { $Arguments += "--no-probabilities" }
if ($NoPreviews) { $Arguments += "--no-previews" }
if ($DisableAmp) { $Arguments += "--disable-amp" }

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE
