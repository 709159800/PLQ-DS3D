param(
    [string]$Checkpoint = "",
    [int]$Gpu = 0,
    [int]$BatchSize = 12,
    [switch]$NoPly,
    [switch]$NoProbabilities,
    [switch]$NoPreviews
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"
if (-not $Checkpoint) {
    $Candidate = Get-ChildItem -LiteralPath (Join-Path $Root "log\frd3d") -Filter "best_val_miou.pth" -File -Recurse |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $Candidate) { throw "No best_val_miou.pth found. Pass -Checkpoint explicitly." }
    $Checkpoint = $Candidate.FullName
}
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
$Arguments = @((Join-Path $Root "tools\evaluate_frd3d_fixed.py"), "--checkpoint", $Checkpoint, "--gpu", $Gpu, "--batch-size", $BatchSize)
if ($NoPly) { $Arguments += "--no-ply" }
if ($NoProbabilities) { $Arguments += "--no-probabilities" }
if ($NoPreviews) { $Arguments += "--no-previews" }
Set-Location -LiteralPath $Root
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "3D-GCN_FRD3D fixed test failed with exit code $LASTEXITCODE." }
