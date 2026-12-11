param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Limit = 0,
    [string]$OutDir = "",
    [switch]$TTA,
    [switch]$NoPly,
    [switch]$NoProbabilities,
    [switch]$NoPreviews,
    [switch]$DisableAmp
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "__BASELINES_ROOT__/shared_sources/spconv;__BASELINES_ROOT__/shared_sources/cumm;$ProjectRoot"
$env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.80,max_split_size_mb:256"

$Arguments = @(
    (Join-Path $ProjectRoot "tools\evaluate_optsnd_fixed.py"),
    "--checkpoint", $Checkpoint,
    "--gpu", $Gpu,
    "--limit", $Limit
)
if ($OutDir) {
    $Arguments += @("--out-dir", $OutDir)
}
if ($TTA) {
    $Arguments += "--tta"
}
if ($NoPly) {
    $Arguments += "--no-ply"
}
if ($NoProbabilities) {
    $Arguments += "--no-probabilities"
}
if ($NoPreviews) {
    $Arguments += "--no-previews"
}
if ($DisableAmp) {
    $Arguments += "--disable-amp"
}

Set-Location -LiteralPath $ProjectRoot
& $Python @Arguments
exit $LASTEXITCODE

