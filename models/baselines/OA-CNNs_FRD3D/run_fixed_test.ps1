param(
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [int]$Gpu = 0,
    [ValidateSet("auto", "off")][string]$CacheCleanup = "auto",
    [switch]$NoVisuals,
    [int]$Limit = 0
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\oacnns_env.ps1"
$arguments = @(
    "$PSScriptRoot\tools\evaluate_frd3d_fixed.py",
    "--checkpoint", $Checkpoint, "--gpu", $Gpu,
    "--coverage", 1, "--cache-cleanup", $CacheCleanup
)
if ($NoVisuals) { $arguments += "--no-visuals" }
if ($Limit -gt 0) { $arguments += @("--limit", $Limit) }
& $script:OACNNsPython @arguments
if ($LASTEXITCODE -ne 0) { throw "OA-CNNs_FRD3D fixed test failed with exit code $LASTEXITCODE." }
