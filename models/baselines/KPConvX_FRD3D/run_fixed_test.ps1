param(
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1,
    [ValidateSet("auto", "off")][string]$CacheCleanup = "auto",
    [switch]$NoVisuals
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\kpconvx_env.ps1"
Set-Location -LiteralPath $script:KPConvXProject
$arguments = @(
    "$PSScriptRoot\tools\evaluate_frd3d_fixed.py",
    "--checkpoint", $Checkpoint,
    "--gpu", $Gpu,
    "--coverage", $Coverage,
    "--cache-cleanup", $CacheCleanup
)
if ($NoVisuals) { $arguments += "--no-visuals" }
& $script:KPConvXPython @arguments
if ($LASTEXITCODE -ne 0) { throw "KPConvX_FRD3D fixed test failed with exit code $LASTEXITCODE." }
