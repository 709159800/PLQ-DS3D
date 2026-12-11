param(
    [int]$Gpu = 0,
    [int]$BatchSize = 6,
    [int]$AccumSteps = 2,
    [int]$Workers = 2,
    [int]$Loop = 15,
    [ValidateSet("mild", "none")][string]$ClassWeightMode = "mild",
    [ValidateSet("hybrid50", "official_random")][string]$SamplingMode = "hybrid50",
    [ValidateSet("auto", "off")][string]$CacheCleanup = "auto",
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\kpconvx_env.ps1"
Set-Location -LiteralPath $script:KPConvXProject
$arguments = @(
    "$PSScriptRoot\tools\train_frd3d_kpconvx.py",
    "--gpu", $Gpu,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--workers", $Workers,
    "--loop", $Loop,
    "--class-weight-mode", $ClassWeightMode,
    "--sampling-mode", $SamplingMode,
    "--cache-cleanup", $CacheCleanup
)
if ($Resume) { $arguments += @("--resume", $Resume) }
& $script:KPConvXPython @arguments
if ($LASTEXITCODE -ne 0) { throw "KPConvX_FRD3D training failed with exit code $LASTEXITCODE." }
