param(
    [int]$Gpu = 0,
    [int]$BatchSize = 8,
    [int]$Workers = 2,
    [int]$Loop = 10,
    [ValidateSet("mild", "none")][string]$ClassWeightMode = "mild",
    [ValidateSet("hybrid50", "official_random")][string]$SamplingMode = "hybrid50",
    [string]$Resume = ""
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\spunet_env.ps1"
Set-Location -LiteralPath $script:SpUNetProject
$arguments = @(
    "$PSScriptRoot\tools\train_frd3d_spunet.py",
    "--gpu", $Gpu,
    "--batch-size", $BatchSize,
    "--workers", $Workers,
    "--loop", $Loop,
    "--class-weight-mode", $ClassWeightMode,
    "--sampling-mode", $SamplingMode
)
if ($Resume) { $arguments += @("--resume", $Resume) }
& $script:SpUNetPython @arguments
if ($LASTEXITCODE -ne 0) { throw "SPUNET_FRD3D training failed with exit code $LASTEXITCODE." }
