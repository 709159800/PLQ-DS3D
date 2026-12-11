param(
    [int]$Gpu = 0,
    [int]$BatchSize = 12,
    [int]$AccumSteps = 1,
    [int]$Workers = 2,
    [int]$Loop = 15,
    [ValidateSet("mild", "none")][string]$ClassWeightMode = "mild",
    [ValidateSet("hybrid50", "official_random")][string]$SamplingMode = "hybrid50",
    [ValidateSet("auto", "off")][string]$CacheCleanup = "auto",
    [string]$Resume = "",
    [int]$Epochs = 0,
    [int]$TrainLimit = 0,
    [int]$ValLimit = 0,
    [string]$RunName = ""
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\oacnns_env.ps1"
Set-Location -LiteralPath $script:OACNNsProject
$arguments = @(
    "$PSScriptRoot\tools\train_frd3d_oacnns.py",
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
if ($Epochs -gt 0) { $arguments += @("--epochs", $Epochs) }
if ($TrainLimit -gt 0) { $arguments += @("--train-limit", $TrainLimit) }
if ($ValLimit -gt 0) { $arguments += @("--val-limit", $ValLimit) }
if ($RunName) { $arguments += @("--run-name", $RunName) }
& $script:OACNNsPython @arguments
if ($LASTEXITCODE -ne 0) { throw "OA-CNNs_FRD3D training failed with exit code $LASTEXITCODE." }
