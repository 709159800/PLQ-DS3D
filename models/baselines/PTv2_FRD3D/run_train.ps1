param(
    [int]$Gpu = 0,
    [int]$Workers = 0,
    [int]$BatchSize = 3,
    [int]$AccumSteps = 4,
    [int]$Loop = 12,
    [int]$Epochs = 100,
    [int]$ValInterval = 1,
    [int]$ValBatchSize = 3,
    [string]$Resume = "",
    [switch]$NoClassWeight,
    [switch]$DisableAmp,
    [switch]$EnableCheckpointing
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
if (-not (Test-Path -LiteralPath $Python)) { throw "Shared Python environment not found: $Python" }

$Arguments = @(
    "$Root\tools\train_frd3d_ptv2.py",
    "--config", "$Root\configs\frd3d_ptv2m2.json",
    "--gpu", $Gpu,
    "--workers", $Workers,
    "--batch-size", $BatchSize,
    "--accum-steps", $AccumSteps,
    "--loop", $Loop,
    "--epochs", $Epochs,
    "--val-interval", $ValInterval,
    "--val-batch-size", $ValBatchSize,
    "--cache-cleanup-interval", 5,
    "--cache-cleanup-threshold", 0.75
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($NoClassWeight) { $Arguments += "--no-class-weight" } else { $Arguments += "--use-class-weight" }
if ($DisableAmp) { $Arguments += "--disable-amp" }
if ($EnableCheckpointing) { $Arguments += "--enable-checkpointing" }

& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "PTv2_FRD3D training failed with exit code $LASTEXITCODE." }
