param(
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [int]$Gpu = 0,
    [int]$Coverage = 1,
    [switch]$NoVisuals
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\spunet_env.ps1"
Set-Location -LiteralPath $script:SpUNetProject
$arguments = @("$PSScriptRoot\tools\evaluate_frd3d_fixed.py", "--checkpoint", $Checkpoint, "--gpu", $Gpu, "--coverage", $Coverage)
if ($NoVisuals) { $arguments += "--no-visuals" }
& $script:SpUNetPython @arguments
if ($LASTEXITCODE -ne 0) { throw "SPUNET_FRD3D fixed test failed with exit code $LASTEXITCODE." }
