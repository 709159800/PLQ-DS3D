param(
    [int]$Gpu = 0,
    [string]$Checkpoint = "",
    [switch]$NoVisuals
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnext_env.ps1"
Set-Location -LiteralPath $script:PointNeXtProject

if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $best = Get-ChildItem -LiteralPath "$PSScriptRoot\log\frd3d" -Recurse -Filter "best_val_miou.pth" -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $best) { throw "No best_val_miou.pth found under $PSScriptRoot\log\frd3d" }
    $Checkpoint = $best.FullName
}
$arguments = @("$PSScriptRoot\tools\evaluate_frd3d_fixed.py", "--checkpoint", $Checkpoint, "--gpu", $Gpu, "--coverage", 1)
if ($NoVisuals) { $arguments += "--no-visuals" }
& $script:PointNeXtPython @arguments
if ($LASTEXITCODE -ne 0) { throw "Fixed Test-152 evaluation failed with exit code $LASTEXITCODE." }
