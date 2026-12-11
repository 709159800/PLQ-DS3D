param(
    [Parameter(Mandatory=$false)][string]$Checkpoint = "",
    [int]$Gpu = 0
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\pointnet2_env.ps1"
if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $candidate = Get-ChildItem -LiteralPath "$PSScriptRoot\log\frd3d" -Filter best_val_miou.pth -File -Recurse |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $candidate) { throw "No best_val_miou.pth was found under $PSScriptRoot\log\frd3d" }
    $Checkpoint = $candidate.FullName
}
$Checkpoint = [System.IO.Path]::GetFullPath($Checkpoint)
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw "Checkpoint not found: $Checkpoint" }
& $script:PointNet2Python "$PSScriptRoot\tools\evaluate_frd3d_fixed.py" `
    --checkpoint $Checkpoint --gpu $Gpu
if ($LASTEXITCODE -ne 0) { throw "PointNet++_FRD3D fixed test failed with exit code $LASTEXITCODE." }
