param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$OutputDirectory = "",
    [string]$ModelName = "PointNet++-SSG"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Checkpoint = [System.IO.Path]::GetFullPath($Checkpoint)
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path `
        "$ProjectRoot\test_results\cps3dseg_z_v2_fixed195_v1\$ModelName" `
        ([System.IO.Path]::GetFileNameWithoutExtension($Checkpoint))
}

Set-Location -LiteralPath $ProjectRoot
& "$ProjectRoot\.conda_env\python.exe" `
    "$ProjectRoot\tools\evaluate_cps3dseg_fixed.py" `
    --cfg "$ProjectRoot\cfgs\cps3dseg\pointnet2-ssg-z.yaml" `
    --ckpt $Checkpoint `
    --manifest "$ProjectRoot\data\cps3dseg_z_v2\splits\test.txt" `
    --model_name $ModelName `
    --out_dir $OutputDirectory

exit $LASTEXITCODE
