param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Checkpoint = [System.IO.Path]::GetFullPath($Checkpoint)
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $RunDirectory = Split-Path -Parent (Split-Path -Parent $Checkpoint)
    $OutputDirectory = Join-Path $RunDirectory "fixed_test_163"
}

Set-Location -LiteralPath $ProjectRoot
& "$ProjectRoot\.conda_env\python.exe" `
    "$ProjectRoot\tools\evaluate_optsnd_fixed.py" `
    --cfg "$ProjectRoot\cfgs\optsnd\pointnet2-ssg-xyznormal.yaml" `
    --ckpt $Checkpoint `
    --manifest "$ProjectRoot\data_splits\optsnd_fixed_v1\test_manifest.csv" `
    --out_dir $OutputDirectory

exit $LASTEXITCODE
