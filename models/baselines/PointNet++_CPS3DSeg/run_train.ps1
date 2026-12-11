param(
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
$env:CUDA_VISIBLE_DEVICES = [string]$Gpu

& "$ProjectRoot\.conda_env\python.exe" `
    "$ProjectRoot\examples\segmentation\main_cps3dseg.py" `
    --cfg "$ProjectRoot\cfgs\cps3dseg\pointnet2-ssg-z.yaml" `
    mode=train `
    wandb.use_wandb=False

exit $LASTEXITCODE
