param(
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
$env:CUDA_VISIBLE_DEVICES = [string]$Gpu

& "$ProjectRoot\.conda_env\python.exe" `
    "$ProjectRoot\examples\segmentation\main_optsnd.py" `
    --cfg "$ProjectRoot\cfgs\optsnd\pointnet2-ssg-xyznormal.yaml" `
    wandb.use_wandb=False

exit $LASTEXITCODE
