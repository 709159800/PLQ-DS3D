param(
    [int]$Gpu = 0,
    [string]$Resume = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
$env:CUDA_VISIBLE_DEVICES = [string]$Gpu

$Arguments = @(
    "$ProjectRoot\examples\segmentation\main_rsrd.py",
    "--cfg",
    "$ProjectRoot\cfgs\rsrd\pointnet2-ssg-z.yaml",
    "wandb.use_wandb=False"
)
if ([string]::IsNullOrWhiteSpace($Resume)) {
    $Arguments += "mode=train"
}
else {
    $Resume = [System.IO.Path]::GetFullPath($Resume)
    if (-not (Test-Path -LiteralPath $Resume -PathType Leaf)) {
        throw "Resume checkpoint not found: $Resume"
    }
    $Arguments += "mode=resume"
    $Arguments += "pretrained_path=$Resume"
}

& "$ProjectRoot\.conda_env\python.exe" @Arguments

exit $LASTEXITCODE
