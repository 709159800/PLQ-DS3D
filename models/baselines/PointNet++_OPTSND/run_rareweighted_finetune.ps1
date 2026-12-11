param(
    [int]$Gpu = 0,
    [string]$Checkpoint = "__BASELINES_ROOT__/PointNet++_OPTSND/log/optsnd/optsnd-train-pointnet2-ssg-xyznormal-ngpus1-20260725-200346-QzBgCCodjAN7YsCovaxwye/checkpoint/best_val_defect_miou.pth"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
$Config = Join-Path $ProjectRoot "cfgs\optsnd\pointnet2-ssg-xyznormal.yaml"
$EntryPoint = Join-Path $ProjectRoot "examples\segmentation\main_optsnd.py"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "PointNet++ Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Fine-tune checkpoint not found: $Checkpoint"
}

Set-Location -LiteralPath $ProjectRoot
$env:CUDA_VISIBLE_DEVICES = [string]$Gpu

& $Python `
    $EntryPoint `
    --cfg $Config `
    mode=train `
    pretrained_path=$Checkpoint `
    use_manual_class_weight=True `
    criterion_args.label_smoothing=0.0 `
    epochs=50 `
    lr=0.0005 `
    min_lr=0.00001 `
    wandb.use_wandb=False

exit $LASTEXITCODE
