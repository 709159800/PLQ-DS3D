$ErrorActionPreference = "Stop"
$script:PointNet2Project = "__BASELINES_ROOT__/PointNet++_FRD3D"
$script:PointNet2Python = "__BASELINES_ROOT__/PointNet++_OPTSND/.conda_env/python.exe"

if (-not (Test-Path -LiteralPath $script:PointNet2Python -PathType Leaf)) {
    throw "Shared PointNet++ Python was not found: $script:PointNet2Python"
}
if (-not (Test-Path -LiteralPath "$script:PointNet2Project\openpoints\cpp\pointnet2_batch" -PathType Container)) {
    throw "Project-local PointNet++ CUDA operators were not found."
}
$env:PYTHONPATH = "$script:PointNet2Project"
