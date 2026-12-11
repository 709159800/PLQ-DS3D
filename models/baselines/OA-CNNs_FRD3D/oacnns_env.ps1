$script:OACNNsProject = $PSScriptRoot
$script:OACNNsPython = "__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe"
if (-not (Test-Path -LiteralPath $script:OACNNsPython)) {
    throw "Shared OA-CNNs environment not found: $script:OACNNsPython"
}
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$PSScriptRoot"
