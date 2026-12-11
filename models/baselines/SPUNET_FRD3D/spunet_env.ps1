$script:SpUNetProject = $PSScriptRoot
$script:SpUNetPython = "__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe"
if (-not (Test-Path -LiteralPath $script:SpUNetPython)) {
    throw "Shared SpUNet environment not found: $script:SpUNetPython"
}
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
