$script:KPConvXProject = $PSScriptRoot
$script:KPConvXPython = "__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe"
if (-not (Test-Path -LiteralPath $script:KPConvXPython)) {
    throw "Shared KPConvX environment not found: $script:KPConvXPython"
}
$env:CUMM_CUDA_ARCH_LIST = "12.0"
$env:CUMM_DISABLE_JIT = "1"
$env:SPCONV_DISABLE_JIT = "1"
$env:PYTHONPATH = "$PSScriptRoot;$PSScriptRoot\libs"
