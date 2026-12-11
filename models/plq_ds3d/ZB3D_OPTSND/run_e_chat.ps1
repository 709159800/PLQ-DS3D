param(
    [int]$Gpu = 0,
    [switch]$SkipQwen
)

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = "__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe"
$tool = Join-Path $project "tools\chat_e6_e8.py"
$arguments = @($tool, "--gpu", $Gpu)
if ($SkipQwen) { $arguments += "--skip-qwen" }

& $python @arguments
exit $LASTEXITCODE

