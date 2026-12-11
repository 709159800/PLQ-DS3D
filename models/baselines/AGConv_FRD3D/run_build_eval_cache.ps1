param(
    [ValidateSet("val", "test")]
    [string]$Split = "val"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PLQ_PYTHON) { $env:PLQ_PYTHON } else { "python" }
& $Python (Join-Path $Root "tools\build_eval_cache.py") --split $Split
if ($LASTEXITCODE -ne 0) { throw "FRD3D $Split cache build failed with exit code $LASTEXITCODE" }

