param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$OutputDirectory = "",
    [string]$ModelName = "PointNet++-SSG-Z"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Checkpoint = [System.IO.Path]::GetFullPath($Checkpoint)
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path `
        "$ProjectRoot\test_results\rsrd_official90_v1\$ModelName" `
        ([System.IO.Path]::GetFileNameWithoutExtension($Checkpoint))
}

Set-Location -LiteralPath $ProjectRoot
& "$ProjectRoot\.conda_env\python.exe" `
    "$ProjectRoot\tools\evaluate_rsrd_fixed.py" `
    --checkpoint $Checkpoint `
    --split test `
    --output-dir $OutputDirectory `
    --model-name $ModelName `
    --save-ply

exit $LASTEXITCODE
