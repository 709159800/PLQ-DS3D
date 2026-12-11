param(
    [Parameter(Mandatory=$true)][string]$Resume,
    [int]$Gpu = 0,
    [int]$BatchSize = 12,
    [int]$Workers = 2,
    [switch]$NoClassWeight
)
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $Root "run_train.ps1") -Gpu $Gpu -BatchSize $BatchSize -Workers $Workers -Resume $Resume -NoClassWeight:$NoClassWeight
exit $LASTEXITCODE
