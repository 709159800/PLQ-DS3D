param()

$ErrorActionPreference = "Stop"
$DestinationDirectory = "__BASELINES_ROOT__/shared_weights/oneformer3d"
$Destination = Join-Path $DestinationDirectory "instance-only-oneformer3d_1xb2_scannet-and-structured3d.pth"
$Temporary = "$Destination.part"
$Url = "https://github.com/oneformer3d/oneformer3d/releases/download/v1.0/instance-only-oneformer3d_1xb2_scannet-and-structured3d.pth"
$ExpectedBytes = 635658748
$ExpectedSha256 = "974903B2744C603B9395465F2BC35B81E54BD822C1793FF382EFE5854B2A3896"

New-Item -ItemType Directory -Force -Path $DestinationDirectory | Out-Null
if (Test-Path -LiteralPath $Destination -PathType Leaf) {
    $Size = (Get-Item -LiteralPath $Destination).Length
    $Hash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash
    if ($Size -eq $ExpectedBytes -and $Hash -eq $ExpectedSha256) {
        Write-Host "Official pretrained checkpoint already exists; download skipped:"
        Write-Host $Destination
        exit 0
    }
    throw "Existing checkpoint failed the official size/SHA256 check: $Destination"
}

Write-Host "Downloading official OneFormer3D pretraining checkpoint once..."
curl.exe -L --fail --retry 3 --continue-at - --output $Temporary $Url
if ($LASTEXITCODE -ne 0) {
    throw "Download failed with exit code $LASTEXITCODE"
}
$Size = (Get-Item -LiteralPath $Temporary).Length
$Hash = (Get-FileHash -LiteralPath $Temporary -Algorithm SHA256).Hash
if ($Size -ne $ExpectedBytes -or $Hash -ne $ExpectedSha256) {
    throw "Downloaded checkpoint failed validation: bytes=$Size sha256=$Hash"
}
Move-Item -LiteralPath $Temporary -Destination $Destination
Write-Host "Saved: $Destination"
Write-Host "Bytes: $Size"
