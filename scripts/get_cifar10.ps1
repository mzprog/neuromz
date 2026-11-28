# get_cifar10.ps1 - the Windows version of get_cifar10.sh: download CIFAR-10
# (the binary version) into data\ (gitignored), verify the same checksums.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\get_cifar10.ps1 [DIR]
# (or: cmake --build build --target data-cifar10). Works in Windows PowerShell
# 5.1 and PowerShell 7; extracts with tar.exe (part of Windows 10 1803 and later).
param([string]$Dir = "data")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Url = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
$Md5 = "c32a1d4ab5d03f1284b67883e8d87530"
$Files = @(
    @("data_batch_1.bin", "cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5"),
    @("data_batch_2.bin", "a591ca11fa1708a91ee40f54b3da4784ccd871ecf2137de63f51ada8b3fa57ed"),
    @("data_batch_3.bin", "bbe8596564c0f86427f876058170b84dac6670ddf06d79402899d93ceea26f67"),
    @("data_batch_4.bin", "014e562d6e23c72197cc727519169a60359f5eccd8945ad5a09d710285ff4e48"),
    @("data_batch_5.bin", "755304fc0b379caeae8c14f0dac912fbc7d6cd469eb67a1029a08a39453a9add"),
    @("test_batch.bin", "8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b")
)

$Dir = [IO.Path]::GetFullPath((Join-Path (Get-Location) $Dir))
New-Item -ItemType Directory -Force -Path $Dir | Out-Null

function Hash-Of([string]$Path, [string]$Algo) {
    $h = if ($Algo -eq "MD5") { [Security.Cryptography.MD5]::Create() } else { [Security.Cryptography.SHA256]::Create() }
    $s = [IO.File]::OpenRead($Path)
    try { ([BitConverter]::ToString($h.ComputeHash($s)) -replace '-', '').ToLower() } finally { $s.Close(); $h.Dispose() }
}

function Check-All {
    foreach ($f in $Files) {
        $p = Join-Path (Join-Path $Dir "cifar-10-batches-bin") $f[0]
        if (-not (Test-Path -LiteralPath $p) -or (Hash-Of $p SHA256) -ne $f[1]) { return $false }
    }
    return $true
}

if (Check-All) { Write-Output "ok      $Dir\cifar-10-batches-bin (already present)"; exit 0 }
$tgz = Join-Path $Dir "cifar-10-binary.tar.gz"
if (-not (Test-Path -LiteralPath $tgz) -or (Hash-Of $tgz MD5) -ne $Md5) {
    Remove-Item -LiteralPath $tgz -ErrorAction SilentlyContinue
    Write-Output "fetch   $Url"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile "$tgz.part"
    Move-Item -Force "$tgz.part" $tgz
}
$got = Hash-Of $tgz MD5
if ($got -ne $Md5) { Remove-Item -LiteralPath $tgz; throw "checksum mismatch for cifar-10-binary.tar.gz: got $got, expected $Md5" }
Write-Output "verify  cifar-10-binary.tar.gz md5 $got"
& tar.exe -xzf $tgz -C $Dir
if ($LASTEXITCODE -ne 0) { throw "tar.exe could not extract $tgz" }
if (-not (Check-All)) { throw "an extracted batch does not have its SHA-256" }
Remove-Item -LiteralPath $tgz
Write-Output "CIFAR-10 is ready in $Dir\cifar-10-batches-bin"
