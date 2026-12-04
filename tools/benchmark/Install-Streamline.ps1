# Download official, version-pinned runtime locally. No SDK binaries redistributed.
$ErrorActionPreference = 'Stop'
$version = 'v2.14.16'
$expected = '32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b'
$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("X36-Streamline-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    $zip = Join-Path $temp 'sdk.zip'
    Invoke-WebRequest "https://github.com/NVIDIA-RTX/Streamline/releases/download/$version/streamline-sdk-$version.zip" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Official archive checksum mismatch' }
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $temp 'sdk')
    $required = @('sl.interposer.dll','sl.common.dll','sl.dlss.dll','sl.dlss_g.dll','sl.reflex.dll','sl.pcl.dll','nvngx_dlss.dll','nvngx_dlssg.dll')
    # Select a complete production runtime directory.
    $dirs = @(Get-ChildItem (Join-Path $temp 'sdk') -Recurse -File -Filter 'sl.interposer.dll' | ForEach-Object {
        $d = $_.DirectoryName
        if ($d -notmatch '[\\/](debug|development|dev|x86|win32|arm64|arm64ec)([\\/]|$)' -and
            @($required | Where-Object { -not (Test-Path (Join-Path $d $_)) }).Count -eq 0) { $d }
    } | Select-Object -Unique)
    if ($dirs.Count -ne 1) { throw 'Could not identify one complete production x64 runtime. Extract the official SDK and copy its production runtime DLLs to Streamline.' }
    $dest = Join-Path $PSScriptRoot 'Streamline'
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    foreach ($name in $required) { Copy-Item -LiteralPath (Join-Path $dirs[0] $name) -Destination $dest -Force }
    # Keep any other signed production Streamline plug-ins shipped alongside these.
    Get-ChildItem -LiteralPath $dirs[0] -File -Filter '*.dll' | ForEach-Object {
        if ((Get-AuthenticodeSignature -FilePath $_.FullName).Status -eq 'Valid') { Copy-Item $_.FullName $dest -Force }
    }
    Write-Host "Streamline $version installed to $dest. Enable DLSS/FG explicitly with BenchmarkHost12.exe."
} finally { Remove-Item -LiteralPath $temp -Recurse -Force }
