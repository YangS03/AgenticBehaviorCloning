# Normal playground entry: runs the current checkout's code and frontend through Start-Editor.ps1.
# -EnvironmentRoot only selects dependency interpreters (<root>\server and <root>\worker).
# -UseInstalledPackage runs the ars package installed in those interpreters instead (historical
# reproduction only; that code is not the current checkout).
param([string]$Scene,[int]$Port=8093,[string]$Device='cpu',
 [string]$EnvironmentRoot,
 [switch]$UseInstalledPackage)
$ErrorActionPreference='Stop'
$selectedPort = $null
foreach ($candidatePort in $Port..($Port+19)) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,$candidatePort)
    try {
        $listener.Start()
        $selectedPort = $candidatePort
        break
    } catch [System.Net.Sockets.SocketException] {
        continue
    } finally {
        $listener.Stop()
    }
}
if ($null -eq $selectedPort) { throw "No free port in $Port..$($Port+19). Use -Port with another starting port." }
$Port = $selectedPort
Write-Host "Starting project editor on port $Port. Wait for the full preview URL."

$editorParameters = @{ Port = $Port; Device = $Device }
if ($Scene) { $editorParameters.Scene = $Scene }
if ($EnvironmentRoot) {
    $editorParameters.ServerPython = Join-Path $EnvironmentRoot 'server/Scripts/python.exe'
    $editorParameters.WorkerPython = Join-Path $EnvironmentRoot 'worker/Scripts/python.exe'
}
if ($UseInstalledPackage) { $editorParameters.UseInstalledPackage = $true }
& (Join-Path $PSScriptRoot '../../tools/scripts_win/Start-Editor.ps1') @editorParameters
exit $LASTEXITCODE
