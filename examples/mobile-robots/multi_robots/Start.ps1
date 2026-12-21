# Normal entry: runs the current checkout's code and frontend through Start-Editor.ps1.
# -EnvironmentRoot only selects dependency interpreters (<root>\server and <root>\worker); without
# it Start-Editor.ps1 uses its default dependency environments. -UseInstalledPackage runs the ars
# package installed in those interpreters instead (historical reproduction only).
param(
    [ValidateRange(1024,65535)][int]$Port = 8110,
    [string]$Device = 'cuda:0',
    [string]$Scene = 'scene.json',
    [string]$EnvironmentRoot,
    [string]$ArtifactRoot,
    [string]$CacheRoot,
    [switch]$Eager,
    [switch]$UseInstalledPackage
)
$ErrorActionPreference = 'Stop'
try {
    $scenePath = if ([IO.Path]::IsPathRooted($Scene)) { $Scene } else { Join-Path $PSScriptRoot $Scene }
    $repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
    $launcherPath = Join-Path $repo 'tools\scripts_win\Start-Editor.ps1'
    # Same artifact root as Start-Editor.ps1 (tools\launch\artifact_root.py); this scene keeps its own cache in it.
    . (Join-Path $repo 'tools\scripts_win\ArtifactRoot.ps1')
    $resolvedRoot = (Resolve-ArsArtifactRoot $ArtifactRoot $repo).path
    if (-not $CacheRoot) { $CacheRoot = Join-Path $resolvedRoot 'multi-robots-cache' }
    $requiredPaths = @($scenePath, $launcherPath)
    $editorParameters = @{ Scene = $scenePath; Device = $Device; CacheRoot = $CacheRoot; Eager = $Eager; UseInstalledPackage = $UseInstalledPackage }
    # Forward -ArtifactRoot only when given, so the launch record keeps the real resolution source.
    if ($ArtifactRoot) { $editorParameters.ArtifactRoot = $ArtifactRoot }
    if ($EnvironmentRoot) {
        $editorParameters.ServerPython = Join-Path $EnvironmentRoot 'server/Scripts/python.exe'
        $editorParameters.WorkerPython = Join-Path $EnvironmentRoot 'worker/Scripts/python.exe'
        $requiredPaths += @($editorParameters.ServerPython, $editorParameters.WorkerPython)
    }
    foreach ($requiredPath in $requiredPaths) {
        if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
            throw "Missing file: $requiredPath. See README.md; -EnvironmentRoot selects other dependency interpreters."
        }
    }
    # Choose a free loopback port without terminating another running scene.
    $selectedPort = $null
    for ($candidatePort = $Port; $candidatePort -le [Math]::Min(65535,$Port+19); $candidatePort++) {
        $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$candidatePort)
        try {
            $listener.Server.ExclusiveAddressUse = $true
            $listener.Start()
            $selectedPort = $candidatePort
            break
        } catch [Net.Sockets.SocketException] {
            continue
        } finally {
            $listener.Stop()
        }
    }
    if ($null -eq $selectedPort) { throw 'No free port in the requested range. Use -Port with another starting port.' }
    $editorParameters.Port = $selectedPort
    Write-Host "Starting configured robot scene on $Device, port $selectedPort."
    Write-Host 'Open the editor-http-ready URL (http://127.0.0.1:<port>/). The page shows actual initialization progress.'
    Write-Host 'Keep this window open. Press Ctrl+C to stop. No browser is opened automatically.'
    & $launcherPath @editorParameters
    exit $LASTEXITCODE
} catch {
    Write-Host ("Startup failed: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
