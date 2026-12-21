<#
Articulation handles test scene: a correct cabinet, a deliberately misconfigured copy and a Franka Panda.

cabinet.py writes the MJCF source, object packs and scene outside the checkout (standard library and git only),
then the normal playground entry runs the current checkout in the editor. In the page choose the joint tool J
(viewport toolbar, after the gripper S), click a drawer or door and drag its handle (or G / R for its own
joint): the drag is a physical spring, so each joint shows how it really moves.
#>
param(
    [string]$Python,
    [int]$Port = 18330,
    [string]$Device = 'cpu',
    [string]$OutputRoot,
    [string]$EnvironmentRoot,
    [switch]$NoRobot
)
$ErrorActionPreference = 'Stop'
$example = $PSScriptRoot
# cabinet.py needs only the standard library; default to the ARS main environment's interpreter (see SETUP.md).
if (-not $Python) {
    $repo = (Resolve-Path (Join-Path $example '..\..\..')).Path
    . (Join-Path $repo 'tools\scripts_win\ArtifactRoot.ps1')
    $Python = Join-Path (Resolve-ArsArtifactRoot '' $repo).path 'envs\main\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { $Python = 'python' }
}
$generator = @((Join-Path $example 'cabinet.py'))
if ($OutputRoot) { $generator += @('--output-root', $OutputRoot) }
if ($NoRobot) { $generator += '--no-robot' }
$line = & $Python -I -B @generator | Select-Object -Last 1
if ($LASTEXITCODE -ne 0) { throw "cabinet.py failed with exit code $LASTEXITCODE" }
$made = $line | ConvertFrom-Json
Write-Host "Scene: $($made.scene)"
$playground = @{ Scene = $made.scene; Device = $Device; Port = $Port }
if ($EnvironmentRoot) { $playground.EnvironmentRoot = $EnvironmentRoot }
& (Join-Path $example '..\..\playground\Start-Playground.ps1') @playground
exit $LASTEXITCODE
