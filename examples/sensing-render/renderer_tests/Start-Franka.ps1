<#
Franka + renderer_tests desk in the editor, with the Nyx viewport pipelines and this example's appearance.

Generates the desk object pack, scene and appearance profile outside the checkout (franka_tabletop.py),
then runs tools\scripts_win\Start-Editor.ps1 (main environment by default, or -Python as worker) with
ARS_RENDER_APPEARANCE pointing at the profile. In the page choose "Renderer → Nyx …".
#>
param(
    [string]$Python = $env:ARS_RENDERER_TEST_PYTHON,
    [int]$Port = 18320,
    [string]$Device = 'cuda:0',
    [string]$OutputRoot,
    [string]$ServerPython,
    [switch]$Eager,
    [string]$ArtifactRoot
)
$ErrorActionPreference = 'Stop'
$example = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $example '..\..\..')).Path
# Default: the ARS main environment (see SETUP.md), which Start-Editor.ps1 also uses for both roles.
$explicitWorker = [bool]$Python
if (-not $Python) {
    . (Join-Path $repo 'tools\scripts_win\ArtifactRoot.ps1')
    $mainEnv = Join-Path (Resolve-ArsArtifactRoot $ArtifactRoot $repo).path 'envs\main'
}
if (-not $Python -and (Test-Path -LiteralPath (Join-Path $mainEnv 'ars-env.json') -PathType Leaf)) { $Python = Join-Path $mainEnv 'Scripts\python.exe' }
if (-not $Python) { throw 'Build the main environment (python tools\env\provision_env.py build), or pass -Python <Nyx dependency environment python.exe> / set ARS_RENDERER_TEST_PYTHON.' }
$generator = @((Join-Path $example 'franka_tabletop.py'))
if ($OutputRoot) { $generator += @('--output-root', $OutputRoot) }
$line = & $Python -I -B @generator | Select-Object -Last 1
if ($LASTEXITCODE -ne 0) { throw "franka_tabletop.py failed with exit code $LASTEXITCODE" }
$made = $line | ConvertFrom-Json
Write-Host "Scene: $($made.scene)"
Write-Host "Appearance: $($made.appearance)"
$env:ARS_RENDER_APPEARANCE = $made.appearance
$editor = @{ Scene = $made.scene; Device = $Device; Port = $Port }
if ($ArtifactRoot) { $editor.ArtifactRoot = $ArtifactRoot }
if ($explicitWorker) { $editor.WorkerPython = $Python }
if ($ServerPython) { $editor.ServerPython = $ServerPython }
if ($Eager) { $editor.Eager = $true }
& (Join-Path $repo 'tools\scripts_win\Start-Editor.ps1') @editor
exit $LASTEXITCODE
