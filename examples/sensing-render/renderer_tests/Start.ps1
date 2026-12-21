param(
    [string]$Python = $env:ARS_RENDERER_TEST_PYTHON,
    [string]$OutputRoot = (Join-Path $env:LOCALAPPDATA 'AgenticReal2Sim\renderer-tests'),
    [ValidateSet('newton','nyx','both')][string]$Backend = 'both',
    [ValidateSet('fast','reference')][string]$Renderer = 'reference',
    [int]$Width = 960,
    [int]$Height = 680,
    [int]$Spp = 128,
    [ValidateSet(1,2)][int]$Cameras = 2,
    [int]$BenchmarkFrames = 0,
    [string]$Device = 'cuda:0',
    [string]$ArtifactRoot
)
$ErrorActionPreference = 'Stop'
# -Python only selects the dependency environment; ARS always comes from this checkout's current source.
$RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
$OutputRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
if ($OutputRoot.TrimEnd('\') -eq $RepoRoot.TrimEnd('\') -or $OutputRoot.StartsWith($RepoRoot.TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'OutputRoot must be outside the checkout.'
}
# Default: the ARS main environment (has Newton and Nyx; see SETUP.md); else an older Setup.ps1 environment.
if (-not $Python) {
    . (Join-Path $RepoRoot 'tools\scripts_win\ArtifactRoot.ps1')
    $MainEnv = Join-Path (Resolve-ArsArtifactRoot $ArtifactRoot $RepoRoot).path 'envs\main'
}
if (-not $Python -and (Test-Path -LiteralPath (Join-Path $MainEnv 'ars-env.json') -PathType Leaf)) { $Python = Join-Path $MainEnv 'Scripts\python.exe' }
if (-not $Python) { $Python = Join-Path $OutputRoot 'env\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Python environment not found. Build the main environment (python tools\env\provision_env.py build), pass -Python, or set ARS_RENDERER_TEST_PYTHON. See README.md.'
}
Write-Host "Dependency environment: $Python"
$Python = (Resolve-Path -LiteralPath $Python).ProviderPath
$RuntimeRoot = Join-Path $OutputRoot 'source-runtime'
$Record = Join-Path $RuntimeRoot ('records\{0}-{1}.json' -f (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'), [guid]::NewGuid().ToString('N').Substring(0,8))
$Require = if ($Backend -eq 'newton') { 'renderer=warp,newton' } else { 'renderer=warp,newton,gs_nyx' }
# Native stderr must not become a terminating error (Windows PowerShell 5.1 with 2>&1); exit codes decide.
$ErrorActionPreference = 'Continue'
$Prepared = & $Python -I -B (Join-Path $RepoRoot 'tools\launch\ars_runtime.py') prepare --repo $RepoRoot `
    --cache-root $RuntimeRoot --role "renderer=$Python" --require $Require --record $Record --launcher 'renderer_tests/Start.ps1'
$PrepareExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($PrepareExit -ne 0) {
    Write-Host "Could not prepare the current ARS source (exit $PrepareExit); see the ars-runtime message above."
    exit $PrepareExit
}
$Runtime = ($Prepared | Select-Object -Last 1) | ConvertFrom-Json
Write-Host ('ARS source {0} (package {1}) from {2}' -f $Runtime.source.tree_sha256.Substring(0,12), $Runtime.source.package_digest.Substring(0,12), $RepoRoot)
$RenderArgs = @('-I','-B',(Join-Path $PSScriptRoot 'run.py'),'--output-root',$OutputRoot,'--backend',$Backend,
    '--renderer',$Renderer,'--width',"$Width",'--height',"$Height",'--spp',"$Spp",'--cameras',"$Cameras",
    '--benchmark-frames',"$BenchmarkFrames",'--device',$Device,'--repo-root',$RepoRoot,'--launch-record',$Record)
$ErrorActionPreference = 'Continue'
& $Runtime.roles.renderer.python @RenderArgs
$RunExit = $LASTEXITCODE
# run.py copies the record into report.json; the per-launch file is not kept.
Remove-Item -LiteralPath $Record -Force -ErrorAction SilentlyContinue
exit $RunExit
