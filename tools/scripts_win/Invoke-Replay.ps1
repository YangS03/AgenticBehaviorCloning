<#
.SYNOPSIS
Replay checks with the current checkout's code.

.DESCRIPTION
-RunDir: ars exec replay (re-execute a recorded episode's commands and compare; -Episode, -Strict).
-Scene with -Reference: ars replay (replay a reference report or recording through an online episode; -Out).
-Device is passed to both; -Gpu picks the physical card for cuda.

.EXAMPLE
.\tools\scripts_win\Invoke-Replay.ps1 -RunDir .\runs\example-run -Strict
.EXAMPLE
.\tools\scripts_win\Invoke-Replay.ps1 -Scene .\runs\example-run\scene.arsscene -Reference .\runs\example-run\reference.json -Out .\runs\example-run-replay
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$RunDir,
    [string]$Scene,
    [string]$Reference,
    [string]$Out,
    [string]$Device,
    [int]$Episode = -1,
    [switch]$Strict,
    [string]$Gpu,
    [switch]$DryRun
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
if ($RunDir) {
    $arguments = @('exec', 'replay', (Resolve-Path -LiteralPath $RunDir).Path)
    if ($Episode -ge 0) { $arguments += @('--episode', "$Episode") }
    if ($Strict) { $arguments += '--strict' }
} elseif ($Scene -and $Reference) {
    $arguments = @('replay', (Resolve-Path -LiteralPath $Scene).Path, (Resolve-Path -LiteralPath $Reference).Path)
    if ($Out) { $arguments += @('--out', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)) }
} else {
    throw 'give -RunDir (ars exec replay) or -Scene and -Reference (ars replay)'
}
if ($Device) { $arguments += @('--device', $Device) }
Invoke-ArsCli (Get-ArsGpuEnv $Gpu) $arguments -DryRun:$DryRun
exit $LASTEXITCODE
