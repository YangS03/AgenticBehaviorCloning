<#
.SYNOPSIS
Seal a scene revision (ars scene seal) or render a finished run's final video again (ars render-final).

.DESCRIPTION
Default: ars scene seal <Recon> --commit <Commit> [--plan] [--out] seals one scene revision into a read-only scene file.
-RenderFinal: ars render-final with the remaining arguments (ars render-final --help).
To seal-gate a blocked recon stage without an agent session use Start-ReconRun.ps1 -Reseal.

.EXAMPLE
.\tools\scripts_win\Invoke-Seal.ps1 -Recon .\runs\example-run\recon -Commit HEAD -Out .\runs\example-run\scene.arsscene
.EXAMPLE
.\tools\scripts_win\Invoke-Seal.ps1 -RenderFinal -Out .\runs\example-run\final --samples 64
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Recon,
    [string]$Commit,
    [string]$Plan,
    [string]$Out,
    [switch]$RenderFinal,
    [string]$Gpu,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
if ($RenderFinal) {
    $arguments = @('render-final')
    if ($Out) { $arguments += @('--out', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)) }
} else {
    if (-not $Recon -or -not $Commit) { throw 'give -Recon and -Commit (or -RenderFinal)' }
    $arguments = @('scene', 'seal', (Resolve-Path -LiteralPath $Recon).Path, '--commit', $Commit)
    if ($Plan) { $arguments += @('--plan', (Resolve-Path -LiteralPath $Plan).Path) }
    if ($Out) { $arguments += @('--out', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)) }
}
if ($Rest) { $arguments += $Rest }
Invoke-ArsCli (Get-ArsGpuEnv $Gpu) $arguments -DryRun:$DryRun
exit $LASTEXITCODE
