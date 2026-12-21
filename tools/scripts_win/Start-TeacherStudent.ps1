<#
.SYNOPSIS
Teacher/student episodes on a sealed scene: ars agent rollout with the current checkout's code.

.DESCRIPTION
Thin wrapper over Invoke-Ars.ps1 "agent rollout" (src\ars\agent_workflows_verified\flows\teacher_student\README.md). -Out must be new or
empty. -Backend/-Model/-Effort/-Gpu as in Start-ReconRun.ps1 (this run only). Start it from the desktop session.

.EXAMPLE
.\tools\scripts_win\Start-TeacherStudent.ps1 -Scene .\runs\example-run\scene.arsscene -Task .\runs\example-run\task.json -Out .\runs\example-rollout -Roles teacher+student -Episodes 4
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)][string]$Scene,
    [Parameter(Mandatory = $true)][string]$Task,
    [Parameter(Mandatory = $true)][string]$Out,
    [ValidateSet('teacher', 'teacher+student')][string]$Roles,
    [int]$Episodes,
    [string]$AgentProxy,
    [ValidateSet('account', 'api')][string]$Backend = 'account',
    [string]$Model,
    [string]$Effort,
    [string]$Gpu,
    [switch]$DryRun
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
Test-ArsSshSession 'Teacher/student run'
$arguments = @('agent', 'rollout', '--scene', (Resolve-Path -LiteralPath $Scene).Path, '--task', (Resolve-Path -LiteralPath $Task).Path,
    '--out', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out))
$childEnv = Get-ArsGpuEnv $Gpu
if ($Gpu) { $arguments += @('--gpu', '0') }
if ($Roles) { $arguments += @('--roles', $Roles) }
if ($Episodes) { $arguments += @('--episodes', "$Episodes") }
if ($AgentProxy) { $arguments += @('--agent-proxy', $AgentProxy) }
if ($Backend -eq 'api') { $childEnv['ARS_AGENT_TERMINAL_CODEX_BACKEND'] = 'api' }
if ($Model) { $childEnv['ARS_AGENT_TERMINAL_MODEL'] = $Model }
if ($Effort) { $childEnv['ARS_AGENT_TERMINAL_EFFORT'] = $Effort }
Invoke-ArsCli $childEnv $arguments -DryRun:$DryRun
exit $LASTEXITCODE
