<#
.SYNOPSIS
Reconstruction agent run (real2sim or human2sim): ars pipeline run with the current checkout's code.

.DESCRIPTION
Thin wrapper over Invoke-Ars.ps1 "pipeline run" (docs\architecture\agent-workflows\README.md); runs from the checkout root (the
pipeline confirms the checkout with git). Rerunning with the same -RunDir resumes the run. Exit 0 = selection_state
succeeded. -Backend api sets ARS_AGENT_TERMINAL_CODEX_BACKEND=api for this run only; the default leaves Codex on the
user account. -Model/-Effort set ARS_AGENT_TERMINAL_MODEL/_EFFORT for this run only. -Gpu picks the physical card
(CUDA_VISIBLE_DEVICES) and the pipeline gets --gpu 0. Start agent runs from the desktop session, not from ssh.

.EXAMPLE
.\tools\scripts_win\Start-ReconRun.ps1 -InputDir .\runs\in\lathe -RunDir .\runs\example-run
.EXAMPLE
.\tools\scripts_win\Start-ReconRun.ps1 -InputDir .\runs\in\lathe -RunDir .\runs\example-run -Reseal -Stages recon,seal
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)][string]$InputDir,
    [Parameter(Mandatory = $true)][string]$RunDir,
    [ValidateSet('full', 'scene')][string]$Mode,
    [string]$Stages,
    [int]$Episodes,
    [string]$BudgetFile,
    [string]$AgentProxy,
    [ValidateSet('account', 'api')][string]$Backend = 'account',
    [string]$Model,
    [string]$Effort,
    [string]$Gpu,
    [switch]$Reseal,
    [switch]$KeepIntermediate,
    [switch]$SessionBlobs,
    [switch]$SharedKernelCache,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
$InputDir = (Resolve-Path -LiteralPath $InputDir).Path
$RunDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)
Test-ArsSshSession 'Reconstruction agent run'
$arguments = @('pipeline', 'run', '--input', $InputDir, '--run-dir', $RunDir)
$childEnv = Get-ArsGpuEnv $Gpu
if ($Gpu) { $arguments += @('--gpu', '0') }
if ($Mode) { $arguments += @('--mode', $Mode) }
if ($Stages) { $arguments += @('--stages', $Stages) }
if ($Episodes) { $arguments += @('--episodes', "$Episodes") }
if ($BudgetFile) { $arguments += @('--budget-file', (Resolve-Path -LiteralPath $BudgetFile).Path) }
if ($AgentProxy) { $arguments += @('--agent-proxy', $AgentProxy) }
if ($Reseal) { $arguments += '--reseal' }
if ($KeepIntermediate) { $arguments += '--keep-intermediate' }
if ($SessionBlobs) { $arguments += '--session-blobs' }
if ($Rest) { $arguments += $Rest }
if ($Backend -eq 'api') { $childEnv['ARS_AGENT_TERMINAL_CODEX_BACKEND'] = 'api' }
if ($Model) { $childEnv['ARS_AGENT_TERMINAL_MODEL'] = $Model }
if ($Effort) { $childEnv['ARS_AGENT_TERMINAL_EFFORT'] = $Effort }
$wrapper = @(); if ($SharedKernelCache) { $wrapper += '-SharedKernelCache' }
Invoke-ArsCli $childEnv $arguments -DryRun:$DryRun -WrapperOptions $wrapper
exit $LASTEXITCODE
