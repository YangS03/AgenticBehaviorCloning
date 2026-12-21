<#
.SYNOPSIS
human2sim agent run: Start-ReconRun.ps1 after checking that -InputDir is a human2sim input.

.DESCRIPTION
The pipeline routes an input to human2sim by the first line of task.md: "profile: video-human-single" (single-worker
default) or "profile: video-human-multi" (multi-worker); anything else runs as real2sim. `ars inputs check --h2s` checks that line,
the robot lines (optional: none means the agent chooses), a video (.mp4/.mov/.mkv) in videos\ and the manifest first (agent_workflows_verified/driver/input_edit.py); a problem
stops the start. All parameters are Start-ReconRun.ps1's.
On a Windows host start it from the desktop session (a one-off /IT scheduled task when you are remote), not from ssh.

.EXAMPLE
.\tools\scripts_win\Start-H2sRun.ps1 -InputDir .\runs\in\desk -RunDir .\runs\desk-med-1 -Effort medium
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
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
Invoke-ArsCli @{} @('inputs', 'check', '--h2s', (Resolve-Path -LiteralPath $InputDir).Path) -DryRun:$DryRun
if ($LASTEXITCODE -ne 0) { throw "ars inputs check --h2s $InputDir found problems (listed above); the run is not started" }
& (Join-Path $PSScriptRoot 'Start-ReconRun.ps1') @PSBoundParameters
exit $LASTEXITCODE
