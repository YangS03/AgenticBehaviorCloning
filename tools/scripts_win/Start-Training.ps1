<#
.SYNOPSIS
RL training (PPO, rsl_rl) on a task with a reset set.

.DESCRIPTION
ars train through Invoke-Ars.ps1 (src\ars\app\learning), --candidate = checkout HEAD. SGS statistics come from the
spec's task.statistics.
Placeholder: when training splits into MBRL and PPO entry points, add one mode per entry point here, not new scripts.
Remaining arguments (--worlds, --iterations, --seed, --output-root, --cache-root ...) pass through.

.EXAMPLE
.\tools\scripts_win\Start-Training.ps1 -Task .\runs\gear\task.json -Spec examples\playground\sgs-gear\rl\rl-spec.json -ResetSet .\runs\gear\merged\reset_set.json --seed 0
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)][string]$Task,
    [string]$Spec,
    [string]$ResetSet,
    [string]$Device = 'cuda:0',
    [string]$Gpu,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
$arguments = @('train', (Resolve-Path -LiteralPath $Task).Path, '--device', $Device, '--candidate', (Get-ArsHead))
if ($Spec) { $arguments += @('--spec', (Resolve-Path -LiteralPath $Spec).Path) }
if ($ResetSet) { $arguments += @('--reset-set', (Resolve-Path -LiteralPath $ResetSet).Path) }
if ($Rest) { $arguments += $Rest }
$childEnv = Get-ArsGpuEnv $Gpu
Invoke-ArsCli $childEnv $arguments -DryRun:$DryRun
exit $LASTEXITCODE
