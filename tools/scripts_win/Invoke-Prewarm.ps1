<#
.SYNOPSIS
Compile Warp kernels into the shared kernel cache (ars dev prewarm) so later -SharedKernelCache launches start warm.

.DESCRIPTION
Invoke-Ars.ps1 -SharedKernelCache dev prewarm --repo <checkout> plus the remaining arguments (--scene S --device D,
--force after module moves, --neighbours, --no-render, --wait, --background). The cache root is
ARS_KERNEL_CACHE_ROOT or <ArtifactRoot>\kernel-cache. Keep the shared cache off when profiling.

.EXAMPLE
.\tools\scripts_win\Invoke-Prewarm.ps1 --scene examples\soft-goods\panda-ring\scene.json --device cuda:0
.EXAMPLE
.\tools\scripts_win\Invoke-Prewarm.ps1 --force
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Gpu,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
$arguments = @('dev', 'prewarm', '--repo', $ArsRepo)
if ($Rest) { $arguments += $Rest }
Invoke-ArsCli (Get-ArsGpuEnv $Gpu) $arguments -DryRun:$DryRun -WrapperOptions @('-SharedKernelCache')
exit $LASTEXITCODE
