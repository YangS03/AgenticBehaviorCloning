# Dot-source this file. Shared by the task scripts in tools\scripts_win (index: tools\README.md); not run on its own.
# Gives: $ArsRepo (this checkout), $ArsInvoke (Invoke-Ars.ps1, which runs the current checkout's code), Invoke-ArsCli
# (Invoke-Ars with child-only variables, from the checkout root, honouring -DryRun), the checkout's dev-venv python,
# and the ssh warning for agent runs. Windows PowerShell 5.1 compatible.
$ErrorActionPreference = 'Stop'
$ArsRepo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ArsInvoke = Join-Path $PSScriptRoot 'Invoke-Ars.ps1'
. (Join-Path $PSScriptRoot 'ArtifactRoot.ps1')

# Variables for the child processes only: set, run, restore (the caller's session and its proxy settings stay as they were).
function Invoke-ArsWithEnv([hashtable]$Environment, [scriptblock]$Command) {
    $saved = @{}
    foreach ($name in $Environment.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $Environment[$name])
    }
    try { & $Command } finally { foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) } }
}

# CUDA_VISIBLE_DEVICES for -Gpu: a card index, or 'none' (-1: no card visible). Empty = leave the caller's value.
function Get-ArsGpuEnv([string]$Gpu) {
    $environment = @{}
    if ($Gpu -eq 'none') { $environment['CUDA_VISIBLE_DEVICES'] = '-1' } elseif ($Gpu) { $environment['CUDA_VISIBLE_DEVICES'] = $Gpu }
    return $environment
}

# ars <Arguments> through Invoke-Ars.ps1 from the checkout root. -DryRun prints the command and the variables instead.
# The exit code is left in $LASTEXITCODE.
function Invoke-ArsCli([hashtable]$Environment, [string[]]$Arguments, [switch]$DryRun, [string[]]$WrapperOptions = @()) {
    if ($DryRun) {
        foreach ($name in ($Environment.Keys | Sort-Object)) { Write-Output "env: $name=$($Environment[$name])" }
        Write-Output ('cmd: ' + $ArsInvoke + ' ' + (($WrapperOptions + $Arguments) -join ' '))
        $global:LASTEXITCODE = 0
        return
    }
    Push-Location -LiteralPath $ArsRepo
    try { Invoke-ArsWithEnv $Environment { & $ArsInvoke @WrapperOptions @Arguments } } finally { Pop-Location }
}

function Get-ArsHead { (& git -C $ArsRepo rev-parse HEAD).Trim() }

# The checkout's dev-venv (New-DevVenv.ps1): <parent>\venv-<checkout name>. Processes ARS re-executes with -I (test
# children, workers) import the checkout only through it.
function Get-ArsDevVenvPython([string]$Venv) {
    if (-not $Venv) { $Venv = Join-Path (Split-Path -Parent $ArsRepo) ('venv-' + (Split-Path -Leaf $ArsRepo)) }
    return Join-Path $Venv 'Scripts\python.exe'
}

function Get-ArsMainPython {
    $root = Resolve-ArsArtifactRoot $null $ArsRepo
    return Join-Path $root.path 'envs\main\Scripts\python.exe'
}

# Codex agent sessions started from an ssh shell inherit an ssh-owned working directory and break the Codex sandbox on
# Windows hosts; start them from the desktop session (a one-off interactive /IT scheduled task when remote).
function Test-ArsSshSession([string]$What) {
    if ($env:SSH_CONNECTION -or $env:SSH_CLIENT) {
        Write-Warning "$What started from an ssh session: Codex inside it may fail (ssh-owned cwd breaks the sandbox). Start it from the desktop session or a one-off /IT scheduled task."
    }
}
