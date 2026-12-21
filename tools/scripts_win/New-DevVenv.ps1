<#
.SYNOPSIS
Make a checkout or worktree runnable from its own code: its dev-venv, the menagerie submodule, no stale bytecode.

.DESCRIPTION
1. dev-venv <parent>\venv-<checkout name> on the main environment (tools\env\provision_env.py dev-venv). Processes ARS
   re-executes with -I (test children, workers, Test-Modules.ps1) import this checkout only
   through it; PYTHONPATH does not reach them. Invoke-Ars.ps1 / Start-Editor.ps1 do not need it (they use snapshots).
2. -MenagerieFrom DIR: when third_party\mujoco_menagerie is empty, a junction to DIR (a checkout of the pinned sha that
   you keep), marked skip-worktree so it is never committed. Without the submodule robot tests skip or fail.
3. __pycache__ directories left in src by packages that moved away, and the directories they emptied.

.EXAMPLE
.\tools\scripts_win\New-DevVenv.ps1
.EXAMPLE
.\tools\scripts_win\New-DevVenv.ps1 -Checkout ..\work\wt -MenagerieFrom ..\checkout\third_party\mujoco_menagerie
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Checkout,
    [string]$Venv,
    [switch]$Force,
    [string]$MenagerieFrom,
    [switch]$DryRun
)
. (Join-Path $PSScriptRoot 'ArsScript.ps1')
$Checkout = if ($Checkout) { (Resolve-Path -LiteralPath $Checkout).Path } else { $ArsRepo }
if (-not (Test-Path -LiteralPath (Join-Path $Checkout 'src\ars\__init__.py') -PathType Leaf)) { throw "not an ARS checkout: $Checkout" }
if (-not $Venv) { $Venv = Join-Path (Split-Path -Parent $Checkout) ('venv-' + (Split-Path -Leaf $Checkout)) }
$Venv = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Venv)
function Invoke-Step([string]$Text, [scriptblock]$Action) { if ($DryRun) { Write-Output "cmd: $Text" } else { & $Action } }

# 1. dev-venv (recreated when it belongs to another checkout)
$record = Join-Path $Venv 'ars-dev-venv.json'
$ours = $false
if (Test-Path -LiteralPath $record -PathType Leaf) { $ours = ((Get-Content -LiteralPath $record -Raw | ConvertFrom-Json).worktree -eq $Checkout) }
if ($Force -or -not $ours) {
    $python = Get-ArsMainPython
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "main environment missing: $python (python tools\env\provision_env.py build)" }
    $arguments = @('-I', '-B', (Join-Path $Checkout 'tools\env\provision_env.py'), 'dev-venv', $Checkout, $Venv)
    if (Test-Path -LiteralPath $record -PathType Leaf) { $arguments += '--force' }
    Invoke-Step "$python $($arguments -join ' ')" { & $python @arguments | Out-Null; if ($LASTEXITCODE -ne 0) { throw "provision_env.py dev-venv failed ($LASTEXITCODE)" } }
}
Write-Output "dev-venv $Venv -> $Checkout\src"

# 2. menagerie
$sub = Join-Path $Checkout 'third_party\mujoco_menagerie'
$empty = -not (Test-Path -LiteralPath $sub) -or (@(Get-ChildItem -LiteralPath $sub -Force).Count -eq 0)
if ($empty -and $MenagerieFrom) {
    $target = (Resolve-Path -LiteralPath $MenagerieFrom).Path
    Invoke-Step "junction $sub -> $target; git update-index --skip-worktree third_party/mujoco_menagerie" {
        if (Test-Path -LiteralPath $sub) { Remove-Item -LiteralPath $sub }
        New-Item -ItemType Junction -Path $sub -Target $target | Out-Null
        & git -C $Checkout update-index --skip-worktree third_party/mujoco_menagerie
    }
} elseif ($empty) {
    Write-Warning "third_party\mujoco_menagerie is empty; robot tests will skip. Pass -MenagerieFrom <checkout of the pinned sha>, or: git -C $Checkout submodule update --init --reference <another checkout>\third_party\mujoco_menagerie third_party/mujoco_menagerie"
}

# 3. stale bytecode of moved packages; an emptied src\ars\<old> would still import as a namespace package
foreach ($cache in @(Get-ChildItem -LiteralPath (Join-Path $Checkout 'src') -Recurse -Directory -Filter '__pycache__')) {
    if (@(Get-ChildItem -LiteralPath $cache.Parent.FullName -Filter '*.py' -File).Count -eq 0) {
        Invoke-Step "remove $($cache.FullName)" { Remove-Item -LiteralPath $cache.FullName -Recurse -Force }
        Write-Output "removed stale $($cache.FullName)"
    }
}
if (-not $DryRun) {
    $dirs = @(Get-ChildItem -LiteralPath (Join-Path $Checkout 'src') -Recurse -Directory | Sort-Object { $_.FullName.Length } -Descending)
    foreach ($dir in $dirs) { if (@(Get-ChildItem -LiteralPath $dir.FullName -Force).Count -eq 0) { Remove-Item -LiteralPath $dir.FullName } }
}
