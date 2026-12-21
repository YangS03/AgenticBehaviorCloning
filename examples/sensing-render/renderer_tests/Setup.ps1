param(
    [string]$OutputRoot = (Join-Path $env:LOCALAPPDATA 'AgenticReal2Sim\renderer-tests'),
    [string]$Python = '3.12',
    [switch]$NewtonOnly
)
$ErrorActionPreference = 'Stop'
$RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
$TargetRoot = [IO.Path]::GetFullPath($OutputRoot)
if ($TargetRoot.TrimEnd('\') -eq $RepoRoot.TrimEnd('\') -or $TargetRoot.StartsWith($RepoRoot.TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'OutputRoot must be outside the checkout.'
}
$EnvRoot = Join-Path $TargetRoot 'env'
if (Test-Path -LiteralPath $EnvRoot) { throw 'Environment already exists; use Start.ps1 -Python or choose a new OutputRoot.' }
$UvCommand = Get-Command uv -ErrorAction SilentlyContinue
$Uv = if ($UvCommand) { $UvCommand.Source } else { Join-Path $RepoRoot 'reference\.tools\Scripts\uv.exe' }
if (-not (Test-Path -LiteralPath $Uv -PathType Leaf)) { throw 'uv not found. Install uv or prepare an environment using the README.' }
$Cache = Join-Path $TargetRoot 'uv-cache'
New-Item -ItemType Directory -Path $TargetRoot -Force | Out-Null
& $Uv venv --python $Python --managed-python --cache-dir $Cache $EnvRoot
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
$Interpreter = Join-Path $EnvRoot 'Scripts\python.exe'
& $Uv pip install --python $Interpreter --cache-dir $Cache -r (Join-Path $PSScriptRoot 'requirements-newton.txt')
if ($LASTEXITCODE -ne 0) { throw 'Newton dependency installation failed.' }
if (-not $NewtonOnly) {
    & $Uv pip install --python $Interpreter --cache-dir $Cache 'torch==2.6.0+cu126' --index-url 'https://download.pytorch.org/whl/cu126'
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
    & $Uv pip install --python $Interpreter --cache-dir $Cache -r (Join-Path $PSScriptRoot 'requirements-nyx.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Nyx dependency installation failed.' }
}
Write-Host "Ready: $Interpreter"
Write-Host 'Run Start.ps1 with the same OutputRoot; use -Backend newton after NewtonOnly setup.'
Write-Host 'This environment holds dependencies only (no ARS). Start.ps1 runs the current checkout source via tools/launch/ars_runtime.py, cached under OutputRoot/source-runtime.'
