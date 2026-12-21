param([Parameter(Mandatory)][string]$Job,
      [string]$Python = $(if ($env:ARS_MAIN_PY) { $env:ARS_MAIN_PY } else { 'python' }),
      [Parameter(Mandatory)][string]$Once)
$ErrorActionPreference = 'Stop'
$Job = (Resolve-Path -LiteralPath $Job).Path
# Use a plain-process launcher because the pipeline calls Codex per clip.
$src = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
$boot = "import os,sys;os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),PYTHONDONTWRITEBYTECODE='1');sys.path.insert(0,sys.argv.pop(1));from ars.agent_workflows_verified.flows.knowledge_growth.video.pipeline import main;sys.exit(main())"
$argsLine = "-B -c ""$boot"" ""$src"" label --videos videos.jsonl --out labels --outline outline.txt --config config.json --frame-host local"
& $Once -Name ("ARS-label-" + [guid]::NewGuid().ToString('N')) -Exe $Python -Arg $argsLine -Dir $Job
