"""Run a library tool with isolated Python and the trusted checkout paths."""
from pathlib import Path
import os
import runpy
import sys

here=Path(__file__).resolve().parent
if not sys.flags.isolated:
    raise SystemExit('Invoke with python -I')
tool=sys.argv.pop(1)
if Path(tool).name!=tool or not (here/(tool+'.py')).is_file():
    raise SystemExit('Expected a tool name from tools/asset_library')
sys.path[:0]=[str(here),str(here.parents[1]/'src')]
usd=(Path(os.environ.get('ARS_ASSET_VENV') or Path.home()/'.ars'/'asset-venv')/'lib')/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'
if usd.is_dir():sys.path.append(str(usd))
sys.argv[0]=str(here/(tool+'.py'))
runpy.run_path(sys.argv[0],run_name='__main__')

