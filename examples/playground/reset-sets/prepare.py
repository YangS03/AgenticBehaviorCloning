"""Write the inputs of `ars resets build` for one video-replay run: its sealed scene materialised under <out>/scene,
<out>/task.json (the run's task on that scene) and <out>/spec.json (spec.json here, replay report filled in).

usage: python prepare.py <data-dir> <out-dir>
<data-dir> holds scene.arsscene, *-task.json and *-replay.json of the run (README.md: where the PANDA-01 one lives).
"""
import hashlib
import json
from pathlib import Path
import sys

from ars.base.project.bundle import open_scene

data, out = Path(sys.argv[1]), Path(sys.argv[2])
scene = open_scene(data / 'scene.arsscene', dest=out / 'scene')
task = json.loads(next(data.glob('*-task.json')).read_text())
task.pop('budgets')  # the recon agent's budgets (above today's caps); building resets runs no agent
task.update(scene=str(scene), scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest())
(out / 'task.json').write_text(json.dumps(task, indent=1))
spec_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / 'spec.json'
spec = json.loads(spec_path.read_text())
replay = str(next(data.glob('*-replay.json')).resolve())
if 'replay' in spec['families']:
    spec['families']['replay']['report'] = replay
for family in ('trajectory', 'trajectory_grasp'):
    if family in spec['families']:
        spec['families'][family]['trajectories'] = [replay]
(out / 'spec.json').write_text(json.dumps(spec, indent=1))
print(out / 'task.json', out / 'spec.json')
