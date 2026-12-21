import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TASK = 'tests/fixtures/settle-task.json'


class RuntimeExport(unittest.TestCase):
    def test_export(self):
        if not (ROOT / 'tools/dev/export_runtime.py').is_file():
            self.skipTest('tools/dev/export_runtime.py is not shipped in this release')
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / 'runtime'
            subprocess.run([sys.executable, ROOT / 'tools/dev/export_runtime.py', ROOT / TASK,
                            '--out', out, '--cache', str(Path(work) / 'cache')], check=True)
            for name in ('core', 'cloth', 'render-nyx', 'render-ovrtx'):
                self.assertIn('--hash=sha256:', (out / 'locks' / f'{name}.linux.txt').read_text())
            self.assertTrue((out / 'NOTICES').is_file())
            subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
from ars.app.evaluation.env import Action, Env
from ars.base.tasks.definition import load_task
env = Env(load_task(sys.argv[1]), device='cpu', cache=Path(sys.argv[2]), use_cuda_graph=False)
try:
    env.reset()
    observation, _, _, _, info = env.step(Action())
    assert observation['step'] == 1 and 'metrics' in info
finally:
    env.close()
""", TASK, str(Path(work) / 'consumer-cache')], cwd=out,
                           env={**os.environ, 'PYTHONPATH': str(out / 'src')}, check=True)

    @unittest.skipUnless((ROOT / 'tools/dev/runtime/check_release.py').is_file(), 'the release scan is not part of this copy')
    def test_deny_hit_in_resource(self):
        from zipfile import ZipFile
        with patch.object(sys, 'path', [str(ROOT / 'tools/dev'), *sys.path]):
            from runtime.check_release import check
        with tempfile.TemporaryDirectory() as work:
            with ZipFile(Path(work) / 'resources.zip', 'w') as archive:
                archive.writestr('note.txt', 'scene data\nTODO\n')
            with self.assertRaisesRegex(ValueError, r'resources.zip!note.txt(\[zip:member\])?:2: P04'):
                check(Path(work), ROOT)

    def test_episode_imports(self):
        with tempfile.TemporaryDirectory() as cache:
            subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
class Guard:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('ars.') and any(s in fullname.split('.') for s in
                ('agent_terminal', 'knowledge', 'human2sim', 'h2s')) or fullname == 'ars.world.render.registry':
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from ars.base.tasks.definition import load_task
from ars.app.evaluation.env import Action, Env
env = Env(load_task(sys.argv[1]), device='cpu', cache=Path(sys.argv[2]), use_cuda_graph=False)
try:
    env.reset()
    assert env.step(Action())[0]['step'] == 1
finally:
    env.close()
""", ROOT / TASK, cache], cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')}, check=True)
