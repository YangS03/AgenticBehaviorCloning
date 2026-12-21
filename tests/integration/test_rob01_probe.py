"""ROB-01's robot probe: a scene robot's prepared IR is compared with its pack as it is (id and semantics), with no
stored pack hash, so a pack edit after the scene was written does not fail it; body-pose gripper tips compare in the
site form prepare gives them."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ars.agent_workflows_verified.checks import task

ROOT = Path(__file__).resolve().parents[2]
PANDA = ROOT / 'content/robots/arms/franka-panda/manifest.json'  # gripper_tips given as body + pose
SOURCE = ROOT / 'third_party/mujoco_menagerie'


@unittest.skipUnless((SOURCE / 'franka_emika_panda').is_dir(), 'needs the mujoco_menagerie submodule')
class RobotProbe(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('ARS_TEST_TMP')
        self.work = Path(tempfile.mkdtemp(prefix='rob01-', dir=base if base and Path(base).is_dir() else None))
        self.addCleanup(shutil.rmtree, self.work, True)

    def rob01(self, manifest):
        prepared = json.loads(subprocess.run(
            [sys.executable, '-B', '-m', 'ars', 'robots', 'prepare', str(manifest), '--source-root', str(SOURCE),
             '--cache-root', str(self.work / 'cache')], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(prepared['status'], 'PREPARED')
        probe = subprocess.run([sys.executable, '-B', '-c', task.PROBE], capture_output=True, text=True,
                               input=json.dumps(dict(operation='robot', pack=str(manifest), ir=prepared['ir'])))
        self.assertEqual(probe.returncode, 0, probe.stderr[-2000:])
        ir = json.loads(probe.stdout)
        return prepared['sha256'] == ir['sha256'] and ir['matches']

    def test_catalogue_pack_and_an_edited_copy_match_their_ir(self):
        self.assertTrue(self.rob01(PANDA))
        edited = self.work / 'franka-panda'
        shutil.copytree(PANDA.parent, edited)
        data = json.loads((edited / 'manifest.json').read_text(encoding='utf-8'))
        data['overrides'][0]['reason'] += ' (edited after the scene was written)'
        (edited / 'manifest.json').write_text(json.dumps(data, indent=1), encoding='utf-8')
        self.assertTrue(self.rob01(edited / 'manifest.json'))


if __name__ == '__main__':
    unittest.main()
