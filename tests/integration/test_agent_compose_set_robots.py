"""ars_robot_compose -> ars_scene_set_robots in one call: the composed mobile manipulator of the playground
(examples/mobile-robots/mobile-manipulator-assembly) is written to the scene repository's .agent/, set_robots copies it into
dependencies/, adopts its verified solver options, and the committed scene compiles and steps from a clone without
.agent/. CPU physics; several minutes (the composer's physics verification)."""
from ars.base.contracts.checkpoint import CheckpointMode
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock

sys.path.append(str(Path(__file__).resolve().parents[1] / 'unit'))  # shared fixtures, as test_library_asset_seal.py does

from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from test_agent_scene_tools import GIT_ENV, Lease, StubReloader

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'examples/mobile-robots/mobile-manipulator-assembly/ranger-gen3-2f85.json'


def git(root, *args):
    return subprocess.run(['git', '-c', f'safe.directory={Path(root).as_posix()}', '-C', str(root), *args], check=True,
                          capture_output=True, text=True, env=GIT_ENV).stdout.strip()


class ComposeSetRobotsTest(unittest.IsolatedAsyncioTestCase):
    def editor(self, temp, robots=()):
        from ars.base.project.bundle import canonical
        repo = temp / 'repo'
        repo.mkdir(parents=True)
        scene = {'schema_version': 1, 'solver': 'mujoco', 'control_hz': 100, 'objects': [],
                 'bodies': [{'name': 'box', 'position': [3, 0, .05], 'half_extents': [.05, .05, .05], 'density': 500}]}
        if robots:
            scene['robots'] = list(robots)
        (repo / 'scene.json').write_bytes(canonical(scene))
        (repo / '.gitignore').write_bytes(b'.recon/\n')
        git(repo, 'init', '-q')
        git(repo, 'add', '-A')
        git(repo, 'commit', '-q', '-m', 'init')
        startup = types.SimpleNamespace(config=repo / 'scene.json', status='READY', interpreter=sys.executable, catalogue=ROOT,
                                        context=types.SimpleNamespace(temporary=None, cache=temp / 'cache'),
                                        reloader=StubReloader(repo), checkpoint_mode=CheckpointMode.parse(False),
                                        owner=types.SimpleNamespace(revision={'config_sha256': 'c0'}))

        async def ask(*_):
            return True
        tools = ArsTools(WorkerBridge(startup, Lease()), ask)
        tools.bridge.state = AsyncMock(return_value={'generation': 3})
        tools.bridge.read = AsyncMock(return_value={'status': 'APPLIED', 'data': []})
        return repo, tools

    async def test_ready_menagerie_compose_set_robots(self):
        from unittest.mock import patch
        from ars.base.contracts.scene.repo import FRAMEWORK, FRAMEWORK_ROOT
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {FRAMEWORK_ROOT: str(ROOT)}):
            repo, tools = self.editor(Path(folder))
            ready = await tools.ars_robot_compose(dict(schema='ars.robot-composition.v1', name='panda',
                root=dict(part=dict(pack='content/robots/arms/franka-panda')), edges=[]))
            text, failed = await tools.call('ars_scene_set_robots', dict(robots=[
                dict(name='panda', pack=ready['manifest'], base_pose=dict(position=[0, 0, 0]))], reload=True))
            self.assertFalse(failed, text)
            self.assertEqual(json.loads(text)['status'], 'RELOADED')
            source = f'{FRAMEWORK}/third_party/mujoco_menagerie'
            self.assertEqual(ready['source_root'], source)
            stored = json.loads((repo / 'scene.json').read_bytes())
            self.assertEqual(stored['robots'][0]['source_root'], source)
            # A robot newly put into a scene gets the control mode its pack recommends; the answers name it.
            self.assertEqual({ready['controller_mode'], stored['robots'][0]['controller_mode'],
                              json.loads(text)['controller_mode']['panda']}, {'joint_impedance'})
            # A robot that was in the scene without a mode keeps the servo of its pack when the robots are set again.
            del stored['robots'][0]['controller_mode']
            repo, tools = self.editor(Path(folder) / 'old', stored['robots'])
            row = dict(name='panda', pack=ready['manifest'], base_pose=dict(position=[0, .1, 0]))
            text, failed = await tools.call('ars_scene_set_robots', dict(robots=[row, dict(row, name='second',
                base_pose=dict(position=[0, 2, 0]), controller_mode='model_pd')], reload=True))
            self.assertFalse(failed, text)
            old, chosen = json.loads((repo / 'scene.json').read_bytes())['robots']
            self.assertNotIn('controller_mode', old)
            self.assertEqual(chosen['controller_mode'], 'model_pd')

    async def test_composed_pack_is_set_in_one_call(self):
        from ars.base.project.loading import load_project
        from ars.world.robots.adapters.verified import SUPPORT_OPTIONS, scene_options
        from ars.world.scene.compiler import compile_scene
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            temp = Path(tmp)
            repo, tools = self.editor(temp)
            composed = await tools.ars_robot_compose(json.loads(SPEC.read_bytes()))
            self.assertTrue(composed['manifest'].startswith('.agent/robots/'), composed['manifest'])
            report = json.loads((repo / composed['manifest']).with_name('provenance.json').read_bytes())['physics_verification']
            expected = scene_options({**SUPPORT_OPTIONS, **report['options']}, 100)
            # The compose output as is (it used to be refused as a git-ignored .agent/ path).
            text, failed = await tools.call('ars_scene_set_robots', {'robots': [
                {'name': 'mobile', 'pack': composed['manifest'], 'base_pose': {'position': [0, 0, 0]}}], 'reload': True})
            self.assertFalse(failed, text)
            receipt = json.loads(text)
            self.assertEqual(receipt['status'], 'RELOADED')
            stored = json.loads((repo / 'scene.json').read_bytes())
            for key in ('substeps', 'solver_iterations', 'mujoco_integrator'):
                self.assertEqual((stored[key], receipt['physics'][key]), (expected[key], expected[key]), key)
            self.assertEqual({k: stored['solver_options'][k] for k in expected['solver_options']}, expected['solver_options'])
            self.assertTrue(stored['robots'][0]['pack'].startswith('dependencies/'), stored['robots'][0])
            self.assertFalse([f for f in git(repo, 'ls-files').splitlines() if f.startswith('.agent/')])
            # The committed revision alone (a clone has no .agent/) loads, takes the verified options and steps.
            clone = temp / 'clone'
            git(temp, 'clone', '-q', str(repo), str(clone))
            config, _ = load_project(clone / 'scene.json')
            execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=temp / 'cache')
            try:
                self.assertEqual(execution.solver.mj_model.opt.iterations, expected['solver_iterations'])
                execution.step(10)
            finally:
                execution.close()


if __name__ == '__main__':
    unittest.main()
