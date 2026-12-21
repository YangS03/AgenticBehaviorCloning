"""Placement through the scene writer and a sealed, reopened coupled trial."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from ars.app.runtime.session.trial_requests import TrialRequests
from ars.base.project.bundle import open_scene, seal
from ars.base.project.loading import load_project
from ars.front.agent_terminal.tools.scene import SceneTools
from ars.front.cli.main import _validate_sealed_scene
from ars.front.cli.settle_start import bake
from ars.world.robots.manager import RobotManager
from ars.world.scene.compiler import compile_scene
from test_stability_watch import scene


class DropScene(unittest.TestCase):
    def test_unstable_drop_keeps_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = scene(Path(directory), .5)
            initial = repo.scene_json.read_bytes()

            async def cli(group, path, commit, names, options):
                return bake(path, json.loads(names), commit, **json.loads(options)), {}

            async def write(tool, title, detail, prepare, apply, subject, **kwargs):
                apply(repo, await prepare(repo))
                return {}

            tool = SimpleNamespace(_scene_write=write, _ars=cli, bridge=SimpleNamespace(startup=SimpleNamespace(device='cpu')))
            name = repo.scene()['bodies'][0]['name']
            result = asyncio.run(SceneTools.ars_scene_drop(tool, [name], release_height=.8))
            self.assertFalse(result['stable'])
            self.assertIn(name, result['reason'])
            self.assertLess(result['positions'][name][2], .8)
            self.assertEqual(repo.scene_json.read_bytes(), initial)

    def test_drape_reopen_seal_trial_and_stale_edit(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = scene(root, .1)
            raw = dict(schema_version=1, solver='mujoco', control_hz=50, substeps=12,
                       bodies=[dict(name='support', position=[0,0,.05], half_extents=[.12,.12,.05])],
                       cloths=[dict(name='sheet', position=[-.14,-.14,.12], size=[.4,.4], cells=[4,4],
                                    areal_density=.25, particle_radius=.005, tri_ke=100., tri_ka=100., tri_kd=0.,
                                    edge_ke=.1, edge_kd=0.)], soft_contact=dict(ke=1000., kd=10., friction=.3),
                       fba=dict(contact_warmstart=True, friction_anchors=True, contact_stiffness=1000., rayleigh_alpha=4.),
                       fba_coupling=dict(direction='two_way', soft_iterations=10))
            from ars.agent_workflows_verified.scene_tools.lib import write_pack
            (repo.root/'stand').mkdir()
            (repo.root/'stand/model.xml').write_text('<mujoco model="stand"><worldbody><body name="stand"><freejoint name="stand_free"/>'
                '<geom name="foot" type="box" size=".1 .1 .02"/></body></worldbody></mujoco>')
            digest = write_pack(repo.root, 'stand', 'stand/model.xml', source='agent')
            raw['objects'] = [dict(name='stand', position=[.4,0,.02], source_root='.',
                                   pack='packs/stand/manifest.json', pack_sha256=digest)]
            repo.scene_json.write_text(json.dumps(raw))
            repo.commit('unsettled sheet', {})
            with unittest.mock.patch.dict(os.environ, ARS_DATA_ROOT=str(root/'runs')):
                landed = bake(repo.scene_json, ['sheet'], repo.head(), device=device)
                self.assertTrue(landed['stable'], landed)
                final = next((root/'runs').rglob('state.json'))
                state = json.loads(final.read_bytes())
                checkpoint = json.loads((final.parent/'manifest.json').read_bytes())['checkpoint']
            saved = repo.scene_json.read_bytes()
            repeated = bake(repo.scene_json, ['sheet'], repo.head(), device=device)
            np.testing.assert_allclose(landed['positions']['sheet'], repeated['positions']['sheet'], atol=1e-7)
            self.assertEqual(saved, repo.scene_json.read_bytes())
            repo.commit('settled sheet', {})
            packed = seal(repo.root, repo.head(), robot_manager=RobotManager, out=root/'sheet.arsscene',
                          validate=_validate_sealed_scene)
            path = open_scene(packed['scene'], dest=root/'unpacked')
            ex = compile_scene(load_project(path)[0], device=device, use_cuda_graph=False, cache=root/'cache')
            try:
                def compare(sample):
                    for key in ('particle_q', 'particle_qd', 'body_q', 'body_qd'):
                        np.testing.assert_array_equal(sample[key], state[key])
                compare(ex.snapshot())
                ex.step()
                ex.reset()
                ctrl = TrialRequests()
                ctrl.trial, ctrl.trial_lock = None, threading.Lock()
                ctrl.bus, ctrl.service = SimpleNamespace(snapshot=ex.snapshot()), SimpleNamespace(execution=ex, kept_renderer=None)
                ctrl.batch_runner = None
                trial = SimpleNamespace(start=Mock(side_effect=compare))
                ctrl.start_trial('owner', trial)
                trial.start.assert_called_once()
            finally:
                ex.close()
            from dataclasses import replace
            from ars.app.evaluation.env import Env
            from ars.base.tasks.definition import load_task
            from ars.base.records.artifacts import RunContext
            fixture = Path(__file__).resolve().parents[1]/'fixtures/reach-task.json'
            task = replace(load_task(fixture), scene=load_project(path)[0])
            context = RunContext.create(task_id='drop-trial', candidate_commit=repo.head())
            env = Env(task, device=device, cache=context.cache, use_cuda_graph=False, checkpoints='boundaries', context=context)
            try:
                compare(env.execution.snapshot())
            finally:
                env.close()
            dirty = repo.scene()
            dirty['bodies'][0]['position'][0] += .1
            repo.scene_json.write_text(json.dumps(dirty))
            with self.assertRaisesRegex(ValueError, 'identity mismatch|guard differs'):
                compile_scene(load_project(repo.scene_json)[0], device=device, use_cuda_graph=False, cache=root/'cache')
            repo.commit('move support', {})
            self.assertNotIn('initial_checkpoint', repo.scene())

            # A watch bake is indexed by the clean tree before an explicit tool edit.
            from ars.agent_workflows_verified.checks.stability import save_coupled_start
            repo.scene_json.write_text(json.dumps(raw))
            repo.commit('original placement', {})
            ctx = SimpleNamespace(tree=repo.tree(), ws=SimpleNamespace(root=repo.root, scene_json=repo.scene_json))
            save_coupled_start(ctx, {}, checkpoint)
            derived = load_project(repo.scene_json)[0].initial_checkpoint
            self.assertEqual(Path(derived).read_bytes(), Path(checkpoint['path']).read_bytes())
            packed = seal(repo.root, repo.head(), robot_manager=RobotManager, out=root/'auto.arsscene',
                          validate=_validate_sealed_scene)
            reopened = open_scene(packed['scene'], dest=root/'auto')
            self.assertEqual(Path(load_project(reopened)[0].initial_checkpoint).read_bytes(), Path(derived).read_bytes())
