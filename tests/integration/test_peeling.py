"""Continue a scripted stroke from a scene checkpoint and judge the replay."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

DEMO = Path(__file__).resolve().parents[2]/'examples/mechanics/peeling/demo.py'


class PeelingTest(unittest.TestCase):
    def start(self, hand, weak=False):
        spec = importlib.util.spec_from_file_location('peel_demo', DEMO)
        self.demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.demo)
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        c = self.demo.scene(Path(tmp.name), hand, weak=weak)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))), c)
        cache = RunContext.create(task_id='peel', candidate_commit='0'*40).cache
        self.e = compile_scene(c, device='cpu', use_cuda_graph=False, cache=cache)
        self.addCleanup(self.e.close)
        self.e.scene_snapshots()
        self.hand = hand
        return effect(self.e, 'cloth_uipc' if hand else 'peeling')

    def drive(self, start, end):
        for k in range(start, end):
            cmd = self.demo.command(k/self.e.config.control_hz, self.hand)
            self.e.robots.set_actuator_controls('rig', cmd)
            self.e.step()
        return self.e.snapshot()['object_states']

    def test_fracture_restore(self):
        stage = self.start(False, weak=True)
        self.assertEqual(self.drive(0, 240)['apple_breaks'], 0)
        point = self.e.capture_checkpoint()
        result = self.drive(240, 290)
        self.assertEqual(result['apple_breaks'], 1)
        self.assertEqual(result['apple_strips'], 2)
        self.assertLess(result['apple_longest_m'], .2)
        pieces = stage.vertices.numpy().copy()
        broken = self.e.capture_checkpoint()
        self.e.restore_checkpoint(point)
        self.assertEqual(result, self.drive(240, 290))
        np.testing.assert_allclose(stage.vertices.numpy(), pieces, atol=1e-6)
        self.e.reset()
        self.assertEqual(self.e.snapshot()['object_states']['apple_breaks'], 0)
        self.e.restore_checkpoint(broken)
        self.assertEqual(len(stage.ribbons.used), 2)
        np.testing.assert_array_equal(stage.vertices.numpy(), pieces)

    def test_shave_restore(self):
        stage = self.start(False)
        self.drive(0, 150)
        point = self.e.capture_checkpoint()
        expected = self.drive(150, 170)
        vertices = stage.vertices.numpy().copy()
        path = stage.atlas.sweeps[:stage.atlas.count[0]].copy()
        self.e.restore_checkpoint(point)
        self.assertEqual(expected, self.drive(150, 170))
        np.testing.assert_allclose(stage.vertices.numpy(), vertices, atol=1e-6)
        np.testing.assert_allclose(stage.atlas.sweeps[:stage.atlas.count[0]], path, atol=1e-6)
        self.drive(170, 335)
        r = stage.ribbons
        x = r.x[0, :r.used[0]]
        ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
        self.assertAlmostEqual(ds.sum(), r.length[0], delta=.001)
        self.assertGreater(x[-1, 2]-x[0, 2], .07)
        # Curvature along the released length, excluding the blade guide.
        tangents = np.diff(x[:-3], axis=0)/ds[:-3, None]
        turn = np.linalg.norm(np.diff(tangents, axis=0), axis=1)
        radius = np.median(ds[:-4]/turn)
        self.assertTrue(.008 < radius < .02)
        self.assertGreater(turn.sum(), 4*np.pi)
        goal = Goal.parse(dict(kind='all', of=[dict(kind='object_state', subject='apple_'+key, lower=lo, upper=hi)
            for key, lo, hi in [('strips',1,1), ('longest_m',.2,1), ('removed',.15,1), ('gouges',0,0)]]))
        goal.check(self.e.config, joint_types={})
        self.assertTrue(GoalEvaluator(goal)(self.e.snapshot()).success)
        self.e.reset()
        self.assertEqual(self.e.snapshot()['object_states']['apple_removed'], 0)
        self.assertEqual(stage.atlas.count[0], 0)

    @unittest.skipUnless(os.getenv('ARS_TEST_DEVICE', '').startswith('cuda'), 'libuipc needs CUDA')
    def test_pull_restore(self):
        stage = self.start(True)
        mid = self.drive(0, 200)['banana_removed']
        self.assertGreater(mid, 0)
        point = self.e.capture_checkpoint()
        self.drive(200, 205)
        damage = stage.extension('rind').bonds.cz.damage.copy()
        self.e.restore_checkpoint(point)
        self.drive(200, 205)
        np.testing.assert_allclose(stage.extension('rind').bonds.cz.damage, damage, atol=1e-5)
        self.assertGreater(self.drive(205, 520)['banana_removed'], mid)
        self.e.reset()
        self.assertEqual(self.e.snapshot()['object_states']['banana_removed'], 0)

    @unittest.skipUnless(os.getenv('ARS_TEST_DEVICE', '').startswith('cuda'), 'libuipc needs CUDA')
    def test_opposing_seam_load(self):
        stage = self.start(True)
        b = stage.extension('rind').bonds
        a, c = b.cz.seam_pairs[len(b.cz.seam_pairs)//2]
        gap = b.rest[a]-b.rest[c]
        b.cz.host_local[[a,c]] = b.rest[[c,a]]
        b.cz.anchor_mask[[a,c]] = True
        b.cz.k0_adh[[a,c]] = 1000
        for _ in range(10):
            self.e.step()
            separation = np.linalg.norm(stage.positions[a]-stage.positions[c])
            self.assertGreaterEqual(separation, .0004)
        self.assertLess(separation, np.linalg.norm(gap))
