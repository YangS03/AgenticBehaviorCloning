"""Embroidery on the libuipc cloth (CUDA lane): a slide-finger rig holds a needle by friction only and pushes it into a
hooped linen disk. The tip must stop at the fabric until the fingers' push reaches the pierce force, then part the
fibres into a lasting slit and pass through; the fingers feel the fabric's resistance (two-way coupling); a checkpoint
taken with the hole restores the changed topology; a reset closes it. A pierce force far above the push leaves the
fabric whole. Rig: tests/fixtures/physics_cloth/embroidery_rig.py.
"""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
Z = .1                  # fabric height
SQUEEZE = .002          # finger actuator input [m]: about 0.6 N normal force per finger
DESCENT = 1e-4          # gantry descent per control step [m] (1 cm/s)


def available():
    return DEVICE.startswith('cuda') and importlib.util.find_spec('uipc') is not None


def fixture():
    spec = importlib.util.spec_from_file_location('embroidery_rig', ROOT/'tests/fixtures/physics_cloth/embroidery_rig.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(available(), 'CUDA device and pyuipc required')
class EmbroideryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = fixture()
        cls.ctx = RunContext.create(task_id='embroidery', candidate_commit='0' * 40)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))

    def compile(self, name, **scene):
        from ars.base.contracts.physics.effects import effect
        raw = self.m.scene(self.tmp/name/'rig', z=Z, **scene)
        e = self.m.compile_at(self.tmp/name/'scene', raw, DEVICE, self.ctx.cache)
        self.addCleanup(e.close)
        return e, effect(e, 'cloth_uipc')

    def push(self, e, u, steps, until=None):
        """Descend the gantry with the fingers squeezed; returns the per-step finger loads along +Z [N]."""
        loads = []
        for _ in range(steps):
            self.depth = getattr(self, 'depth', 0.) + DESCENT
            e.robots.set_actuator_controls('rig', dict(x=0., y=0., z=-self.depth, a=SQUEEZE, b=-SQUEEZE))
            e.step()
            loads.append(sum(float(f[2]) for f, _ in u.body_wrenches().values()))
            if until is not None and until(u.extension('embroidery').state()):
                break
        return loads

    def test_puncture_slit_checkpoint_and_reset(self):
        e, u = self.compile('pierce')
        e.scene_snapshots()
        initial = len(u.fabrics[0].x)
        self.depth = 0.
        loads = self.push(e, u, 120, until=lambda s: s['holes']['linen'] > 0)
        state = u.extension('embroidery').state()
        self.assertEqual(state['holes']['linen'], 1, 'needle did not pierce the fabric')
        event = state['threads']['floss']['events'][0]
        self.assertEqual((event['side'], event['new'], event['hole']), ('down', True, 1))
        self.assertGreaterEqual(event['force'], .3, 'pierced below the pierce force')
        # Two-way coupling: before the puncture the fingers carried the fabric's push-back.
        self.assertGreater(max(loads[:-1]), .2, 'fingers did not feel the fabric resisting')
        fabric = u.fabrics[0]
        a, b = fabric.holes[0]['lips']
        self.assertGreater(float(np.linalg.norm(fabric.x[a] - fabric.x[b])), 6.4e-4, 'slit narrower than the needle')
        self.push(e, u, 30)
        tip = u.extension('embroidery').state()['needles']['needle']['tip']
        self.assertLess(tip[2], Z - .002, 'needle did not pass through its slit')
        self.assertEqual(set(u.extension('embroidery').passing.values()), {None}, 'a tip that left the cloth must be free to pierce again')
        point = e.capture_checkpoint()
        captured = u.cloth_positions('linen').copy()
        depth = self.depth
        self.push(e, u, 10)
        reference = u.cloth_positions('linen').copy()
        e.restore_checkpoint(point)
        self.assertEqual(u.extension('embroidery').state()['holes']['linen'], 1)
        np.testing.assert_array_equal(u.cloth_positions('linen'), captured)
        self.depth = depth
        self.push(e, u, 10)
        self.assertLess(float(np.abs(u.cloth_positions('linen') - reference).max()), 1e-4,
                        'restored run diverged from the original')
        e.reset()
        self.assertEqual(u.extension('embroidery').state()['holes']['linen'], 0)
        self.assertEqual(len(u.fabrics[0].x), initial, 'reset kept the slit vertices')

    def test_newton_warp_draws_the_hooped_fabric(self):
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        e, _ = self.compile('draw')
        renderer = RENDERERS['newton_warp'].create(e, self.tmp/'render')
        self.addCleanup(renderer.close)
        view = dict(width=65, height=65, fx=80., fy=80., cx=32., cy=32., options={},
                    world_from_optical=np.asarray(look_at_matrix((.02, -.03, Z + .04), (.02, 0., Z))).tolist())
        with e.read_state() as state:
            depth = np.asarray(renderer.render(state, [view], {'color', 'depth_z'})[0]['depth_z'])
        self.assertAlmostEqual(float(depth[32, 32]), .05, delta=.001)

    def test_push_below_pierce_force_leaves_fabric_whole(self):
        e, u = self.compile('whole', pierce_force=5.)
        self.depth = 0.
        self.push(e, u, 60)
        state = u.extension('embroidery').state()
        self.assertEqual(state['holes']['linen'], 0)
        self.assertGreater(state['needles']['needle']['tip'][2], Z - .006, 'needle went through without a hole')


if __name__ == '__main__':
    unittest.main()
