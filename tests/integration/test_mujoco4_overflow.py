"""MuJoCo capacity overflow stays observable under Newton 1.9 / MuJoCo 4.

Newton 1.9 zeroes MuJoCo-Warp's overflow flags at the start of every solver step, so an overflow in an early physics
substep would be gone by the control boundary where ARS checks capacity; Execution carries the bits across substeps
(_overflow_kept). MuJoCo C has no fixed contact/row capacity (one arena; declared mujoco_nconmax/njmax do not apply)
and warns when the arena fills; that is the same capacity fault. Both are raised as _MuJoCoCapacityOverflow with an
INVALID health report. CUDA cases skip without a GPU.
"""
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_KINDS
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.execution.execution import _MuJoCoCapacityOverflow
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SUBSTEPS = 4


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def pile(n=36, **fields):
    h, s = .025, .052
    bodies = [dict(name=f'box{i}', position=[s * (i % 6), s * ((i // 6) % 6), h + .001 + s * (i // 36)],
                   half_extents=[h] * 3, density=500.) for i in range(n)]
    return SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=100, substeps=SUBSTEPS, contact_gap=0,
                                      bodies=bodies, **fields))


class Overflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='mujoco4-overflow', candidate_commit='0' * 40, repository=ROOT)

    def build(self, device, config=None):
        e = compile_scene(config or pile(), device=device, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        return e

    def flag_first_substep(self, e, bit):
        # Raise one MuJoCo-Warp overflow bit after the first substep of the next control step only, as an overflow that
        # clears again in the later substeps would.
        calls = []

        def hook(state, dt):
            calls.append(dt)
            if len(calls) == 1:
                e.solver.mjw_data.overflow.assign(np.array([bit], dtype=np.int32))
        e._after_substep_hooks = (hook,)
        return calls

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_overflow_in_an_early_substep_reaches_the_boundary(self):
        bit, name = next(iter(MUJOCO_CAPACITY_KINDS.items()))
        e = self.build('cuda:0')
        e.step(5)
        calls = self.flag_first_substep(e, bit)
        with self.assertRaisesRegex(_MuJoCoCapacityOverflow, name):
            e.step()
            e.settle()
        self.assertEqual(len(calls), SUBSTEPS)
        self.assertEqual(e.fault['stage'], 'capacity')
        self.assertEqual(e.fault['health']['severity'], 'INVALID')
        self.assertIn(name, e.fault['health']['per_world'][0]['overflow_kinds'])

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_without_the_carry_newton_drops_it(self):
        # Why the carry exists: the same flag is zeroed by Newton's next solver step and nothing is reported.
        bit, _ = next(iter(MUJOCO_CAPACITY_KINDS.items()))
        e = self.build('cuda:0')
        e.step(5)
        e._overflow_kept = None
        self.flag_first_substep(e, bit)
        e.step()
        e.settle()
        self.assertIsNone(e.fault)
        self.assertEqual(int(e.solver.mjw_data.overflow.numpy()[0]), 0)

    def test_cpu_declared_capacity_does_not_apply(self):
        e = self.build('cpu', pile(mujoco_nconmax=20, mujoco_njmax=60))
        self.assertEqual((int(e.solver.mj_model.nconmax), int(e.solver.mj_model.njmax)), (-1, -1))
        e.step(60)
        self.assertIsNone(e.fault)
        self.assertGreater(int(e.solver.mj_data.ncon), 20)
        self.assertFalse(e.health_signals()['overflow_events'].any())

    def test_cpu_arena_full_is_a_capacity_fault(self):
        import mujoco
        e = self.build('cpu')
        e.step(5)
        e.solver.mj_data.warning[mujoco.mjtWarning.mjWARN_CONTACTFULL].number = 1  # what mj_step leaves when the arena fills
        with self.assertRaisesRegex(_MuJoCoCapacityOverflow, 'MuJoCo C arena full.*mjWARN_CONTACTFULL'):
            e.step()
            e.settle()
        self.assertEqual(e.fault['health']['severity'], 'INVALID')
        self.assertIn('OVERFLOW', e.fault['health']['flags'])
        e.reset()
        e.step(5)
        self.assertIsNone(e.fault)


if __name__ == '__main__':
    unittest.main()
