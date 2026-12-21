"""MuJoCo 4 speculative contacts (solver_options.speculative): a fast thin tile and a 1 mm sheet.

At the ARS default 5 ms substep a tile dropped 1 m onto the sheet moves 22 mm per substep, more than tile plus sheet
(5 mm): without the option it passes through and lands on the floor, with it MuJoCo C (cpu) keeps it on the sheet.
MuJoCo-Warp (cuda) refuses the option with UnsupportedSolverOption. CUDA cases skip without a GPU.
"""
from pathlib import Path
import unittest

import mujoco
import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.solver import SolverOptions, UnsupportedSolverOption
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SHEET_Z = .3
SPECULATIVE = int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def drop(speculative):
    return SceneConfig.from_dict(dict(
        schema_version=1, solver='mujoco', control_hz=50, substeps=4,
        statics=[dict(name='sheet', kind='box', position=[0, 0, SHEET_Z], half_extents=[.2, .2, .0005])],
        bodies=[dict(name='tile', position=[0, 0, SHEET_Z + 1.], half_extents=[.03, .03, .002], density=2700.)],
        solver_options=dict(speculative=True) if speculative else {}))


class Speculative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='mujoco4-speculative', candidate_commit='0' * 40, repository=ROOT)

    def build(self, config, device='cpu', **options):
        e = compile_scene(config, device=device, use_cuda_graph=False, cache=self.ctx.cache, **options)
        self.addCleanup(e.close)
        return e

    def test_option_is_typed(self):
        self.assertIsNone(SolverOptions().speculative)
        with self.assertRaisesRegex(ValueError, 'speculative: boolean'):
            SolverOptions(speculative='yes')
        self.assertTrue(drop(True).solver_options.speculative)

    def test_cpu_keeps_fast_tile_on_thin_sheet(self):
        heights = {}
        for speculative in (False, True):
            e = self.build(drop(speculative))
            self.assertEqual(bool(e.solver.mj_model.opt.enableflags & SPECULATIVE), speculative)
            e.step(60)
            heights[speculative] = float(e.state_0.body_q.numpy()[0, 2])
        self.assertLess(heights[False], SHEET_Z)  # tunnelled to the floor
        self.assertAlmostEqual(heights[True], SHEET_Z + .0005 + .002, delta=1e-3)

    def test_cpu_checkpoint_round_trip(self):
        e = self.build(drop(True), checkpoints=True)
        e.step(20)
        point = e.capture_checkpoint()
        e.step(30)
        after = e.state_0.body_q.numpy().copy()
        e.restore_checkpoint(point)
        e.step(30)
        np.testing.assert_array_equal(e.state_0.body_q.numpy(), after)

    def test_native_scene_sets_the_flag(self):
        from ars.world.scene.native_scene import _options
        m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
        _options(m, drop(True))
        self.assertTrue(m.opt.enableflags & SPECULATIVE)

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_cuda_refuses(self):
        with self.assertRaises(UnsupportedSolverOption) as refusal:
            self.build(drop(True), device='cuda:0')
        self.assertEqual((refusal.exception.option, refusal.exception.backend), ('speculative', 'MuJoCo-Warp (cuda)'))
        e = self.build(drop(False), device='cuda:0')
        e.step(60)
        self.assertLess(float(e.state_0.body_q.numpy()[0, 2]), SHEET_Z)  # the same tunnelling as MuJoCo C without the flag


if __name__ == '__main__':
    unittest.main()
