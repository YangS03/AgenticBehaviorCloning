"""MuJoCo 4 sleeping (solver_options.sleep) on MuJoCo-Warp, and its checkpoint.

A small pile settles on a table and falls asleep; a late box lands on it and wakes it. Checkpoints save the sleep state
(checkpoint_cuda.SLEEP_FIELDS), so a restore continues exactly, across the wake, with and without CUDA graphs; a restore
that dropped the sleep state would not. Exactness is bitwise under solver_options.deterministic=run_to_run (without it
MuJoCo-Warp contact atomics already differ run to run by ~1e-10, sleeping or not). MuJoCo C (cpu) and the CG constraint solver refuse the option with
UnsupportedSolverOption. CUDA cases skip without a GPU.
"""
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.solver import SolverOptions, UnsupportedSolverOption
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
TABLE_TOP = .2
SETTLED, WAKE = 60, 50   # control steps (50 Hz): asleep by 1.2 s; the late box lands at ~1.5 s


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def pile(sleep=True, **options):
    h = .03
    bodies = [dict(name=f'box{i}', position=[.07 * (i % 3), .07 * ((i // 3) % 3), TABLE_TOP + h + .01 + .07 * (i // 9)],
                   half_extents=[h] * 3, density=600.) for i in range(18)]
    bodies.append(dict(name='late', position=[.07, .07, TABLE_TOP + 11.], half_extents=[h] * 3, density=600.))
    return SceneConfig.from_dict(dict(
        schema_version=1, solver='mujoco', control_hz=50, substeps=4, contact_gap=0, bodies=bodies,
        statics=[dict(name='table', kind='box', position=[0, 0, TABLE_TOP / 2], half_extents=[.5, .5, TABLE_TOP / 2])],
        solver_options=dict(sleep=True, **options) if sleep else options))


class Sleeping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='mujoco4-sleeping', candidate_commit='0' * 40, repository=ROOT)

    def build(self, config, device='cuda:0', **options):
        e = compile_scene(config, device=device, use_cuda_graph=options.pop('graph', False), cache=self.ctx.cache, **options)
        self.addCleanup(e.close)
        return e

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_compact_mass_wake_and_fresh_restore(self):
        boxes = [dict(name=f'pad{i}', position=[.08*(i%6), .08*(i//6), .03], half_extents=[.03]*3)
                 for i in range(36)]
        boxes.append(dict(name='plate', position=[.2, .2, .25], half_extents=[.24, .24, .012]))
        config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=50, substeps=4,
                                            contact_gap=0, bodies=boxes,
                                            solver_options=dict(sleep=True, deterministic='run_to_run')))
        e = self.build(config, graph=True, checkpoints=True)
        self.assertLess(e._compact[0], e.solver.mj_model.nv)
        e.step(3)
        self.assertEqual(e.solver.mjw_data.nv_awake.numpy()[0], 6)
        point = e.capture_checkpoint()
        e.step(8)
        self.assertGreater(e.solver.mjw_data.nv_awake.numpy()[0], e._compact[0])
        awake = e.capture_checkpoint()
        e.step(110)
        self.assertEqual(e.solver.mjw_data.nv_awake.numpy()[0], 0)
        end = e.capture_checkpoint()
        eager = self.build(config)
        eager.step(11)
        fresh = self.build(config, graph=True, checkpoints=True)
        fresh.restore_checkpoint(point)
        fresh.step(8)
        self.assertEqual(awake, fresh.capture_checkpoint())
        np.testing.assert_array_equal(eager.state_0.body_q.numpy(), fresh.state_0.body_q.numpy())
        fresh.step(110)
        self.assertEqual(end, fresh.capture_checkpoint())

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_stack_and_dominoes(self):
        stack = [dict(name=f'layer{i}', position=[0, 0, .012+.024*i], half_extents=[.07, .07, .012])
                 for i in range(20)]
        dominoes = [dict(name=f'tile{i}', position=[.055*i, .3, .06], half_extents=[.009, .03, .06])
                    for i in range(8)]
        dominoes[0].update(position=[0, .3, .061], quaternion=[0, float(np.sin(.16)), 0, float(np.cos(.16))])
        runs = []
        for enabled in (True, False):
            config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=50, substeps=8,
                                                solver_iterations=100, contact_gap=0, bodies=stack+dominoes,
                                                solver_options=dict(sleep=enabled, deterministic='run_to_run')))
            e = self.build(config, graph=True)
            e.step(120)
            runs.append(e.state_0.body_q.numpy()[:, :3].copy())
        self.assertLess(runs[0][-2, 2], .04)
        self.assertLess(np.linalg.norm(runs[0]-runs[1], axis=1).max(), .005)

    def test_option_is_typed(self):
        self.assertIsNone(SolverOptions().sleep)
        with self.assertRaisesRegex(ValueError, 'sleep: boolean'):
            SolverOptions(sleep=1)
        with self.assertRaisesRegex(ValueError, 'sleep_tolerance requires sleep'):
            SolverOptions(sleep_tolerance=1e-3)
        self.assertEqual(pile(sleep_tolerance=2e-3).solver_options.sleep_tolerance, 2e-3)

    def test_cpu_refuses(self):
        with self.assertRaises(UnsupportedSolverOption) as refusal:
            self.build(pile(), device='cpu')
        self.assertEqual((refusal.exception.option, refusal.exception.backend), ('sleep', 'MuJoCo C (cpu)'))

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_cuda_refuses_cg(self):
        with self.assertRaisesRegex(UnsupportedSolverOption, 'Newton constraint solver'):
            self.build(pile(constraint_solver='cg'))

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_pile_sleeps_and_the_late_box_wakes_it(self):
        e = self.build(pile())
        self.assertTrue(e.solver.enable_sleeping)
        d = e.solver.mjw_data
        e.step(SETTLED)
        self.assertLessEqual(int(d.ntree_awake.numpy()[0]), 1)  # only the falling box
        awake = []
        for _ in range(WAKE):
            e.step()
            awake.append(int(d.ntree_awake.numpy()[0]))
        self.assertGreater(max(awake), 1)  # the late box and the boxes it hits
        z = e.state_0.body_q.numpy()[:, 2]
        self.assertTrue((z > TABLE_TOP).all())
        reference = self.build(pile(sleep=False))
        reference.step(SETTLED + WAKE)
        # Sleeping freezes resting boxes where they were; the pile ends up in the same place to within a few mm.
        np.testing.assert_allclose(z, reference.state_0.body_q.numpy()[:, 2], atol=5e-3)

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_checkpoint_restores_sleep_state_exactly(self):
        for graph in (False, True):
            with self.subTest(graph=graph):
                e = self.build(pile(deterministic='run_to_run'), graph=graph, checkpoints=True)
                d = e.solver.mjw_data
                e.step(SETTLED)
                asleep = d.tree_asleep.numpy().copy()
                self.assertTrue((asleep >= 0).sum() >= 17)
                point = e.capture_checkpoint()
                e.step(WAKE)
                after = e.state_0.body_q.numpy().copy(), d.tree_asleep.numpy().copy()
                e.restore_checkpoint(point)
                np.testing.assert_array_equal(d.tree_asleep.numpy(), asleep)
                e.step(WAKE)
                np.testing.assert_array_equal(e.state_0.body_q.numpy(), after[0])
                np.testing.assert_array_equal(d.tree_asleep.numpy(), after[1])
                fresh = self.build(pile(deterministic='run_to_run'), graph=graph, checkpoints=True)
                fresh.restore_checkpoint(point)
                fresh.step(WAKE)
                np.testing.assert_array_equal(fresh.state_0.body_q.numpy(), after[0])
                fields = {f.name for f in point.fields}
                self.assertTrue({'mujoco.warp.tree_asleep', 'mujoco.warp.dof_awake_ind'} <= fields)

    @unittest.skipUnless(cuda(), 'CUDA unavailable')
    def test_sleep_state_is_needed(self):
        # The same restore, but every tree woken afterwards (what a restore without the sleep fields would give from an
        # awake moment): the continuation differs, so the sleep fields are state, not scratch.
        e = self.build(pile(deterministic='run_to_run'), checkpoints=True)
        e.step(SETTLED)
        point = e.capture_checkpoint()
        e.step(WAKE)
        after = e.state_0.body_q.numpy().copy()
        e.restore_checkpoint(point)
        e.solver._wake_sleeping_worlds(wp.ones(1, dtype=bool, device=e.model.device))
        e.step(WAKE)
        self.assertFalse(np.array_equal(e.state_0.body_q.numpy(), after))


if __name__ == '__main__':
    unittest.main()
