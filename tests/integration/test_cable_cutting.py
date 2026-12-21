"""Cuttable cables (base.contracts.scene.cables cut_force_n, cutters; world.physics.effects.common.cutting.cables): a knife pressed on
a rope lying on a table severs it into two live pieces at the contact, with the cut position as evidence; checkpoints
restore across the cut bit-identically and reset() brings the uncut rope back.

Acceptance: the cut lands within one segment (2 cm) of the knife plane and the piece lengths add up to the rope
length (1e-9 m); after 50 more steps every vertex is finite, above the table top minus the radius, and the two new
ends stay within 5 cm of each other (the knife between them pushes them apart) (no blow-up at the split). Checkpoint (tolerance 0): the whole-scene checkpoint at
the end of a continuation restored from before the cut, and from a cold instance restored after it, equals the one of
the uninterrupted run field for field. MuJoCo C on the CPU (ARS_TEST_DEVICE=cuda:0: MuJoCo-Warp with the CUDA graph and
solver_options.deterministic run_to_run),
about 400 control steps in all."""
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig

TOP = .75
KNIFE_X = .1
SCENE = dict(
    schema_version=1, solver='mujoco', mujoco_integrator='discrete', control_hz=50, substeps=10, solver_iterations=50,
    ground_height=0.,
    bodies=[dict(name='knife', position=[KNIFE_X, 0., TOP + .05], half_extents=[.001, .04, .02], density=2000.)],
    statics=[dict(name='table', kind='box', position=[0, 0, TOP / 2], half_extents=[.3, .3, TOP / 2], friction=.5)],
    cables=[dict(name='rope', start=[-.25, 0, TOP + .005], direction=[1, 0, 0], length=.5, segments=25, radius=.005,
                 mass=.05, young=2e7, cut_force_n=1., cutters=[['knife']])])
# Warp memory one live topology of this scene may hold on CUDA (measured 249-270 MiB, see the module text).
VRAM_BUDGET_MIB = 768
# The knife target goes from 5 cm above the table to 1 cm into it over 50 control steps, then stays.
COMMANDS = [[KNIFE_X, 0., TOP + .05 - .06 * min(1., (k + 1) / 50)] for k in range(100)]


class CableCutting(unittest.TestCase):
    def build(self):
        from ars.world.scene.compiler import compile_scene
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        # MuJoCo-Warp orders contacts nondeterministically unless asked (KG-PHY-002); bit-identity needs run_to_run.
        scene = dict(SCENE, solver_options=dict(deterministic='run_to_run')) if device != 'cpu' else SCENE
        execution = compile_scene(SceneConfig.from_dict(scene), device=device, use_cuda_graph=device != 'cpu',
                                  cache=Path(os.environ['ARS_TEST_TMP']), checkpoints='boundaries')
        self.addCleanup(execution.close)
        return execution

    @staticmethod
    def run_commands(execution, a, b):
        for position in COMMANDS[a:b]:
            execution.drag_rigid('knife', position, [0., 0., 0., 1.])
            execution.step()

    def assertSameCheckpoint(self, actual, expected):
        self.assertEqual(actual.step, expected.step)
        self.assertEqual([f.name for f in actual.fields], [f.name for f in expected.fields])
        for a, b in zip(actual.fields, expected.fields):
            self.assertEqual(a, b, f'{a.name} differs after restore')

    def test_cut_splits_into_two_live_pieces_and_reset_restores(self):
        e = self.build()
        self.assertEqual(e.snapshot()['pieces'], {'rope': {'rope': .5}})
        self.run_commands(e, 0, 60)
        state = e.snapshot()
        (cut,) = state['cut_history']
        self.assertEqual((cut['cable'], cut['parent'], cut['children'], cut['cutter']),
                         ('rope', 'rope', ['rope/1', 'rope/2'], ['knife']))
        self.assertLess(abs(cut['s'] - .35), .02)
        self.assertLess(abs(cut['position'][0] - KNIFE_X), .02)
        self.assertGreaterEqual(min(cut['forces_n']), 1.)
        (rebuild,) = e.rebuild_seconds  # sim cost: one rebuild per cut, timed
        self.assertGreater(rebuild, 0.)
        pieces = state['pieces']['rope']
        self.assertEqual(sorted(pieces), ['rope/1', 'rope/2'])
        self.assertAlmostEqual(sum(pieces.values()), .5, places=9)
        self.assertAlmostEqual(pieces['rope/1'], cut['s'], places=12)
        e.step(50)
        q = np.asarray(e.snapshot()['particle_q'])
        self.assertTrue(np.isfinite(q).all())
        self.assertGreater(q[:, 2].min(), TOP - .005)
        (_, a0, a1), (_, b0, b1) = e.particle_spans
        self.assertLess(np.linalg.norm(q[a1 - 1] - q[b0]), .05)
        e.reset()
        self.assertEqual(e.snapshot()['pieces'], {'rope': {'rope': .5}})
        self.assertEqual(e.snapshot()['cut_history'], [])
        self.assertEqual(len(e.particle_spans), 1)

    def test_checkpoint_across_cut_bit_identical(self):
        e = self.build()
        self.run_commands(e, 0, 8)
        before = e.capture_checkpoint()
        self.assertEqual(e.snapshot()['pieces'], {'rope': {'rope': .5}})
        self.run_commands(e, 8, 60)
        after = e.capture_checkpoint()
        self.run_commands(e, 60, 100)
        expected, final = e.capture_checkpoint(), e.snapshot()
        self.assertEqual(len(final['cut_history']), 1)
        # Validating another topology's checkpoint leaves the live execution untouched.
        e.checkpoints.validate(before)
        self.assertSameCheckpoint(e.capture_checkpoint(), expected)
        # Back over the cut: the uncut rope is rebuilt and the cut happens again.
        e.restore_checkpoint(before)
        self.assertEqual(e.snapshot()['pieces'], {'rope': {'rope': .5}})
        self.run_commands(e, 8, 100)
        self.assertSameCheckpoint(e.capture_checkpoint(), expected)
        self.assertEqual(e.snapshot()['cut_history'], final['cut_history'])
        # A cold instance rebuilds the two pieces from the saved cut history; then a same-topology restore. The first
        # instance is closed first, as a new process would find it: with the CUDA graph and deterministic atomics each
        # live topology holds GBs of graph memory, and the cold restore over the cut briefly holds two of its own.
        e.close()
        cold = self.build()
        cold.restore_checkpoint(after)
        self.assertEqual(cold.snapshot()['pieces'], final['pieces'])
        self.run_commands(cold, 60, 100)
        self.assertSameCheckpoint(cold.capture_checkpoint(), expected)
        cold.restore_checkpoint(after)
        self.run_commands(cold, 60, 100)
        self.assertSameCheckpoint(cold.capture_checkpoint(), expected)

    def test_cuda_buffers_follow_the_scene(self):
        if os.environ.get('ARS_TEST_DEVICE', 'cpu') == 'cpu':
            self.skipTest('MuJoCo-Warp buffers exist on CUDA only')
        import warp as wp
        from ars.world.physics.backends.mujoco.flex_rows import flex_row_bound
        device = wp.get_device(os.environ['ARS_TEST_DEVICE'])

        def live_mib():
            wp.synchronize_device(device)
            return (wp.get_mempool_used_mem_current(device) - start) / 2 ** 20

        wp.synchronize_device(device)
        start = wp.get_mempool_used_mem_current(device)
        e = self.build()
        self.assertLess(live_mib(), VRAM_BUDGET_MIB)
        widest = 0
        for k in range(60):
            self.run_commands(e, k, k + 1)
            solver = e.execution.solver
            bound = flex_row_bound(solver.mj_model)
            self.assertEqual(solver.mjw_model.max_efc_J_rownnz, bound)
            self.assertLess(bound, solver.mj_model.nv)
            data = solver.mjw_data
            rows = int(data.nefc.numpy()[0])
            if rows:
                widest = max(widest, int(data.efc.J_rownnz.numpy()[0, :rows].max()))
                self.assertLessEqual(widest, bound)
        self.assertEqual(len(e.snapshot()['cut_history']), 1)
        self.assertGreater(widest, 0)
        self.assertLess(live_mib(), VRAM_BUDGET_MIB)


if __name__ == '__main__':
    unittest.main()
