"""Cushions on FBA (base.contracts.scene.cushions, fba.integration.plasticity): a box sinks into a cotton cushion and
leaves a permanent dent where an elastic fill springs back, the compaction state checkpoints exactly (warm and cold),
and the smooth cover renders with rest texture coordinates. ARS_FBA_TEST_DEVICE picks the device (default cpu)."""
import os
import unittest
from pathlib import Path

import numpy as np

from ars.base.contracts.scene import cushions
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
SIZE, BOX = (.3, .3, .12), .05  # a small seat cushion (9 x 9 x 3 cells) and a 1 kg box of half extent 5 cm


def scene(**soft):
    row = dict(kind='cushion', name='cushion', position=[0., 0., .002], size=list(SIZE), **soft)
    return dict(schema_version=1, solver='mujoco', control_hz=60, substeps=4, solver_iterations=60, gravity=-9.81,
                implicit_ground=True, ground_height=0., ground_friction=.8,
                bodies=[dict(name='box', position=[0., 0., SIZE[2] + BOX + .01], half_extents=[BOX] * 3,
                             density=1. / (2 * BOX) ** 3, friction=.7)],
                softs=[cushions.expand(row)], soft_contact=dict(friction=cushions.SOFT_FRICTION),
                fba=dict(cushions.fba_options([row], None), memory_budget_bytes=1 << 30),
                fba_coupling=dict(direction='two_way', soft_iterations=cushions.SOFT_ITERATIONS))


class CushionTests(unittest.TestCase):
    device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')

    def build(self, data, checkpoints=False):
        ctx = RunContext.create(task_id='soft-cushions', candidate_commit='a' * 40, repository=ROOT)
        e = compile_scene(SceneConfig.from_dict(data), device=self.device, use_cuda_graph=False, cache=ctx.cache,
                          checkpoints=checkpoints)
        self.addCleanup(e.close)
        return e

    @staticmethod
    def place(e, position, vz):
        joint_q, joint_qd = e.state_0.joint_q.numpy(), e.state_0.joint_qd.numpy()
        joint_q[:3], joint_q[3:7], joint_qd[:] = position, (0., 0., 0., 1.), 0.
        joint_qd[2] = vz
        e.state_0.joint_q.assign(joint_q)
        e.state_0.joint_qd.assign(joint_qd)

    def press_and_lift(self, **soft):
        """(sink, dent after lifting, compaction readout): top-centre depth [m] under the box after 1 s, and 1 s after
        the box is taken away."""
        e = self.build(scene(**soft))
        q0 = e.state_0.particle_q.numpy()
        top = q0[:, 2].max()
        centre = (q0[:, 2] > top - .02) & (np.abs(q0[:, :2]) < .04).all(axis=1)
        e.step(60)
        sink = top - e.state_0.particle_q.numpy()[centre, 2].mean()
        # Lift the box straight up at 0.6 m/s (a jump would leave the cushion's contact rows on a far-away box), then
        # park it beside the cushion.
        z = float(e.state_0.joint_q.numpy()[2])
        for k in range(30):
            self.place(e, (0., 0., z + .01 * (k + 1)), .6)
            e.step(1)
        self.place(e, (2., 0., BOX), 0.)
        e.step(60)
        dent = top - e.state_0.particle_q.numpy()[centre, 2].mean()
        return sink, dent, e.diagnostics()['fba'].get('plasticity')

    def test_cotton_keeps_a_dent_where_an_elastic_fill_recovers(self):
        sink, dent, readout = self.press_and_lift()
        elastic_sink, elastic_dent, none = self.press_and_lift(plasticity=False)
        self.assertIsNone(none)
        self.assertGreater(readout['max_compaction'], .1)
        self.assertLessEqual(readout['max_compaction'], .4 + 1e-6)
        self.assertTrue(.02 < elastic_sink < sink < SIZE[2] * .9, (sink, elastic_sink))
        self.assertGreater(dent, 2 * elastic_dent + .005, (dent, elastic_dent))

    def test_cotton_needs_a_second_press_and_release_to_regain_loft(self):
        data = scene()
        data['bodies'][0]['position'][0] = 1.
        e = self.build(data)

        def loft():
            return np.ptp(e.state_0.particle_q.numpy()[:, 2])

        def press(depth, hold):
            for start, end in ((.15, depth), (depth, .15)):
                for i in range(15):
                    z = start + (end - start) * (i + 1) / 15
                    self.place(e, (0., 0., z + BOX), (end - start) * 4)
                    e.step(1)
                if end == depth and hold:
                    e.step(hold)
            self.place(e, (1., 0., BOX), 0.)
            e.step(30)

        e.step(30)
        rest = loft()
        press(.035, 20)
        dented = loft()
        self.assertLess(dented, .85 * rest)
        e.step(60)
        self.assertAlmostEqual(loft(), dented, delta=.002)
        press(.055, 0)
        self.assertGreater(loft(), .95 * rest)
        e.reset()
        e.step(30)
        press(.035, 20)
        self.assertAlmostEqual(loft(), dented, delta=.002)

    def test_compaction_checkpoint_is_exact_warm_and_cold(self):
        data = scene()
        e = self.build(data, checkpoints=True)
        e.step(20)
        point = e.capture_checkpoint()
        e.step(20)
        expected = e.state_0.particle_q.numpy().copy()
        compaction = e.control.tet_activations.numpy().copy()
        self.assertGreater(compaction.max(), 0.)
        e.restore_checkpoint(point)
        self.assertEqual(e.capture_checkpoint(), point)
        e.step(20)
        np.testing.assert_array_equal(e.state_0.particle_q.numpy(), expected)
        np.testing.assert_array_equal(e.control.tet_activations.numpy(), compaction)
        cold = self.build(data, checkpoints=True)
        cold.restore_checkpoint(point)
        cold.step(20)
        np.testing.assert_array_equal(cold.state_0.particle_q.numpy(), expected)

    def test_centred_pillow_stack(self):
        height = cushions.DEFAULT_SIZES['pillow'][2]
        for fill in ('cotton', 'memory_foam', 'latex'):
            with self.subTest(fill=fill):
                rows = [dict(kind='pillow', name=name, position=[0., 0., z], fill=fill)
                        for name, z in [('lower', .002), ('upper', .002 + height + .01)]]
                data = scene()
                data['bodies'][0]['position'][0] = 3.
                data['softs'] = [cushions.expand(row) for row in rows]
                data['fba'] = dict(cushions.fba_options(rows, None), memory_budget_bytes=2 << 30)
                e = self.build(data)
                spans = {name: slice(start, end) for name, start, end in e.particle_spans}
                initial = e.state_0.particle_q.numpy()[spans['lower']].copy()
                half = np.ptp(initial[:, :2], axis=0) / 2
                for step in range(3 * data['control_hz']):
                    e.step(1)
                    q = e.state_0.particle_q.numpy()
                    lower, upper = q[spans['lower']], q[spans['upper']]
                    centred = (np.abs(upper[:, :2] - lower[:, :2].mean(axis=0)) <= half).all(axis=1)
                    above = upper[:, 2] > (lower[:, 2].min() + lower[:, 2].max()) / 2
                    self.assertGreaterEqual((centred & above).mean(), .95, step)

                if fill == 'cotton':
                    # Mean height through each material column tracks bending independently of thickness.
                    centre = (np.abs(initial[:, :2]) < .01).all(axis=1)
                    ends = np.abs(initial[:, 1]) > half[1] - .001
                    crown = lambda p: p[centre, 2].mean() - p[ends, 2].mean()
                    self.assertLess(np.ptp(lower[centre, 2]), .9 * height)
                    self.assertGreater(crown(upper) - crown(initial), .006)

    def test_cover_draws_a_smooth_textured_surface(self):
        import warp as wp
        from ars.world.physics.core.render_export import export_render_scene
        from ars.world.render.deformables import Surfaces
        e = self.build(scene())
        description = export_render_scene(e)
        (name, uv, subdivisions, smoothing), = description.particle_covers
        self.assertEqual((name, subdivisions, smoothing), ('cushion', 1, .45))
        surfaces = Surfaces(description, e.model.device, lambda name, color: dict(projection='planar', size=[.1, .1], offset=[0., 0.]))
        _, count, triangles, texture, _ = surfaces.rows[0]
        plain = len(description.particle_surfaces[0][3])
        self.assertEqual(len(triangles), 4 * plain)
        self.assertGreater(np.ptp(texture, axis=0).min(), 2.)  # 0.3 m at 0.1 m per tile: about three tiles
        vertices = wp.zeros(surfaces.vertex_count, dtype=wp.vec3, device=e.model.device)
        surfaces.write(e.model, e.state_0, vertices)
        drawn, q = vertices.numpy(), e.state_0.particle_q.numpy()
        self.assertTrue(np.isfinite(drawn).all())
        self.assertTrue((drawn.min(0) >= q.min(0) - 1e-6).all() and (drawn.max(0) <= q.max(0) + 1e-6).all())


if __name__ == '__main__':
    unittest.main()
