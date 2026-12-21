"""The neutral wrench feed (world.physics.coupling.wrench_feed) and its pairing table (base.contracts.physics.coupling).

Runs on cpu, and on ARS_TEST_DEVICE too when that is a CUDA device (the reduction must repeat bit for bit there)."""
import os
from types import SimpleNamespace
import unittest

import numpy as np

from ars.base.contracts import solvers
from ars.base.contracts.physics import coupling
from ars.base.contracts.physics.effects import EFFECTS

def _devices():
    import warp as wp
    device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
    return ['cpu'] + ([device] if device.startswith('cuda') and wp.is_cuda_available() else [])


DEVICES = _devices()


def scene(**fields):
    base = dict(particles=(), particle_options=None, cloth_uipc=None, host=None, fba=None, fba_coupling=None,
                one_way=None, cloth_coupling='one_way')
    base.update(fields)
    return SimpleNamespace(**base)


class Pairings(unittest.TestCase):
    def test_rows_name_known_backends(self):
        effects = {info.name for info in EFFECTS}
        for name, p in coupling.WRENCH_PAIRINGS.items():
            with self.subTest(name):
                self.assertEqual(p.name, name)
                self.assertIn(p.timing, coupling.TIMINGS)
                self.assertIn(p.producer, set(solvers.SOLVERS) | set(solvers.ENGINES))
                self.assertIn(p.rigid, set(solvers.SOLVERS) | set(solvers.ENGINES))
                self.assertIn(p.owner, set(solvers.SOLVERS) | effects)
                self.assertTrue(p.staged and p.lag and p.reduction)

    def test_scene_pairings(self):
        two_way = SimpleNamespace(coupling='two_way')
        self.assertEqual(coupling.wrench_pairings(scene()), [])
        self.assertEqual(coupling.wrench_pairings(scene(particles=('water',), particle_options=two_way)),
                         [coupling.PARTICLES_MUJOCO])
        self.assertEqual(coupling.wrench_pairings(scene(particles=('water',),
                                                        particle_options=SimpleNamespace(coupling='one_way'))), [])
        self.assertEqual(coupling.wrench_pairings(scene(particles=('water',), particle_options=two_way,
                                                        cloth_uipc=SimpleNamespace(liquid_shell=None))),
                         [coupling.PARTICLES_MUJOCO, coupling.UIPC_MUJOCO])
        self.assertEqual(coupling.wrench_pairings(scene(particles=('water',), particle_options=two_way,
                                                        cloth_uipc=SimpleNamespace(liquid_shell='bag'))),
                         [coupling.PARTICLES_MUJOCO, coupling.UIPC_MUJOCO, coupling.PARTICLES_UIPC])
        self.assertEqual(coupling.wrench_pairings(scene(host=SimpleNamespace(feedback='off'))), [])
        self.assertEqual(coupling.wrench_pairings(scene(host=SimpleNamespace(feedback='auto'))), [coupling.SUPERDEX_MUJOCO])
        self.assertEqual(coupling.wrench_pairings(scene(fba=object(), fba_coupling=SimpleNamespace(direction='one_way'))), [])
        self.assertEqual(coupling.wrench_pairings(scene(fba=object(), fba_coupling=SimpleNamespace(direction='two_way'))),
                         [coupling.FBA_MUJOCO])
        self.assertEqual(coupling.wrench_pairings(scene(one_way=object(), cloth_coupling='net_force')),
                         [coupling.ONE_WAY_MUJOCO])


def bodies_model(device):
    """Four bodies: a free box, a box on a slide joint to the world, a box welded to the world and a box on a hinge
    below the free box."""
    import newton
    import warp as wp
    b = newton.ModelBuilder()
    pose = lambda x, z: wp.transform((x, 0., z), wp.quat_identity())
    links = [b.add_link(xform=pose(x, z), mass=m) for x, z, m in ((0., 1., 2.), (1., 1., 3.), (2., 1., 4.), (0., .5, 1.))]
    for link in links:
        b.add_shape_box(link, hx=.1, hy=.1, hz=.1)
    free, slide, fixed, child = links
    first = b.add_joint_free(free)
    b.add_joint_revolute(free, child, axis=(0., 1., 0.), parent_xform=pose(0., -.5))
    b.add_articulation([first, first + 1])
    b.add_articulation([b.add_joint_prismatic(-1, slide, axis=(0., 0., 1.), parent_xform=pose(1., 1.))])
    b.add_articulation([b.add_joint_fixed(-1, fixed, parent_xform=pose(2., 1.))])
    return b.finalize(device=device), (free, slide, fixed, child)


class Feed(unittest.TestCase):
    def rows(self, device, n, seed=0):
        import warp as wp
        rng = np.random.default_rng(seed)
        body = rng.integers(-1, 4, n).astype(np.int32)
        linear, angular = rng.normal(size=(n, 3)).astype(np.float32), rng.normal(size=(n, 3)).astype(np.float32)
        arrays = (wp.array(body, dtype=int, device=device), wp.array(linear, dtype=wp.vec3, device=device),
                  wp.array(angular, dtype=wp.vec3, device=device))
        return (body, linear, angular), arrays

    def test_next_step_sums_and_applies_one_step_late(self):
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        for device in DEVICES:
            with self.subTest(device=device):
                model, _ = bodies_model(device)
                (body, linear, angular), arrays = self.rows(device, 1000)
                feed = WrenchFeed(model, coupling.PARTICLES_MUJOCO, bodies=[0, 1, 2, 3, -1])
                state = model.state()
                feed.add(*arrays)
                feed.add(*arrays, count=300)
                self.assertFalse(state.body_f.numpy().any())  # nothing reaches the bodies before the next stage
                dt = .01
                feed.stage(state, dt)
                expected = np.zeros((4, 6))
                for rows in (slice(None), slice(0, 300)):
                    for b, l, a in zip(body[rows], linear[rows], angular[rows]):
                        if b >= 0:
                            expected[b] += np.concatenate((l, a))
                np.testing.assert_allclose(state.body_f.numpy(), expected / dt, rtol=1e-4, atol=1e-3)
                np.testing.assert_array_equal(feed.array.numpy(), state.body_f.numpy())
                self.assertFalse(feed.impulse.numpy().any())
                self.assertEqual(set(feed.state_arrays()), {'array', 'impulse'})
                self.assertEqual(set(feed.forces()), {model.body_label[b] for b in range(4) if expected[b, :3].any()})
                feed.stage(state, dt)  # an empty interval applies nothing more
                np.testing.assert_array_equal(feed.array.numpy(), 0.)
                feed.add(*arrays)
                feed.reset()
                self.assertFalse(any(a.numpy().any() for a in feed.state_arrays().values()))

    def test_next_step_reduction_repeats_bit_for_bit(self):
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        for device in DEVICES:
            with self.subTest(device=device):
                model, _ = bodies_model(device)
                _, arrays = self.rows(device, 5000, seed=3)
                results = []
                for _ in range(3):
                    feed = WrenchFeed(model, coupling.PARTICLES_MUJOCO, bodies=range(4))
                    for _ in range(4):
                        feed.add(*arrays)
                    results.append(feed.impulse.numpy().tobytes())
                self.assertEqual(len(set(results)), 1)

    def test_held_feed_adds_its_wrench_every_stage(self):
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        for device in DEVICES:
            with self.subTest(device=device):
                model, _ = bodies_model(device)
                feed = WrenchFeed(model, coupling.UIPC_MUJOCO)
                self.assertIsNone(feed.impulse)
                wrench = np.arange(24, dtype=np.float32).reshape(4, 6)
                feed.assign(wrench)
                state = model.state()
                feed.stage(state, .01)
                feed.stage(state, .01)
                np.testing.assert_array_equal(state.body_f.numpy(), 2 * wrench)
                with self.assertRaises(ValueError):
                    WrenchFeed(model, coupling.PARTICLES_MUJOCO, origin_mode=True)

    def test_effective_masses_follow_the_joint_graph(self):
        import mujoco
        import newton
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        model, (free, slide, fixed, child) = bodies_model('cpu')
        rigid = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)
        mujoco.mj_forward(rigid.mj_model, rigid.mj_data)
        masses = WrenchFeed(model, coupling.PARTICLES_MUJOCO).effective_masses(rigid)
        masses.refresh()
        jac, weighted = masses.jac.numpy(), masses.weighted.numpy()
        # Spatial mobility of the slider admits only translation along its axis.
        mobility = jac[slide].T @ weighted[slide]
        expected = np.zeros((6, 6))
        expected[2, 2] = 1. / model.body_mass.numpy()[slide]
        np.testing.assert_allclose(mobility, expected, rtol=1e-5)
        np.testing.assert_array_equal(jac[fixed], 0.)
        # The hinge admits independent spin of the child about its COM.
        spin = jac[child].T @ weighted[child]
        np.testing.assert_allclose(spin[4, 4], 1. / model.body_inertia.numpy()[child, 1, 1], rtol=1e-5)
        # A vertical impulse on the hinged child accelerates the floating assembly.
        cross = jac[free].T @ weighted[child]
        self.assertAlmostEqual(cross[2, 2], 1. / model.body_mass.numpy()[[free, child]].sum(), places=5)

    def test_mobility_matches_the_rigid_step(self):
        """J A^-1 J^T P predicts the velocity a load P (applied as P/h over one rigid step) adds to a servo-held,
        damped slide and hinge under each integrator, at two step lengths (the coupled particle solve relies on it)."""
        import newton
        import warp as wp
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        xml = '''<mujoco><worldbody><body name="carriage" pos="0 0 .1">
          <joint name="slide" type="slide" axis="0 0 1" damping="1" armature=".002"/>
          <geom type="box" size=".02 .02 .01" mass=".12"/>
          <body name="tool" pos=".03 0 0"><joint name="wrist" type="hinge" axis="0 1 0" damping=".002"/>
            <geom type="box" pos=".02 0 0" size=".02 .005 .002" mass=".02"/></body></body></worldbody>
          <actuator><position joint="slide" kp="2400" kv="30"/><position joint="wrist" kp="3" kv=".05"/></actuator></mujoco>'''
        impulse = np.array([.0, .0, 2e-3, 1e-5, -2e-5, 0.])
        for device in DEVICES:
            for integrator in ('implicitfast', 'euler'):
                for hz in (240., 960.):
                    with self.subTest(device=device, integrator=integrator, hz=hz):
                        b = newton.ModelBuilder()
                        b.add_mjcf(xml)
                        model = b.finalize(device=device)
                        rigid = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=device == 'cpu',
                                                            integrator=integrator, disable_contacts=True)
                        tool = next(i for i, n in enumerate(model.body_label) if n.endswith('tool'))
                        h = 1. / hz
                        masses = WrenchFeed(model, coupling.PARTICLES_MUJOCO, bodies=[tool]).effective_masses(rigid)
                        start = model.state()
                        start.joint_qd.assign(np.array([.05, .3], dtype=np.float32))
                        newton.eval_fk(model, model.joint_q, start.joint_qd, start)
                        control = model.control()

                        def step(load):
                            s0, s1 = model.state(), model.state()
                            for name in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
                                wp.copy(getattr(s0, name), getattr(start, name))
                            s0.clear_forces()
                            if load:
                                f = np.zeros((model.body_count, 6), dtype=np.float32)
                                f[tool] = impulse / h
                                s0.body_f.assign(f)
                            rigid.step(s0, s1, control, None, h)
                            return s1.joint_qd.numpy().astype(float)

                        free = step(False)
                        masses.refresh(start)
                        weighted = masses.weighted.numpy()[tool]
                        predicted = weighted @ impulse  # generalized velocity change, one entry per dof
                        measured = step(True) - free
                        np.testing.assert_allclose(measured, predicted, rtol=2e-3, atol=1e-6 * np.abs(predicted).max())

if __name__ == '__main__':
    unittest.main()
