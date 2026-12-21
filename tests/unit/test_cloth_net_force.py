"""Cloth net-force coupling (scene field cloth_coupling "net_force"; ars.world.physics.coupling.one_way.net_force).

CPU only, no NeDO: the momentum readout and the lagged feed run on a small Newton model with stand-in rigid, particle
and collision halves. The towel grasp rig with NeDO is tests/integration/test_physics_cloth_backends.py.
"""
import types
import unittest

import numpy as np
import newton
import warp as wp

from ars.base.contracts.physics.coupling import describe_coupling
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.coupling.one_way.net_force import NetForceOneWay

DT = 1 / 480
MASS = np.array([.01, .02, 0.])  # the third particle is fixed (zero mass): it is left out of the momentum sum


def _scene(**extra):
    cloth = dict(name='towel', position=[0, 0, .01], size=[.1, .1], cells=[4, 4], areal_density=.3,
                 particle_radius=.004, tri_ke=25., tri_ka=50., tri_kd=0., edge_ke=7.5e-6, edge_kd=0.)
    box = dict(name='finger', position=[0, 0, .1], half_extents=[.01, .01, .01], density=500.)
    return {**dict(schema_version=1, bodies=[box], solver='mujoco', cloths=[cloth], one_way={}), **extra}


class SceneContract(unittest.TestCase):
    def test_default_keeps_the_fingerprint(self):
        config = SceneConfig.from_dict(_scene(vbd_backend='nedo'))
        self.assertEqual((config.cloth_coupling, config.cloth_coupling_relax), ('one_way', .05))
        self.assertNotIn('cloth_coupling', config.to_dict())
        self.assertNotIn('cloth_coupling_relax', config.to_dict())
        self.assertEqual(SceneConfig.from_dict(_scene()).sha256,
                         SceneConfig.from_dict(_scene(cloth_coupling='one_way')).sha256)

    def test_net_force(self):
        config = SceneConfig.from_dict(_scene(cloth_coupling='net_force', cloth_coupling_relax=.2))
        self.assertEqual({k: config.to_dict()[k] for k in ('cloth_coupling', 'cloth_coupling_relax')},
                         dict(cloth_coupling='net_force', cloth_coupling_relax=.2))
        self.assertNotIn('cloth_coupling_relax',
                         SceneConfig.from_dict(_scene(vbd_backend='nedo', cloth_coupling='net_force')).to_dict())

    def test_refusals(self):
        cases = [(dict(cloth_coupling='two_way'), "cloth_coupling must be"),
                 (dict(cloth_coupling='net_force', one_way=None, solver='vbd', bodies=[]), "needs one_way"),
                 (dict(vbd_backend='nedo', cloth_coupling_relax=.5), "applies to cloth_coupling 'net_force' only"),
                 (dict(vbd_backend='nedo', cloth_coupling='net_force', cloth_coupling_relax=0), "invalid sign"),
                 (dict(vbd_backend='nedo', cloth_coupling='net_force', cloth_coupling_relax=1.5), r"in \(0, 1\]")]
        for extra, message in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                SceneConfig.from_dict(_scene(**extra))
        fixed = _scene(vbd_backend='nedo', cloth_coupling='net_force')
        fixed['cloths'][0].update(sets=[dict(name='corner', indices=[0])], fixed_sets=['corner'])
        with self.assertRaisesRegex(ValueError, 'fixed particle sets'):
            SceneConfig.from_dict(fixed)

    def test_described_as_delayed_two_way(self):
        net = describe_coupling(SceneConfig.from_dict(_scene(vbd_backend='nedo', cloth_coupling='net_force')))
        self.assertEqual((net['direction'], net['feedback_model']), ('bidirectional_delayed', 'momentum_net_force'))
        self.assertAlmostEqual(net['feedback_delay_s'], 1 / (50 * 4))
        one = describe_coupling(SceneConfig.from_dict(_scene(vbd_backend='nedo')))
        self.assertEqual((one['direction'], one['feedback_model'], one['feedback_delay_s']),
                         ('rigid_to_deformable', 'none', None))


class Rig:
    """Newton model: one box body at (0, 0, 1) and a static box, three particles. The particle 'solve' sets the
    velocities given to it and writes the CONTACT_F rows given to it; the rigid 'step' records body_f."""

    def __init__(self, relax):
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform((0., 0., 1.), wp.quat_identity()), label='finger')
        self.body_shape = builder.add_shape_box(body, hx=.01, hy=.01, hz=.01)
        self.static_shape = builder.add_shape_box(-1, hx=.1, hy=.1, hz=.01)
        self.x = np.array([[0., 0., .99], [.01, 0., 1.], [.5, 0., 0.]])
        for x, m in zip(self.x, MASS):
            builder.add_particle(pos=wp.vec3(*x), vel=wp.vec3(0.), mass=float(m), radius=.003)
        self.model = model = builder.finalize(device='cpu')
        self.recorded, self.velocity, self.rows = [], np.zeros((3, 3)), []
        rig = self

        class Contacts:
            def __init__(self, capacity=8):
                self.rigid_contact_max, self.soft_contact_max = 2, capacity
                self.soft_contact_count = wp.zeros(1, dtype=wp.int32, device='cpu')
                for name, dtype in (('soft_contact_normal', wp.vec3), ('soft_contact_barycentric', wp.vec3),
                                    ('soft_contact_shape', int), ('soft_contact_indices', wp.vec3i)):
                    setattr(self, name, wp.zeros(capacity, dtype=dtype, device='cpu'))

        class Soft:
            ObservableKind = types.SimpleNamespace(CONTACT_F='contact_f')
            supported_observables = {'contact_f'}

            def observables(self, kinds, contacts):
                return types.SimpleNamespace(contact_f=wp.zeros(contacts.rigid_contact_max + contacts.soft_contact_max,
                                                                dtype=wp.spatial_vector, device='cpu'))

            def step(self, state_in, state_out, control, contacts, dt, observables=None):
                c, rows = contacts, rig.rows
                c.soft_contact_count.assign([len(rows)])
                f = np.zeros((c.rigid_contact_max + c.soft_contact_max, 6), np.float32)
                for i, (shape, particle, normal, force) in enumerate(rows):
                    f[c.rigid_contact_max + i, :3] = force
                c.soft_contact_shape.assign(np.array([r[0] for r in rows] + [0] * (c.soft_contact_max - len(rows))))
                idx = np.full((c.soft_contact_max, 3), -1, np.int32)
                idx[:len(rows), 0] = [r[1] for r in rows]
                c.soft_contact_indices.assign(idx)
                normals = np.zeros((c.soft_contact_max, 3), np.float32)
                for i, r in enumerate(rows):
                    normals[i] = r[2]
                c.soft_contact_normal.assign(normals)
                observables.contact_f.assign(f)
                state_out.particle_qd.assign(rig.velocity.astype(np.float32))

            def reset(self, state):
                pass

        class Rigid:
            def step(self, state_in, state_out, control, contacts, dt):
                rig.recorded.append(state_in.body_f.numpy().copy())

            def reset(self, state):
                pass

        collision = types.SimpleNamespace(contacts=Contacts, collide=lambda state, contacts: None)
        self.solver = NetForceOneWay(model, Rigid(), Soft(), collision, relax)
        self.state_in, self.state_out = model.state(), model.state()

    def step(self):
        self.state_in.clear_forces()
        self.solver.step(self.state_in, self.state_out, None, None, DT)


class Readout(unittest.TestCase):
    def setUp(self):
        self.rig = rig = Rig(relax=.25)
        rig.velocity = np.array([[0., 0., .002], [.001, 0., -.001], [5., 5., 5.]])
        # Two rows on the finger (normal loads 3 N and 1 N) and one on the static box (4 N).
        rig.rows = [(rig.body_shape, 0, (0., 0., 1.), (0., 0., -3.)), (rig.body_shape, 1, (1., 0., 0.), (-1., 0., 0.)),
                    (rig.static_shape, 1, (0., 0., 1.), (0., 0., -4.))]

    def expected(self):
        m = MASS[:2, None]
        total = (m * self.rig.velocity[:2] / DT).sum(0) - m.sum() * np.array([0., 0., -9.81])
        force = -.5 * total  # finger share of the normal load: 4 / 8
        point = (3 * self.rig.x[0] + 1 * self.rig.x[1]) / 4
        return np.concatenate([force, np.cross(point - (0., 0., 1.), force)])

    def test_momentum_readout_split_by_normal_load(self):
        self.rig.step()
        load = self.rig.solver.load.numpy()[0]
        np.testing.assert_allclose(load, self.expected(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(self.rig.solver.feed.array.numpy()[0], .25 * load, rtol=1e-6)

    def test_feed_is_lagged_and_under_relaxed(self):
        rig = self.rig
        rig.step()
        rig.step()
        wrench = self.expected()
        np.testing.assert_array_equal(rig.recorded[0][0], np.zeros(6))  # nothing fed in the first substep
        np.testing.assert_allclose(rig.recorded[1][0], .25 * wrench, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(rig.solver.feed.array.numpy()[0], (.25 + .75 * .25) * wrench, rtol=1e-5, atol=1e-7)
        loads = rig.solver.cloth_loads()
        self.assertEqual((loads['mode'], loads['relax'], list(loads['bodies'])), ('net_force', .25, ['finger']))
        rig.solver.reset(rig.state_in)
        self.assertFalse(rig.solver.feed.array.numpy().any() or rig.solver.load.numpy().any())

    def test_no_contact_no_force(self):
        self.rig.rows = []
        self.rig.step()
        self.assertFalse(self.rig.solver.load.numpy().any())

    def test_external_particle_force_is_not_contact(self):
        rig = self.rig
        rig.velocity = np.zeros((3, 3))
        rig.rows = rig.rows[:1]
        # At rest, gravity is carried by the finger row; an external push on the particle is not a contact force.
        rig.state_in.clear_forces()
        rig.state_in.particle_f.assign(np.array([[0., 0., .1], [0., 0., 0.], [0., 0., 0.]], np.float32))
        rig.solver.step(rig.state_in, rig.state_out, None, None, DT)
        np.testing.assert_allclose(rig.solver.load.numpy()[0, :3], [0., 0., -(.03 * 9.81 - .1)], rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
