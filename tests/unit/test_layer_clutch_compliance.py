"""Optional layer clutch compliance: backlash band, corner-cutting window and soft detent (stages.layer_clutch)."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.behavior import ObjectBehavior
from ars.base.contracts.scene.layer_clutch import SLOTS, LayerClutch
from ars.world.physics.effects.common.scene_rules.floating_clutch import FloatingClutch
from ars.world.physics.effects.common.scene_rules.layer_clutch import NORMAL, PITCH, Clutch

CENTER = np.array([0., 0., .09])
GAP, MASS, INERTIA, DT = .019, .003, 1.7e-7, 1e-3
U, R = 0, 1  # URFDLB


class Rows:
    def __init__(self, values):
        self.values = np.array(values)

    def numpy(self):
        return self.values.copy()

    def assign(self, values):
        self.values = np.array(values, dtype=self.values.dtype)


def model():
    poses = np.column_stack((CENTER+GAP*np.asarray(SLOTS, float), np.tile([0, 0, 0, 1.], (26, 1))))
    return type('Model', (), dict(
        body_label=[f'piece{i}' for i in range(26)], body_q=Rows(poses), body_mass=Rows(np.full(26, MASS)),
        body_inertia=Rows(np.tile(np.eye(3)*INERTIA, (26, 1, 1))), gravity=Rows([0., 0., 0.]),
        joint_child=Rows(np.arange(26)), joint_q_start=Rows(np.arange(26)*7), joint_qd_start=Rows(np.arange(26)*6)))()


def spec(**fields):
    return LayerClutch(**dict(dict(id='cube', cubies=tuple(f'piece{i}' for i in range(26)), capture_angle=.12,
                                   detent_torque=.0455, friction_torque=.0045, damping=.0005), **fields))


class Cube:
    def __init__(self, **compliance):
        m = model()
        self.clutch = Clutch(m, spec(**compliance))
        self.state = type('State', (), dict(body_q=Rows(m.body_q.values), body_qd=Rows(np.zeros((26, 6))),
                                            joint_q=Rows(np.zeros(26*7)), joint_qd=Rows(np.zeros(26*6))))()

    def turning(self, face, angle, speed=0.):
        self.clutch.motion[:] = (face, angle, speed)
        self.exchange()  # writes the turning layer's pose and twist

    def push(self, face, spin, exclude=None):
        """Adds rigid spin about the face normal to the cubies of its (lattice) layer, as a contact impulse would."""
        layer = self.clutch.slots() @ NORMAL[face] == 1
        if exclude is not None:layer &= ~(self.clutch.slots() @ NORMAL[exclude] == 1)
        twist = self.state.body_qd.numpy()
        arms = self.state.body_q.numpy()[:, :3]-CENTER
        twist[layer, :3] += np.cross(spin*NORMAL[face], arms[layer])
        twist[layer, 3:] += spin*NORMAL[face]
        self.state.body_qd.assign(twist)

    def exchange(self):
        self.clutch.exchange(self.state, DT, None)

    def tilt(self, face, exclude):
        """Largest rotation of the cubies in `face`'s layer outside `exclude`'s layer (rad)."""
        layer = (self.clutch.slots() @ NORMAL[face] == 1) & ~(self.clutch.slots() @ NORMAL[exclude] == 1)
        return Rotation.from_quat(self.state.body_q.numpy()[layer, 3:]).magnitude().max()


class Contract(unittest.TestCase):
    def test_defaults_are_rigid_and_not_serialised(self):
        rigid = spec()
        self.assertEqual((rigid.play, rigid.switch_window, rigid.detent_stiffness, rigid.detent_damping), (None,)*4)
        self.assertEqual(set(ObjectBehavior(layer_clutches=(rigid,)).to_dict()['layer_clutches'][0]),
                         {'id', 'cubies', 'capture_angle', 'detent_torque', 'friction_torque', 'damping'})
        soft = spec(play=.026, switch_window=.15, detent_stiffness=.5, detent_damping=.006)
        self.assertEqual(ObjectBehavior.from_dict(ObjectBehavior(layer_clutches=(soft,)).to_dict()).layer_clutches, (soft,))

    def test_ranges(self):
        for bad, message in ((dict(play=0.), 'invalid sign'), (dict(play=.2), 'backlash band'),
                             (dict(switch_window=.8), 'half a detent'), (dict(detent_damping=.01), 'requires detent_stiffness'),
                             (dict(detent_stiffness=-1.), 'invalid sign')):
            with self.assertRaisesRegex(ValueError, message):
                spec(**bad)


class Compliance(unittest.TestCase):
    def test_rigid_lock_blocks_orthogonal_layers(self):
        cube = Cube()
        cube.turning(U, -.4, -3.)
        for _ in range(10):
            cube.push(R, 5., exclude=U)
            cube.exchange()
        self.assertEqual(cube.tilt(R, U), 0)
        self.assertEqual(cube.clutch.motion[0], U)

    def test_play_band(self):
        play = .02
        cube = Cube(play=play)
        cube.turning(U, -PITCH/2)  # half way: the detent cam is balanced and friction holds the layer
        angles = []
        for _ in range(20):
            cube.push(R, 5., exclude=U)
            cube.exchange()
            angles.append(cube.clutch.slack[1])
        self.assertEqual(cube.clutch.slack[0], R)
        self.assertTrue(all(b >= a for a, b in zip(angles, angles[1:])))
        self.assertEqual(angles[-1], play)  # inelastic stop at the band edge
        self.assertEqual(cube.clutch.slack[2], 0)
        self.assertAlmostEqual(cube.tilt(R, U), play, places=6)
        self.assertEqual(cube.clutch.motion[0], U)  # the turning layer keeps turning
        for _ in range(40):  # pushed back through zero: the band is free again
            cube.push(R, -5., exclude=U)
            cube.exchange()
            if cube.clutch.slack[0] < 0:break
        self.assertEqual(cube.clutch.slack[0], -1)
        cube.push(R, 5., exclude=U)
        cube.exchange()
        cube.clutch.motion[1] = -PITCH+.01  # the turn completes: every layer seats
        cube.clutch.motion[2] = -3.
        cube.exchange()
        self.assertEqual((cube.clutch.motion[0], cube.clutch.slack[0]), (-1, -1))
        self.assertEqual(cube.tilt(R, U), 0)

    def test_switch_window(self):
        for window, switched in ((None, False), (.15, True)):
            cube = Cube(capture_angle=.05, switch_window=window)
            cube.turning(U, -PITCH+.1)
            self.assertEqual(cube.clutch.motion[0], U)  # 0.1 rad from the detent: outside the capture window
            cube.push(R, 8.)
            cube.exchange()
            moved = sum(cube.clutch.states()[f'cube.cubie_{i}'] != i for i in range(26))
            if switched:
                # Corner cutting: U seats a quarter turn and R starts turning in the same exchange.
                self.assertEqual(cube.clutch.motion[0], R)
                self.assertGreater(cube.clutch.motion[1], 0)
                self.assertEqual(moved, 8)
            else:
                self.assertEqual(cube.clutch.motion[0], U)
                self.assertEqual(moved, 0)

    def test_soft_detent(self):
        rigid = Cube()
        rigid.turning(U, -PITCH+.1)
        self.assertEqual(rigid.clutch.motion[0], -1)  # instant capture
        cube = Cube(detent_stiffness=.5, detent_damping=.006)
        cube.turning(U, -PITCH+.1)
        errors = []
        for _ in range(400):
            if cube.clutch.motion[0] < 0:break
            errors.append(abs(cube.clutch.motion[1]+PITCH))
            cube.exchange()  # free layer: the clutch reads back its own twist
        self.assertEqual(cube.clutch.motion[0], -1)
        self.assertGreater(len(errors), 5)  # pulled in over several substeps, not snapped
        self.assertTrue(all(b <= a for a, b in zip(errors, errors[1:])))
        self.assertLess(errors[-1], .01)
        self.assertEqual(sum(cube.clutch.states()[f'cube.cubie_{i}'] != i for i in range(26)), 8)


class FreeCore(unittest.TestCase):
    def test_grip_does_not_hide_the_turned_face(self):
        """A grip loads R across its axis more than the fingers load U about theirs: U starts, R stays locked."""
        m = model()
        m.body_label.append('core')
        for name, row in (('body_q', [*CENTER, 0, 0, 0, 1.]), ('body_mass', MASS), ('body_inertia', np.eye(3)*INERTIA)):
            getattr(m, name).values = np.concatenate((getattr(m, name).values, [row]))
        for name, width in (('joint_child', 1), ('joint_q_start', 7), ('joint_qd_start', 6)):
            getattr(m, name).values = np.arange(27)*width
        clutch = FloatingClutch(m, spec(core='core', capture_angle=.10, unlock_cone=.50))
        slots = clutch.slots()
        turn, grip = .02*DT, np.array([.03, .08, 0.])*DT  # N m s
        for gripped, expected in ((False, U), (True, U)):
            clutch.reset()
            twist = np.zeros((27, 6))
            top = np.flatnonzero(slots @ NORMAL[U] == 1)
            twist[top, 5] = turn/(9*INERTIA)
            if gripped:
                centre = np.flatnonzero((slots == NORMAL[R]).all(axis=1))
                twist[centre, 3:] += grip/INERTIA
            before, state = (type('State', (), dict(body_q=Rows(m.body_q.values), body_qd=Rows(v), joint_q=Rows(np.zeros(27*7)),
                                                    joint_qd=Rows(np.zeros(27*6))))() for v in (np.zeros((27, 6)), twist))
            clutch.exchange(state, DT, before)
            self.assertEqual(int(clutch.motion[0]), expected, f'gripped={gripped}')


if __name__ == '__main__':
    unittest.main()
