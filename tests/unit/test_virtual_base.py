"""Virtual base rewrite of a floating root and recorded base pose / velocity conversion."""
import math
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np

XML = '''<mujoco><worldbody><body name="root" pos="0.1 0.2 0.8" quat="0.9238795 0 0 0.3826834">
<freejoint name="float"/><inertial pos="0 0 0" mass="10" diaginertia="0.4 0.5 0.6"/><geom type="box" size=".1 .1 .1" mass="0"/>
<body name="link" pos="0.3 0 0"><joint name="hinge" axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>
</body></worldbody><actuator><position name="servo" joint="hinge" kp="10"/></actuator>
<keyframe><key name="home" qpos="0.1 0.2 0.9 1 0 0 0 0.25" ctrl="0.25"/></keyframe></mujoco>'''


def quat(yaw, pitch, roll):
    """xyzw quaternion of Rz(yaw) Ry(pitch) Rx(roll)."""
    cy, sy, cp, sp, cr, sr = (f(a/2) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    return [sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]


class VirtualBaseRewrite(unittest.TestCase):
    def prepare(self, kind, base=None):
        import mujoco
        from ars.world.robots.importers.mjcf import parse
        folder = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        (folder/'robot.xml').write_text(XML, encoding='utf-8')
        if base is None:
            base = dict(kind=kind, **({} if kind == 'fixed' else dict(servo=dict(bandwidth_hz=dict(value=4, source='test')))))
        ir = parse(folder/'robot.xml', {}, dict(home='home', base=base))
        return ir, mujoco.MjModel.from_xml_string(ir.native['xml'])

    def test_native_physics_keeps_floating_home_and_actuator(self):
        ir, model = self.prepare('physics', dict(kind='physics'))
        self.assertEqual([j['name'] for j in ir.joints], ['float', 'hinge'])
        self.assertEqual(model.nu, 1)
        self.assertAlmostEqual(model.key_qpos[0, 2], .9)

    def test_planar_force_limits_under_load(self):
        import mujoco
        limits = {name: dict(value=value, source='test fixture') for name, value in [('force_N', 11), ('torque_Nm', 2)]}
        ir, model = self.prepare('dynamic_planar', dict(kind='dynamic_planar', actuator_limits=limits))
        ids = [model.actuator(name).id for name in ir.semantics['channels']['base']['actuators']]
        data = mujoco.MjData(model)
        data.ctrl[ids] = [100, 0, 0]
        mujoco.mj_step(model, data, nstep=50)
        np.testing.assert_allclose(data.actuator_force[ids], [11, 0, 0])
        self.assertGreater(data.qpos[0], 0)
        self.assertLess(data.qpos[0], .01)

    def test_rewrite_names_gains_keyframe_and_root_pose(self):
        import mujoco
        original = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(original)
        mujoco.mj_forward(original, data)
        root = (data.xpos[1].copy(), data.xquat[1].copy())
        omega = 2*math.pi*4
        for kind, names in (('fixed', []), ('planar3', ['x', 'y', 'yaw']), ('floating6', ['x', 'y', 'z', 'yaw', 'pitch', 'roll'])):
            with self.subTest(kind=kind):
                ir, model = self.prepare(kind)
                names = ['ars_base_' + n for n in names]
                self.assertEqual([j['name'] for j in ir.joints], [*names, 'hinge'])
                self.assertEqual([a['name'] for a in ir.actuators], ['servo', *names])
                self.assertEqual(ir.semantics.get('channels', {}).get('base', {}).get('actuators', []), names)
                self.assertEqual(ir.semantics.get('joint_groups', {}).get('base', []), names)
                # Key: virtual joints and their targets at 0, the authored hinge value kept, the free key pose dropped.
                key = ir.keyframes[0]
                self.assertEqual(key['qpos'], [0.]*len(names) + [.25])
                self.assertEqual(key['ctrl'], [.25] + [0.]*len(names))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'root')
                np.testing.assert_allclose(data.xpos[body], root[0], atol=1e-12)
                np.testing.assert_allclose(data.xquat[body], root[1], atol=1e-7)
                carried = 11 + 1e-3*len(names)
                for a in ir.actuators[1:]:
                    gain, bias = a['gainprm'][0], a['biasprm'][:3]
                    if a['name'] in ('ars_base_x', 'ars_base_y', 'ars_base_z'):
                        expected = carried - 1e-3*names.index(a['name'])  # bodies above this joint do not move with it
                        self.assertAlmostEqual(gain, expected*omega**2, places=6)
                        self.assertAlmostEqual(bias[2], -2*expected*omega, places=6)
                        self.assertAlmostEqual(bias[0], expected*9.81 if a['name'] == 'ars_base_z' else 0., places=6)
                    self.assertAlmostEqual(gain + bias[1], 0., places=9)
                if kind == 'planar3':
                    # Yaw turns the root about its own origin; the root position stays.
                    data.qpos[2] = .3
                    mujoco.mj_forward(model, data)
                    np.testing.assert_allclose(data.xpos[body], root[0], atol=1e-12)
                    yaw = 2*math.atan2(data.xquat[body][3], data.xquat[body][0])
                    self.assertAlmostEqual(yaw, math.pi/4 + .3, places=6)

    def test_base_requires_servo_and_one_root(self):
        from ars.world.robots.validation import validate_base
        with self.assertRaisesRegex(ValueError, 'base servo'):validate_base(dict(kind='floating6'))
        with self.assertRaisesRegex(ValueError, 'no servo'):
            validate_base(dict(kind='fixed', servo=dict(bandwidth_hz=dict(value=1, source='x'))))
        with self.assertRaisesRegex(ValueError, 'positive'):
            validate_base(dict(kind='planar3', servo=dict(bandwidth_hz=dict(value=0, source='x'))))


class BaseStreams(unittest.TestCase):
    def test_relative_pose_heading_frame_and_unwrap(self):
        from ars.base.contracts.recording.replay_mapping import relative_poses
        yaw0, pitch0 = 3., .1
        rows = []
        for k in range(9):
            # Forward 0.1 m per sample along the first heading, up 1 cm, turning 0.5 rad per sample (4 rad in all).
            rows.append([1 + .1*k*math.cos(yaw0), 2 + .1*k*math.sin(yaw0), .8 + .01*k, *quat(yaw0 + .5*k, pitch0, 0.)])
        poses = np.array(relative_poses(rows))
        np.testing.assert_allclose(poses[0], 0, atol=1e-12)
        np.testing.assert_allclose(poses[:, 0], .1*np.arange(9), atol=1e-12)
        np.testing.assert_allclose(poses[:, 1:3], np.c_[np.zeros(9), .01*np.arange(9)], atol=1e-12)
        # A constant tilt cancels; the turn is unwrapped past pi.
        self.assertGreater(poses[-1, 3], math.pi)
        np.testing.assert_allclose(poses[:, 3], .5*np.arange(9), atol=1e-6)

    def test_unicycle_and_targets(self):
        from ars.base.contracts.recording.replay_mapping import integrate_planar, targets
        times, rows = [0., .1, .3], [[1., .5], [1., .5], [1., 0.]]
        poses = integrate_planar(rows, times)
        np.testing.assert_allclose(poses, [[0, 0, 0], [.1, 0, .05], [.1 + .2*math.cos(.05), .2*math.sin(.05), .15]], atol=1e-12)
        stream = dict(kind='base_velocity', role='action', names=['v', 'w'], values=rows)
        floating = targets(stream, dict(actuators=['a']*6, transform='relative_pose'), times)
        np.testing.assert_allclose(floating[2], [poses[2][0], poses[2][1], 0, poses[2][2], 0, 0], atol=1e-12)
        pose = dict(kind='base_pose', role='action', names=list('xyz') + ['qx', 'qy', 'qz', 'qw'], rotation='quat_xyzw',
                    values=[[0, 0, 0, *quat(0, 0, 0)], [1, 0, 0, *quat(.2, 0, 0)]])
        np.testing.assert_allclose(targets(pose, dict(actuators=['a']*3, transform='relative_pose'), [0, 1])[1], [1, 0, .2], atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'without map'):
            targets(pose, dict(actuators=['a']*4, transform='relative_pose'), [0, 1])


if __name__ == '__main__':
    unittest.main()
