"""Plan key poses against a recorded trial (world.robots.ik.key_poses) on a two-link model placed in the world."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.robots.ik.key_poses import RecordedRobot, key_pose_rows, matrices
from ars.world.robots.ik.problem import IkProblem
from ars.world.robots.ik.track import IDENTITY

XML = '''<mujoco><compiler angle="radian"/><worldbody>
  <body name="link1"><joint name="a" axis="0 0 1" range="-3 3"/>
    <geom type="capsule" fromto="0 0 0 1 0 0" size=".02" contype="0" conaffinity="0"/>
    <body name="link2" pos="1 0 0"><joint name="b" axis="0 0 1" range="-3 3"/>
      <geom type="capsule" fromto="0 0 0 1 0 0" size=".02" contype="0" conaffinity="0"/>
      <site name="tip" pos="1 0 0"/></body></body></worldbody>
  <actuator><position name="a" joint="a" kp="10"/><position name="b" joint="b" kp="10"/></actuator>
  <keyframe><key name="home" qpos=".3 .7"/></keyframe></mujoco>'''


def pose(matrix):
    return [*matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_quat()]


class KeyPoses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls.addClassCleanup(folder.cleanup)
        xml = Path(folder.name) / 'two-link.xml'
        xml.write_text(XML)
        binding = SimpleNamespace(kinematic_xml=str(xml), ranges={'a': [-3, 3], 'b': [-3, 3]},
                                  semantics={'home': 'home'}, coordinates={}, mount_pose=IDENTITY)
        cls.problem = IkProblem.from_binding(binding, dict(site='tip', joints=['a', 'b'], actuators=['a', 'b']))
        cls.model = mujoco.MjModel.from_xml_path(str(xml))

    def recording(self, joints):
        """Samples of the arm mounted at `mount` (world) and a box moving along y; joint_q holds the box's own
        coordinate first, so the robot's joints are found by model_robots, not by position."""
        mount = matrices([[.5, -.2, .8, *Rotation.from_rotvec([0, 0, .4]).as_quat()]])[0]
        data = mujoco.MjData(self.model)
        samples, tips = [], []
        for i, q in enumerate(joints):
            data.qpos[:] = q
            mujoco.mj_kinematics(self.model, data)
            def world(body=None, site=None):
                local = np.eye(4)
                xmat, xpos = (data.xmat[body], data.xpos[body]) if body is not None else (data.site_xmat[site], data.site_xpos[site])
                local[:3, :3], local[:3, 3] = xmat.reshape(3, 3), xpos
                return mount @ local
            box = matrices([[1., .1 * i, .8, *Rotation.from_rotvec([0, 0, .2 * i]).as_quat()]])[0]
            tips.append(world(site=0))
            samples.append(dict(step=2 * i, body_names=['arm/worldbody/link1', 'arm/worldbody/link2', 'box/box'],
                                body_q=[pose(world(body=1)), pose(world(body=2)), pose(box)], joint_q=[.05 * i, *q],
                                model_robots=[dict(instance='arm', coordinates={'a': 1, 'b': 2})]))
        return samples, tips

    def test_recorded_pose_is_found_and_reached(self):
        joints = [[.3, .7], [.1, .9], [-.4, 1.2], [.6, -.5]]
        samples, tips = self.recording(joints)
        robot = RecordedRobot(self.problem, 'local_lm', samples, 'arm')
        np.testing.assert_allclose(robot.world_tcp[:, :3, 3], np.array(tips)[:, :3, 3], atol=1e-9)
        box = matrices(samples[2]['body_q'][2])[0]
        tcp_obj = pose(np.linalg.inv(box) @ tips[2])
        steps = [dict(id='reach', key_poses=[dict(tcp_obj=tcp_obj, frame='box/box', from_trial='t', gripper=0.)])]
        [row] = key_pose_rows(samples, steps, {'arm': {'default': robot}}, 'arm')
        self.assertEqual((row['step_id'], row['pose_index'], row['robot'], row['tcp']), ('reach', 0, 'arm', 'default'))
        self.assertEqual(row['match']['step'], 4)
        self.assertLess(row['match']['position_error_m'], 1e-9)
        self.assertLess(row['match']['rotation_error_deg'], 1e-6)
        self.assertTrue(row['ik']['within_tolerance'] and row['ik']['collision_free'], row['ik'])

    def test_pose_off_the_recording(self):
        samples, tips = self.recording([[.3, .7], [.1, .9]])
        robot = RecordedRobot(self.problem, 'local_lm', samples, 'arm')
        box = matrices(samples[1]['body_q'][2])[0]
        shifted = tips[1].copy()
        shifted[:3, 3] += [0, 0, .05]  # out of the arm's plane: no recorded state and no joint solution reach it
        steps = [dict(id='reach', key_poses=[dict(tcp_obj=pose(np.linalg.inv(box) @ shifted), frame='box/box', from_trial='t')])]
        [row] = key_pose_rows(samples, steps, {'arm': {'default': robot}}, 'arm')
        self.assertAlmostEqual(row['match']['position_error_m'], .05, places=6)
        self.assertFalse(row['ik']['within_tolerance'])


if __name__ == '__main__':
    unittest.main()
