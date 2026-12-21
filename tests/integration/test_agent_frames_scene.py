"""ars_frames on a compiled scene (a free box, a one-hinge camera robot with a site, a fixed and a wrist camera): the
worker's frame_tree read lists every frame, and the pose of A in B matches MuJoCo forward kinematics of the robot's
own model and the camera-rig resolver to 1e-6 after the arm has moved."""
import json
import math
import os
import unittest
import uuid

import numpy as np

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.render.cameras import bind_camera_rig, camera_poses_from_bodies, xform_from_matrix
from ars.world.scene.compiler import compile_scene
from test_multicamera_observation import HEAD, assets, camera_rig


def close(test, result, expected, message=None):
    """result['pose'] against a 4x4 pose: position and quaternion (sign aligned) each within 1e-6."""
    want = xform_from_matrix(expected)
    quaternion = np.array(result['pose']['quaternion'])
    if quaternion @ want[3:] < 0:
        quaternion = -quaternion
    test.assertLess(np.abs(np.array(result['pose']['position']) - want[:3]).max(), 1e-6, message)
    test.assertLess(np.abs(quaternion - want[3:]).max(), 1e-6, message)


def matrix(pose):
    x, y, z, w = pose[3:]
    m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    m[:3, 3] = pose[:3]
    return m


class Bridge:
    """The tools' worker view answered by a CommandService on the compiled execution."""
    def __init__(self, service, execution):
        self.service, self.execution = service, execution

    def run(self, name, payload):
        receipt = self.service.execute(dict(schema='ars.command.v1', request_id=uuid.uuid4().hex,
                                            generation=self.execution.generation, name=name, payload=payload))
        assert receipt['status'] == 'APPLIED', receipt
        return receipt

    async def frames(self, geoms=False):
        return self.run('frame_tree', {'geoms': geoms})['data']

    async def state(self):
        return dict(self.execution.snapshot(), static_poses=self.execution.static_positions())


class FrameTreeScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='frames-test', candidate_commit=HEAD)
        scene = assets(cls.ctx)
        value = json.loads(scene.read_text())
        value['camera_rig'] = camera_rig()
        scene.write_text(json.dumps(value))
        cls.execution = compile_scene(load_project(scene)[0], device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu'),
                                      use_cuda_graph=False, cache=cls.ctx.cache)
        cls.service = CommandService(cls.execution, cls.ctx)
        cls.bridge = Bridge(cls.service, cls.execution)

        async def ask(*_):
            return True
        cls.tools = ArsTools(cls.bridge, ask)

    @classmethod
    def tearDownClass(cls):
        cls.execution.close()

    def call(self, **arguments):
        import asyncio
        text, failed = asyncio.run(self.tools.call('ars_frames', arguments))
        self.assertFalse(failed, text)
        result = json.loads(text)
        self.assertEqual(tags.untagged(result, TOOLS['ars_frames'].fields), [])
        return result

    def test_tree_and_relative_poses(self):
        self.bridge.run('actuators', {'instance': 'robot', 'values': {'drive': .3}})
        self.bridge.run('step', {'count': 30})
        snapshot = self.execution.snapshot()
        q = float(snapshot['joint_q'][snapshot['model_robots'][0]['coordinates']['tilt']])
        self.assertGreater(abs(q), .05)
        tree = self.call()['tree']
        kinds = {line.split()[0]: (line.split() + [None])[1] for line in tree}
        self.assertEqual(kinds, {'world': None, 'robot': 'robot', 'robot/head': 'link', 'robot/camera_mount': 'tcp(default)',
                                 'target': 'body', 'fixed': 'camera', 'wrist': 'camera'}, tree)
        self.assertIn(' j=tilt:revolute', next(line for line in tree if line.split()[0] == 'robot/head'))
        # The site in the robot base frame = MuJoCo forward kinematics of the robot's own compiled model at the live q.
        import mujoco
        binding = self.execution.model_bindings[0]
        model = mujoco.MjModel.from_xml_path(binding.kinematic_xml)
        data = mujoco.MjData(model)
        data.qpos[0] = q
        mujoco.mj_kinematics(model, data)
        site = model.site('camera_mount').id
        expected = np.eye(4)
        expected[:3, :3], expected[:3, 3] = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
        result = self.call(a='robot/camera_mount', b='robot')
        self.assertEqual(result['path'], ['robot/camera_mount', 'robot/head', 'robot'])
        close(self, result, expected)
        # The wrist camera (optical frame) in world and in the box = the camera-rig resolver's pose.
        bound = bind_camera_rig(self.execution, self.execution.config.camera_rig)
        body_q = self.execution.snapshot()['body_q']
        cameras = {camera.id: m for camera, m in camera_poses_from_bodies(bound, np.array(body_q))}
        for b, frame in (('world', np.eye(4)), ('target', matrix(body_q[0]))):
            result = self.call(a='wrist', b=b)
            expected = np.linalg.inv(frame) @ cameras['wrist']
            close(self, result, expected, b)
            self.assertAlmostEqual(result['pose']['distance'], float(np.linalg.norm(expected[:3, 3])), places=6)
        # The reset pose: the hinge at its model coordinate (0), the box where the scene puts it.
        reference = self.call(a='robot/camera_mount', b='robot', state='reference')['pose']
        self.assertLess(np.abs(np.array(reference['position']) - [.9, 0., 1.3]).max(), 1e-6)
        self.assertEqual(self.call(a='target', state='reference')['pose']['position'], [.9, 0., .05])
        geoms = self.call(under='target', geoms=True)['tree']
        self.assertEqual(len(geoms), 2, geoms)
        self.assertIn('geom(box)', geoms[1])


if __name__ == '__main__':
    unittest.main()
