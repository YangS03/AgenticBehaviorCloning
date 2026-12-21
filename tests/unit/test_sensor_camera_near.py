"""A camera bound on a sensor pack clips that pack's own housing (world.render.cameras.own_housing_near).

Regression: the ZED Mini left optical frame (vendor ROS frame) is 21.8 mm behind the housing front face, so with the
default 0.01 m near clip the wrist view drew the lens bore as a black ring around the image centre.
Regression 2: any composed-part site (``left_hand__palm`` of a Wuji hand) was taken for a sensor site, so a wrist camera
on a hand palm clipped the hand's own fingers away (h2s packaging-clamshells-hand2arm-r2)."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from ars.base.contracts.render.scene import RenderShape
from ars.base.contracts.render.camera import CameraRig
from ars.base.contracts.scene.robots import ModelAttachment, ModelRobotInstance
from ars.world.render.cameras import DEFAULT_NEAR_M, bind_camera_rig, own_housing_near, pose_matrix
from ars.world.render.contract import pinhole_view

ROOT = Path(__file__).resolve().parents[2]
ZED_MINI = ROOT / 'content/robots/sensors/stereolabs-zed-mini'
OPTICAL = [-.5, .5, -.5, .5]  # body +X forward -> optical +Z (vendor mount frame +X forward, +Y left, +Z up)


def obj_vertices(path):
    return np.array([[float(v) for v in line.split()[1:4]] for line in path.read_text().splitlines() if line.startswith('v ')])


def mesh_shape(index, body, label, pose=(0., 0., 0., 0., 0., 0., 1.)):
    return RenderShape(index, 'MESH', body, list(pose), [1., 1., 1.], [.1, .1, .1], True, True, False, False, label)


def description(shapes, meshes):
    return SimpleNamespace(visual_shapes=lambda: list(shapes), meshes=meshes)


class OwnHousingNearTest(unittest.TestCase):
    def test_zed_mini_left_camera_clears_its_lens_bore(self):
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(ZED_MINI / 'stereolabs-zed-mini/model.xml'))
        site = model.site('optical_color_left')
        body_from_optical = pose_matrix(site.pos, [*site.quat[1:], site.quat[0]])
        housing = obj_vertices(ZED_MINI / 'stereolabs-zed-mini/meshes/visual.obj')
        scene = description([mesh_shape(0, 3, 'panda/model/worldbody/jaws__base_mount/wrist__visual'),
                             mesh_shape(1, 3, 'panda/model/worldbody/jaws__base_mount/jaws__finger')],
                            {0: SimpleNamespace(vertices=housing), 1: SimpleNamespace(vertices=housing + [.5, 0., 0.])})
        near = own_housing_near(scene, 3, 'wrist__', body_from_optical)
        front = float(housing[:, 0].max() - site.pos[0])  # front face depth along the optical axis
        self.assertGreater(front, .02)  # the vendor frame really is inside the housing
        self.assertAlmostEqual(near, front + .001, places=6)  # gripper shapes on the same body are not clipped
        self.assertEqual(pinhole_view(dict(width=2, height=2, intrinsics=dict(fx=1., fy=1., cx=.5, cy=.5), near_m=near))['near_m'], near)

    def test_camera_ahead_of_its_housing_keeps_the_default_clip(self):
        box = np.array([[x, y, z] for x in (-.03, 0.) for y in (-.01, .01) for z in (-.01, .01)])
        scene = description([mesh_shape(0, 1, 'r/m/worldbody/b/cam__visual'), mesh_shape(1, 2, 'r/m/worldbody/c/cam__visual')],
                            {0: SimpleNamespace(vertices=box), 1: SimpleNamespace(vertices=box + [1., 0., 0.])})
        ahead = pose_matrix([.001, 0., 0.], OPTICAL)
        self.assertEqual(own_housing_near(scene, 1, 'cam__', ahead), DEFAULT_NEAR_M)
        inside = pose_matrix([-.02, 0., 0.], OPTICAL)
        self.assertAlmostEqual(own_housing_near(scene, 1, 'cam__', inside), .021)  # shape on another body ignored
        self.assertEqual(pinhole_view(dict(width=2, height=2, intrinsics=dict(fx=1., fy=1., cx=.5, cy=.5)))['near_m'], .01)


    def test_only_a_sensor_binding_clips_its_housing_not_a_hand_or_gripper(self):
        from unittest.mock import patch
        box = lambda x0, x1: np.array([[x, y, z] for x in (x0, x1) for y in (-.01, .01) for z in (-.01, .01)])
        sha = '0' * 64
        hand = ModelAttachment('left_hand', 'flange', '/packs/wuji-hand-left/manifest.json', sha)
        wrist = ModelAttachment('wrist', '', '/packs/zed-mini/manifest.json', sha, body='left_hand__palm',
                                position=(0., 0., 0.), quaternion=(0., 0., 0., 1.), source_root='/packs/zed-mini',
                                sensor_sha256='1' * 64)
        robot = ModelRobotInstance('packer', '/packs/ur5e/manifest.json', sha, '/packs/ur5e', attachments=(hand, wrist))
        model = SimpleNamespace(particle_count=0, world_count=1, shape_body=SimpleNamespace(numpy=lambda: np.array([3, 3])),
                                shape_transform=SimpleNamespace(numpy=lambda: np.array([[0., 0., 0., 0., 0., 0., 1.]] * 2)))
        binding = SimpleNamespace(instance='packer', world_id=0, sites={'left_hand__palm': 0, 'wrist__optical': 1})
        execution = SimpleNamespace(model=model, model_bindings=[binding], config=SimpleNamespace(model_robots=(robot,)))
        scene = description([mesh_shape(0, 3, 'packer/model/worldbody/left_hand__palm/left_hand__finger'),
                             mesh_shape(1, 3, 'packer/model/worldbody/left_hand__palm/wrist__visual')],
                            {0: SimpleNamespace(vertices=box(.03, .1)), 1: SimpleNamespace(vertices=box(-.03, .02))})
        row = lambda id, site: dict(id=id, model='pinhole', width=2, height=2, intrinsics=dict(fx=1., fy=1., cx=.5, cy=.5),
                                    mount=dict(kind='robot_site', instance='packer', site=site, position=[0., 0., 0.],
                                               quaternion=OPTICAL))
        rig = CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=[row('left_wrist', 'left_hand__palm'),
                                                                             row('zed', 'wrist__optical')]))
        with patch('ars.world.render.scene.single_surface_world', return_value=None), \
                patch('ars.world.render.scene.render_scene', return_value=scene):
            palm, zed = bind_camera_rig(execution, rig)
        self.assertEqual(palm.near_m, DEFAULT_NEAR_M)  # the hand's fingers (from 0.03 m) stay in view
        self.assertAlmostEqual(zed.near_m, .021)  # the bound sensor still clears its own housing, not the fingers


if __name__ == '__main__':
    unittest.main()
