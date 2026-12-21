"""RL camera observations on a CUDA fleet: the batched camera agrees with the single-world capture path (pose and
image of a moving site camera), task.randomization.render draws per world and is seeded, and RLEnv returns
camera.<id>.<kind> fields beside its flat observations."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multicamera_observation import HEAD, assets, camera_rig  # noqa: E402  (camera robot: site camera_mount)
import test_learning_train as learning  # noqa: E402  (Panda + cube fleet, its reset-set builder)

DEVICE = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cuda:0')
OPTICAL_FROM_BACK = np.diag([1., -1., -1., 1.])   # Newton camera axes (right, up, back) -> OpenCV (right, down, forward)


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def pose_matrix(pose):
    from ars.world.render.cameras import pose_matrix as matrix
    return matrix(pose[:3], pose[3:])


@unittest.skipUnless(cuda(), 'CUDA unavailable')
class BatchedCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        cls.ctx = RunContext.create(task_id='rl-camera-observations', candidate_commit=HEAD)
        config = load_project(assets(cls.ctx))[0]
        # world 1 tilts the camera head as the single-world reference does; worlds 0 and 2 stay at home
        cls.fleet = compile_scene(config, device=DEVICE, num_worlds=3, use_cuda_graph=False, cache=cls.ctx.cache)
        cls.fleet.robots.set_actuator_controls('robot', {'drive': .25}, world_id=1)
        cls.fleet.step(20)
        cls.single = compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=cls.ctx.cache)
        cls.single.robots.set_actuator_controls('robot', {'drive': .25})
        cls.single.step(20)

    @classmethod
    def tearDownClass(cls):
        cls.fleet.close()
        cls.single.close()

    def test_views_match_the_single_world_capture(self):
        from ars.base.contracts.render.camera import CameraRig
        from ars.world.render.cameras import bind_camera_rig, bind_world_cameras, resolve_camera_poses
        from ars.world.render.newton_warp.batched import BatchedCamera
        from ars.world.render.observation import capture_many
        from ars.world.render.registry import RENDERERS
        from ars.world.render.scene import render_scene
        rig = CameraRig.from_dict(camera_rig(), self.single.config.model_robots)
        reference = {c.id: m for c, m in resolve_camera_poses(bind_camera_rig(self.single, rig), self.single.state_0)}
        backend = RENDERERS['newton_warp'].create(self.single, self.ctx.temporary / 'single')
        images, _ = capture_many(self.single, None, rig.to_dict(), 0, backend=backend,
                                 views=[dict(width=c.width, height=c.height, intrinsics=dict(zip(('fx', 'fy', 'cx', 'cy'), c.calibration())),
                                             options={}) for c in rig.cameras])
        description = render_scene(self.fleet)
        for camera in rig.cameras:
            with self.subTest(camera=camera.id):
                bodies, body_from_optical = bind_world_cameras(self.fleet, camera)
                batched = BatchedCamera(self.fleet, description, bodies, body_from_optical, camera.width,
                                        camera.height, camera.calibration(), depth=True, segment=True)
                batched.render(self.fleet.state_0)
                views = [pose_matrix(v) @ OPTICAL_FROM_BACK for v in batched.views.cpu().numpy()]
                np.testing.assert_allclose(views[1], reference[camera.id], atol=1e-4, rtol=0)
                rgb = batched.rgb.cpu().numpy()
                difference = np.abs(rgb[1].astype(int) - images[camera.id]['rgb'].astype(int)).max(-1)
                self.assertLess(difference.mean(), 1.)
                self.assertLess((difference > 8).mean(), .01)
                np.testing.assert_array_equal(rgb[0], rgb[2])   # the two home worlds see the same image
                if camera.mount.kind != 'world':   # the tilted head's camera moved and sees another one
                    self.assertGreater(np.abs(views[1] - views[0]).max(), .01)
                    self.assertFalse(np.array_equal(rgb[0], rgb[1]))
                batched.close()

    def observations(self, seed, render):
        from ars.app.learning.cameras import CameraObservations
        rows = [dict(c, size=[c['width'] // 2 * 2, c['height'] // 2 * 2]) for c in camera_rig()['cameras']]
        return CameraObservations(self.fleet, rows, ['camera.fixed.rgb', 'camera.fixed.seg', 'camera.wrist.depth'],
                                  render, seed=seed, device=DEVICE)

    def test_render_randomization_is_per_world_and_seeded(self):
        import torch
        from ars.base.contracts.learning.render_randomization import validate
        corners = [[x, y, .05] for x in (-.08, .08) for y in (-.08, .08)]
        render = validate({
            'cameras': {'wrist': {'position_m': .01, 'rotation_deg': 2., 'focal_scale': .03},
                        'fixed': {'look_at': {'target': {'body': 'target'}, 'away_from': 'robot*head',
                                              'distance_m': [.6, 1.2], 'elevation_deg': [30, 70], 'azimuth_deg': [-60, 60],
                                              'fov_deg': [58, 90],
                                              'keep_in_view': {'points_m': corners, 'margin_px': 2}}}},
            'colors': [{'shapes': ['target*'], 'palette': [[.8, .1, .1], [.9, .9, .9], [.05, .05, .05]],
                        'hsv_jitter': [.02, .08, .08]}],
            'lighting': {'groups': 3, 'redraw_steps': 1},
            'image': {'noise_std': [0., .02], 'defocus_sigma_px': [0., 1.], 'jpeg': {'probability': .5}},
            'latency': {'image_age_steps': [0, 1]}})
        everything = torch.ones(3, dtype=torch.bool, device=DEVICE)

        def capture(seed):
            observations = self.observations(seed, render)
            observations.reset_where(everything, self.fleet.observe_tensors()['body_q'])
            first = {k: v.clone() for k, v in observations.capture().items()}
            stats = observations.stats() | {'fx': observations.cameras['fixed'].calibration[:, 0].tolist()}
            observations.close()
            return first, stats

        first, stats = capture(5)
        self.assertEqual(stats['camera.fixed.look_at_fallbacks'], 0)
        self.assertGreater(stats['camera.fixed.look_at_acceptance'], 0.)
        rgb, seg, depth = first['camera.fixed.rgb'], first['camera.fixed.seg'], first['camera.wrist.depth']
        self.assertEqual((rgb.shape, rgb.dtype), ((3, 32, 48, 3), torch.uint8))
        self.assertEqual((seg.dtype, depth.dtype), (torch.int32, torch.float32))
        bodies, model = list(self.fleet.model.body_label), self.fleet.model
        target = torch.tensor([b >= 0 and bodies[b] == 'target' for b in model.shape_body.numpy()], device=DEVICE)
        for world in range(3):   # the target is in every world's drawn view
            self.assertGreater(int(target[seg[world].clamp_min(0)][seg[world] >= 0].sum()), 0)
        self.assertFalse(torch.equal(rgb[0], rgb[1]))
        self.assertGreater(len(set(stats['fx'])), 1)   # every world renders with its own drawn FOV
        again, _ = capture(5)
        other, _ = capture(6)
        for field in first:
            torch.testing.assert_close(again[field], first[field])
        self.assertFalse(torch.equal(other['camera.fixed.rgb'], rgb))

    def test_d435_depth_and_ideal(self):
        import torch
        from ars.app.learning.cameras import CameraObservations
        from ars.base.project.loading import load_project
        from ars.world.assets.sources import digest
        from ars.world.scene.compiler import compile_scene

        pack = Path(__file__).resolve().parents[2] / 'content/robots/sensors/intel-realsense-d435'
        scene = json.loads((self.ctx.temporary / 'scene.json').read_bytes())
        scene['robots'][0]['sensors'] = [dict(id='d435', pack=str(pack / 'manifest.json'),
            pack_sha256=digest(pack / 'manifest.json'), source_root=str(pack), sensor_sha256=digest(pack / 'sensor.json'),
            mode='any', body='head', position=[.3, 0, .3], quaternion=[1., 0., 0., 0.],
            provenance=dict(source='downward-facing test camera', level='designed'))]
        path = self.ctx.temporary / 'scene-d435.json'
        path.write_text(json.dumps(scene), encoding='utf-8')
        fleet = compile_scene(load_project(path)[0], device=DEVICE, num_worlds=2, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(fleet.close)
        row = dict(id='d435', mount=dict(kind='sensor', instance='robot', sensor='d435', stream='depth'),
                   mode=[848, 480], size=[106, 60], depth_model='sensor')
        fields = ['camera.d435.depth', 'camera.d435.depth_ideal']
        observations = CameraObservations(fleet, [row], fields, None, seed=1, device=DEVICE)
        self.addCleanup(observations.close)
        images = observations.capture()
        depth, ideal = (images[f] for f in fields)
        self.assertEqual(depth.shape, ideal.shape)
        self.assertTrue((depth == 0).any())
        self.assertFalse(torch.equal(depth, ideal))

    def test_nominal_observations_equal_the_batched_camera(self):
        import torch
        observations = self.observations(0, None)
        observations.reset_where(torch.ones(3, dtype=torch.bool, device=DEVICE), self.fleet.observe_tensors()['body_q'])
        images = observations.capture()
        camera = observations.cameras['fixed']
        torch.testing.assert_close(images['camera.fixed.rgb'], camera.rgb)
        self.assertNotEqual(images['camera.fixed.rgb'].data_ptr(), camera.rgb.data_ptr())   # a copy, not the buffer
        observations.close()


@unittest.skipUnless(cuda(), 'CUDA unavailable')
class RLEnvCameraTests(unittest.TestCase):
    drive = learning.LearningFleet.drive
    reset_set = learning.LearningFleet.reset_set

    @classmethod
    def setUpClass(cls):
        learning.LearningFleet.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        learning.LearningFleet.tearDownClass.__func__(cls)

    def test_env_returns_camera_fields(self):
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-cameras'), DEVICE)
        top = dict(id='top', model='pinhole', width=96, height=64, intrinsics=dict(fx=60., fy=60., cx=47.5, cy=31.5),
                   mount=dict(kind='world', position=[.5, 0., 1.2], quaternion=[1., 0., 0., 0.]))
        def spec(fields, **extra):
            return learning.learning_spec(
                horizon_steps=40, decimation=1,
                action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='absolute'), **extra),
                observation=dict(actor=dict(tags=['proprio', 'image-designated'], fields=fields),
                                 critic=dict(tags=['proprio'], fields=['prev_action']), cameras=[dict(top, size=[48, 32])]),
                budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        task = json.loads(self.task_path.read_text())
        plain = rl_task(task, learning.learning_spec(
            horizon_steps=40, decimation=1,
            action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='absolute')),
            observation=dict(actor=dict(tags=['proprio'], fields=['prev_action']),
                             critic=dict(tags=['proprio'], fields=['prev_action'])),
            budget=dict(iterations=1, gpu_hours=.1, worlds=8)), reset_set.sha256)
        self.assertNotIn('randomization', plain['task'])          # absent blocks stay absent: task hashes unchanged
        self.assertNotIn('cameras', plain['task']['observation'])
        rl = rl_task(task, spec(['prev_action', 'camera.top.rgb']), reset_set.sha256)
        env = RLEnv(self.task, rl, reset_set, worlds=2, device=DEVICE, cache=self.ctx.cache,
                    gamma=DEFAULT_PPO['algorithm']['gamma'], seed=1)
        self.addCleanup(env.close)
        obs, extras = env.get_observations()
        image = extras['observations']['camera.top.rgb']
        self.assertEqual((image.shape, image.dtype), ((2, 32, 48, 3), torch.uint8))
        self.assertEqual(obs.shape[1], env.num_obs)                   # images stay out of the flat vector
        self.assertGreater(int(image.float().std()), 0)
        _, _, _, extras = env.step(torch.zeros((2, env.num_actions), device=DEVICE))
        self.assertEqual(extras['observations']['camera.top.rgb'].shape, (2, 32, 48, 3))
        with self.assertRaises(ValueError):   # action.cameras must name the cameras the actor reads
            RLEnv(self.task, rl_task(task, spec(['prev_action', 'camera.top.rgb'], cameras=['other']), reset_set.sha256),
                  reset_set, worlds=2, device=DEVICE, cache=self.ctx.cache, gamma=.99)
        with self.assertRaises(ValueError):   # the critic's tags do not include image-designated
            bad = spec(['prev_action'])
            bad['task']['observation']['critic']['fields'] = ['camera.top.rgb']
            RLEnv(self.task, rl_task(task, bad, reset_set.sha256), reset_set, worlds=2, device=DEVICE,
                  cache=self.ctx.cache, gamma=.99)


if __name__ == '__main__':
    unittest.main()
