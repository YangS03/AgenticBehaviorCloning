"""Strict RGB-D rig declarations and command migration."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from ars.base.contracts.render.camera import CameraRig
from ars.base.contracts.protocol.commands import Command
from ars.base.records.png import encode_rgb


def world_camera(name='fixed', width=48, height=32):
    return dict(id=name, model='pinhole', width=width, height=height,
        intrinsics=dict(fx=60., fy=61., cx=width/2, cy=height/2),
        mount=dict(kind='world', position=[-1., 0., 2.], quaternion=[1., 0., 0., 0.]))


def rig_value():
    return dict(schema='ars.camera-rig.v1', cameras=[world_camera()])


class Cameras(unittest.TestCase):
    def test_host_snapshot_and_capture_resolve_identical_nonzero_optical_frames(self):
        import numpy as np
        from types import SimpleNamespace
        from ars.world.render.cameras import BoundCamera,pose_matrix,camera_poses_from_bodies,resolve_camera_poses
        rig=CameraRig.from_dict(rig_value())
        local=pose_matrix([.2,.3,.4],[1,0,0,0])
        bound=(BoundCamera(rig.cameras[0],-1,local),BoundCamera(rig.cameras[0],0,local),BoundCamera(rig.cameras[0],1,local))
        q=np.sqrt(.5);bodies=[[2,3,4,0,0,q,q],[-2,-3,-4,0,q,0,q]]
        calls=[]
        state=SimpleNamespace(body_q=SimpleNamespace(numpy=lambda:calls.append(1) or np.array(bodies)))
        host=camera_poses_from_bodies(bound,bodies)
        self.assertEqual(calls,[])
        captured=resolve_camera_poses(bound,state)
        self.assertEqual(calls,[1])
        for (_,a),(_,b) in zip(host,captured):np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(host[1][1][:3,3],[1.7,3.2,4.4],atol=1e-12)
        np.testing.assert_allclose(host[2][1][:3,3],[-1.6,-2.7,-4.2],atol=1e-12)
        np.testing.assert_allclose(host[1][1][:3,2],[0,0,-1],atol=1e-12)
        # Bind once per model/rig. A changed rig or unsupported replacement model must not reuse old mounts.
        from unittest.mock import patch
        from ars.world.render.cameras import CameraPoseResolver
        execution=SimpleNamespace(model=SimpleNamespace(particle_count=0,world_count=1),config=SimpleNamespace(camera_rig=rig))
        resolver=CameraPoseResolver()
        with patch('ars.world.render.cameras.pose_matrix',wraps=pose_matrix) as compute:
            resolver.resolve(execution,[]);resolver.resolve(execution,[])
            self.assertEqual(compute.call_count,1)
        changed=rig_value();changed['cameras'][0]['mount']['position']=[3,4,5]
        execution.config.camera_rig=CameraRig.from_dict(changed)
        np.testing.assert_array_equal(np.array(resolver.resolve(execution,[])['fixed']['world_from_optical'])[:3,3],[3,4,5])
        execution.model=SimpleNamespace(particle_count=1,world_count=2)
        self.assertEqual(resolver.resolve(execution,[]),{'fixed':{'unavailable':'UNSUPPORTED_SCENE'}})

    def test_roundtrip_and_v2_command(self):
        value = rig_value()
        rig = CameraRig.from_dict(value)
        self.assertEqual(rig.to_dict(), value)
        self.assertEqual(rig, CameraRig.from_dict(json.loads(json.dumps(value))))
        self.assertEqual(rig.sha256, CameraRig.from_dict(json.loads(json.dumps(value, sort_keys=True))).sha256)
        command = dict(schema='ars.command.v2', request_id='rgbd', generation=0,
                       name='observe_cameras', payload=dict(rig=value))
        self.assertEqual(Command.from_dict(command).name, 'observe_cameras')
        for bad in ({**command, 'schema':'ars.command.v1'},
                    {**command, 'name':'observe', 'payload':dict(camera={})}):
            with self.assertRaises(ValueError):
                Command.from_dict(bad)

    def test_scene_world_and_robot_site_mounts(self):
        from ars.base.contracts.scene.config import SceneConfig
        value = rig_value()
        wrist = world_camera('wrist')
        wrist['mount'] = dict(kind='robot_site', instance='robot', site='tcp',
                              position=[0., 0., .02], quaternion=[0., 0., 0., 1.])
        value['cameras'].append(wrist)
        scene = dict(schema_version=1, bodies=[dict(name='box', position=[0,0,1], half_extents=[.1,.1,.1])],
                     camera_rig=value, camera_renderer='nyx_fast')
        config = SceneConfig.from_dict(scene)
        self.assertEqual(config.camera_rig.to_dict(), value)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        for mount in (dict(kind='world', position=[0,0,0], quaternion=[0,0,0,1], site='tcp'),
                      dict(kind='robot_site', position=[0,0,0], quaternion=[0,0,0,1], instance='robot')):
            bad = copy.deepcopy(value); bad['cameras'][1]['mount'] = mount
            with self.assertRaises(ValueError):CameraRig.from_dict(bad)
        from ars.base.contracts.world_frame import tcp_pose_in_base
        from math import sqrt
        q = sqrt(.5)
        pose = tcp_pose_in_base((2.,3.,4.,0.,0.,q,q), (2.,4.,4.,0.,0.,q,q))
        for actual, expected in zip(pose, (1.,0.,0.,0.,0.,0.,1.)):
            self.assertAlmostEqual(actual, expected)
        command = dict(schema='ars.command.v2', request_id='designated', generation=0,
                       name='observe_designated_cameras', payload=dict(cameras=['fixed','wrist']))
        self.assertEqual(Command.from_dict(command).payload, command['payload'])
        with self.assertRaises(ValueError):Command.from_dict({**command, 'payload':dict(rig=value)})

    def test_sensor_mount_resolves_only_listed_calibration(self):
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        spec = dict(streams={'color': dict(kind='rgb', projection='pinhole', site='lens',
                    fov_deg={'value':[90,90]}, modes=[dict(width=64,height=48),dict(width=32,height=24)])})
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'semantics.json').write_text(json.dumps({'embedded_sensors':{'head':spec}}))
            import hashlib
            digest = hashlib.sha256((folder/'semantics.json').read_bytes()).hexdigest()
            (folder/'manifest.json').write_text(json.dumps(dict(semantics='semantics.json', semantics_sha256=digest)))
            robot = SimpleNamespace(name='robot', pack=folder/'manifest.json', attachments=[])
            row = dict(id='eye', mount=dict(kind='sensor', instance='robot', sensor='head', stream='color'))
            value = dict(schema='ars.camera-rig.v1', cameras=[row])
            def resolved():return CameraRig.from_dict(value, [robot]).cameras[0]
            self.assertEqual((resolved().width,resolved().height,resolved().mount.site), (64,48,'lens'))
            row['mode'] = [32,24]
            self.assertEqual(resolved().to_dict(),row)
            for found,want in zip(resolved().intrinsics, (16,12,15.5,11.5)):self.assertAlmostEqual(found,want)
            row['mode'] = [31,24]
            with self.assertRaisesRegex(ValueError,'no 31x24'):resolved()
            row['intrinsics'] = dict(fx=10,fy=10,cx=16,cy=12)
            with self.assertRaisesRegex(ValueError,'unknown fields'):resolved()

    def test_invalid_declarations(self):
        changes = [lambda v:v.update(schema='old'), lambda v:v.update(cameras=[]),
            lambda v:v['cameras'].append(copy.deepcopy(v['cameras'][0])),
            lambda v:v['cameras'][0].update(width=True),
            lambda v:v['cameras'][0].update(id='../escape'),
            lambda v:v['cameras'][0].update(model='fisheye'),
            lambda v:v['cameras'][0]['intrinsics'].update(fx=0),
            lambda v:v['cameras'][0]['intrinsics'].update(cy=float('nan')),
            lambda v:v['cameras'][0]['mount'].update(quaternion=[0,0,0,2]),
            lambda v:v['cameras'][0]['mount'].update(site='unexpected'),
            lambda v:v['cameras'][0]['mount'].update(kind='robot_site'),
            lambda v:v['cameras'][0].pop('height')]
        for mutate in changes:
            value = rig_value(); mutate(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                CameraRig.from_dict(value)
        # Only the total pixel budget limits a rig, not the camera count (N robots, one wrist camera each).
        CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=[world_camera('c'+str(i), 1, 2048) for i in range(5)]))
        value = dict(schema='ars.camera-rig.v1', cameras=[world_camera('c'+str(i), 2048, 2048) for i in range(2)])
        with self.assertRaises(ValueError):CameraRig.from_dict(value)

    def test_png_and_lightweight_import(self):
        self.assertTrue(encode_rgb(1,1,b'\xff\x00\x00').startswith(b'\x89PNG\r\n\x1a\n'))
        with self.assertRaises(ValueError):encode_rgb(2,1,b'abc')
        import ars
        root = str(Path(ars.__file__).parent.parent)
        code = 'import sys; sys.path.insert(0,'+repr(root)+'); import ars.base.contracts.render.camera,ars.base.records.camera_observation,ars.world.render.observation; assert not any(n.split(".")[0] in {"numpy","warp","newton","PIL"} for n in sys.modules)'
        result = subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
