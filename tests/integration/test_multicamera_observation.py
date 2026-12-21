"""Real Newton RGB-D capture, site motion, persistence and command failure behavior."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.base.contracts.render.camera import CameraRig
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService, CommandRecordingError
from ars.world.render.cameras import bind_camera_rig, resolve_camera_poses
from ars.base.records.camera_observation import read_camera_observation

HEAD = 'a' * 40


def assets(ctx):
    source = ctx.temporary/'source'; folder = source/'camera_robot'; folder.mkdir(parents=True)
    (folder/'LICENSE').write_text('SPDX-License-Identifier: Apache-2.0\n')
    (folder/'model.xml').write_text('''<mujoco model="camera_robot">
      <worldbody><body name="head" pos=".6 0 1"><joint name="tilt" type="hinge" axis="0 1 0" range="-.5 .5" damping="2"/>
      <geom name="housing" type="box" size=".03 .03 .03" mass="1"/>
      <site name="camera_mount" pos=".3 0 .3" quat="0 1 0 0"/></body></worldbody>
      <actuator><position name="drive" joint="tilt" kp="1000" ctrlrange="-.5 .5"/></actuator>
      <keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>''')
    from ars.base.contracts.scene.repo import git_command
    def git(*args):subprocess.run([*git_command(source),*args],check=True,capture_output=True)
    git('init','--initial-branch=main');git('add','camera_robot')
    git('-c','user.name=ARS test','-c','user.email=test@invalid','commit','-m','Pin generated camera fixture')
    semantics = ctx.temporary/'semantics.json'
    semantics.write_text(json.dumps(dict(home='home',joint_groups={},channels={},tcp={'site':'camera_mount'})))
    manifest = ctx.temporary/'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=2,id='camera-robot',source='mujoco_menagerie',
        entry='camera_robot/model.xml',semantics=semantics.name,
        semantics_sha256=hashlib.sha256(semantics.read_bytes()).hexdigest(),overrides=[])))
    scene = ctx.temporary/'scene.json'
    scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', gravity=0., substeps=4,
        ground_height=0., bodies=[dict(name='target',position=[.9,0,.05],half_extents=[.08,.08,.05])],
        robots=[dict(name='robot',pack=str(manifest),source_root=str(source),position=[0,0,0])])) )
    return scene


def camera_rig():
    def camera(name, width, height, mount):
        return dict(id=name,model='pinhole',width=width,height=height,
                    intrinsics=dict(fx=60.,fy=61.,cx=width/2,cy=height/2),mount=mount)
    return dict(schema='ars.camera-rig.v1',cameras=[
        camera('fixed',48,32,dict(kind='world',position=[-1,0,2],quaternion=[1,0,0,0])),
        camera('wrist',32,24,dict(kind='robot_site',instance='robot',site='camera_mount',position=[.02,0,0],quaternion=[0,0,0,1]))])


class MulticameraTests(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id='multicamera-test',candidate_commit=HEAD)
        scene = assets(self.ctx)
        self.execution = compile_scene(load_project(scene)[0],device=os.environ.get('ARS_CAMERA_TEST_DEVICE','cpu'),
                                       use_cuda_graph=False,cache=self.ctx.cache)
        self.addCleanup(self.execution.close)
        self.service = CommandService(self.execution,self.ctx)

    def capture(self, rid='capture', rig=None, generation=None):
        return self.service.execute(dict(schema='ars.command.v2',request_id=rid,
            generation=self.execution.generation if generation is None else generation,
            name='observe_cameras',payload=dict(rig=rig or camera_rig())))

    def read(self, receipt):
        path = self.ctx.path/('command-'+hashlib.sha256(receipt['request_id'].encode()).hexdigest()+'.json')
        return read_camera_observation(path)

    def test_synchronized_rgbd_motion_reset_and_retry(self):
        before = self.execution.snapshot()
        receipt = self.capture()
        self.assertEqual(receipt['status'],'APPLIED',receipt)
        self.assertEqual(receipt['recording'],'COMPLETE')
        self.assertEqual(self.execution.snapshot(),before)
        observed = self.read(receipt)
        self.assertEqual(self.capture(),receipt)
        self.assertEqual(observed['metadata']['step'],before['step'])
        for name, shape in (('fixed',(32,48)),('wrist',(24,32))):
            camera = observed['cameras'][name]
            self.assertEqual(camera['rgb'].shape,shape+(3,));self.assertEqual(camera['rgb'].dtype,np.uint8)
            self.assertEqual(camera['depth'].shape,shape);self.assertEqual(camera['depth'].dtype,np.float32)
            self.assertTrue(np.isfinite(camera['depth']).all())
            self.assertGreater(np.count_nonzero(camera['depth']),0)
        np.testing.assert_allclose(observed['cameras']['fixed']['depth'][4:-4,4:-4],2.,atol=.001,rtol=0)
        initial = observed['cameras']['wrist']['world_from_optical']
        np.testing.assert_allclose(initial[:3,3],[.92,0,1.3],atol=1e-6,rtol=0)
        # Compare rendered target pixels with an independently projected world point.
        optical = np.linalg.inv(initial) @ np.array([.9,0,.1,1.])
        projected = [60*optical[0]/optical[2]+16,61*optical[1]/optical[2]+12]
        target_pixels = (observed['cameras']['wrist']['depth'] > 1.19) & (observed['cameras']['wrist']['depth'] < 1.21)
        rows, cols = np.nonzero(target_pixels)
        self.assertGreater(len(rows),4)
        np.testing.assert_allclose([cols.mean(),rows.mean()],projected,atol=1.,rtol=0)
        self.execution.robots.set_actuator_controls('robot',{'drive':.25});self.execution.step(20)
        moved = self.read(self.capture('moved'))
        np.testing.assert_array_equal(moved['cameras']['fixed']['world_from_optical'],observed['cameras']['fixed']['world_from_optical'])
        self.assertGreater(np.linalg.norm(moved['cameras']['wrist']['world_from_optical']-initial),.01)
        self.assertFalse(np.array_equal(moved['cameras']['wrist']['depth'],observed['cameras']['wrist']['depth']))
        old_generation = self.execution.generation
        self.execution.reset()
        self.assertEqual(self.capture('stale',generation=old_generation)['status'],'REJECTED')
        reset = self.read(self.capture('reset'))
        np.testing.assert_allclose(reset['cameras']['wrist']['world_from_optical'],initial,atol=1e-6,rtol=0)

    def test_mount_and_budget_preflight_write_nothing(self):
        for key, value in (('site','missing'),('instance','missing')):
            rig = camera_rig();rig['cameras'][1]['mount'][key]=value
            before = set(self.ctx.path.glob('observation-*'))
            receipt = self.capture(key,rig)
            self.assertEqual(receipt['status'],'REJECTED',receipt)
            self.assertEqual(set(self.ctx.path.glob('observation-*')),before)
            self.assertNotIn('data',receipt)

    def test_display_poses_match_capture_for_fixed_and_two_independent_wrists(self):
        from ars.app.runtime.session.visual import describe
        scene=self.ctx.temporary/'scene.json'
        value=json.loads(scene.read_text())
        second={**value['robots'][0],'name':'second','position':[1.,.5,.2]}
        value['robots'].append(second)
        rig=camera_rig();wrist=copy.deepcopy(rig['cameras'][1]);wrist['id']='second_wrist';wrist['mount']['instance']='second'
        rig['cameras'].append(wrist);value['camera_rig']=rig
        scene.write_text(json.dumps(value))
        execution=compile_scene(load_project(scene)[0],device=os.environ.get('ARS_CAMERA_TEST_DEVICE','cpu'),use_cuda_graph=False,cache=self.ctx.cache)
        self.addCleanup(execution.close)
        service=CommandService(execution,self.ctx);self.addCleanup(service.close)
        self.assertEqual(describe(execution)['cameras'],rig['cameras'])
        def compare(name):
            with patch.object(execution,'snapshot',wraps=execution.snapshot) as snapshot:
                sample=service.publish_state()
                self.assertEqual(snapshot.call_count,1)
            receipt=service.execute(dict(schema='ars.command.v2',request_id=name,generation=execution.generation,
                name='observe_cameras',payload=dict(rig=rig)))
            self.assertEqual(receipt['status'],'APPLIED',receipt)
            captured=self.read(receipt)
            self.assertEqual((sample['generation'],sample['step']),
                (captured['metadata']['generation'],captured['metadata']['step']))
            for key,pose in sample['camera_poses'].items():
                np.testing.assert_allclose(pose['world_from_optical'],captured['cameras'][key]['world_from_optical'],atol=1e-7)
            return {key:np.array(pose['world_from_optical']) for key,pose in sample['camera_poses'].items()}
        initial=compare('overlay-initial')
        np.testing.assert_allclose(initial['second_wrist'][:3,3]-initial['wrist'][:3,3],[1,.5,.2],atol=1e-6)
        execution.robots.set_joint_positions('robot',{'tilt':.004})
        moved=compare('overlay-first-moved')
        self.assertGreater(np.linalg.norm(moved['wrist']-initial['wrist']),.001)
        np.testing.assert_array_equal(moved['second_wrist'],initial['second_wrist'])
        execution.robots.set_joint_positions('second',{'tilt':-.004})
        both=compare('overlay-second-moved')
        np.testing.assert_array_equal(both['wrist'],moved['wrist'])
        self.assertGreater(np.linalg.norm(both['second_wrist']-moved['second_wrist']),.001)
        np.testing.assert_array_equal(both['fixed'],initial['fixed'])
        execution.reset();reset=compare('overlay-reset')
        for key in initial:np.testing.assert_allclose(reset[key],initial[key],atol=1e-6)

    def test_cloth_pixels_follow_recorded_particles(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.physics.core.render_export import RecordedPoses
        from ars.world.render.newton_warp.tiled import render_many
        from ars.world.render.scene import render_scene
        fixture = Path(__file__).resolve().parents[1] / 'fixtures/cloth.json'
        scene = json.loads(fixture.read_text())
        rig = camera_rig()
        camera = rig['cameras'][0]
        camera['mount']['position'] = [0, 0, 2]
        scene['camera_rig'] = dict(rig, cameras=[camera])
        e = compile_scene(SceneConfig.from_dict(scene), device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu'), use_cuda_graph=False, cache=self.ctx.cache)
        try:
            cameras = bind_camera_rig(e, e.config.camera_rig)
            poses = RecordedPoses(e)
            particles = poses.state.particle_q.numpy()
            views = resolve_camera_poses(cameras, poses.state)
            def mask(dx):
                poses.set([], particles + [dx, 0., 0.])
                frame = render_many(e.model, poses.state, views, render_scene(e))['fixed']
                return (frame['depth'] > 0) & (frame['depth'] < 1.8)
            before, after = mask(-.15), mask(.15)
            self.assertGreater(before.sum(), 10)
            self.assertGreater(after.sum(), 10)
            self.assertGreater(np.where(after)[1].mean() - np.where(before)[1].mean(), 5)
        finally:
            e.close()

    def test_rigid_penetration_with_cloth(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.physics.probes.inspection import read_penetration
        fixture = Path(__file__).resolve().parents[1] / 'fixtures/cloth.json'
        scene = json.loads(fixture.read_text())
        scene['cloths'][0].update(tri_kd=0., edge_kd=0.)
        scene.update(solver='mujoco', fba=dict(contact_stiffness=1000., memory_budget_bytes=8 << 30),
                     fba_coupling=dict(direction='two_way', soft_iterations=5))
        scene['bodies'] = [dict(name=name, position=[x, 0, 1.], half_extents=[.1]*3)
                           for name, x in [('left', 0.), ('right', .15)]]
        e = compile_scene(SceneConfig.from_dict(scene), device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu'), use_cuda_graph=False, cache=self.ctx.cache)
        try:
            with e.read_state() as state:
                rows = read_penetration(e, state)['rows']
            self.assertTrue(any(set(r['between']) == {'left','right'} and r['depth_mm'] > 0 for r in rows), rows)
        finally:
            e.close()

    def test_optional_camera_display_preserves_multiworld_publication(self):
        from ars.base.contracts.scene.config import SceneConfig
        fixtures=Path(__file__).resolve().parents[1]/'fixtures'
        rig=camera_rig();rig['cameras']=rig['cameras'][:1]
        for name,worlds in [('drop.json',2)]:
            with self.subTest(fixture=name):
                value=json.loads((fixtures/name).read_text());value['camera_rig']=rig
                execution=compile_scene(SceneConfig.from_dict(value),device='cpu',use_cuda_graph=False,cache=self.ctx.cache,num_worlds=worlds)
                service=CommandService(execution,self.ctx)
                try:
                    sample=service.publish_state()
                    self.assertEqual(sample['camera_poses'],{'fixed':{'unavailable':'UNSUPPORTED_SCENE'}})
                    self.assertIn('body_q',sample)
                    with self.assertRaisesRegex(ValueError,'MULTI_WORLD_UNSUPPORTED'):
                        bind_camera_rig(execution,execution.config.camera_rig)
                    # Unsupported capture stays a command refusal; display availability must not widen it.
                    receipt=service.execute(dict(schema='ars.command.v2',request_id='unsupported-'+Path(name).stem,generation=execution.generation,
                        name='observe_cameras',payload=dict(rig=rig)))
                    self.assertEqual(receipt['status'],'REJECTED',receipt)
                finally:service.close();execution.close()
        broken=camera_rig();broken['cameras'][1]['mount']['site']='missing'
        with self.assertRaisesRegex(ValueError,'unknown camera instance/site'):
            bind_camera_rig(self.execution,CameraRig.from_dict(broken),display=True)

    def test_render_failure_has_no_complete_capture(self):
        with patch('ars.world.render.capture.capture_many',side_effect=RuntimeError('second camera failed')):
            receipt = self.capture('render-failed')
        self.assertEqual(receipt['status'],'FAILED_UNKNOWN')
        self.assertNotIn('data',receipt);self.assertNotIn('frame',receipt)
        self.assertFalse(list(self.ctx.path.glob('observation-*.json')))
        self.assertEqual(self.execution.step_count,0)

    def test_world_camera_misses_are_zero(self):
        rig = camera_rig();rig['cameras'] = rig['cameras'][:1]
        rig['cameras'][0]['mount']['quaternion'] = [0,0,0,1]
        observed = self.read(self.capture('sky',rig))
        np.testing.assert_array_equal(observed['cameras']['fixed']['depth'],0.)

    def test_second_camera_output_failure_has_no_manifest(self):
        from ars.base.records.png import encode_rgb
        calls = 0
        def encode(*args):
            nonlocal calls
            calls += 1
            if calls == 2:raise OSError('second RGB write failed')
            return encode_rgb(*args)
        with patch('ars.world.render.observation.encode_rgb',side_effect=encode):
            receipt = self.capture('output-failed')
        self.assertEqual(receipt['status'],'FAILED_UNKNOWN')
        self.assertNotIn('data',receipt)
        self.assertFalse(list(self.ctx.path.glob('observation-*.json')))
        self.assertTrue(list(self.ctx.path.glob('observation-*-fixed-rgb.png')))
        self.assertEqual(self.execution.step_count,0)

    def test_real_worker_roundtrip(self):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess, current_interpreter
        revision = prepare_revision(self.ctx.temporary/'scene.json',self.ctx,0)
        worker = WorkerProcess(current_interpreter(),revision,self.ctx,
            device=os.environ.get('ARS_CAMERA_TEST_DEVICE','cpu'),index=0,use_cuda_graph=False)
        try:
            receipt = worker.command('observe_cameras',payload=dict(rig=camera_rig()),request_id='remote-cameras')
            directory = Path(worker.ready['access_file']).parent
            path = directory/('command-'+hashlib.sha256(b'remote-cameras').hexdigest()+'.json')
            result = read_camera_observation(path)
            self.assertEqual(set(result['cameras']),{'fixed','wrist'})
            self.assertEqual(receipt['before'],receipt['after'])
            self.assertEqual(worker.command('status')['data']['step'],0)
            self.assertEqual(worker.command('observe_cameras',payload=dict(rig=camera_rig()),request_id='remote-cameras'),receipt)
        finally:
            self.assertEqual(worker.close()['status'],'CLOSED')

    def test_reader_rejects_tamper_missing_channels_and_clock(self):
        receipt = self.capture();observed = self.read(receipt)
        manifest = self.ctx.path/receipt['data']['manifest']['file']
        original = manifest.read_text()
        value = json.loads(original);value['step']+=1;manifest.write_text(json.dumps(value))
        with self.assertRaises(ValueError):read_camera_observation(manifest)
        value = json.loads(original);del value['cameras']['wrist']['files']['depth'];manifest.write_text(json.dumps(value))
        with self.assertRaises(ValueError):read_camera_observation(manifest)
        value = json.loads(original);value['cameras']['fixed']['files']['rgb']['file']='../escape.png';manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'local filename'):read_camera_observation(manifest)
        value = json.loads(original);value['cameras']['fixed']['world_from_optical'][0][0]=2;manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'rotation'):read_camera_observation(manifest)
        manifest.write_text(original)
        depth = self.ctx.path/observed['metadata']['cameras']['fixed']['files']['depth']['file']
        raw_depth = depth.read_bytes()
        np.savez_compressed(depth,depth=observed['cameras']['fixed']['depth'].astype(np.float64))
        value = json.loads(original)
        value['cameras']['fixed']['files']['depth']['sha256'] = hashlib.sha256(depth.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'depth'):read_camera_observation(manifest)
        depth.write_bytes(raw_depth);manifest.write_text(original)
        depth.write_bytes(depth.read_bytes()+b'tamper')
        with self.assertRaisesRegex(ValueError,'digest'):self.read(receipt)

    def test_recording_retry_does_not_render_again(self):
        original = self.ctx.write
        failed = False
        def write(name,value,**kwargs):
            nonlocal failed
            if name.startswith('observation-') and name.endswith('.json') and not failed:
                failed = True
                raise OSError('injected manifest write failure')
            return original(name,value,**kwargs)
        with patch.object(type(self.ctx),'write',lambda _,*a,**kw:write(*a,**kw)):
            with self.assertRaises(CommandRecordingError):self.capture('recording-retry')
            with patch('ars.world.render.capture.capture_many',side_effect=AssertionError('must not re-render')):
                receipt = self.capture('recording-retry')
        self.assertEqual(receipt['status'],'APPLIED');self.read(receipt)

    def test_rigid_pose_and_optical_projection(self):
        rig = CameraRig.from_dict(camera_rig())
        bound = bind_camera_rig(self.execution,rig)
        with self.execution.read_state() as state:
            resolved = resolve_camera_poses(bound,state)
        matrix = dict((c.id,m) for c,m in resolved)['fixed']
        point = np.linalg.inv(matrix)@np.array([-1.,0.,0.,1.])
        fx,fy,cx,cy = rig.cameras[0].calibration()
        np.testing.assert_allclose([fx*point[0]/point[2]+cx,fy*point[1]/point[2]+cy],[24,16],atol=1e-8)


if __name__ == '__main__':unittest.main()
