import os
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from test_layer_clutch import DRIVER, EXAMPLE, REFERENCE, colors
from ars.base.project.loading import load_project
from ars.base.records.artifacts import artifact_home
from ars.world.scene.compiler import compile_scene


class FloatingCube(unittest.TestCase):
    def check_free_cube(self, device):
        scene,_ = load_project(EXAMPLE/'free-scene.json')
        passive = replace(scene,behavior=replace(scene.behavior,script=None,state=()))
        cache = Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path']/'cache')
        def compile(config):
            ex = compile_scene(config,device=device,use_cuda_graph=False,cache=cache,checkpoints=True)
            self.addCleanup(ex.close)
            return ex

        ex = compile(passive)
        core = ex.model.body_label.index('core')
        ids = [ex.model.body_label.index(name) for name in scene.behavior.layer_clutches[0].cubies]
        start = ex.state_0.body_q.numpy().copy()
        arms = start[ids,:3]-start[core,:3]

        def local_centers():
            pose = ex.state_0.body_q.numpy()
            return Rotation.from_quat(pose[core,3:]).inv().apply(pose[ids,:3]-pose[core,:3])

        for _ in range(140):
            ex.step()
            np.testing.assert_allclose(local_centers(),arms,atol=1e-7,rtol=0)
        height = ex.state_0.body_q.numpy()[core,2]
        self.assertAlmostEqual(height,.0282,delta=.001)
        self.assertEqual(ex.object_states()['cube.solved'],1)
        ex.reset()
        bodies = ids+[core]
        angular = np.array([3.,1.,-2.])
        linear = np.array([.12,.04,.7])
        velocities = np.column_stack((linear+np.cross(angular,start[bodies,:3]-start[core,:3]),np.tile(angular,(27,1))))
        children = list(ex.model.joint_child.numpy())
        dofs = ex.model.joint_qd_start.numpy()[[children.index(i) for i in bodies],None]+np.arange(6)
        for field,indices in (('body_qd',bodies),('joint_qd',dofs)):
            array = getattr(ex.state_0,field)
            host = array.numpy()
            host[indices] = velocities
            array.assign(host)
        for _ in range(32):
            ex.step()
            np.testing.assert_allclose(local_centers(),arms,atol=1e-7,rtol=0)
        elapsed = 32/scene.control_hz
        end = ex.state_0.body_q.numpy()[core]
        ballistic = start[core,:3]+linear*elapsed+[0,0,.5*scene.gravity*elapsed**2]
        np.testing.assert_allclose(end[:3],ballistic,atol=.001,rtol=0)
        self.assertGreater(Rotation.from_quat(end[3:]).magnitude(),.4)
        self.assertEqual(ex.object_states()['cube.solved'],1)

        ex = compile(scene)
        def drive(steps):
            poses = []
            for i in steps:
                DRIVER['pads'](ex,'R',3*i/scene.control_hz,-1)
                ex.step()
                poses.append(ex.state_0.body_q.numpy()[bodies].copy())
            return poses

        drive(range(46))
        st = ex.object_states()
        self.assertEqual(st['cube.face'],1)
        self.assertTrue(-1.2 < st['cube.angle'] < -.2)
        self.assertGreater(np.linalg.norm(ex.state_0.body_qd.numpy()[core,3:]),.1)
        checkpoint = ex.capture_checkpoint()
        reference = drive(range(46,129))
        ex.restore_checkpoint(checkpoint)
        np.testing.assert_array_equal(drive(range(46,129)),reference)
        DRIVER['pads'](ex,'R',0,-1,parked=True)
        ex.step(100)
        self.assertEqual(ex.object_states()['cube.face'],-1)
        for face,sense in [('U',-1),('R',1),('U',1)]:
            DRIVER['push'](ex,face,sense)
        self.assertEqual(colors(ex.object_states()),REFERENCE)
        self.assertEqual((ex.object_states()['cube.solved'],ex.object_states()['cube.face']),(0,-1))
        np.testing.assert_allclose(np.linalg.norm(local_centers(),axis=1),np.linalg.norm(arms,axis=1),atol=1e-7)
        ex.reset()
        self.assertEqual(ex.object_states()['cube.solved'],1)
        np.testing.assert_allclose(local_centers(),arms,atol=1e-7)

    def test_timestep(self):
        scene,_ = load_project(EXAMPLE/'free-scene.json')
        angles = []
        for substeps in (scene.substeps, 2*scene.substeps):
            ex = compile_scene(replace(scene,substeps=substeps),device='cpu',use_cuda_graph=False,
                               cache=Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path']/'cache'))
            try:
                sampled = []
                def observe(i):
                    if i == 60:
                        sampled.append(ex.object_states()['cube.angle'])
                for face,sense in [('R',-1),('U',-1),('R',1),('U',1)]:
                    DRIVER['push'](ex,face,sense,observe)
                self.assertEqual(colors(ex.object_states()),REFERENCE)
                angles.append(sampled)
            finally:
                ex.close()
        np.testing.assert_allclose(angles[0],angles[1],atol=.1,rtol=0)

    def test_cpu(self):
        self.check_free_cube('cpu')

    @unittest.skipUnless(wp.is_cuda_available(),'CUDA unavailable')
    def test_cuda(self):
        self.check_free_cube('cuda:0')

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda_graph_parity_and_checkpoint(self):
        scene, _ = load_project(EXAMPLE / 'free-scene.json')
        cache = Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache')
        ex_g = compile_scene(scene, device='cuda:0', use_cuda_graph=True, cache=cache, checkpoints=True)
        ex_e = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=cache)
        self.addCleanup(ex_g.close)
        self.addCleanup(ex_e.close)
        self.assertTrue(ex_g.captured)
        for i in range(50):
            for ex in (ex_g, ex_e):
                DRIVER['pads'](ex, 'R', 3 * i / scene.control_hz, -1)
                ex.step()
        self.assertEqual(ex_g.steps_replayed, 50)
        self.assertEqual(ex_g.steps_eager, 0)
        for field in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
            a, b = getattr(ex_g.state_0, field).numpy(), getattr(ex_e.state_0, field).numpy()
            scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
            self.assertLessEqual(float(np.max(np.abs(a - b) / scale)), 1e-6, field)
        ckpt = ex_g.capture_checkpoint()
        ex_g.step(20)
        expected_q = ex_g.state_0.body_q.numpy().copy()
        ex_g.restore_checkpoint(ckpt)
        ex_g.step(20)
        np.testing.assert_allclose(ex_g.state_0.body_q.numpy(), expected_q, rtol=1e-6, atol=1e-6)
