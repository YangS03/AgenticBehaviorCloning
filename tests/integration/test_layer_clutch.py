import os
import tempfile
from pathlib import Path
import runpy
import unittest

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.layer_clutch import FACES as FACE_AXES
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

EXAMPLE = Path(__file__).resolve().parents[2]/'examples/articulated/layer-clutch'
DRIVER = runpy.run_path(str(EXAMPLE/'push.py'))
FACES = 'URFDLB'
# Singmaster R U R' U', row-major URFDLB.
REFERENCE = 'UULUUFUUFRRUBRRURRFFDFFUFFFDDRDDDDDDBLLLLLLLLBRRBBBBBB'


def colors(states):
    return ''.join(FACES[int(states[f'cube.{f}{n}'])] for f in FACES for n in range(1,10))


class LayerContact(unittest.TestCase):
    def run_pushes(self, device):
        scene,_ = load_project(EXAMPLE/'scene.json')
        cache = os.environ.get('ARS_CACHE_ROOT')
        if cache is None:
            cache = self.enterContext(tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')))
        ex = compile_scene(scene, device=device, use_cuda_graph=False,
                           cache=Path(cache), checkpoints=True)
        try:
            # Opposed vertical pushes at diagonally opposite corners give equal X and Y torque.
            contacts = 0
            for depth in np.linspace(.032,.029,12):
                arm = np.array([.019,.019,depth])
                poses = [np.r_[DRIVER['CENTER']+sign*arm,0,0,0,1] for sign in (1,-1)]
                twists = [np.array([0,0,-sign*.06,0,0,0]) for sign in (1,-1)]
                DRIVER['place_pads'](ex,poses,twists)
                ex.step()
                self.assertEqual(ex.object_states()['cube.solved'],1)
                count = ex.solver.mj_data.ncon if device == 'cpu' else ex.solver.mjw_data.nacon.numpy()[0]
                contacts = max(contacts,count)
            self.assertGreater(contacts,0)
            for face in FACES:
                ex.reset()
                rest = ex.state_0.body_q.numpy()[:26,:3].copy()
                axis = np.array(FACE_AXES[FACES.index(face)][0])
                arm = rest - DRIVER['CENTER']
                layer = arm @ axis > .01
                moving = []
                def record(i):
                    st = ex.object_states()
                    if st['cube.face'] >= 0:
                        moving.append((st['cube.face'], st['cube.angle']))
                        expected = rest.copy()
                        expected[layer] = DRIVER['CENTER'] + Rotation.from_rotvec(axis*st['cube.angle']).apply(arm[layer])
                        np.testing.assert_allclose(ex.state_0.body_q.numpy()[:26,:3], expected, rtol=0, atol=1e-7)
                DRIVER['push'](ex, face, observe=record)
                st = ex.object_states()
                self.assertEqual({f for f,_ in moving}, {FACES.index(face)}, face)
                self.assertLess(min(a for _,a in moving), -1.3, face)
                self.assertEqual((st['cube.solved'],st['cube.face']), (0,-1),face)
                self.assertEqual(sum(st[f'cube.cubie_{i}'] != i for i in range(26)), 8,face)
                rest[layer] = DRIVER['CENTER'] + np.outer(arm[layer] @ axis,axis) - np.cross(axis,arm[layer])
                np.testing.assert_allclose(ex.state_0.body_q.numpy()[:26,:3],rest,atol=1e-6)
            ex.reset()
            for face,sense in [('R',-1),('U',-1),('R',1),('U',1)]:
                DRIVER['push'](ex, face, sense)
            self.assertEqual(colors(ex.object_states()), REFERENCE)
            ex.reset()
            for i in range(48):
                DRIVER['pads'](ex,'U',3*i/ex.config.control_hz,-1)
                ex.step()
            checkpoint = ex.capture_checkpoint()
            angle = ex.object_states()['cube.angle']
            self.assertTrue(-1.2 < angle < -.25, angle)
            def finish():
                trajectory = []
                for i in range(48,129):
                    DRIVER['pads'](ex,'U',3*i/ex.config.control_hz,-1)
                    ex.step()
                    trajectory.append(ex.state_0.body_q.numpy()[:26].copy())
                DRIVER['pads'](ex,'U',0,-1,parked=True)
                ex.step(100)
                return ex.object_states(), np.asarray(trajectory)
            expected,poses = finish()
            ex.restore_checkpoint(checkpoint)
            before = ex.state_0.body_q.numpy()[:26].copy()
            DRIVER['pads'](ex,'R',.06,-1)
            ex.step()
            self.assertEqual(ex.object_states()['cube.face'],0)
            locked = before[:,2] < DRIVER['CENTER'][2] + .01
            np.testing.assert_array_equal(ex.state_0.body_q.numpy()[:26][locked],before[locked])
            ex.restore_checkpoint(checkpoint)
            actual,replay = finish()
            self.assertEqual(actual, expected)
            np.testing.assert_array_equal(poses,replay)
        finally:
            ex.close()

    def test_cpu(self):
        self.run_pushes('cpu')

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda(self):
        self.run_pushes('cuda:0')

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda_graph_parity(self):
        scene, _ = load_project(EXAMPLE / 'scene.json')
        cache = Path(os.environ.get('ARS_CACHE_ROOT') or artifact_home()['path'] / 'cache')
        ex_g = compile_scene(scene, device='cuda:0', use_cuda_graph=True, cache=cache, checkpoints=True)
        ex_e = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=cache)
        self.addCleanup(ex_g.close)
        self.addCleanup(ex_e.close)
        self.assertTrue(ex_g.captured)
        for i in range(60):
            for ex in (ex_g, ex_e):
                DRIVER['pads'](ex, 'U', 3 * i / scene.control_hz, -1)
                ex.step()
        self.assertEqual(ex_g.steps_replayed, 60)
        self.assertEqual(ex_g.steps_eager, 0)
        for field in ('body_q', 'body_qd', 'joint_q', 'joint_qd'):
            a, b = getattr(ex_g.state_0, field).numpy(), getattr(ex_e.state_0, field).numpy()
            scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
            self.assertLessEqual(float(np.max(np.abs(a - b) / scale)), 1e-6, field)
        self.assertAlmostEqual(ex_g.object_states()['cube.angle'], ex_e.object_states()['cube.angle'], delta=1e-6)
