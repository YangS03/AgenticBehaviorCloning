"""Motion tracking building blocks without physics: quaternion helpers, the clip set and goal window, the SuperMimic
state representation, normalizer and actor checkpoint round trip. Physics parity with mjlab is checked by
examples/playground/g1-tracking/sim2sim.py."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ars.app.learning.mbrl.actor import Actor, Normalizer
from ars.app.learning.mbrl.representation import rep_state
from ars.app.learning.tasks.motion_tracking import quat
from ars.app.learning.tasks.motion_tracking.motion import GOAL_FRAMES, GOAL_STRIDE, MotionSet

JOINTS = ['a_joint', 'b_joint']


def random_quat(n, generator):
    q = torch.randn(n, 4, generator=generator)
    return q / q.norm(dim=-1, keepdim=True)


def write_clip(path, frames, offset):
    t = np.arange(frames, dtype=np.float32)[:, None]
    half = (0.01 * t[:, 0] + offset) / 2
    np.savez(path, fps=np.float32(50), joint_names=np.array(JOINTS),
             root_pos_w=np.concatenate([t * 0.02, t * 0 + offset, t * 0 + 0.8], 1),
             root_quat_w=np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], 1),
             root_lin_vel_w=np.zeros((frames, 3), np.float32), root_ang_vel_w=np.zeros((frames, 3), np.float32),
             joint_pos=np.concatenate([t, -t], 1) + offset, joint_vel=np.ones((frames, 2), np.float32))


class Quaternions(unittest.TestCase):
    def test_apply_mul_matrix_agree(self):
        g = torch.Generator().manual_seed(0)
        a, b, v = random_quat(64, g), random_quat(64, g), torch.randn(64, 3, generator=g)
        torch.testing.assert_close(quat.apply(quat.mul(a, b), v), quat.apply(a, quat.apply(b, v)), atol=1e-5, rtol=0)
        torch.testing.assert_close(quat.apply(a, v), (quat.matrix(a) @ v[..., None])[..., 0], atol=1e-5, rtol=0)
        torch.testing.assert_close(quat.apply_inverse(a, quat.apply(a, v)), v, atol=1e-5, rtol=0)
        torch.testing.assert_close(quat.wxyz(quat.xyzw(a)), a)

    def test_rot6d_euler_yaw_angle(self):
        q = quat.from_euler(torch.tensor(0.), torch.tensor(0.), torch.tensor(math.pi / 2))
        torch.testing.assert_close(quat.rot6d(q), torch.tensor([0., -1., 1., 0., 0., 0.]), atol=1e-6, rtol=0)
        tilted = quat.mul(q, quat.from_euler(torch.tensor(0.3), torch.tensor(-0.2), torch.tensor(0.)))
        torch.testing.assert_close(quat.angle_between(quat.yaw(tilted), q), torch.tensor(0.), atol=1e-6, rtol=0)
        self.assertAlmostEqual(quat.angle_between(q, torch.tensor([1., 0., 0., 0.])).item(), math.pi / 2, places=5)


class Motions(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.files = [Path(self.folder.name) / 'one.npz', Path(self.folder.name) / 'two.npz']
        write_clip(self.files[0], 30, 0.)
        write_clip(self.files[1], 12, 1.)

    def tearDown(self):
        self.folder.cleanup()

    def test_clip_layout_and_window(self):
        mo = MotionSet(self.files, JOINTS, 'cpu')
        self.assertEqual((mo.frames, mo.names, mo.fps), (42, ['one', 'two'], 50.))
        self.assertEqual(mo.ends.tolist(), [30, 42])
        self.assertEqual(mo.clip_of(torch.tensor([0, 29, 30, 41])).tolist(), [0, 0, 1, 1])
        window = mo.goal_window(torch.tensor([0, 20, 31]))
        self.assertEqual(window[0].tolist(), [min(k * GOAL_STRIDE, 29) for k in range(GOAL_FRAMES)])
        self.assertEqual(window[1].tolist(), [min(20 + k * GOAL_STRIDE, 29) for k in range(GOAL_FRAMES)])
        self.assertEqual(window[2].tolist(), [min(31 + k * GOAL_STRIDE, 41) for k in range(GOAL_FRAMES)])

    def test_goal_relative_to_the_robot_root(self):
        mo = MotionSet(self.files, JOINTS, 'cpu')
        t = torch.tensor([3, 33])
        content, rel_pos, rel_ori = mo.goal(t, mo.root_pos_w[t], mo.root_quat_w[t])
        self.assertEqual((content.shape, rel_pos.shape, rel_ori.shape), ((2, GOAL_FRAMES * 4), (2, GOAL_FRAMES * 3),
                                                                         (2, GOAL_FRAMES * 6)))
        torch.testing.assert_close(content[:, :4], torch.cat([mo.joint_pos[t], mo.joint_vel[t]], -1))
        torch.testing.assert_close(rel_pos[:, :3], torch.zeros(2, 3))
        torch.testing.assert_close(rel_ori[:, :6], torch.tensor([[1., 0., 0., 1., 0., 0.]] * 2), atol=1e-6, rtol=0)

    def test_joint_names_must_match(self):
        with self.assertRaises(ValueError):
            MotionSet(self.files, list(reversed(JOINTS)), 'cpu')


class SuperMimicParts(unittest.TestCase):
    def test_rep_state_in_the_root_frame(self):
        q = quat.from_euler(torch.tensor([0.]), torch.tensor([0.]), torch.tensor([math.pi / 2]))
        full = torch.cat([torch.tensor([[0., 0., 0.7]]), q, torch.zeros(1, 2), torch.tensor([[1., 0., 0.]]),
                          torch.tensor([[0., 0., 2.]]), torch.ones(1, 2)], -1)
        out = rep_state(full)
        torch.testing.assert_close(out, torch.tensor([[0.7, 0., 0., -1., 0., -1., 0., 0., 0., 2., 0., 0., 1., 1.]]),
                                   atol=1e-6, rtol=0)

    def test_normalizer_running_moments(self):
        g = torch.Generator().manual_seed(1)
        a, b = torch.randn(50, 3, generator=g) * 2 + 1, torch.randn(70, 3, generator=g) - 3
        n = Normalizer(3)
        n.update(a)
        n.update(b)
        both = torch.cat([a, b])
        torch.testing.assert_close(n._mean[0], both.mean(0), atol=1e-5, rtol=0)
        torch.testing.assert_close(n._std[0], both.std(0, unbiased=False), atol=1e-5, rtol=0)
        self.assertEqual(int(n.count), 120)

    def test_actor_checkpoint_round_trip(self):
        actor = Actor(5, {'motion': 7}, 2, latent_dim=4, hidden_dims=(8,), history_length=2)
        config = dict(obs_dim=5, goal_dims={'motion': 7}, action_dim=2, latent_dim=4, hidden_dims=[8], history_length=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'actor.pt'
            torch.save({'state_dict': actor.state_dict(), 'config': config}, path)
            loaded = Actor.load(path)
        history, goal = torch.randn(3, 2, 5), torch.randn(3, 7)
        torch.testing.assert_close(loaded(history, goal), actor.eval()(history, goal))


if __name__ == '__main__':
    unittest.main()
