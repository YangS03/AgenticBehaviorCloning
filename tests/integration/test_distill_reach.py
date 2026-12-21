"""End to end distillation (app.learning.distill) on a tiny 2-D reaching task: an analytic teacher, a student that sees
its own position plus a keypoint camera image of point and goal; the distilled student (bc, and dagger) beats a random
policy by a wide margin. CUDA when available (about a minute on a CPU core set of a quiet host)."""
import unittest

import torch

from ars.app.learning.distill.images import KeypointCameras, OnBodies
from ars.app.learning.distill.runner import Distiller
from ars.app.learning.distill.sources import DataSource
from ars.app.learning.distill.student import Student

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'


class Reach2D:
    """Point mass in [-1, 1]^2 reaching a random goal: action = velocity (clamped to [-1, 1]) x 0.1 per step; success
    within 0.08 of the goal; episodes end on success or after 40 steps. The teacher sees (position, goal); the student's
    proprioception is the position only, so it must find the goal in its image (or learn nothing useful)."""

    num_envs = 64
    max_episode_steps = 40
    aux_layout = [('goal', 2, 'value'), ('near', 1, 'binary')]

    def __init__(self, worlds=64, seed=0):
        self.num_envs = worlds
        self.g = torch.Generator(device=DEVICE).manual_seed(seed)
        self.reset()

    def _draw(self, n):
        return 1.6 * torch.rand((n, 2), generator=self.g, device=DEVICE) - .8

    def reset(self):
        self.p, self.goal = self._draw(self.num_envs), self._draw(self.num_envs)
        self.t = torch.zeros(self.num_envs, dtype=torch.long, device=DEVICE)

    def teacher_obs(self):
        return torch.cat((self.p, self.goal), 1)

    def proprio(self):
        return self.p.clone()

    def aux(self):
        near = ((self.p - self.goal).norm(dim=1, keepdim=True) < .2).float()
        return torch.cat((self.goal, near), 1)

    def body_q(self):
        """Two 'bodies' (point, goal) on the z = 0 plane, identity orientation: (W, 2, 7)."""
        q = torch.zeros((self.num_envs, 2, 7), device=DEVICE)
        q[:, 0, :2], q[:, 1, :2], q[..., 6] = self.p, self.goal, 1.
        return q

    def step(self, action):
        self.p = (self.p + .1 * action.clamp(-1, 1)).clamp(-1, 1)
        self.t += 1
        success = (self.p - self.goal).norm(dim=1) < .08
        done = success | (self.t >= self.max_episode_steps)
        n = int(done.sum())
        if n:
            self.p[done], self.goal[done] = self._draw(n), self._draw(n)
            self.t[done] = 0
        return done, success


def teacher(obs):
    p, goal = obs[:, :2], obs[:, 2:]
    return ((goal - p) / .1).clamp(-1, 1), torch.full_like(p, .2)



class DistillReachTests(unittest.TestCase):
    """End to end: an image student distilled from the analytic teacher beats a random policy by a wide margin."""

    def run_mode(self, mode, iterations=12):
        torch.manual_seed(0)
        env = Reach2D(worlds=64)
        cameras = KeypointCameras([dict(eye_box_m=[[0., -.05, 2.], [0., .05, 2.]], target_m=[0., 0., 0.])],
                                  [(0, [0., 0., 0.], [1., 0., 0.]), (1, [0., 0., 0.], [0., 1., 0.])],
                                  worlds=64, size=24, device=DEVICE, fov_deg=60., blob_px=6.)
        student = Student(dict(cameras=1, encoder='cnn', feature=32, history=2, hidden=[128, 128]), proprio=2,
                          actions=2, aux=Reach2D.aux_layout).to(DEVICE)
        source = DataSource({'mode': mode, 'decay': .5, 'warmup': 4}, worlds=64, device=DEVICE)
        runner = Distiller(env, teacher, student, source, dict(iterations=iterations, steps=40, updates=60, batch=128,
                                                               lr=1e-3, eval_every=iterations, capacity=100_000,
                                                               perturb=dict(at=5, steps=5, scale=1.)),
                           images=OnBodies(cameras, env.body_q), device=DEVICE)
        return runner.run()[-1]

    def test_student_beats_random(self):
        env = Reach2D(worlds=256, seed=1)
        won = torch.zeros(256, dtype=torch.bool, device=DEVICE)
        active = torch.ones(256, dtype=torch.bool, device=DEVICE)
        g = torch.Generator(device=DEVICE).manual_seed(0)
        for _ in range(env.max_episode_steps + 1):
            done, success = env.step(2 * torch.rand((256, 2), generator=g, device=DEVICE) - 1)
            won |= active & done & success
            active &= ~done
        random_rate = won.float().mean().item()
        for mode in ('bc', 'dagger'):
            with self.subTest(mode=mode):
                final = self.run_mode(mode)
                print(f'distill reach {mode}: success {final["success"]:.3f}, perturbed {final["success_perturbed"]:.3f}, '
                      f'random {random_rate:.3f}')
                self.assertGreater(final['success'], random_rate + .3, (final, random_rate))


if __name__ == '__main__':
    unittest.main()
