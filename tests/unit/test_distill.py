"""app.learning.distill: frame ring (commit, history), data-source modes, losses and student shapes. The end-to-end
distillation on a tiny 2-D reaching task is tests/integration/test_distill_reach.py."""
import math
import unittest

import torch

from ars.app.learning.distill.buffer import FrameRing
from ars.app.learning.distill.losses import action_loss, aux_loss, gaussian_kl
from ars.app.learning.distill.sources import DataSource
from ars.app.learning.distill.student import Student


class FrameRingTests(unittest.TestCase):
    def ring(self, capacity=40, worlds=2):
        return FrameRing(capacity, worlds, {'x': ((), torch.float32)}, 'cpu')

    def test_delayed_commit_keeps_only_kept_episodes(self):
        ring = self.ring()
        for t in range(3):
            ring.add({'x': torch.tensor([t, 10. + t])})
        self.assertEqual(len(ring), 0)                                   # nothing committed before episodes end
        ring.end(torch.tensor([True, True]), torch.tensor([True, False]))
        self.assertEqual(len(ring), 3)
        self.assertEqual(sorted(ring.data['x'][ring.valid].tolist()), [0., 1., 2.])

    def test_history_stops_at_episode_start(self):
        ring = self.ring()
        for t in range(2):
            ring.add({'x': torch.tensor([t, 10. + t])})
        ring.end(torch.tensor([True, False]), torch.tensor([True, True]))  # world 0: episode of 2 frames
        for t in range(2, 5):
            ring.add({'x': torch.tensor([t, 10. + t])})
        ring.end(torch.tensor([True, True]), torch.tensor([True, True]))
        # world 0's second episode: frames 2, 3, 4 at slots 4, 6, 8; history of 5 for its last frame
        slots = ring.history(torch.tensor([8]), 5)
        self.assertEqual(ring.data['x'][slots].tolist(), [[2., 2., 2., 3., 4.]])
        # world 1: one episode of 5 frames, history of its last frame is the whole episode
        self.assertEqual(ring.data['x'][ring.history(torch.tensor([9]), 5)].tolist(), [[10., 11., 12., 13., 14.]])

    def test_overwritten_frames_leave_the_ring(self):
        ring = self.ring(capacity=4, worlds=2)
        for t in range(2):
            ring.add({'x': torch.tensor([t, t])})
        ring.end(torch.tensor([True, True]), torch.tensor([True, True]))
        self.assertEqual(len(ring), 4)
        ring.add({'x': torch.tensor([9., 9.])})                       # overwrites step 0, uncommitted
        self.assertEqual(len(ring), 2)
        batch = ring.sample(16, 3)['x']
        self.assertTrue(((batch == 1.) | (batch == 0.)).all())       # step 1's history falls back within the episode

    def test_clear_is_fresh(self):
        ring = self.ring()
        ring.add({'x': torch.tensor([0., 0.])})
        ring.end(torch.tensor([True, True]), torch.tensor([True, True]))
        ring.clear()
        self.assertEqual(len(ring), 0)
        with self.assertRaises(RuntimeError):
            ring.sample(1, 2)


class DataSourceTests(unittest.TestCase):
    def test_modes(self):
        teacher_ = (torch.zeros(1000, 2), torch.ones(1000, 2))
        student = (torch.ones(1000, 2), torch.ones(1000, 2))
        done = torch.ones(1000, dtype=torch.bool)
        success = torch.arange(1000) % 2 == 0
        bc = DataSource({'mode': 'bc'}, worlds=1000, device='cpu')
        bc.begin(5, FrameRing(2000, 1000, {}, 'cpu'))
        action, driven = bc.act(teacher_, student)
        self.assertTrue(driven.all() and (action == 0).all())
        self.assertTrue(torch.equal(bc.keep(done, success), success))
        self.assertEqual(bc.reverse_weight(), 0.)

        warm = DataSource({'mode': 'dagger', 'warmup': 2, 'decay': .8}, worlds=10, device='cpu')
        self.assertEqual([warm.beta(i) for i in range(4)], [1., 1., 1., .8])   # bc warm start, then the decay
        self.assertEqual([warm.warm(i) for i in range(3)], [True, True, False])
        dagger = DataSource({'mode': 'dagger', 'warmup': 0, 'beta0': 1., 'decay': .5}, worlds=1000, device='cpu', seed=1)
        self.assertEqual([dagger.beta(i) for i in range(3)], [1., .5, .25])
        dagger.begin(1, FrameRing(2000, 1000, {}, 'cpu'))
        _, driven = dagger.act(teacher_, student)
        self.assertAlmostEqual(driven.float().mean().item(), .5, delta=.06)   # the beta-mixture drives
        self.assertTrue(dagger.keep(done, success).all())                       # the teacher labels every visited state

        opd = DataSource({'mode': 'opd', 'warmup': 2, 'forward_weight': .25}, worlds=1000, device='cpu')
        ring = FrameRing(2000, 1000, {'x': ((), torch.float32)}, 'cpu')
        ring.add({'x': torch.zeros(1000)})
        ring.end(done, done)
        opd.begin(1, ring)                                  # warm start: bc, aggregated
        self.assertEqual((opd.beta(), opd.reverse_weight(), len(ring)), (1., 0., 1000))
        self.assertTrue(torch.equal(opd.keep(done, success), success))
        opd.begin(2, ring)                                  # on-policy: student only, fresh buffer, reverse KL
        self.assertEqual((opd.beta(), opd.reverse_weight(), len(ring)), (0., .75, 0))
        action, driven = opd.act(teacher_, student)
        self.assertTrue((~driven).all() and (action == 1).all())

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            DataSource({'mode': 'gail'}, worlds=1, device='cpu')


class LossTests(unittest.TestCase):
    def test_gaussian_kl(self):
        mu, std = torch.tensor([[0., 1.]]), torch.tensor([[1., 2.]])
        self.assertAlmostEqual(gaussian_kl(mu, std, mu, std).item(), 0., places=6)
        # KL(N(0,1) || N(1,2)) = log 2 + (1 + 1) / 8 - 1/2 per dimension
        kl = gaussian_kl(torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1, 1), 2 * torch.ones(1, 1)).item()
        self.assertAlmostEqual(kl, math.log(2) + 2 / 8 - .5, places=6)
        a, b = (torch.zeros(1, 1), torch.ones(1, 1)), (torch.ones(1, 1), 2 * torch.ones(1, 1))
        self.assertAlmostEqual(action_loss(a, b, 0.).item(), gaussian_kl(*b, *a).item(), places=6)   # forward
        self.assertAlmostEqual(action_loss(a, b, 1.).item(), gaussian_kl(*a, *b).item(), places=6)   # reverse

    def test_aux(self):
        layout = [('pose', 2, 'value'), ('held', 1, 'binary')]
        total, parts = aux_loss({'pose': torch.zeros(4, 2), 'held': torch.zeros(4, 1)},
                                torch.tensor([[1., 1., 1.]]).expand(4, 3), layout)
        self.assertAlmostEqual(parts['pose'].item(), 1.)
        self.assertAlmostEqual(parts['held'].item(), math.log(2), places=5)
        self.assertAlmostEqual(total.item(), 1. + math.log(2), places=5)


class StudentTests(unittest.TestCase):
    def test_multi_camera_shapes(self):
        for trunk in ('per_camera', 'shared'):
            net = Student(dict(cameras=2, encoder='cnn', trunk=trunk, feature=32, history=5, hidden=[64, 64]),
                          proprio=7, actions=7, aux=[('board', 7, 'value'), ('held', 1, 'binary')])
            mean, std, aux = net(torch.zeros(3, 5, 7), torch.zeros((3, 5, 2, 3, 32, 32), dtype=torch.uint8))
            self.assertEqual((mean.shape, std.shape, aux['board'].shape, aux['held'].shape),
                             ((3, 7), (3, 7), (3, 7), (3, 1)))
            self.assertEqual(len(net.trunks), 2 if trunk == 'per_camera' else 1)

    def test_proprio_only(self):
        net = Student(dict(encoder='none', history=2, hidden=[16]), proprio=3, actions=2)
        mean, _, _ = net(torch.zeros(4, 2, 3))
        self.assertEqual(mean.shape, (4, 2))


if __name__ == '__main__':
    unittest.main()
