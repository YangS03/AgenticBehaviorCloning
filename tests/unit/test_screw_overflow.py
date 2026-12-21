"""yam-screw on the shared RL env: MuJoCo-Warp's overflow flags are sticky (kernels only OR bits in), and
ScrewBackend.health() consumes them once per policy step, as the cable-tie backend does. One injected capacity overflow
in world 0 truncates that episode once (the spec's reward.fault 'truncate'); the reset world's next episode and the
neighbour world run clean. 2 worlds, CUDA."""
import unittest

import torch

if __package__:
    from . import test_screw_common as K
else:
    import test_screw_common as K

WHY = K.available()


@unittest.skipIf(WHY, WHY)
class ScrewOverflow(unittest.TestCase):
    def test_an_overflow_ends_one_episode_only(self):
        import warp as wp
        from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS
        bit = int(MUJOCO_CAPACITY_BITS) & -int(MUJOCO_CAPACITY_BITS)     # lowest capacity bit
        env, b = K.make_env(2)
        try:
            K.force_rows(env, [0, 0])        # the first row: the longest time limit of the set
            env.reset()
            env.pop_stats()
            zero = torch.zeros((2, env.num_actions), device=env.device)
            _, _, done, _ = env.step(zero)
            self.assertEqual(done.tolist(), [False, False])
            wp.to_torch(b.sim.dd.overflow)[0] = bit                           # world 0 overflows in the next step
            _, _, done, extras = env.step(zero)
            self.assertEqual(done.tolist(), [True, False])
            self.assertEqual(extras['time_outs'].tolist(), [True, False])    # truncated, not abnormal
            self.assertEqual(env._overflow.tolist(), [bit, 0])
            for _ in range(5):
                _, _, done, _ = env.step(zero)
                self.assertEqual(done.tolist(), [False, False])   # the reset world's next episode is not truncated again
                self.assertEqual(env._overflow.tolist(), [0, 0])
            self.assertEqual(env.pop_stats()['truncated_overflow'], 1)
            self.assertEqual(wp.to_torch(b.sim.dd.overflow).tolist(), [0, 0])  # consumed by health()
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
