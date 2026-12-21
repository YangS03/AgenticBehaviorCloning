"""SGS RL playground smoke run for the gear example (one representative of gear, rod, nut: the pipeline is identical, only
the scene differs; rod and nut are in test_playground_sgs_rl_more): scene + expert trial 0 (CPU), a small trajectory reset
set, expert-state rows merged in as the profile says, 2 PPO iterations on 16 worlds through the shared SGS trainer with injected
guard faults, one deterministic evaluation (one-shot evaluation) and a 1-iteration resume. CUDA + rsl_rl. Several minutes.
"""
import unittest

import importlib.util

from _sgs_rl import SgsRlExample, cuda


@unittest.skipUnless(cuda(), 'CUDA unavailable')
@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class SgsRlSmoke(SgsRlExample, unittest.TestCase):
    BUILDER = ['-m', 'ars']  # the generic `ars resets build`

    def test_gear(self):
        self.example('gear')


if __name__ == '__main__':
    unittest.main()
