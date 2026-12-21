"""SGS RL playground smoke run for the rod and nut examples (gear is test_playground_sgs_rl; the pipeline is identical, only
the scene differs; the gate selects this module only when sgs-rod or sgs-nut changes): scene + expert trial 0 (CPU), a small trajectory reset
set, expert-state rows merged in as the profile says, 2 PPO iterations on 16 worlds through the shared SGS trainer with injected
guard faults, one deterministic evaluation (one-shot evaluation) and a 1-iteration resume. CUDA + rsl_rl. Several minutes.
"""
import unittest

import importlib.util

from _sgs_rl import LEGACY, SgsRlExample, cuda, script


@unittest.skipUnless(cuda(), 'CUDA unavailable')
@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class SgsRlMoreSmoke(SgsRlExample, unittest.TestCase):
    BUILDER = [script('build_resets', LEGACY)]  # the SGS recipe's own reset builder (patches in spawned workers)

    def test_rod(self):
        self.example('rod')

    def test_nut(self):
        self.example('nut')


if __name__ == '__main__':
    unittest.main()
