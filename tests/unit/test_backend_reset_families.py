"""One generated reach row passes the physical checks and is consumable by the shared RLEnv."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .tie_support import RESETS, cuda_device, tie_module
else:
    from tie_support import RESETS, cuda_device, tie_module


@unittest.skipUnless(RESETS.exists() and cuda_device(), 'requires CUDA and the cable-tie reset fixture')
class BackendResetFamilies(unittest.TestCase):
    def test_reach_through_the_shared_env(self):
        from ars.app.learning.init_state.backend_families import build
        from ars.app.learning.tasks.goal.env import ResetSet
        task = tie_module('backend')
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as root:
            out = Path(root) / 'generated'
            backend = task.FlexTieBackend(worlds=1, device='cuda:0', config={'hold_worlds': 1})
            try:
                families = dict(reach_anywhere=dict(count=1, random_fraction=0, region_m=[.254,-.004,.264,.004],
                                                     surface_z_m=.0001, tcp_box_m=[[.24,.08,.10],[.26,.10,.12]]))
                result = build(backend, RESETS/'reset_set.json', out, families, arm='left', objects=['tie'],
                               approach=[0,0,1], pad_geoms=['left__left_pad','left__right_pad'], attempts=20)
                self.assertEqual(result['families']['reach_anywhere']['count'], 1)
            finally:
                backend.close()
            reset_set = ResetSet(out/'reset_set.json', 'cuda:0')
            env = task.make_env(reset_set, worlds=1, device='cuda:0', gamma=.99, config={'hold_worlds': 1})
            try:
                row = env.backend.reset_row()
                with np.load(out/'states.npz') as stored:
                    for name in env.backend.columns:
                        with self.subTest(name=name):
                            np.testing.assert_allclose(row[name], stored[name][0], rtol=0, atol=1e-6)
            finally:
                env.close()
