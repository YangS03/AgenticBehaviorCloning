"""A spinning shard in free flight keeps its horizontal COM velocity."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2] / 'examples/articulated/special-objects/brittle-egg/scene.json'


class ShardFlight(unittest.TestCase):
    def test_horizontal_momentum(self):
        with tempfile.TemporaryDirectory() as tmp:
            ex = compile_scene(load_project(SCENE)[0], device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                               use_cuda_graph=False, cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp)))
            self.addCleanup(ex.close)
            ex._rebuild(ex.geometry.divide('egg', sites=[[-.02, 0., 0.], [.02, 0., 0.]]))
            # Separate the halves before spinning them, so neither can receive a contact impulse.
            q = ex.state_0.joint_q.numpy()
            q[0] -= .2
            q[7] += .2
            ex.robots.apply_carry([(0, q)], velocities=[(0, [0., 0., 0., 0., 500., 0.] * 2)])
            for _ in range(5):
                ex.step()
                np.testing.assert_allclose(ex.state_0.body_qd.numpy()[:, :2], 0., atol=1e-4)
