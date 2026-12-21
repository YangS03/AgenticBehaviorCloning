"""MuJoCo C steps it on CPU and readers such as ars.world.robots.ik.overlap run kinematics on the same CPU model on CUDA,
so both the solver data and a fresh kinematics pass on the model must place the box where it was moved."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

import mujoco
import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import StaticShape
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


class StaticSameframe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        if device == 'cpu':
            wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='static-sameframe', candidate_commit=HEAD, repository=ROOT)
        config = load_project(ROOT / 'tests/fixtures/franka-panda.json')[0]
        config = replace(config, statics=(StaticShape(name='box', kind='box', position=(0., 0., 0.), half_extents=(.05, .05, .05)),))
        cls.e = compile_scene(config, device=device, use_cuda_graph=False, cache=ctx.cache)
        cls.solver = getattr(cls.e.solver, 'rigid', cls.e.solver)
        shape = list(cls.e.model.shape_label).index('box')
        cls.geom = int(np.flatnonzero(cls.solver.mjc_geom_to_newton_shape.numpy()[0] == shape)[0])
        cls.compiled = int(cls.solver.mj_model.geom_sameframe[cls.geom])

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def placed(self):
        m = self.solver.mj_model
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.e.step()
        solved = self.solver.mj_data.geom_xpos if self.solver.use_mujoco_cpu else self.solver.mjw_data.geom_xpos.numpy()[0]
        return d.geom_xpos[self.geom].copy(), np.asarray(solved[self.geom], dtype=float)

    def test_moved_origin_static_follows_on_mujoco_c(self):
        self.assertEqual(self.compiled, 1)  # compiled in the world frame: the case MuJoCo C skipped
        for target in ([.6, .6, .05], [-.6, .6, .05]):
            self.e.set_static_position('box', target)
            for xpos in self.placed():
                np.testing.assert_allclose(xpos, target, atol=1e-6)
        self.e.reset()
        for xpos in self.placed():
            np.testing.assert_allclose(xpos, [0., 0., 0.], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
