"""SceneConfig.solver_iterations: unset, the solver's own default (SolverInfo.iterations); the fingerprint holds the
value the scene runs at."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

from ars.base.contracts.physics.seam import MUJOCO_ITERATION_BIT
from ars.base.contracts.scene.config import SceneConfig

ROOT = Path(__file__).resolve().parents[2]


def scene(**fields):
    return SceneConfig.from_dict({**dict(schema_version=1, bodies=[dict(name='box', position=[0, 0, 1], half_extents=[.1] * 3)]),
                                  **fields})


class SolverIterations(unittest.TestCase):
    def test_each_solver_fills_in_its_own(self):
        for solver, iterations in (('mujoco', 100), ('xpbd', 4), ('vbd', 4)):
            fields = dict(solver=solver)
            if solver == 'vbd':
                fields = {**json.loads((ROOT / 'tests/fixtures/rope.json').read_text()), **fields}
                fields.pop('solver_iterations')
            config = scene(**fields)
            self.assertEqual(config.solver_iterations, iterations, solver)
            self.assertNotIn('solver_iterations', config._explicit_physics)
            self.assertEqual(config.sha256, scene(**fields, solver_iterations=iterations).sha256)
            self.assertEqual(config, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        self.assertEqual(scene(solver='mujoco', solver_iterations=None).solver_iterations, 100)

    def test_declared_value_wins(self):
        config = scene(solver='mujoco', solver_iterations=4)
        self.assertEqual((config.solver_iterations, replace(config, gravity=0.).solver_iterations), (4, 4))
        self.assertIn('solver_iterations', config._explicit_physics)
        self.assertNotEqual(config.sha256, scene(solver='mujoco').sha256)
        for wrong in (0, 2.5, True):
            with self.assertRaisesRegex(ValueError, 'solver_iterations: positive integer'):
                scene(solver='mujoco', solver_iterations=wrong)

    def test_iteration_bit_is_mujoco_warps(self):
        from mujoco_warp import OverflowType
        self.assertEqual(MUJOCO_ITERATION_BIT, int(OverflowType.ITERATIONS))


if __name__ == '__main__':
    unittest.main()
