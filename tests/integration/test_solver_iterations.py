"""The iteration cap of a scene that declares none: MuJoCo's own 100, so a pile of boxes settles (at 4 it explodes on
the CPU), and the one warning when a solve stops at the cap instead of its tolerance."""
from pathlib import Path
import unittest
import warnings

import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 'iteration limit'


def pile(**fields):
    """64 boxes of 6 cm in four layers, 15 mm apart, each layer shifted: they fall onto the edges of those below."""
    bodies = [dict(name=f'box{i}', position=[.07 * (i % 4) + .012 * (i // 16), .07 * (i // 4 % 4) + .009 * (i // 16),
                                             .04 + .075 * (i // 16)], half_extents=[.03] * 3) for i in range(64)]
    return SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=100, bodies=bodies, **fields))


class PileOfBoxes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id='solver-iterations', candidate_commit='0' * 40, repository=ROOT)

    def run_pile(self, config, steps, device='cpu'):
        """(fastest body speed in m/s, the iteration-limit warnings) over the control steps."""
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            execution = compile_scene(config, device=device, use_cuda_graph=False, cache=self.ctx.cache)
            try:
                speed = 0.
                for _ in range(steps):
                    execution.step()
                    speed = max(speed, float(abs(execution.state_0.body_qd.numpy()[:, :3]).max()))
                execution.settle()
            finally:
                execution.close()
        return speed, [str(w.message) for w in seen if LIMIT in str(w.message)]

    def test_default_pile_settles(self):
        speed, limit = self.run_pile(pile(), 60)
        self.assertLess(speed, 2.)
        self.assertEqual(limit, [])

    def test_cap_warns_once(self):
        _, limit = self.run_pile(pile(solver_iterations=4), 20)
        self.assertEqual(len(limit), 1, limit)
        self.assertRegex(limit[0], r'control step \d+ \(solver_iterations=4\).*Raise solver_iterations')

    def test_checkpoint_after_the_warning(self):
        with self.assertWarnsRegex(RuntimeWarning, LIMIT):
            execution = compile_scene(pile(solver_iterations=4), device='cpu', use_cuda_graph=False,
                                      cache=self.ctx.cache, checkpoints=True)
            try:
                execution.step(20)
                point = execution.capture_checkpoint()
                execution.step(2)
                execution.restore_checkpoint(point)
                self.assertEqual(execution.capture_checkpoint(), point)
            finally:
                execution.close()

    def test_cap_warns_once_on_cuda(self):
        wp.init()
        if not wp.get_cuda_device_count():
            self.skipTest('no CUDA device')
        _, limit = self.run_pile(pile(solver_iterations=4), 20, 'cuda:0')
        self.assertEqual(len(limit), 1, limit)


if __name__ == '__main__':
    unittest.main()
