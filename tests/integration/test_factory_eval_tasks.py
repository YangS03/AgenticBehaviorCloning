"""The factory benchmark task: two arms under the control stack, the designated cameras, and a cap that only turning frees."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ars.base.tasks.definition import load_task

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT/'examples/benchmark/factory/bottle-cap'


class BottleCapTask(unittest.TestCase):
    def test_two_hands_limits_and_cameras(self):
        task = load_task(TASK/'task.json')
        self.assertEqual({arm: entry['robot'] for arm, entry in task.policy['arms'].items()}, {'left': 'left_arm', 'right': 'right_arm'})
        self.assertEqual([c.id for c in task.scene.camera_rig.cameras], ['wide', 'left_wrist', 'right_wrist'])
        self.assertEqual(task.start_state['objects'][0]['bodies'], ['reagent_bottle', 'bottle_cap'])
        with np.load(TASK/'expert.npz') as motion:
            actuators, knots = [str(a) for a in motion['actuators']], motion['knots']
        self.assertEqual(knots.shape[1], len(actuators))
        for robot in task.scene.model_robots:
            limits = json.loads((Path(robot.pack).parent/'part.json').read_text())['actuator_limits']
            driven = {a.split('/', 1)[1] for a in actuators if a.startswith(robot.name.removesuffix('_arm') + '/')}
            self.assertEqual(len(driven), 28)
            rows = limits if isinstance(limits, dict) else {row['actuator']: row for row in limits}
            self.assertEqual(driven - set(rows), set())
            self.assertTrue(all(rows[a]['max_speed']['value'] > 0 for a in driven))


class BottleCapThread(unittest.TestCase):
    """Without the robots: load the cap and the bottle with opposite wrenches and read the thread."""
    @classmethod
    def setUpClass(cls):
        from ars.base.project.loading import load_project
        from ars.base.sim.solvers import mujoco_solver
        from ars.world.scene.compiler import compile_scene
        scene = json.loads((TASK/'scene.json').read_text())
        scene['robots'] = []
        del scene['camera_rig']
        for entry in scene['objects']:
            entry.update({key: str((TASK/entry[key]).resolve()) for key in ('pack', 'source_root')})
        hdr = scene['lighting']['environment']
        hdr['hdr'] = str((TASK/hdr['hdr']).resolve())
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls.addClassCleanup(cls.tmp.cleanup)
        path = Path(cls.tmp.name)/'scene.json'
        path.write_text(json.dumps(scene))
        cls.ex = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=Path(cls.tmp.name)/'cache')
        cls.addClassCleanup(cls.ex.close)
        model = mujoco_solver(cls.ex.solver).mj_model
        body = {part: next(i for i in range(model.nbody) if model.body(i).name.startswith(part)) for part in ('bottle_cap', 'reagent_bottle')}
        cls.pull = cls.turn = 0.

        def wrench(m, d):
            for part, sign in (('bottle_cap', 1), ('reagent_bottle', -1)):
                out = np.zeros(m.nv)
                mujoco.mj_applyFT(m, d, np.array([0, 0, sign*cls.pull]), np.array([0, 0, sign*cls.turn]), d.xipos[body[part]], body[part], out)
                d.qfrc_passive[:] += out
        mujoco.set_mjcb_passive(wrench)
        cls.addClassCleanup(mujoco.set_mjcb_passive, None)

    def load(self, pull=0., turn=0.):
        type(self).pull, type(self).turn = pull, turn
        self.ex.reset()
        self.ex.step(100)
        return self.ex.snapshot()['object_states']

    def test_a_straight_pull_does_not_free_the_cap(self):
        states = self.load(pull=180.)
        self.assertEqual((states['bottle_cap.engaged'], states['bottle_cap.unscrewed']), (1., 0.))
        self.assertAlmostEqual(states['bottle_cap.turns'], 1.25, delta=.02)

    def test_turning_frees_the_cap(self):
        self.assertAlmostEqual(self.load(turn=.08)['bottle_cap.turns'], 1.25, delta=.02)
        self.assertLess(self.load(turn=.15)['bottle_cap.turns'], .5)


if __name__ == '__main__':
    unittest.main()
