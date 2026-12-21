"""Multi-world MuJoCo C (cpu_worlds, mujoco.batch): world i of an N-world CPU execution is bit-identical to a
single-world CPU execution given the same inputs.

Scene: the mujoco4-pid rig (a PID with slew and integral states and a position servo on a fixed stand, posed as a
mocap root) and a box falling onto the floor (contacts, solver warm start). Each world gets its own target; a reset of
one world leaves the others on their single-world trajectories and puts it back at the initial state with zeroed
PID integral."""
import importlib.util
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest

import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (.4, 1.0, 1.5)
STEPS, RESET_AT = 120, 80


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PID = load('pid_example', ROOT / 'examples/mechanics/mujoco4-pid/run.py')
PLASTIC = load('plasticity_example', ROOT / 'examples/mechanics/mujoco4-plasticity/run.py')


class CpuWorlds(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        path = PID.scene(self.tmp, camera=False)
        document = json.loads(path.read_text())
        document['bodies'] = [dict(name='box', position=[.45, 0, .3], half_extents=[.04, .04, .04], quaternion=[0, 0, 0, 1],
                                   density=500., friction=.5)]
        path.write_text(json.dumps(document))
        self.config, _ = load_project(path)

    def compile(self, **options):
        return compile_scene(self.config, device='cpu', use_cuda_graph=False, cache=self.tmp / 'cache', **options)

    @staticmethod
    def state(execution, world=None):
        q, qd = execution.state_0.joint_q.numpy(), execution.state_0.joint_qd.numpy()
        if world is None:
            return np.concatenate([q, qd])
        n, m = len(q) // execution.layout.count, len(qd) // execution.layout.count
        return np.concatenate([q[world * n:(world + 1) * n], qd[world * m:(world + 1) * m]])

    def single(self, target):
        execution = self.compile()
        try:
            rows = []
            for step in range(STEPS):
                execution.robots.set_actuator_controls('rig', {'pid': target if step >= 10 else 0., 'servo': target})
                execution.step()
                rows.append(self.state(execution))
            return np.array(rows)
        finally:
            execution.close()

    def test_worlds_match_single_world_runs(self):
        reference = [self.single(target) for target in TARGETS]
        execution = self.compile(num_worlds=len(TARGETS))
        try:
            solver = execution.solver
            self.assertEqual(type(solver).__name__, 'CpuWorldsSolverMuJoCo')
            pid = next(a for a in range(solver.mj_model.nu) if int(solver.mj_model.actuator_gaintype[a]) == 5)
            integral = int(solver.mj_model.actuator_actadr[pid]) + 1
            for step in range(STEPS):
                rows = np.array([[t if step >= 10 else 0., t] for t in TARGETS], np.float32)
                execution.set_controls(wp.array(rows, device='cpu'))
                execution.step()
                if step == RESET_AT:
                    self.assertTrue(np.all(solver.field('act')[:, integral] != 0))
                    execution.reset([1])
                    self.assertEqual(execution.world_steps, [step + 1, 0, step + 1])
                    self.assertEqual(solver.field('act')[1, integral], 0.)
                    np.testing.assert_array_equal(self.state(execution, 1)[:len(reference[1][0]) // 2],
                                                  execution._initial.joint_q.numpy()[:len(reference[1][0]) // 2])
                for world in (0, 2) if step >= RESET_AT else range(len(TARGETS)):
                    np.testing.assert_array_equal(self.state(execution, world), reference[world][step],
                                                  f'world {world} step {step}')
            self.assertGreater(np.abs(reference[0][-1] - reference[2][-1]).max(), .5)   # the worlds really differ
        finally:
            execution.close()


    def test_plastic_worlds(self):
        """Spring yields (plasticity solver under cpu_worlds): each world keeps its own plastic state, equal to a
        single-world run; resetting one world puts only its state back to the compiled rest."""
        (self.tmp / 'plastic').mkdir()
        config, _ = load_project(PLASTIC.scene(self.tmp / 'plastic', camera=False))
        depth = (1., .6)

        def drive(execution, worlds):
            for step in range(120):
                target = PLASTIC.press(step / PLASTIC.CONTROL_HZ)
                if worlds == 1:
                    execution.robots.set_actuator_controls('rig', {'press_plastic': target, 'press_elastic': target})
                else:
                    rows = np.array([[target * d, target * d] for d in depth], np.float32)
                    execution.set_controls(wp.array(rows, device='cpu'))
                execution.step()

        single = compile_scene(config, device='cpu', use_cuda_graph=False, cache=self.tmp / 'cache')
        try:
            rest = np.array(single.solver.mj_data.plastic)
            drive(single, 1)
            reference = np.array(single.solver.mj_data.plastic)
        finally:
            single.close()
        execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=self.tmp / 'cache', num_worlds=2)
        try:
            solver = execution.solver
            self.assertEqual(type(solver).__mro__[1].__module__, 'ars.world.physics.effects.mujoco.plasticity')
            drive(execution, 2)
            plastic = solver.field('plastic').copy()
            np.testing.assert_array_equal(plastic[0], reference)
            self.assertGreater(np.abs(plastic[0] - rest).max(), .05)
            self.assertGreater(np.abs(plastic[0] - plastic[1]).max(), .01)   # the shallower press yields less
            execution.reset([0])
            np.testing.assert_array_equal(solver.field('plastic')[0], rest)
            np.testing.assert_array_equal(solver.field('plastic')[1], plastic[1])
        finally:
            execution.close()


if __name__ == '__main__':
    unittest.main()
