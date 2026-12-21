"""MuJoCo 4 PID actuators through ARS scenes on MuJoCo C (cpu) and MuJoCo-Warp (cuda:0).

Tracking: the playground example's PID holds a 4 kg lever at the target where the same-gain position servo sags by
gravity moment / kp, its integral force equals the gravity moment, and its slew state ramps the step command at slewmax.
State: the slew and integral states are checkpointed (restore + replay is bit-identical) and a reset execution replays
a fresh one."""
import importlib.util
import math
from pathlib import Path
import os
import tempfile
import unittest

import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXAMPLE = load('pid_example', ROOT / 'examples/mechanics/mujoco4-pid/run.py')


class PIDActuator(unittest.TestCase):
    def tracking(self, device):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            report = EXAMPLE.run(tmp, device=device)
        pid, servo, expected = report['pid'], report['servo'], report['analytic']
        self.assertLess(abs(pid['error_deg']), .01)
        self.assertAlmostEqual(pid['integral_force_Nm'], expected['gravity_moment_Nm'], delta=.02)
        self.assertAlmostEqual(-math.radians(servo['error_deg']), expected['servo_sag_rad'], delta=1e-3)
        self.assertLessEqual(pid['peak_speed_rad_s'], expected['pid']['slewmax'] * 1.15)   # follows the slewed setpoint
        self.assertGreater(servo['peak_speed_rad_s'], 5 * expected['pid']['slewmax'])
        return report

    def states(self, device):
        """Checkpoint restore and reset reproduce the PID's slew and integral states."""
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            config, _ = load_project(EXAMPLE.scene(Path(tmp), camera=False))
            for checkpoints in ('boundaries', False):   # boundaries: save/restore between commands
                execution = compile_scene(config, device=device, use_cuda_graph=False, cache=Path(tmp) / 'cache',
                                          checkpoints=checkpoints)
                try:
                    self.replay(execution, checkpoints)
                finally:
                    execution.close()

    def replay(self, execution, checkpoints):
        rigid = execution.solver
        pid = next(a for a in range(rigid.mj_model.nu) if int(rigid.mj_model.actuator_gaintype[a]) == 5)
        adr = int(rigid.mj_model.actuator_actadr[pid])

        def state():
            fields = ('qpos', 'qvel', 'act')
            return np.concatenate([np.asarray(getattr(rigid.mj_data, f), np.float64) if rigid.use_mujoco_cpu else
                                   getattr(rigid.mjw_data, f).numpy()[0].astype(np.float64) for f in fields])

        def run(steps):
            rows = []
            for _ in range(steps):
                execution.robots.set_actuator_controls('rig', {'pid': EXAMPLE.TARGET, 'servo': EXAMPLE.TARGET})
                execution.step()
                rows.append(state())
            return np.array(rows)

        if checkpoints:
            run(80)
            act = state()[-rigid.mj_model.na:]
            self.assertNotEqual(act[adr + 1], 0.)                       # mid-lift: integral wound up
            self.assertLess(act[adr], EXAMPLE.TARGET)                   # slew state still ramping
            checkpoint = execution.capture_checkpoint()
            first = run(40)
            execution.restore_checkpoint(checkpoint)
            np.testing.assert_array_equal(run(40), first)
        else:
            fresh = run(60)
            execution.reset()
            np.testing.assert_array_equal(run(60), fresh)

    def test_cpu(self):
        self.tracking('cpu')
        self.states('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        cpu, cuda = self.tracking('cpu'), self.tracking('cuda:0')
        self.assertLess(abs(cpu['pid']['final_angle_deg'] - cuda['pid']['final_angle_deg']), 1e-3)
        self.states('cuda:0')


if __name__ == '__main__':
    unittest.main()
