"""MuJoCo 4 DC motors through ARS scenes on MuJoCo C (cpu) and MuJoCo-Warp (cuda:0), against the analytic motor.

Torque-speed: a voltage-driven geared wheel spins up from rest; every step's joint torque must lie on the DC motor
line gear * min(K (V - K gear w) / R, K I_max). Stall: the playground example's current-limited arm must settle at the
angle where gravity equals the rated joint torque, on both backends."""
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
K, R, V, GEAR, CURRENT = (.0302 * .030124) ** .5, .317, 24., 4.8, 10.   # maxon RE 40 148877, 10 A current limit
WHEEL = f"""<mujoco model="wheel"><worldbody><body name="hub"><geom type="box" size=".02 .02 .02" mass="1"/>
<body name="wheel"><joint name="axle" axis="0 0 1"/><geom type="cylinder" size=".05 .01" mass=".5"/></body></body></worldbody>
<actuator><dcmotor name="motor" joint="axle" gear="{GEAR}" motorconst="0.0302 0.030124" resistance="{R}" saturation="0 {CURRENT} 0"
 ctrlrange="-24 24"/></actuator><keyframe><key name="home"/></keyframe></mujoco>"""


def analytic(speed):
    return GEAR * min(K * (V - K * GEAR * speed) / R, K * CURRENT)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DCMotor(unittest.TestCase):
    def torque_speed(self, device):
        packs = load('ex_s1_fixtures', ROOT / 'tests/fixtures/ex_s1_fixtures.py')
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(packs.MODELS, {'t/wheel.xml': WHEEL}), patch.dict(packs.PACKS, {'wheel': ('t/wheel.xml', {'home': 'home'})}):
                fixture = packs.build(tmp)
            config = packs.scene(model_robots=[packs.instance(fixture, 'wheel', 'wheel', position=(0, 0, .5))],
                                 control_hz=500, mujoco_integrator='euler')
            ex = compile_scene(SceneConfig.from_dict(config), device=device, use_cuda_graph=False, cache=Path(tmp))
            try:
                rigid, dt = ex.solver, 1 / 500 / config['substeps']
                ex.robots.set_actuator_controls('wheel', {'motor': V})
                rows = []
                for _ in range(300):
                    ex.step()
                    qvel, qacc, qfrc = ((getattr(rigid.mj_data, f) for f in ('qvel', 'qacc', 'qfrc_actuator')) if rigid.use_mujoco_cpu
                                        else (getattr(rigid.mjw_data, f).numpy()[0] for f in ('qvel', 'qacc', 'qfrc_actuator')))
                    # Explicit Euler, no passive force: the last substep started at qvel - dt qacc.
                    rows.append((float(qvel[0] - dt * qacc[0]), float(qfrc[0])))
            finally:
                ex.close()
        speeds, torques = np.array(rows).T
        error = np.abs(torques - [analytic(w) for w in speeds]) / analytic(0)
        self.assertLess(error.max(), 1e-4)
        saturated = speeds < (V - R * CURRENT) / (K * GEAR)
        self.assertTrue(saturated.any() and (~saturated).any(), 'covers the current limit and the back-EMF line')
        self.assertAlmostEqual(speeds[-1] / (V / (K * GEAR)), 1., delta=1e-3)   # reaches the no-load speed

    def stall(self, device):
        run = load('dc_motor_example', ROOT / 'examples/mechanics/mujoco4-dc-motor/run.py')
        with tempfile.TemporaryDirectory() as tmp:
            report = run.run(tmp, device=device)
        self.assertLess(abs(report['dc']['stall_error_deg']), .2)
        self.assertAlmostEqual(report['dc']['motor_torque_Nm'], K * CURRENT, places=5)
        self.assertGreater(report['servo']['final_angle_deg'], 85)   # the force-unlimited servo lifts the same load
        self.assertGreater(report['servo']['joint_torque_Nm'], report['analytic']['joint_torque_limit'])
        return report

    def test_cpu(self):
        self.torque_speed('cpu')
        self.stall('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        self.torque_speed('cuda:0')
        cpu, cuda = self.stall('cpu'), self.stall('cuda:0')
        self.assertLess(abs(cpu['dc']['final_angle_deg'] - cuda['dc']['final_angle_deg']), 1e-3)


if __name__ == '__main__':
    unittest.main()
