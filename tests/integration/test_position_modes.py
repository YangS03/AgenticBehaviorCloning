"""The position mode of the arms whose maker publishes no loop gains (`servoj`, `ServoJ`, `position`), on MuJoCo C.

The gains come from the tracking delay in the record, so that is what each arm is measured against: the lag behind a moving
target, no visible error with 1 kg at the tool, and a bounded integral part when the arm is held. All at the verified time
step of the pack."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ars.base.contracts.robots import controller
from ars.base.project.loading import load_project
from ars.world.robots.actuators.mode import driven
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
ARMS = {'ur3': 'servoj', 'ur5': 'servoj', 'elite-cs66': 'servoj', 'dobot-nova2': 'ServoJ', 'sawyer': 'position'}


class Arm:
    def __init__(self, folder, name, mode):
        import mujoco
        self.mujoco, pack = mujoco, ROOT / 'content/robots/arms' / name
        manifest = json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))
        source = pack if manifest.get('source') == 'local_robot' else ROOT / 'third_party/mujoco_menagerie'
        step = json.loads((pack / 'part.json').read_text(encoding='utf-8'))['properties']['verified_timestep_s']['value']
        self.hz = 100
        path = Path(folder) / f'{name}.json'
        path.write_text(json.dumps(dict(
            schema_version=1, solver='mujoco', control_hz=self.hz, substeps=max(1, round(1 / self.hz / step)), solver_iterations=100, bodies=[], ground_height=-10,
            robots=[dict(name='arm', pack=str(pack / 'manifest.json'), source_root=str(source), controller_mode=mode)])), encoding='utf-8')
        self.execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=Path(folder) / 'cache')
        self.model, self.data = self.execution.solver.mj_model, self.execution.solver.mj_data
        pick = lambda full, names: max((n for n in names if full.endswith(n)), key=len)     # the compiled names carry a prefix
        by_joint, own = driven(self.model), self.execution.model_bindings[0].dofs
        self.actuators = list(by_joint.values())
        joints = [self.model.joint(name) for name in by_joint]
        self.joints = [pick(name, own) for name in by_joint]
        inputs = {index: name for name, index in self.execution.model_bindings[0].actuators.items()}
        self.names = [inputs[a] for a in self.actuators]
        self.q, self.v = [int(j.qposadr[0]) for j in joints], [int(j.dofadr[0]) for j in joints]
        self.body = int(joints[-1].bodyid[0])
        self.home = np.array(self.data.qpos[self.q])
        rows = controller.chosen_mode(controller.load(pack), self.joints, mode)['joints']
        self.gain = lambda field: np.array([rows[j][field] for j in self.joints])
        self.delay = controller.load(pack)['modes'][mode]['tracking_delay_s']['value']

    def tick(self, target):
        self.execution.robots.set_actuator_controls('arm', dict(zip(self.names, map(float, target))))
        self.execution.step()
        return np.array(self.data.qpos[self.q])

    def weight(self, kilograms):
        """Joint torques of a mass at the last link."""
        jacobian = np.zeros((3, self.model.nv))
        self.mujoco.mj_jacBody(self.model, self.data, jacobian, None, self.body)
        return -9.81 * kilograms * jacobian[2, self.v]

    def load(self, torques):
        binding, forces = self.execution.model_bindings[0], self.execution.control.joint_f.numpy()
        forces[[binding.dofs[j] for j in self.joints]] = torques
        self.execution.control.joint_f.assign(forces)


class PositionModes(unittest.TestCase):
    def test_delay_load_and_bounded_integral(self):
        for name, mode in ARMS.items():
            with self.subTest(robot=name), tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
                arm = Arm(folder, name, mode)
                self.addCleanup(arm.execution.close)
                # a ramp of 0.1 rad/s on every joint in turn has the lag of the record
                target, lags = arm.home.copy(), []
                for joint in range(len(arm.q)):
                    sign, behind = -1. if target[joint] > 0 else 1., []
                    for _ in range(arm.hz // 2):
                        target[joint] += sign * .1 / arm.hz
                        behind.append(sign * (target[joint] - arm.tick(target)[joint]) / .1)
                    lags.append(max(behind))
                    for _ in range(arm.hz // 2):
                        arm.tick(target)
                print(name, 'lag', np.round(lags, 3), flush=True)
                # the largest lag, before the integral part takes it away
                self.assertLess(max(lags), 1.2 * arm.delay)
                self.assertGreater(min(lags), .5 * arm.delay)
                for _ in range(arm.hz * 2):
                    q = arm.tick(target)
                rest = np.abs(q - target).max()
                torque = arm.weight(1.)
                arm.load(torque)
                for _ in range(arm.hz * 3):
                    q = arm.tick(target)
                sag = np.abs(q - target)
                beyond = np.maximum(np.abs(torque) - arm.gain('integral_limit'), 0) / arm.gain('kp')   # what the integral part may not carry
                print(name, 'rest', rest, 'sag', sag.max(), 'beyond', beyond.max(), flush=True)
                self.assertLess(rest, 5e-4)
                self.assertLess((sag - beyond).max(), 5e-4)
                # held away from its target: the integral part stays at its limit
                arm.load(np.zeros(len(arm.q)))
                push = np.zeros(len(arm.q)); push[0] = -.9 * arm.model.actuator_forcerange[arm.actuators[0], 1]
                arm.load(push)
                away = max(abs(target[0] - arm.tick(target)[0]) for _ in range(arm.hz * 3))
                address = int(arm.model.actuator_actadr[arm.actuators[0]])
                integral = arm.gain('ki')[0] * arm.data.act[address]
                self.assertGreaterEqual(integral, arm.gain('integral_limit')[0] * .9999)
                self.assertLess(integral, arm.gain('integral_limit')[0] + 1.01 * arm.gain('ki')[0] * away * arm.model.opt.timestep)   # MuJoCo stops it one step late
                self.assertTrue(np.isfinite(arm.data.qpos).all())


if __name__ == '__main__':
    unittest.main()
