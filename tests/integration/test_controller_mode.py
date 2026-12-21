"""The control mode of a robot pack chosen by the scene (`controller_mode`), on MuJoCo C (cpu) and MuJoCo-Warp (cuda:0).

One UR10e runs in the servo of its pack model, in `servoj` (a stiff position servo with a bounded integral part, a MuJoCo
<pid>) and in `direct_torque` (a soft torque PD): a target step, 1 kg at the tool and a wall in the way. Each measured
number is compared with the gains of the pack's controller.json. The default mode is the pack model to the byte."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

from ars.app.runtime.control.policy import controller_line
from ars.base.contracts.robots import controller
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
PACK, MODELS = ROOT / 'content/robots/arms/ur10e/manifest.json', ROOT / 'third_party/mujoco_menagerie'
RECORD = controller.load(PACK.parent)
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
ACTUATORS = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']


def gains(mode):
    return controller.chosen_mode(RECORD, JOINTS, mode)['joints']


class Arm:
    """A UR10e in a scene with one mode; angles are read and targets written in the order of JOINTS."""

    def __init__(self, folder, mode, device, *, wall=None, checkpoints=False):
        robot = dict(name='arm', pack=str(PACK), source_root=str(MODELS), **({} if mode is None else {'controller_mode': mode}))
        scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=4, contact_gap=0, solver_iterations=100, bodies=[], robots=[robot])
        if wall is not None:
            scene['statics'] = [dict(name='wall', kind='box', position=wall, half_extents=[.04, .04, .3])]
        path = Path(folder) / f'{mode}-{device[:4]}-{wall is not None}.json'
        path.write_text(json.dumps(scene))
        self.config, _ = load_project(path)
        self.execution = compile_scene(self.config, device=device, use_cuda_graph=False, cache=Path(folder) / 'cache', checkpoints=checkpoints)
        self.solver, self.model = self.execution.solver, self.execution.solver.mj_model
        self.binding = self.execution.model_bindings[0]
        find = lambda count, get, name: next(i for i in range(count) if get(i).name.endswith(name))
        joints = [self.model.joint(find(self.model.njnt, self.model.joint, j)) for j in JOINTS]
        self.q, self.v = [int(j.qposadr[0]) for j in joints], [int(j.dofadr[0]) for j in joints]
        self.actuators = [next(a for a in range(self.model.nu) if int(self.model.actuator_trnid[a, 0]) == j.id) for j in joints]
        self.home = self.read('qpos')[self.q]

    def read(self, field):
        data = self.solver.mj_data if self.solver.use_mujoco_cpu else self.solver.mjw_data
        value = getattr(data, field)
        return np.array(value if self.solver.use_mujoco_cpu else value.numpy()[0], float)

    def run(self, target, seconds):
        rows = []
        for _ in range(round(seconds * 100)):
            self.execution.robots.set_actuator_controls('arm', dict(zip(ACTUATORS, map(float, target))))
            self.execution.step()
            rows.append(self.read('qpos')[self.q])
        return np.array(rows)

    def load(self, torques):
        forces = self.execution.control.joint_f.numpy()
        forces[[self.binding.dofs[j] for j in JOINTS]] = torques
        self.execution.control.joint_f.assign(forces)


def tool(q):
    """(position, Jacobian of the height) of the tool of the pack model at the joint angles q."""
    with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
        model = mujoco.MjModel.from_xml_path(str(RobotManager(MODELS, tmp).prepare(PACK).xml))
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    jacobian, site = np.zeros((3, model.nv)), model.site('attachment_site').id
    mujoco.mj_jacSite(model, data, jacobian, None, site)
    return data.site_xpos[site].copy(), jacobian[2]


class ControllerMode(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def arm(self, mode, device, **options):
        arm = Arm(self.folder, mode, device, **options)
        self.addCleanup(arm.execution.close)
        return arm

    def test_default_mode_is_the_pack_model(self):
        manager = RobotManager(MODELS, Path(self.folder) / 'cache')
        plain, named, stiff = (manager.prepare(PACK, controller_mode=mode) for mode in (None, 'model_pd', 'servoj'))
        self.assertEqual(plain.xml.read_bytes(), named.xml.read_bytes())
        self.assertEqual(plain.ir.sha256, named.ir.sha256)
        self.assertNotIn('controller_mode', plain.ir.source)
        self.assertNotEqual(plain.xml.read_bytes(), stiff.xml.read_bytes())
        self.assertNotIn('controller_mode', json.dumps(self.arm(None, 'cpu').config.to_dict()))

    def test_unknown_and_unusable_modes(self):
        manager = RobotManager(MODELS, Path(self.folder) / 'cache')
        with self.assertRaisesRegex(ValueError, r"'servoL' is not in controller.json; this robot has model_pd \(mit_pd\), servoj \(position_servo\)"):
            manager.prepare(PACK, controller_mode='servoL')
        with self.assertRaisesRegex(ValueError, 'has no controller.json'):
            controller.chosen_mode(None, JOINTS, 'servoj')
        without = json.loads(json.dumps(RECORD))
        del without['modes']['servoj']['kp']
        with self.assertRaisesRegex(ValueError, 'recorded without kp and kd'):
            controller.chosen_mode(without, JOINTS, 'servoj')

    def test_a_composed_robot_takes_modes_by_part(self):
        data = controller.composed([('left_', RECORD), ('right_', RECORD)])
        joints = [side + j for side in ('left_', 'right_') for j in JOINTS]
        self.assertEqual(list(controller.chosen_mode(data, joints, 'servoj')['joints']), joints)
        mode = controller.chosen_mode(data, joints, {'right_': 'direct_torque'})
        self.assertEqual(list(mode['joints']), joints[6:])
        with self.assertRaisesRegex(ValueError, "this robot has \\['left_', 'right_'\\]"):
            controller.chosen_mode(data, joints, {'middle_': 'servoj'})

    def behaviour(self, device):
        kp = {mode: np.array([row['kp'] for row in gains(mode).values()]) for mode in ('servoj', 'direct_torque')}
        kp['model_pd'] = np.full(6, 5000.)
        sag, delay = {}, {}
        for mode in ('model_pd', 'servoj', 'direct_torque'):
            with self.subTest(mode=mode, device=device):
                arm = self.arm(mode, device)
                step = arm.home + [.01, 0., 0., 0., 0., .01]
                path = arm.run(step, 2.)
                np.testing.assert_allclose(path[-1], step, atol=2e-4)
                delay[mode] = next(i for i, q in enumerate(path) if q[0] > arm.home[0] + .0063) / 100
                torque = 9.81 * -tool(step)[1]          # 1 kg at the tool
                arm.load(torque)
                sag[mode] = arm.run(step, 4.)[-1] - step
                expected = np.zeros(6) if mode == 'servoj' else torque / kp[mode]
                np.testing.assert_allclose(sag[mode], expected, atol=2e-4 + .06 * np.abs(expected).max())
        self.assertGreater(np.abs(sag['direct_torque']).max(), 5e-3)
        self.assertLess(delay['servoj'], .08)
        return sag, delay

    def blocked(self, device):
        """A wall stops the arm: the integral part stays inside its limit, the actuator inside the torque limit."""
        start = tool(self.arm('servoj', device).home)[0]
        radius = np.array([-start[1], start[0], 0.]) / np.hypot(*start[:2])    # direction of a positive pan
        arm = self.arm('servoj', device, wall=(start + .16 * radius).tolist())
        row = gains('servoj')['shoulder_pan_joint']
        target = arm.home + [.6, 0., 0., 0., 0., 0.]
        arm.run(target, 2.)
        pan, error = arm.actuators[0], target[0] - arm.read('qpos')[arm.q[0]]
        integral = row['ki'] * arm.read('act')[int(arm.model.actuator_actadr[pan])]
        self.assertGreater(error, .2)
        self.assertGreaterEqual(integral, row['integral_limit'] * .9999)       # full, and bounded: MuJoCo stops it one step late
        self.assertLess(integral, row['integral_limit'] + row['ki'] * .6 / 400)
        self.assertLessEqual(abs(arm.read('actuator_force')[pan]), 330.01)
        back = arm.run(arm.home, 1.5)[-1] - arm.home     # and it leaves the wall without a long unwinding
        self.assertLess(np.abs(back).max(), 2e-3)
        return error, integral

    def states(self, device):
        arm = self.arm('servoj', device, checkpoints='boundaries')
        target = arm.home + [.2, 0., .1, 0., 0., 0.]
        arm.run(target, .3)
        self.assertGreater(np.abs(arm.read('act')).max(), 1e-3)
        checkpoint = arm.execution.capture_checkpoint()
        first = arm.run(target, .4)
        arm.execution.restore_checkpoint(checkpoint)
        np.testing.assert_array_equal(arm.run(target, .4), first)
        arm = self.arm('servoj', device)
        fresh = arm.run(target, .4)
        arm.execution.reset()
        np.testing.assert_array_equal(arm.run(target, .4), fresh)

    def test_the_policy_is_told_the_mode(self):
        from ars.world.robots.tcp import descriptors
        row = descriptors(self.arm('servoj', 'cpu').execution)[0]
        line = controller_line(row['controller_mode'])
        self.assertTrue(line.startswith('servoj (position_servo): torque = kp (target - q)'), line)
        self.assertIn('integral limit 40 40 40', line)
        self.assertNotIn('controller_mode', descriptors(self.arm(None, 'cpu').execution)[0])

    def test_cpu(self):
        self.behaviour('cpu')
        self.blocked('cpu')
        self.states('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        self.behaviour('cuda:0')
        self.blocked('cuda:0')
        self.states('cuda:0')


if __name__ == '__main__':
    unittest.main()
