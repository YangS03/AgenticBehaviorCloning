"""The simulated motors of a robot (world.physics.effects.mujoco.motors) on a real hand pack: off costs and changes nothing, the
heat follows the model equations, a hot motor loses current, a fault takes the torque until the enable request, and resets,
checkpoints, effort caps and the control stream treat the motor state like every other state."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from ars.base.contracts.robots import controller
from ars.base.contracts.robots.motor_state import ENABLE_FAULT_ACTIVE, ENABLE_OK, FIELDS
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.robots import ModelRobotInstance
from ars.world.physics.control.stack import ControlStack
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'content/robots/hands/wuji-hand-2-right'
IDLE = next(iter(controller.load(PACK)["thermal"]["idle_temperature"]["value"].values()))  # of the first joint
FINGER = 'r_index_finger_mcp_flex'
TOO_HOT, WARNING = 0x1003, 0x0002
COOLING = {'start_temperature_c': 101., 'ambient_c': 15.}  # too hot at the start, in a cool room so that the fault clears soon


def _config(motor_model):
    robot = ModelRobotInstance('hand', str(PACK / 'manifest.json'), digest(PACK / 'manifest.json'), str(PACK),
                               position=(0., 0., .5), motor_model=motor_model)
    return SceneConfig(bodies=(), robots=(), model_robots=(robot,), solver='mujoco', control_hz=50, substeps=8)


class MotorModel(unittest.TestCase):
    device = 'cpu'

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix='ars-motors-')
        cls.addClassCleanup(folder.cleanup)
        cls.cache = folder.name

    def scene(self, motor_model, *, faster=1., worlds=None, checkpoints=False):
        """A compiled hand; `faster` divides its heat capacities, so that minutes pass in seconds."""
        data = copy.deepcopy(controller.load(PACK))
        for name in ('heat_capacity', 'body_heat_capacity', 'winding_heat_capacity'):
            data['thermal'][name]['value'] /= faster
        with mock.patch.object(controller, 'load', lambda folder: data):
            e = compile_scene(_config(motor_model), device=self.device, use_cuda_graph=self.device != 'cpu', num_worlds=worlds, cache=self.cache,
                              checkpoints=checkpoints)
        self.addCleanup(e.close)
        return e, ControlStack.of(e)

    def close_hand(self, stack, fraction=.6):
        points = stack.joints('hand')
        lower, upper = points.lower_limits, points.upper_limits
        stack.set_joint_target('hand', {n: float(lo + fraction * (hi - lo)) for n, lo, hi in zip(points.names, lower, upper)})

    def push(self, e, joint, torque):
        """A steady outside torque on one joint: its servo has to hold against it."""
        binding = next(b for b in e.model_bindings if b.instance == 'hand' and b.world_id == 0)
        values = e.control.joint_f.numpy()
        values[binding.dofs[joint]] = torque
        e.control.joint_f.assign(values)

    def test_cool_motors_change_nothing(self):
        paths = []
        for motor_model in (None, {}):
            e, stack = self.scene(motor_model)
            self.assertEqual('motors' in [x.info.name for x in e.effects], motor_model is not None)
            self.assertEqual(stack.motor_state('hand') is None, motor_model is None)
            self.close_hand(stack)
            rows = []
            for _ in range(50):
                e.step()
                rows.append(e.state_0.joint_q.numpy().copy())
            paths.append(np.array(rows))
        np.testing.assert_array_equal(*paths)
        self.assertGreater(np.abs(paths[0][-1] - paths[0][0]).max(), .3)

    def test_heat_follows_the_equations(self):
        # The same equations integrated here in double precision from the reported currents; and the heat balance.
        e, stack = self.scene({}, faster=50.)
        self.push(e, FINGER, .5)
        spec, joints = stack.motor_spec('hand'), 20
        data = controller.load(PACK)
        value = lambda s, f: data[s][f]['value']
        r, share = value('motors', 'resistance'), value('thermal', 'neighbour_share')
        c, cb = value('thermal', 'heat_capacity') / 50., value('thermal', 'body_heat_capacity') / 50.
        near = np.zeros((joints, joints))
        for a, b in data['neighbours']:
            a, b = spec.joints.index(a), spec.joints.index(b)
            near[a, b] = near[b, a] = share
        near[np.diag_indices(joints)] = 1. - 1.5 * share
        x, s, made, lost, dt = np.zeros(joints), 0., 0., 0., 1. / 400.
        motors = stack.motors()
        for _ in range(400):  # 1 s
            e._block(1)
            heat = r * np.array(stack.motor_state('hand')['current_a']) ** 2
            flow = (x - s) / value('thermal', 'to_body')
            x, s, out = (x + dt * (near @ heat - flow) / c,
                         s + dt * (flow.sum() - s / value('thermal', 'body_to_ambient')) / cb, s / value('thermal', 'body_to_ambient'))
            made, lost = made + dt * (near @ heat).sum(), lost + dt * out
        state = stack.motor_state('hand')
        idle = np.array([value('thermal', 'idle_temperature')[j] for j in spec.joints])
        np.testing.assert_allclose(np.array(state['chip_temperature_c']) - idle, x, atol=2e-4)
        self.assertGreater(x[spec.joints.index(FINGER)], 1.)
        self.assertGreater(x[spec.joints.index('r_index_finger_mcp_abd')], .2)  # the neighbour warms with it
        stored = c * motors.state['joint_rise'].numpy().sum() + cb * motors.state['body_rise'].numpy().sum()
        self.assertAlmostEqual(stored + lost, made, delta=1e-4 * made)

    def test_hot_motor_loses_current(self):
        e, stack = self.scene({'start_temperature_c': 84.}, faster=30.)
        j = stack.motor_spec('hand').joints.index(FINGER)
        self.push(e, FINGER, 5.)  # more than the motor can hold
        e.step()
        first = stack.motor_state('hand')
        self.assertAlmostEqual(abs(first['current_a'][j]), 2., places=4)
        self.assertTrue(first['current_limit_active'][j])
        self.assertFalse(first['current_limit_active'][-1])
        e.step(100)
        state = stack.motor_state('hand')
        limit, temperature = state['current_limit_a'][j], state['chip_temperature_c'][j]
        self.assertGreater(temperature, 86.)
        self.assertAlmostEqual(limit, 2. + (temperature - 85.) / 10. * (.1 - 2.), delta=.02)
        self.assertAlmostEqual(abs(state['current_a'][j]), limit, delta=1e-4)
        self.assertAlmostEqual(state['torque_limit'][j], limit * .4136, delta=1e-4)
        self.assertEqual(state['error_code'][j], WARNING)
        self.assertTrue(state['enabled'][j])
        for name, (kind, _, _, _) in FIELDS.items():
            self.assertIs(type(state[name][j]), kind)

    def test_fault_until_enabled(self):
        e, stack = self.scene(COOLING, faster=300.)
        e.step()
        state = stack.motor_state('hand')
        self.assertEqual(set(state['error_code']), {TOO_HOT})
        self.assertEqual(state['fault_count'], [1] * 20)
        self.assertFalse(any(state['enabled']))
        self.assertEqual(stack.enable_motors('hand', [FINGER]), {FINGER: ENABLE_FAULT_ACTIVE})
        self.close_hand(stack)
        e.step(10)
        self.assertEqual(set(stack.motor_state('hand')['current_a']), {0.})
        for _ in range(200):
            e.step(5)
            if set(stack.motor_state('hand')['error_code']) == {0}:
                break
        state = stack.motor_state('hand')
        self.assertLess(max(state['chip_temperature_c']), 80.)
        self.assertFalse(any(state['enabled']))  # cool, but nobody asked
        self.assertEqual(state['last_error_code'], [TOO_HOT] * 20)
        index = stack.motor_spec('hand').joints.index(FINGER)
        self.assertEqual(stack.enable_motors('hand', [FINGER]), {FINGER: ENABLE_OK})
        q0 = e.state_0.joint_q.numpy().copy()
        e.step(50)
        self.assertEqual(sum(stack.motor_state('hand')['enabled']), 1)
        moved = np.abs(e.state_0.joint_q.numpy() - q0)
        self.assertEqual(int(np.argmax(moved)), index)
        self.assertGreater(moved[index], .3)
        with self.assertRaisesRegex(ValueError, 'no motors'):
            stack.enable_motors('hand', ['nobody'])
        e.reset()
        self.assertEqual(stack.motor_state('hand')['fault_count'], [0] * 20)
        self.assertTrue(all(stack.motor_state('hand')['enabled']))

    def test_checkpoint_continues_bit_identical(self):
        e, stack = self.scene({'start_temperature_c': 84.}, faster=30., checkpoints=True)
        self.push(e, FINGER, 5.)
        self.close_hand(stack)
        e.step(20)
        saved = e.capture_checkpoint()
        e.step(40)
        first = stack.motor_state('hand'), e.state_0.joint_q.numpy().copy()
        e.restore_checkpoint(saved)
        e.step(40)
        self.assertEqual(stack.motor_state('hand'), first[0])
        np.testing.assert_array_equal(e.state_0.joint_q.numpy(), first[1])

    def test_rebuilt_execution_continues(self):
        e, stack = self.scene({'start_temperature_c': 101.}, faster=300.)
        e.step(20)
        again, other = self.scene({'start_temperature_c': 101.}, faster=300.)
        other.carry_from(stack)
        self.assertEqual(other.motor_state('hand'), stack.motor_state('hand'))
        self.assertEqual(other.motor_state('hand')['fault_count'], [1] * 20)

    def test_effort_cap_and_heat_limit(self):
        from ars.world.physics.probes.actuator_effort import EffortCap
        e, stack = self.scene({'start_temperature_c': 90.})
        binding = next(b for b in e.model_bindings if b.instance == 'hand')
        name = next(a for a in binding.actuators if binding.source['actuator_limits'][a]['joint'] == FINGER)
        j = stack.motor_spec('hand').joints.index(FINGER)
        e.step()
        hot = stack.motor_state('hand')['torque_limit'][j]
        self.assertAlmostEqual(hot, .4136 * 1.05, delta=.01)  # halfway between 2 A and .1 A
        cap = EffortCap(e, 'hand', name)
        np.testing.assert_allclose(cap.original, [-.8272, .8272], rtol=1e-6)  # the pack's range, not the hot one
        e.robots.set_actuator_effort_cap('hand', name, cap, (-.1, .1))
        e.step()
        self.assertAlmostEqual(stack.motor_state('hand')['torque_limit'][j], .1, places=6)
        np.testing.assert_allclose(e.robots.actuator_effort_limits('hand')[name], [-.1, .1])
        e.robots.clear_actuator_effort_cap('hand', name)
        e.step()
        self.assertAlmostEqual(stack.motor_state('hand')['torque_limit'][j], hot, delta=.01)

    def test_stream_replays_the_enable_request(self):
        def run(stream=None):
            e, stack = self.scene(COOLING, faster=300.)
            recorder = stack.record_stream()
            if stream is not None:
                stack.replay_stream(stream)
            rows, asked = [], False
            for tick in range(260):
                state = stack.motor_state('hand')
                if stream is None and tick == 3:
                    self.close_hand(stack)
                if stream is None and not asked and tick > 3 and not any(state['error_code']):
                    asked = bool(stack.enable_motors('hand'))
                e.step()
                rows.append((e.state_0.joint_q.numpy().copy(), stack.motor_state('hand')))
            self.assertTrue(all(rows[-1][1]['enabled']))
            self.assertIsNotNone(recorder)
            return rows, stack.stop_stream()
        first, stream = run()
        self.assertEqual(len(stream['arrays']['enable.tick']), 20)
        second, again = run(stream)
        for (qa, a), (qb, b) in zip(first, second):
            np.testing.assert_array_equal(qa, qb)
            self.assertEqual(a, b)
        self.assertEqual(set(stream['arrays']), set(again['arrays']))
        for name, values in stream['arrays'].items():
            np.testing.assert_array_equal(values, again['arrays'][name], err_msg=name)

    def test_switch_is_checked(self):
        with self.assertRaisesRegex(ValueError, 'start_temperature_c and ambient_c'):
            _config({'temperature': 3})
        with self.assertRaisesRegex(ValueError, 'between'):
            _config({'start_temperature_c': 500})
        self.assertNotIn('motor_model', _config(None).to_dict()['model_robots'][0])
        data = copy.deepcopy(controller.load(PACK))
        del data['thermal']['heat_capacity']
        with mock.patch.object(controller, 'load', lambda folder: data), self.assertRaisesRegex(ValueError, 'thermal.heat_capacity'):
            compile_scene(_config({}), device='cpu', use_cuda_graph=False, cache=self.cache)

    def test_ambient_shifts_the_idle_temperature(self):
        e, stack = self.scene({'ambient_c': 35.})
        self.assertAlmostEqual(stack.motor_state('hand')['chip_temperature_c'][0], IDLE + 10., places=3)


@unittest.skipUnless(wp.is_cuda_available(), 'needs CUDA')
class MotorModelCuda(MotorModel):
    device = 'cuda:0'

    def test_worlds_reset_one_by_one(self):
        e, stack = self.scene({'start_temperature_c': 90.}, faster=50., worlds=3)
        e.step(40)
        warm = stack.motor_arrays('hand')['chip_temperature_c'].numpy()
        self.assertEqual(warm.shape, (3, 20))
        self.assertLess(warm.max(), 89.5)
        e.reset([1])
        now = stack.motor_arrays('hand')['chip_temperature_c'].numpy()
        np.testing.assert_allclose(now[1], 90., atol=1e-4)
        np.testing.assert_array_equal(now[[0, 2]], warm[[0, 2]])


if __name__ == '__main__':
    unittest.main()
