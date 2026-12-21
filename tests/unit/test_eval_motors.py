"""The motor side of an evaluated agent's tools, with a fake motor model in place of the control stack."""
import asyncio
import copy
import json
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ars.app.runtime.control import motor_requests
from ars.base.contracts.agent.policy import SCHEMA, check
from ars.base.contracts.robots.motor_state import ENABLE_FAULT_ACTIVE, FIELDS, MotorCode, MotorSpec
from ars.front.agent_terminal.session import eval_actions, eval_motors
from ars.front.agent_terminal.tools.core import ArsTools
from ars.world.physics.control.stack import ControlStack
from ars.world.physics.probes.step_watch import StepWatch
from test_eval_tools import EvalTools

JOINTS = ('f0', 'f1', 'f2')
SPEC = MotorSpec(joints=JOINTS, max_current_a=(1.5,)*3, torque_per_ampere=(.4,)*3, warning_c=80., warning_clear_c=75., derating_c=(85., 95.),
                 derated_current_a=.5, fault_c=100., fault_clear_c=80., report_hz=100., estimated=('winding',),
                 reported=('current_a', 'chip_temperature_c', 'current_limit_active', 'enabled', 'error_code'),
                 codes=(MotorCode(7, 'HOT', 'stop', 'the driver is too hot', 'let it cool, then enable it'),
                        MotorCode(3, 'WARM', 'warning', 'the driver is warm', 'less load'), MotorCode(9, 'DEAD', 'fatal', 'broken', 'power cycle')))


class FakeStack:
    """Motors of the robot 'arm'; f1 heats by `rate` degC per control step and stops at the fault temperature."""
    def __init__(self, rate=0.):
        self.rate, self.enabled_calls = rate, []
        self.state = {f: [kind(0)]*3 for f, (kind, *_) in FIELDS.items()}
        self.state.update(enabled=[True]*3, chip_temperature_c=[40., 60., 41.])

    def motor_spec(self, instance):
        return SPEC if instance == 'arm' else None

    def motor_state(self, instance, world_id=0):
        return copy.deepcopy(self.state)

    def enable_motors(self, instance, joints=None, world_id=0):
        self.enabled_calls.append(joints)
        out = {j: ENABLE_FAULT_ACTIVE if self.state['error_code'][JOINTS.index(j)] else '' for j in joints or JOINTS}
        for j, why in out.items():
            self.state['enabled'][JOINTS.index(j)] |= not why
        return out

    def advance(self, steps):
        s = self.state
        s['chip_temperature_c'][1] += self.rate*steps
        s['current_limit_active'][1] = s['chip_temperature_c'][1] > 85.
        if s['chip_temperature_c'][1] > 100. and not s['error_code'][1]:
            s['error_code'][1], s['enabled'][1] = 7, False
            s['fault_count'][1] += 1


class MotorTools(EvalTools):
    def __init__(self, stack=None):
        super().__init__()
        self.stack, self.step_count, self.waits, self.names = stack, 0, [], []
        self.effects, self.watch = [] if stack is None else [stack], StepWatch(self)
        self.env.task.scene.model_robots = [SimpleNamespace(name='arm', motor_model=None if stack is None else object())]
        self.env._command, self.service = self.command, Mock(execution=self)
        if stack is not None:
            self.eval_info.update(asyncio.run(self._motor_spec('arm')))

    def read_state(self):
        return __import__('contextlib').nullcontext()

    def command(self, name, payload):
        self.names.append(name)
        if name == 'step':
            start = self.step_count
            while self.step_count < start + payload['count']:
                run = min(self.watch.steps_to_due() if self.watch.active else payload['count'], start + payload['count'] - self.step_count)
                self.step_count += run
                self.stack.advance(run)
                if self.watch.active and self.watch.after_step():
                    break
            return dict(data=None)
        data = (self.watch.command(payload) if name == 'watch' else motor_requests.run(self.service, name, **payload))
        return json.loads(json.dumps(dict(data=data)))

    def run(self, name, **arguments):
        async def state():
            return dict(step=self.step_count)

        async def base(tools, called, args, access):
            return json.dumps(dict(step=self.step_count, time_s=0., proprio=dict(actuators={}), target={})), False
        self.bridge.state = state
        args = self.arguments(name, **arguments)
        with patch.object(ControlStack, 'of', lambda execution: self.stack), patch.object(ArsTools, 'call', base), \
                patch('ars.front.agent_terminal.session.eval_answers.state_answer', lambda *a: {}), \
                patch('ars.front.agent_terminal.session.eval_answers.motion_answer', lambda *a: {}), \
                patch('ars.front.agent_terminal.session.eval_actions.shortfall', lambda *a: []):
            token = eval_actions.EVAL_CALL.set({})
            try:
                return json.loads(asyncio.run(self._answer(name, args, self.access))[0])
            finally:
                eval_actions.EVAL_CALL.reset(token)


def tools_with(stack):
    with patch.object(ControlStack, 'of', lambda execution: stack):
        return MotorTools(stack)


class MotorToolTests(unittest.TestCase):
    def test_without_the_model_nothing_changes(self):
        tools = MotorTools()
        self.assertEqual(json.dumps(tools.tools()), json.dumps(EvalTools().tools()))
        self.assertNotIn('motor', json.dumps(tools.tools()).replace('the motors', ''))
        self.assertEqual(asyncio.run(tools._motor_spec('arm')), {})
        self.assertEqual((tools.run('ars_robot_state'), tools.names), (dict(step=0, time_s=0.), []))

    def test_catalogue_of_a_robot_with_motors(self):
        offered, plain = tools_with(FakeStack()).tools(), EvalTools().tools()
        self.assertEqual({k for k in offered if offered[k] != plain.get(k)}, {'ars_robot_state', eval_motors.ENABLE_TOOL})

    def test_only_limited_or_stopped_motors_are_named(self):
        stack = FakeStack()
        tools = tools_with(stack)
        self.assertNotIn('motors', tools.run('ars_robot_state'))
        stack.state.update(chip_temperature_c=[82., 88.06, 101.], error_code=[3, 0, 7], enabled=[True, True, False], current_limit_active=[False, True, False])
        self.assertEqual(tools.run('ars_robot_state')['motors'], dict(f1='current limit lowered, 88.1 degC', f2='off, HOT, 101.0 degC'))
        stack.state.update(chip_temperature_c=[40., 40., 70.], error_code=[0]*3, current_limit_active=[True, False, False])
        self.assertEqual(tools.run('ars_robot_state')['motors'], dict(
            f0='at its current limit, 40.0 degC', f2='off, ready for ars_enable_motors, 70.0 degC'))

    def test_the_rule_has_the_numbers_of_the_pack(self):
        self.assertEqual(eval_motors.rule(asdict(SPEC)), 'From 85 to 95 degC the current limit of a motor falls to 0.5 A. Above 100 degC the '
                         'motor switches off; below 80 degC ars_enable_motors switches it on again.')

    def test_a_fault_during_a_call_is_named_at_its_end(self):
        out = tools_with(FakeStack(rate=1.)).run('ars_act_for', duration_s=1, delta_position=[0, 0, 0])
        self.assertEqual((out['steps_advanced'], out['motors']), (100, dict(f1='off, HOT, 160.0 degC')))

    def test_the_watcher_of_the_build_tools(self):
        stack = FakeStack(rate=1.)
        tools = tools_with(stack)
        tools.watch.set(0, [dict(name='m', kind='motor', instance='arm', joints=['f1'], values=['chip_temperature_c', 'fault_count'], every=5,
                                 stop=dict(any=[dict(field='f1.fault_count', op='>', value=0)]))])
        tools.command('step', dict(count=100))
        seen = tools.watch.drain(0)
        self.assertEqual((seen['stop']['stopped_at'], seen['watchers']['m']['rows'][-1]), (45, [45, 105., 1.]))
        spec = dict(name='m', kind='motor', instance='arm', values=['fault_count'])
        tools.bridge.manifest = lambda: dict(robots=[dict(instance='arm')])
        self.assertIn('does not report', tools._watch_allowed(spec, tools.access))
        self.assertIsNone(tools._watch_allowed(dict(spec, values=['current_a']), tools.access))

    def test_enable(self):
        stack = FakeStack()
        tools = tools_with(stack)
        self.assertEqual(tools.run('ars_enable_motors'), dict(enabled=[]))
        stack.state.update(enabled=[False, False, True], error_code=[0, 7, 0], chip_temperature_c=[70., 90., 40.])
        out = tools.run('ars_enable_motors')
        self.assertEqual((out['enabled'], list(out['refused']), stack.enabled_calls), (['f0'], ['f1'], [['f0', 'f1']]))
        self.assertEqual(out['refused']['f1'], 'its error is still present')
        self.assertTrue(stack.state['enabled'][0])

    def test_two_arms_of_which_one_has_motors(self):
        tools = tools_with(FakeStack())
        plain = {k: v for k, v in tools.eval_info.items() if k != 'motors'}
        tools.eval_arms = dict(left=tools.eval_info, right=plain)
        policy = check(dict(schema=SCHEMA, arms=dict(left=dict(robot='arm'), right=dict(robot='other'))), arms=True)
        tools.eval_info, tools.access = None, tools.access._replace(policy=policy)
        offered = tools.tools()
        self.assertEqual(offered['ars_enable_motors']['inputSchema']['required'], ['arm'])
        tools.stack.state['current_limit_active'][0] = True
        with patch.object(ControlStack, 'of', lambda execution: tools.stack):
            seen = {arm: asyncio.run(tools.motors_now(own)) for arm, own in tools.arm_access(tools.access).items()}
        self.assertEqual(seen, dict(left=dict(motors=dict(f0='at its current limit, 40.0 degC')), right={}))


if __name__ == '__main__':
    unittest.main()
