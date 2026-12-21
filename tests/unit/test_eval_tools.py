"""The evaluated agent's tool interface: clear argument errors, hand targets, timed limits, warnings, and its files."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from ars.app.runtime.control import policy as policy_actions
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.policy import check as policy_check
from ars.front.agent_terminal.session.arguments import check, unit_quaternion
from ars.front.agent_terminal.session.common import ArgumentError, ToolError, unexpected_error
from ars.front.agent_terminal.session import eval_answers, eval_command
from ars.front.agent_terminal.session.eval_actions import EvalActions, duration_ticks, shortfall
from ars.front.agent_terminal.session.workspace import Workspace
from ars.front.agent_terminal.tools.controller import HOST_PATH
from ars.front.agent_terminal.tools.core import ArsTools

FINGERS = ['f0_a', 'f1_a', 'f2_a']


class EvalTools(EvalActions, ArsTools):
    """An evaluation session of a robot 'arm' with one three-joint hand, without a worker."""

    def __init__(self, shell=None, lidars=()):
        self.env = SimpleNamespace(task=SimpleNamespace(scene=SimpleNamespace(control_hz=100.), max_steps=None))
        self.bridge = Mock()
        self.shell = shell
        self.eval_info = dict(
            joint_order=['j1', 'j2'], tcp_frames=['default'], speeds={'a1': 2., 'a2': 2.5, **dict.fromkeys(FINGERS, 4.)}, same={'palm': 'grip'},
            hands={'grip'}, effectors={'grip': FINGERS}, ranges={a: [0., 1.] for a in FINGERS}, arm=['a1', 'a2'],
            q={'j1': 0., 'j2': 0., 'f0': 0., 'f1': 0., 'f2': 0.}, actuators=['a1', 'a2', *FINGERS],
            joint_of={'a1': 'j1', 'a2': 'j2', 'f0_a': 'f0', 'f1_a': 'f1', 'f2_a': 'f2'})
        policy = {'schema': 'ars.agent-policy.v1', 'robot': 'arm', 'action_space': 'eef', 'lidars': list(lidars),
                  'eef': {'mode': 'delta', 'max_translation_m': .02, 'max_rotation_rad': .1}}
        self.access = tags.access(3, 'eval')._replace(policy=policy_check(policy))

    def tools(self):
        return {row['name']: row for row in self.eval_catalogue(self.access)}

    def arguments(self, name, **arguments):
        return self._eval_arguments(name, arguments, self.tools()[name]['inputSchema'], self.access)


class CatalogueTests(unittest.TestCase):
    def test_offered_tools_follow_the_session(self):
        plain = EvalTools().tools()
        self.assertEqual(set(plain) & {'ars_lidar_scan', 'ars_run_command', 'ars_play', 'ars_pause', 'ars_act', 'ars_base_move'}, set())
        self.assertNotIn('save_to', plain['ars_camera_capture']['inputSchema']['properties'])
        full = EvalTools(shell=object(), lidars=['arm_top_scan']).tools()
        self.assertLessEqual({'ars_lidar_scan', 'ars_run_command'}, set(full))
        self.assertIn('save_to', full['ars_camera_capture']['inputSchema']['properties'])
        for row in full.values():   # no tool text names a tool of another tier
            for name in __import__('re').findall(r'ars_[a-z_]+', json.dumps(row)):
                self.assertIn(name, full, row['name'])

    def test_a_fixed_base_has_no_base_state(self):
        robot = EvalTools(shell=object())
        before = robot.eval_catalogue(robot.access)
        self.assertIn('ars_base_state', [row['name'] for row in before])
        robot.eval_info['moving_base'] = False
        self.assertEqual(robot.eval_catalogue(robot.access), [row for row in before if row['name'] != 'ars_base_state'])
        robot.eval_arms = dict(left=dict(robot.eval_info), right=dict(robot.eval_info))
        policy = policy_check({'schema': 'ars.agent-policy.v1', 'arms': {'left': {'robot': 'a'}, 'right': {'robot': 'b'}}}, arms=True)
        robot.access = robot.access._replace(policy=policy)
        self.assertNotIn('ars_base_state', robot.tools())
        for moving in (['right'], ['left', 'right']):
            for arm in moving:
                robot.eval_arms[arm]['moving_base'] = True
            self.assertEqual(robot.tools()['ars_base_state']['inputSchema']['properties']['arm']['enum'], moving)

    def test_texts_are_about_this_robot(self):
        tools = EvalTools().tools()
        act = tools['ars_act_for']
        self.assertIn('all 3 joint targets (rad)', act['description'])
        self.assertIn('{"grip": {"f0": 0.3, "f1": 0.3}}', act['description'])
        self.assertIn('arm 2 to 2.5, grip 4', act['description'])
        self.assertNotIn('gripper', act['inputSchema']['properties'])
        kinds = tools['ars_watch']['inputSchema']['properties']['watchers']['items']['properties']['kind']['enum']
        self.assertEqual(kinds, ['joint', 'actuator', 'tcp'])
        example = tools['ars_run_controller']['description'].split('0.1}:\n')[1]
        scope = {}
        exec(example, scope)
        mem = scope['init'](dict(params=dict(goal=.1)))
        self.assertEqual(scope['step']({'arm': {'j1.q': 0.}}, mem), ({'actuators': {'values': {'a1': .1}}}, None))
        self.assertEqual(scope['step']({'arm': {'j1.q': .1}}, mem), (None, 'reached'))


class AnswerTests(unittest.TestCase):
    def test_lists_follow_the_spec_and_only_news_is_named(self):
        info = dict(EvalTools().eval_info, forces={'a1': 10., 'a2': 10.})
        joints = {j: dict(q=.123456, qd=0., tau=-0., unit='N*m', limits=[-1, 1]) for j in reversed(info['q'])}
        actuators = {a: dict(ctrl=.1, force=1., length=.123456, joints=[j], error=.001) for a, j in info['joint_of'].items()}
        actuators['a2'].update(force=-10., force_saturated=True, ctrl_at_limit=False)
        actuators['f1_a']['error'] = .2
        proprio = dict(joints=joints, actuators=actuators, tcp=[
            dict(tcp='default', achieved=[0, 0, .100001, 0, 0, 0, 1], goal=None), dict(tcp='tip', achieved=[0]*6+[1], goal=None)])
        order, state = eval_answers.reading_order(info), eval_answers.state_answer(proprio, info)
        self.assertEqual((order['joints'], order['actuators'], order['max_force']),
                         (['j1', 'j2', 'f0', 'f1', 'f2'], ['a1', 'a2', *FINGERS], [10., 10., None, None, None]))
        self.assertEqual((state['q'], state['force'], state['force_at_limit']), ([.1235]*5, [1., -10., 1., 1., 1.], ['a2']))
        self.assertNotIn('target_at_limit', state)
        policy = EvalTools().access.policy
        done = dict(target=dict(position=[0, 0, .1], quaternion=[0, 0, 0, 1]), ik=dict(within_tolerance=True, warnings=[]))
        self.assertEqual(eval_answers.motion_answer(proprio, info, policy, done), dict(
            tcp=[0, 0, .1, 0, 0, 0, 1], target=[0, 0, .1, 0, 0, 0, 1], end_effector={'grip': [.1235]*3}, loaded={'j2': -1.}, off_target={'f1': .2}))
        done['ik'].update(within_tolerance=False, position_error_m=.02, joint_jump_rad=.1)
        self.assertEqual(eval_answers.motion_answer(proprio, info, policy, done)['ik'],
                         dict(within_tolerance=False, position_error_m=.02, warnings=[]))
        joints = eval_answers.motion_answer(proprio, info, dict(policy, action_space='joint'), dict(target={'a1': .5}))
        self.assertEqual((joints['target'], joints['arm']), ({'a1': .5}, [.1235]*2))


class ArgumentTests(unittest.TestCase):
    def refused(self, text, name, **arguments):
        with self.assertRaises(ArgumentError) as caught:
            EvalTools(shell=object()).arguments(name, **arguments)
        self.assertIn(text, str(caught.exception))

    def test_errors_name_field_value_and_limit(self):
        self.refused('duration_s is required (a finite number, more than 0 and at most 5)', 'ars_act_for', delta_position=[0, 0, 0])
        self.refused('`duration_s` must be more than 0 and at most 5; got 9', 'ars_act_for', duration_s=9)
        self.refused('`delta_position` must have 3 items; got 2', 'ars_act_for', duration_s=1, delta_position=[0, 0])
        self.refused("`delta_position[2]` must be a finite number; got 'a'", 'ars_act_for', duration_s=1, delta_position=[0, 0, 'a'])
        self.refused("there is no argument 'foo'; this tool takes", 'ars_act_for', duration_s=1, foo=1)
        self.refused("`end_effector` has no field 'x'; it takes ['grip']", 'ars_act_for', duration_s=1, end_effector={'x': [0]})
        self.refused("`robot` must be 'arm'", 'ars_robot_state', robot='other')
        self.refused("unknown joints ['cup']", 'ars_watch', action='add', watchers=[dict(name='a', kind='joint', joints=['cup'])])
        self.refused("must be one of ['joint', 'actuator', 'tcp']; got 'body'", 'ars_watch', action='add', watchers=[dict(name='a', kind='body')])
        self.refused('`q` must have 2 values', 'ars_fk', q=[0.])
        self.refused('at most 120', 'ars_run_command', command='ls', timeout_s=900)
        self.refused('at most 5; got 9, the nearest valid value is 5', 'ars_act_for', duration_s=9)
        self.refused("action is required (one of ['add'", 'ars_watch')
        self.refused('to let time pass without moving, give delta_position [0, 0, 0]', 'ars_act_for', duration_s=1)
        for seconds, text in ((.015, 'nearest valid value is 0.02'), (.001, 'nearest valid value is 0.01')):
            with self.assertRaisesRegex(ArgumentError, text):
                duration_ticks(seconds, 100., 5.)
        self.assertEqual(duration_ticks(1/3, 60., 5.), 20)
        self.assertEqual(duration_ticks(.3333, 300., 5.), 100)

    def test_what_the_worker_would_refuse_in_a_controller_call_is_said(self):
        def refused(text, **arguments):
            self.refused(text, 'ars_run_controller', path='a.py', duration_s=1, **arguments)
        refused('`params`: larger than 16384 bytes', params={'way': [0.123456]*3000})
        refused('`params`: nesting deeper than 8 levels', params={'a': [[[[[[[[1]]]]]]]]})
        refused('`params`: non-finite number', params={'a': [float('nan')]})
        refused("observe: 'time_s' is a name `obs` has already", observe=[dict(name='time_s', kind='joint')])
        refused("observe: 'a' is given twice", observe=[dict(name='a', kind='joint'), dict(name='a', kind='tcp')])
        EvalTools().arguments('ars_run_controller', path='a.py', duration_s=1, params={'goal': .1}, observe=[dict(name='a', kind='joint')])

    def test_accepted_forms(self):
        tools = EvalTools()
        # A recorded action names the hand twice, as gripper and as hand.
        args = tools.arguments('ars_act_for', duration_s=1, end_effector={'palm': [0, 0, 0], 'grip': [0, 0, 1]})
        self.assertEqual(args['end_effector'], {'grip': [0, 0, 1]})
        args = tools.arguments('ars_watch', action='add', watchers=[dict(name='a', kind='joint', entity='arm'), dict(name='b', kind='tcp')])
        self.assertEqual([(w.get('entity'), w.get('instance')) for w in args['watchers']], [('arm', None), (None, 'arm')])
        with self.assertRaisesRegex(ArgumentError, "no field 'entity'"):
            tools.arguments('ars_watch', action='add', watchers=[dict(name='a', kind='joint', entity='cup')])

    def test_quaternions(self):
        self.assertAlmostEqual(sum(v*v for v in unit_quaternion([0, 0, .7, .71], 'quaternion')), 1.)
        with self.assertRaisesRegex(ArgumentError, r'must be a unit quaternion \[x, y, z, w\]; .* has norm 1.41'):
            unit_quaternion([1, 0, 0, 1], 'quaternion')
        pose = EvalTools().arguments('ars_ik', target_pose_in_base=[.4, 0, .4, .7, .71, 0, 0])['target_pose_in_base']
        self.assertEqual(pose[:3], [.4, 0, .4])
        self.assertAlmostEqual(sum(v*v for v in pose[3:]), 1.)

    def test_only_argument_errors_are_shown(self):
        access = EvalTools().access
        self.assertEqual(unexpected_error('ars_ik', ArgumentError('`q` is short'), access), '`q` is short')
        for exc in (ToolError('cup at 0.3'), ValueError('/home/x'), OSError('/private'), RuntimeError('goal')):
            self.assertEqual(unexpected_error('ars_ik', exc, access), 'Tool failed (tool_error)')
        self.assertEqual(HOST_PATH.sub('<path>', 'File "/runner.py", see /home/me/x.py and /workspace/a.py'),
                         'File "/runner.py", see <path> and /workspace/a.py')

    def test_schema_check_covers_the_catalogue(self):
        check({'anyOf': [{'type': 'array', 'items': {'type': 'number'}}, {'type': 'object', 'additionalProperties': {'type': 'number'}}]}, {'a': 1})
        with self.assertRaisesRegex(ArgumentError, 'a list or an object; got True'):
            check({'anyOf': [{'type': 'array'}, {'type': 'object'}]}, True, 'x')
        with self.assertRaisesRegex(ArgumentError, 'must be a whole number, at least 1; got 1.5'):
            check({'type': 'integer', 'minimum': 1}, 1.5, 'every')


class HandTargetTests(unittest.TestCase):
    def test_named_subset_and_full_list(self):
        access = EvalTools().access
        spec = dict(arm_actuators={}, gripper_actuators=FINGERS, gripper_range=None, channels=dict(
            hand={'grip': dict(actuators=FINGERS, ranges={a: [0., 1.] for a in FINGERS})}))
        aliases = {'f0': 'f0_a', 'f1': 'f1_a', 'f2': 'f2_a'}
        site = dict(instance='arm', tcp='default', mount_pose=[0, 0, 0, 0, 0, 0, 1], body_index=0,
                    local_pose=[0, 0, 0, 0, 0, 0, 1])

        def plan(target, **options):
            return policy_actions.plan(access.policy, dict(end_effector={'grip': target}), [site], dict(body_q=[[0, 0, 0, 0, 0, 0, 1]]), spec, aliases=aliases, **options)
        commands, out = plan({'f1': .5}, saturate=True)
        self.assertEqual(commands[0][1]['values'], {'f1_a': .5})
        self.assertNotIn('limited', out)
        self.assertEqual(plan({'f2_a': .5}, saturate=True)[0][0][1]['values'], {'f2_a': .5})
        commands, out = plan([.1, .2, 3.], saturate=True)
        self.assertEqual(commands[0][1]['values'], {'f0_a': .1, 'f1_a': .2, 'f2_a': 1.})
        self.assertEqual(out['limited'], ['f2_a 3 is outside its range [0, 1]'])
        with self.assertRaisesRegex(ValueError, r"unknown joints \['nope'\]; its joints: \['f0', 'f1', 'f2'\]"):
            plan({'nope': .5}, saturate=True)
        with self.assertRaises(ValueError):   # other sessions keep the vector form
            plan({'f1': .5})


class ShortfallTests(unittest.TestCase):
    def test_only_commanded_joints_and_amounts(self):
        def joint(name, length, ctrl, setpoint, **more):
            return dict(joints=[name], length=length, ctrl=ctrl, setpoint=setpoint, error=ctrl-length, **more)
        feedback = dict(proprio=dict(joints={}, tcp=[dict(tcp='default', achieved=[0, 0, .1, 0, 0, 0, 1])], actuators={
            'f0_a': joint('f0', .2, .5, .5, force_saturated=True), 'f1_a': joint('f1', .5, .5, .5), 'f2_a': joint('f2', 0., 1., 1.)}))
        call = dict(actuators=dict(values={'f0_a': .5, 'f1_a': .5}, needed_s=.3))
        self.assertEqual(shortfall(call, feedback, 'default', 1.),
                         ['f0 short by 0.300 rad (reached 0.200, target 0.500), force at its limit'])
        call = dict(target=dict(position=[0, 0, .15], quaternion=[0, 0, 0, 1]), tcp_target=dict(needed_s=2.))
        missed = shortfall(call, feedback, 'default', 1.)
        self.assertIn('TCP 50.0 mm and 0.000 rad from its target', missed[0])
        self.assertEqual(missed[1], 'at full speed the arm motion takes about 2.00 s')
        call['target']['position'] = [0, 0, .1]
        self.assertEqual(shortfall(dict(call, tcp_target=dict(needed_s=.5)), feedback, 'default', 1.), [])


@unittest.skipUnless(sys.platform == 'linux', 'workspace files need directory descriptors')
class WorkspaceTests(unittest.TestCase):
    def test_links_and_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as top:
            root, outside = Path(top)/'ws', Path(top)/'secret.py'
            (root/'sub').mkdir(parents=True)
            outside.write_text('secret')
            (root/'ok.py').write_text('ok')
            os.symlink(outside, root/'link.py')
            os.symlink(top, root/'up')
            os.link(outside, root/'hard.py')
            os.mkfifo(root/'fifo')
            workspace = Workspace(root)
            self.assertEqual(workspace.read('/workspace/ok.py', 100), b'ok')
            for path in ('link.py', 'hard.py', 'fifo', 'up/secret.py', '../secret.py', str(outside), 'sub', 'sub/../ok.py', '', None, 'none.py'):
                with self.subTest(path=path), self.assertRaises(ArgumentError) as caught:
                    workspace.read(path, 100)
                self.assertNotIn(top, str(caught.exception).replace(repr(str(path)[:100]), ''))  # the message repeats 100 characters
            for path in ('up/new.py', '../new.py', '/etc/new.py'):
                with self.subTest(path=path), self.assertRaises(ArgumentError):
                    workspace.write(path, b'x')
            workspace.write('link.py', b'new')   # replaces the link itself
            self.assertEqual(outside.read_text(), 'secret')
            self.assertEqual(workspace.read('link.py', 100), b'new')
            files, folders, skipped = workspace.contents(100, 100)
            self.assertEqual((sorted(files), folders, sorted(skipped)), (['link.py', 'ok.py'], ['sub'], ['fifo', 'hard.py', 'up']))
            with self.assertRaisesRegex(ArgumentError, 'more than 1 files'):
                workspace.contents(1, 100)
            workspace.update({'a/b.txt': b'b'}, ['ok.py'], ['a'], ['sub'])
            self.assertEqual(sorted(workspace.contents(100, 100)[0]), ['a/b.txt', 'link.py'])
            self.assertFalse((root/'sub').exists())


class SessionStartTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_sandbox_no_tool(self):
        from unittest.mock import patch
        with patch.object(eval_command.sandbox.Shell, 'run', AsyncMock(side_effect=ValueError('no systemd-run'))), patch('sys.stderr'):
            self.assertIsNone(await eval_command.start())
        self.assertNotIn('ars_run_command', EvalTools(shell=None).tools())


class TimedInputsTests(unittest.TestCase):
    def test_a_robot_outside_the_control_stack_gets_a_ramp_within_its_speeds(self):
        from unittest import mock
        from types import SimpleNamespace
        from ars.app.runtime.control import timed_motion as motion
        from ars.world.robots.joint_profile import transit_sample
        execution = SimpleNamespace(step_count=7, config=SimpleNamespace(control_hz=100),
                                    snapshot=lambda: dict(model_robots=[dict(instance='arm', inputs=dict(a=0., b=1., c=0.))]))
        with mock.patch.object(motion, 'control_stack_of', return_value=None),                 mock.patch.object(motion, 'timed_speeds', return_value=(dict(a=2., b=4., c=1.), False)):
            needed, profile = motion.timed_inputs(execution, 'arm', dict(a=.5, b=.5), 1.)
            self.assertAlmostEqual(needed, .3)
            self.assertEqual(profile['start_step'], 7)
            self.assertLessEqual(profile['steps'], 100)
            goal = dict(a=4., b=.5)   # too far for a: at full speed it is still on its way at the end of the call
            needed, profile = motion.timed_inputs(execution, 'arm', goal, 1.)
            self.assertAlmostEqual(needed, 2.05)
            self.assertAlmostEqual(profile['steps'], 205, delta=1)
            for name, value in goal.items():
                path = [transit_sample(profile['axes'][name], value, tick) for tick in range(profile['steps'] + 1)]
                self.assertAlmostEqual(path[-1], value)
                self.assertLessEqual(max(abs(b - a) for a, b in zip(path, path[1:]))*100, dict(a=2., b=4.)[name] + 1e-6)

    def test_a_streamed_joint_command_never_exceeds_its_speed_limit(self):
        import numpy as np
        import warp as wp
        from ars.world.physics.control.setpoints import JointSetpoints
        limits, dt = np.array([2., 4.]), .002
        ctrl = wp.zeros(2, dtype=float, device='cpu')
        setpoints = JointSetpoints(ctrl, [[0, 1]], limits, limits/.05, [-3., -3.], [3., 3.], dt)
        path = [ctrl.numpy().copy()]
        for goal in ([3., 3.], [-3., 3.], [2.9, -3.], [0., 0.]):   # far jumps and reversals, as an IK change of branch gives
            setpoints.set(np.array([goal], np.float32), steps=20)
            for _ in range(100):
                setpoints.before_substep()
                path.append(ctrl.numpy().copy())
        speeds = np.abs(np.diff(path, axis=0)).max(axis=0)/dt
        self.assertTrue((speeds <= limits*1.001).all(), speeds)
        self.assertTrue((speeds > limits*.8).all(), speeds)


class OwnCameraTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_command_with_a_nul_is_refused_in_words(self):
        with self.assertRaisesRegex(ArgumentError, 'NUL character'):
            await eval_command.run(None, None, 'echo a\0b')

    async def test_refusals_of_the_agents_own_arguments_are_shown(self):
        tools = EvalTools(lidars=['top'])
        tools.peer = tools.guard = None
        tools.bridge.startup = None
        tools.bridge.state = AsyncMock(return_value=dict(generation=0))
        tools.bridge.manifest = Mock(return_value=dict(robots=[dict(instance='arm', tcp='default')]))
        tools._run = lambda name, arguments, access, call_id: getattr(tools, name)(**arguments)
        tools.finished = AsyncMock(return_value={})

        async def answer(name, **arguments):
            return await ArsTools.call(tools, name, arguments, tools.access)
        self.assertEqual(await answer('ars_watch', action='add'), ('add needs `watchers` (and optionally `stop`)', True))
        rows = [dict(name=str(i), kind='joint', entity='arm') for i in range(40)]
        self.assertIn('at most ', (await answer('ars_watch', action='add', watchers=rows))[0])
        self.assertIn("LiDAR ['x'] is not in", (await answer('ars_lidar_scan', lidars=['x']))[0])
        tools.bridge.read = AsyncMock(return_value=dict(status='REJECTED', error="expected 2 joints in order ['j1', 'j2']"))
        self.assertEqual((await answer('ars_fk', q=[0.]))[0], "`q`: expected 2 joints in order ['j1', 'j2']")
        tools.bridge.read.return_value['error'] = 'physics fault'
        self.assertEqual((await answer('ars_fk', q=[0.]))[0], 'Tool failed (tool_error)')

    async def test_the_model_gives_the_calibration_of_the_cameras_the_agent_sees(self):
        from unittest.mock import patch
        lens = dict(model='pinhole', width=640, height=480, intrinsics=dict(fx=500., fy=500., cx=320., cy=240.),
                    depth_model='sensor', sensor=dict(name='d405', stream='depth'))
        rig = [dict(id='wrist', mount=dict(kind='robot_site', instance='arm', site='flange', position=[0., 0., .1],
                                           quaternion=[0., 0., 0., 1.]), **lens),
               dict(id='front', mount=dict(kind='world', position=[1.5, 0., 1.], quaternion=[0., 0., 0., 1.]), **lens),
               dict(id='other_wrist', mount=dict(kind='robot_site', instance='arm2', site='flange', position=[0., 0., 0.],
                                                 quaternion=[0., 0., 0., 1.]), **lens)]
        half = .5**.5
        sites = [dict(name='flange', body='hand', pos=[0., 0., .2], quat=[half, half, 0., 0.])]   # wxyz: a quarter turn about x
        tools = EvalTools()
        tools.bridge.manifest.return_value = dict(cameras=rig, robots=[dict(instance='arm', mount_pose=[1., 0., .4, 0., 0., 0., 1.])])

        async def base(self, name, args, access):
            return json.dumps(dict(robot='arm', data=sites) if args.get('section') == 'sites' else dict(robot='arm', cameras=[])), False
        with patch.object(ArsTools, 'call', base):
            async def ask(**args):
                return json.loads((await tools._answer('ars_robot_model', args, tools.access))[0])
            answer = await ask(section='cameras')
            wrist, front = answer['data']
            self.assertEqual((answer['section'], wrist['name'], wrist['link'], wrist['width'], wrist['intrinsics']['fx']),
                             ('cameras', 'wrist', 'hand', 640, 500.))
            for got, want in ((wrist['position'], [0., -.1, .2]), (wrist['quaternion'], [half, 0., 0., half]),
                              (front['position'], [.5, 0., .6])):
                self.assertTrue(all(abs(a - b) < 1e-4 for a, b in zip(got, want, strict=True)), (got, want))
            self.assertTrue(front['fixed'])
            self.assertEqual([r['name'] for r in (await ask(section='cameras', name='front'))['data']], ['front'])
            with self.assertRaisesRegex(ArgumentError, r"names: \['wrist', 'front'\]"):
                await ask(section='cameras', name='none')
            self.assertEqual(len((await ask())['cameras']), 2)
        tools._policy = lambda: tools.access.policy
        tools._torques, tools.robot_spec = AsyncMock(return_value=({}, None)), Mock(return_value={})
        for row in (await tools.ars_policy_spec())['cameras']:   # colour pictures only, so no depth stream is announced
            self.assertNotIn('depth', json.dumps(row))
            self.assertEqual(row['sensor'], dict(name='d405'))


if __name__ == '__main__':
    unittest.main()
