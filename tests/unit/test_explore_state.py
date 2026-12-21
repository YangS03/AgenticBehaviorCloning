"""Exploration snapshots and debug set_state (app/runtime/control/explore.py, set_state.py): wire validation, tiers, the
in-trial refusal of the tools, and the paths that must never reach set_state."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import EXPLORE_TOOLS, TOOL_NODES, TOOLS
from ars.base.contracts.protocol.commands import Command

from test_agent_tools import make_tools


def command(name, payload):
    return Command.from_dict(dict(schema='ars.command.v1', request_id='r1', generation=0, name=name, payload=payload))


class WireTests(unittest.TestCase):
    def test_snapshot_payloads(self):
        command('explore_state', dict(action='list'))
        command('explore_state', dict(action='save', label='before-grasp_2'))
        for payload in (dict(action='save'), dict(action='restore', label='a b'), dict(action='keep', label='a'),
                        dict(action='save', label='x' * 65), dict(action='list', label='a', extra=1)):
            with self.subTest(payload), self.assertRaises(ValueError):
                command('explore_state', payload)

    def test_set_state_payloads(self):
        pose = dict(position=[0, 0, 1], quaternion=[0, 0, 0, 1])
        command('set_state', dict(instance='arm', joints={'joint1': .1}))
        command('set_state', dict(bodies={'tray': pose}))
        command('set_state', dict(instance='rover', base=dict(x=1., y=-2., yaw_deg=90.), joints={'arm_1': 0.}))
        for payload in ({}, dict(joints={'joint1': .1}), dict(base=dict(x=0, y=0, yaw_deg=0)),
                        dict(instance='arm', joints={'joint1': 'x'}), dict(instance='arm', bodies={'tray': pose}),
                        dict(instance='rover', base=dict(x=0, y=0)), dict(instance='rover', base=dict(x=0, y=0, yaw_deg=0, z=1)),
                        dict(bodies={'tray': dict(position=[0, 0], quaternion=[0, 0, 0, 1])}),
                        dict(bodies={'tray': dict(position=[0, 0, 1], quaternion=[0, 0, 0, 2])}),
                        dict(objects={'tray': pose})):
            with self.subTest(payload), self.assertRaises(ValueError):
                command('set_state', payload)
        with self.assertRaises(ValueError):
            command('explore_teleport', dict(instance='arm', joints={'joint1': .1}))

    def test_joint_positions_leave_virtual_base_joints_to_set_state(self):
        command('joint_positions', dict(instance='arm', values={'finger_joint1': .04}))
        with self.assertRaisesRegex(ValueError, 'set_state'):
            command('joint_positions', dict(instance='rover', values={'ars_base_x': 1.}))


class TierTests(unittest.TestCase):
    def test_snapshots_build_and_teacher_set_state_build_only(self):
        self.assertEqual(TOOLS['ars_explore_snapshot'].cls, 'explore-state')
        self.assertEqual(TOOLS['ars_set_state'].cls, 'set-state')
        self.assertEqual({TOOL_NODES[n] for n in EXPLORE_TOOLS}, {'8.18'})
        for access in (tags.access(1), tags.access(2), tags.access(2, 'teacher')):
            self.assertIn('explore-state', access.classes)
        self.assertIn('set-state', tags.access(1).classes)
        for access in (tags.access(2), tags.access(2, 'teacher'), tags.access(3), tags.access(3, 'student')):
            self.assertNotIn('set-state', access.classes)
        for access in (tags.access(3), tags.access(3, 'student')):
            self.assertNotIn('explore-state', access.classes)

    def test_checkpoint_mode_is_advertised_and_refused(self):
        from ars.app.runtime.control.explore import ExploreState
        explore = ExploreState(SimpleNamespace(checkpoints=object(), segments=None))
        for name in ('ars_explore_snapshot', 'ars_set_state'):
            self.assertIn('without scene checkpoints', TOOLS[name].description)
        with self.assertRaisesRegex(ValueError, 'live editor worker'):
            explore.handle(dict(action='list'))

    def test_tool_says_debug_only(self):
        text = 'Debug only, no physics. For building/debugging scenes. Never use in RL data collection, BC data, or h2s/r2s trials'
        self.assertIn(text, TOOLS['ars_set_state'].description)
        from ars.app.runtime.control import set_state
        self.assertIn(text, ' '.join(set_state.__doc__.split()))
        self.assertIn(text, ' '.join(set_state.apply.__doc__.split()))


class UnreachableTests(unittest.TestCase):
    """RL envs, BC/recording pipelines and the trial runners never import or name the debug state write."""
    ROOTS = ('app/learning', 'app/runtime/media', 'app/evaluation', 'agent_workflows', 'world')

    def test_data_and_trial_code_never_reaches_set_state(self):
        src = Path(__file__).resolve().parents[2] / 'src' / 'ars'
        offenders = []
        for root in self.ROOTS:
            for path in (src / root).rglob('*.py'):
                tree = ast.parse(path.read_text(encoding='utf-8'))
                for node in ast.walk(tree):
                    names = []
                    if isinstance(node, ast.ImportFrom):
                        names = [f'{node.module}.{a.name}' for a in node.names]
                    elif isinstance(node, ast.Import):
                        names = [a.name for a in node.names]
                    elif isinstance(node, ast.Constant) and node.value in ('set_state', 'ars_set_state'):
                        names = [node.value]
                    if any(n.endswith('set_state') for n in names):
                        offenders.append(f'{path.relative_to(src)}:{node.lineno}')
        # The only mention: episode replay refuses a journal that holds one.
        self.assertEqual([o.split(':')[0] for o in offenders], ['app/evaluation/episode_replay.py'], offenders)


class RefusalTests(unittest.IsolatedAsyncioTestCase):
    async def test_refused_in_a_trial_before_anything_is_sent(self):
        tools, lease, asked = make_tools()
        tools.bridge.startup = SimpleNamespace(episode=SimpleNamespace(active=True, preserve_sessions=(), rollout=None))
        for name, arguments, accesses in (('ars_explore_snapshot', {'action': 'save', 'label': 'a'}, (tags.FULL, tags.access(2, 'teacher'))),
                                          ('ars_set_state', {'instance': 'arm', 'joints': {'joint1': 0.}}, (tags.FULL,))):
            for access in accesses:
                text, failed = await tools.call(name, arguments, access)
                self.assertTrue(failed)
                self.assertIn('refused during a trial', text)
        self.assertEqual((lease.sent, asked), ([], []))

    async def test_student_and_teacher_tiers_cannot_set_state(self):
        tools, lease, _ = make_tools()
        for name, arguments, access in (('ars_explore_snapshot', {'action': 'list'}, tags.access(3)),
                                        ('ars_set_state', {'instance': 'arm', 'joints': {'joint1': 0.}}, tags.access(2, 'teacher')),
                                        ('ars_set_state', {'instance': 'arm', 'joints': {'joint1': 0.}}, tags.access(3, 'student'))):
            text, failed = await tools.call(name, arguments, access)
            self.assertTrue(failed)
            self.assertIn("not available to this session's tier", text)
        self.assertEqual(lease.sent, [])

    async def test_sent_as_worker_commands_outside_trials(self):
        tools, lease, _ = make_tools()
        tools.bridge.startup = SimpleNamespace(episode=SimpleNamespace(active=False, preserve_sessions=(), rollout=None))
        await tools.call('ars_explore_snapshot', {'action': 'save', 'label': 'a'}, tags.access(2))
        await tools.call('ars_set_state', {'instance': 'arm', 'base': {'x': 1., 'y': 0., 'yaw_deg': 0.}}, tags.FULL)
        self.assertEqual([(c['name'], c['payload']) for c in lease.sent],
                         [('explore_state', {'action': 'save', 'label': 'a'}),
                          ('set_state', {'instance': 'arm', 'base': {'x': 1., 'y': 0., 'yaw_deg': 0.}})])


if __name__ == '__main__':
    unittest.main()
