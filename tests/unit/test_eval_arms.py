"""Evaluated agents with more than one arm: the policy form, the task field and the private transcript."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from ars.base.contracts.agent.policy import SCHEMA, by_arm, check, robots
from ars.base.tasks.definition import task_policy
from ars.front.cli.eval_agent import EVAL_INSTRUCTIONS, eval_instructions
from ars.front.cli.eval_recording import join_arms
from ars.front.cli.eval_tools import EpisodeTools

TWO_ROBOTS = dict(left=dict(robot='a'), right=dict(robot='b'))
TWO_FRAMES = dict(left=dict(robot='a', tcp='l', effectors=['left_hand']), right=dict(robot='a', tcp='r', effectors=['right_hand']))


def policy(arms, **fields):
    return dict(schema=SCHEMA, arms=arms, **fields)


class PolicyTests(unittest.TestCase):
    def test_one_form_for_two_robots_and_two_frames(self):
        two = check(policy(TWO_ROBOTS), arms=True)
        self.assertEqual(check(two, arms=True), two)
        self.assertEqual(robots(two), ['a', 'b'])
        self.assertEqual({k: (v['robot'], v['eef']['tcp'], v['arm']['shared']) for k, v in by_arm(two).items()},
                         dict(left=('a', 'default', False), right=('b', 'default', False)))
        one = check(policy(TWO_FRAMES), arms=True)
        self.assertEqual(robots(one), ['a'])
        self.assertEqual({k: (v['eef']['tcp'], v['arm']['shared'], v['arm']['effectors']) for k, v in by_arm(one).items()},
                         dict(left=('l', True, ['left_hand']), right=('r', True, ['right_hand'])))

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, 'unknown fields'):   # every session but an evaluation has one arm
            check(policy(TWO_ROBOTS))
        for bad, reason in ((policy(TWO_ROBOTS, robot='a'), 'either robot or arms'),
                            (policy(TWO_ROBOTS, eef=dict(tcp='l')), 'in each arm'),
                            (policy(dict(left=dict(robot='a'))), 'at least two'),
                            (policy(dict(TWO_ROBOTS, duration_s=dict(robot='c'))), 'usable arm name'),
                            (policy(dict(left=dict(robot='a'), right=dict(robot='a', tcp='r'))), 'must each name'),
                            (policy(dict(left=dict(robot='a'), right=dict(robot='b', speed=1))), 'only robot is required')):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                check(bad, arms=True)

    def test_one_robot_policy_is_unchanged(self):
        one = check(dict(schema=SCHEMA, robot='a'))
        self.assertEqual(check(one, arms=True), one)
        self.assertEqual(by_arm(one), {None: one})
        self.assertNotIn('arms', one)
        self.assertEqual(eval_instructions(one), EVAL_INSTRUCTIONS)

    def test_task_names_robots_of_its_scene(self):
        scene = SimpleNamespace(model_robots=[SimpleNamespace(name='a')])
        self.assertEqual(task_policy(dict(robot='a'), scene), dict(robot='a'))
        with self.assertRaisesRegex(ValueError, r"\['b'\] that are not in the scene"):
            task_policy(dict(arms=TWO_ROBOTS), scene)

    def test_recorded_calls_of_two_robots_become_one_call(self):
        row = dict(tool='ars_act', arguments=dict(robot='a', gripper=1))
        other = dict(tool='ars_act', arguments=dict(robot='b', gripper=0))
        self.assertEqual(join_arms([[row, other]], TWO_ROBOTS),
                         [[dict(tool='ars_act', arguments=dict(left=dict(gripper=1), right=dict(gripper=0)))]])


class HoldStillTests(unittest.TestCase):
    def test_a_call_without_targets_says_how_to_hold_still(self):
        from ars.front.agent_terminal.session.common import ArgumentError
        from ars.front.agent_terminal.session.eval_arms import ArmActions
        for own, hint in ((dict(delta_position=dict(type='array')), r'give left: {"delta_position": \[0, 0, 0\]}'), ({}, 'repeat your last target')):
            arm = dict(type='object', properties=own)
            schema = dict(type='object', properties=dict(duration_s=dict(type='number'), left=arm, right=arm), required=['duration_s'])
            with self.subTest(hint), self.assertRaisesRegex(ArgumentError, 'at least one arm.*without moving, ' + hint):
                ArmActions._act_arguments(Mock(), dict(duration_s=1), schema, dict(left=None, right=None))


class TranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_call_keeps_its_arguments_and_answer(self):
        tools, log, transcript = Mock(), io.StringIO(), io.StringIO()
        config = SimpleNamespace(tool_calls=10)
        ran = dict(exit_code=3, wall_s=.1, output='no such file /workspace/x')
        seen = [dict(type='image', mimeType='image/png', data='A' * 100), dict(type='text', text='{"camera": "wrist"}')]
        tools.call = AsyncMock(side_effect=[(json.dumps(ran), False), (seen, False), ('no', True), RuntimeError('worker lost')])
        episode = EpisodeTools(tools, None, log, config, lambda: None, transcript)
        with tempfile.TemporaryDirectory() as folder:
            episode.workspace = Path(folder)
            (episode.workspace/'c.py').write_text('def step(obs, mem): return None, None\n')
            await episode.call('ars_run_command', dict(command='cat x; exit 3'))
            await episode.call('ars_camera_capture', {})
            await episode.call('ars_run_controller', dict(path='c.py', duration_s=1))
            with self.assertRaises(RuntimeError):
                await episode.call('ars_run_controller', dict(path='../secret'))
        command, image, controller, lost = map(json.loads, transcript.getvalue().splitlines())
        self.assertEqual((command['arguments'], command['result']), (dict(command='cat x; exit 3'), ran))
        self.assertEqual(image['result'], [dict(type='image', mimeType='image/png', characters=100),
                                           dict(type='text', text=dict(camera='wrist'))])
        self.assertEqual((controller['status'], controller['result']), ('error', 'no'))
        self.assertIn('def step', controller['code'])
        self.assertEqual(lost['status'], 'interrupted')
        self.assertNotIn('code', lost)
        self.assertNotIn('cat x', log.getvalue())   # the short log stays as it was


if __name__ == '__main__':
    unittest.main()
