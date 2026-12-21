"""The clock that keeps running while an evaluated agent thinks: how much time a gap is, and what ends it."""
import asyncio
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from ars.front.agent_terminal.session import eval_command
from ars.front.agent_terminal.session.common import ArgumentError
from ars.front.agent_terminal.session.eval_actions import CLOCK_RUNS_TEXT, EvalActions
from ars.front.cli.eval_agent import EVAL_INSTRUCTIONS, eval_instructions
from ars.front.cli.eval_thinking import CATCH_UP_S, CHUNK, LATE_NOTE, ThinkingClock, parse
from ars.front.cli.eval_tools import EpisodeTools


class Clock(ThinkingClock):
    time = 0.

    def now(self):
        return self.time


class ThinkingTests(unittest.IsolatedAsyncioTestCase):
    slow = 0.   # wall seconds per simulated second

    def episode(self, mode):
        """An episode at 100 Hz whose simulation is a counter."""
        thinking, tools, log = Clock(mode, 100), Mock(), io.StringIO()

        async def hold(ticks, access):
            thinking.time += self.slow*ticks/100
            return ticks
        tools.hold = AsyncMock(side_effect=hold)
        tools.call = AsyncMock(return_value=('{}', False))
        episode = EpisodeTools(tools, None, log, SimpleNamespace(tool_calls=100),
                               lambda: None, None, thinking)
        return episode, thinking, lambda: [json.loads(line) for line in log.getvalue().splitlines()]

    def test_modes(self):
        self.assertIsNone(parse('off'))
        self.assertEqual([parse(t) for t in ('wall', 'wall:0.5', 'tokens:20')], [('wall', 1.), ('wall', .5), ('tokens', 20.)])
        for wrong in ('', 'on', 'wall:', 'wall:0', 'wall:-1', 'wall:nan', 'wall:inf', 'tokens', 'tokens:', 'tokens:0', 'off:1', None, 2):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, 'thinking_time must be off'):
                parse(wrong)

    def test_only_this_mode_tells_the_agent(self):
        self.assertEqual(eval_instructions(None), EVAL_INSTRUCTIONS)
        self.assertEqual(eval_instructions(None, True), f'{EVAL_INSTRUCTIONS} {CLOCK_RUNS_TEXT}')
        self.assertIn('; no simulated time passes and nothing keeps', eval_command.tool()['description'])
        self.assertIn('; simulated time passes while it runs, and nothing keeps', eval_command.tool(True)['description'])

    async def test_measured_time(self):
        episode, thinking, rows = self.episode('wall:2')
        thinking.time = 50.
        await episode.call('ars_policy_spec', {})   # nothing was answered before: no gap
        thinking.time += .254   # 50.8 ticks; the rest of the tick is kept for the next gap
        await episode.call('ars_policy_spec', {})
        thinking.time += .001
        await episode.call('ars_policy_spec', {})
        self.assertEqual([row['thinking']['steps'] for row in rows()], [0, 50, 1])
        self.assertEqual(thinking.record(), dict(mode='wall:2', simulated_s=.51, waiting_steps=51, gaps=2))

    async def test_calls_sent_together_have_no_gap_and_our_own_work_is_free(self):
        episode, thinking, rows = self.episode('wall')

        async def slow(*args):
            await asyncio.sleep(0)
            thinking.time += 5.   # rendering
            return '{}', False
        episode.tools.call = slow
        await episode.call('ars_camera_capture', {})
        thinking.time += 1.
        await asyncio.gather(episode.call('ars_camera_capture', {}), episode.call('ars_robot_state', {}))
        self.assertEqual([row['thinking']['steps'] for row in rows()], [0, 100, 0])

    async def test_shell_commands_count(self):
        episode, thinking, rows = self.episode('wall')
        episode.tools.call = AsyncMock(return_value=(json.dumps(dict(exit_code=0, wall_s=1.5)), False))
        await episode.call('ars_run_command', dict(command='sleep 1.5'))
        await episode.call('ars_policy_spec', {})
        self.assertEqual([row['thinking']['steps'] for row in rows()], [0, 150])

    async def test_output_tokens_count_one_call_late(self):
        episode, thinking, rows = self.episode('tokens:20')
        usage = dict(output=0)
        thinking.output_tokens = lambda: usage['output']
        shell = AsyncMock(return_value=(json.dumps(dict(exit_code=0, wall_s=1.5)), False))
        for tokens, name in ((100, 'ars_policy_spec'), (50, 'ars_run_command'), (0, 'ars_robot_state'), (30, 'ars_finish')):
            thinking.time += 60.   # the measured time does not matter
            episode.tools.call = shell if name == 'ars_run_command' else AsyncMock(return_value=('{}', False))
            await episode.call(name, {})
            usage['output'] += tokens   # reported once the call is answered
        self.assertEqual([row['thinking']['steps'] for row in rows()], [0, 200, 250, 0])   # 2 s; 1 s and the command's 1.5 s
        self.assertEqual(thinking.record(), dict(mode='tokens:20', simulated_s=4.5, waiting_steps=450, gaps=2, output_tokens=150,
                                                 note=LATE_NOTE))
        usage['output'] = 10   # the session was started again
        self.assertEqual(thinking.gap(thinking.time), 20)

    async def test_a_gap_too_long_for_one_tool_call_is_caught_up_in_several(self):
        episode, thinking, rows = self.episode('wall')
        await episode.call('ars_policy_spec', {})
        self.slow = 2.
        thinking.time += 400.   # takes 800 s
        answer, failed = await episode.call('ars_finish', {})
        self.assertTrue(failed and answer.startswith('Not carried out') and '(100 s to go)' in answer, answer)
        self.assertEqual((episode.tools.call.await_count, rows()[-1]['status'], episode.verdict), (1, 'not run', None))
        self.assertEqual(rows()[-1]['thinking']['steps'], CATCH_UP_S/self.slow*100)
        self.assertEqual(await episode.call('ars_finish', {}), ('{}', False))
        self.assertEqual((thinking.steps, thinking.gaps, episode.verdict), (40000, 1, 'finished'))
        self.assertLessEqual(max(c.args[0] for c in episode.tools.hold.await_args_list), CHUNK)

    async def test_a_simulation_that_cannot_go_on_answers_through_the_call(self):
        episode, thinking, rows = self.episode('wall')
        await episode.call('ars_policy_spec', {})
        thinking.time += 1.
        episode.tools.hold = AsyncMock(side_effect=RuntimeError('step: physics fault'))
        self.assertEqual(await episode.call('ars_policy_spec', {}), ('{}', False))
        self.assertEqual((rows()[-1]['thinking']['steps'], rows()[-1]['thinking_error']), (0, 'step: physics fault'))

    async def test_waiting_leaves_the_step_limit_of_the_actions_alone(self):
        tools = EvalActions.__new__(EvalActions)
        tools.waits, tools.bridge = [[0, 5000], [5010, 5030]], Mock(state=AsyncMock(return_value=dict(step=5040)))
        tools.env = SimpleNamespace(task=SimpleNamespace(max_steps=30, scene=SimpleNamespace(control_hz=100)))
        access = SimpleNamespace(policy={}, session='s')
        with self.assertRaisesRegex(ArgumentError, r': 0\.1 s left'):   # 20 of the 30 steps were its own
            await tools._timed('ars_act_for', dict(duration_s=.11), access)


if __name__ == '__main__':
    unittest.main()
