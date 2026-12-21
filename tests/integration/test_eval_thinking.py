"""An evaluation session with `thinking_time`: a box falls while the agent thinks, the goal sees it, and a replay of the recording
gives the same states. Without the option the clock stands still between the calls."""
import asyncio
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp

from ars.app.evaluation.control_replay import replay
from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.session.eval_actions import CLOCK_RUNS_TEXT
from ars.front.cli.eval_episode import solve
from ars.front.cli.eval_plumbing import rpc
from ars.front.cli.eval_suite import Agent, Case
from ars.front.cli.eval_thinking import ThinkingClock

ROOT = Path(__file__).resolve().parents[2]
HEIGHT = .53   # of the box: it lands after about .32 s


def falling(folder, limit=400):
    """The reach scene with its box in the air beside the arm, and the goal that the box is down."""
    source = ROOT/'examples/playground/rl-reach'
    scene = json.loads((source/'scene.json').read_text())
    scene['bodies'][0]['position'] = [.6, -.6, HEIGHT]   # clear of the arm
    for key in ('pack', 'source_root'):
        scene['robots'][0][key] = str((source/scene['robots'][0][key]).absolute())
    task = json.loads((source/'task.json').read_text())
    task.pop('scene_sha256')
    task.update(schema='ars.task.v2', text='The box is down.', goal=dict(kind='body_axis', subject='box', index=2, lower=0., upper=.05),
                terminate_on_success=True, max_steps=limit, budgets=dict(sim_steps=limit))
    for name, data in (('scene', scene), ('task', task)):
        (folder/f'{name}.json').write_text(json.dumps(data))
    return folder/'scene.json', folder/'task.json'


class ThinkingTime(unittest.TestCase):
    config = EnvConfig(device=os.environ.get('ARS_TEST_DEVICE', 'cpu'), use_cuda_graph=False)

    def run_agent(self, mode, folder, source, gap):
        """Three calls with `gap` seconds before the second and the third: (heights, steps, what the agent read, result, rows)."""
        clock, seen, read, result = [100.], [], [], dict(first_success=None)
        agent = Agent('codex', 'unused', 'medium', 1800, 100, 1000, None, time.monotonic()+1800, mode)

        async def play(_, episode, config, workspace):
            async with aiohttp.ClientSession(headers={'Authorization': 'Bearer '+episode.token}) as client:
                async def call(name, **args):
                    reply = await rpc(client, episode, 'tools/call', dict(name=name, arguments=args))
                    sample = env._sample()
                    height = sample['body_q'][next(i for i, n in enumerate(sample['body_names']) if 'box' in n)][2]
                    seen.append((sample['step'], round(height, 6)))
                    return reply['content'][0]['text']
                read.append((await rpc(client, episode, 'tools/list', {}))['tools'])
                read.append(json.loads(await call('ars_policy_spec')))
                clock[0] += gap
                state = json.loads(await call('ars_robot_state'))
                self.assertEqual(state['step'], seen[-1][0])   # the answer shows the world after the gap
                clock[0] += gap
                await call('ars_finish')
            return episode.verdict

        folder.mkdir()
        with open_env(source, self.config) as env, patch.object(ThinkingClock, 'now', staticmethod(lambda: clock[0])), \
                patch('ars.front.cli.eval_episode.CodexAgent.solve', play):
            observation, _ = env.reset()
            asyncio.run(solve(env, observation, agent, Case('fall', source, None, 1, None, 'cpu'), folder, False, result))
            env._trial('finish')
            env.active = False
            samples = folder/'episode.npz'
            shutil.copyfile(env.samples, samples)
        return seen, read, result, [json.loads(line) for line in (folder/'tools.jsonl').read_text().splitlines()], samples

    def test_the_world_goes_on_while_the_agent_thinks(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            source = falling(Path(tmp))
            seen, (tools, spec), result, rows, samples = self.run_agent('wall', Path(tmp)/'on', source, .2)
            still, (tools_off, spec_off), off, rows_off, _ = self.run_agent('off', Path(tmp)/'off', source, .2)
            (Path(tmp)/'short').mkdir()
            _, _, short, _, _ = self.run_agent('wall', Path(tmp)/'limited', falling(Path(tmp)/'short', limit=5), .2)
            again = replay(source, samples, config=self.config)

        self.assertEqual([step for step, _ in seen], [0, 20, 40])
        heights = [height for _, height in seen]
        self.assertAlmostEqual(heights[1], HEIGHT - .5*9.81*.2**2, delta=.015)
        self.assertLess(heights[2], .05)
        self.assertEqual(result['verdict'], 'success')
        self.assertTrue(30 <= result['first_success']['step'] <= 40, result)   # judged during the gap
        self.assertEqual(result['thinking_time'], dict(mode='wall', simulated_s=.4, waiting_steps=40, action_steps=0, gaps=2))
        self.assertEqual([row['thinking']['steps'] for row in rows], [0, 20, 20])
        for key in ('verdict', 'thinking_time'):   # waiting is no use of the step budget, neither for the calls nor for the judge
            self.assertEqual(short[key], result[key])
        first = result['first_success']['step']   # where the replay, which is judged at every tick, ends
        self.assertTrue(again['compare']['identical'], again['compare'])
        self.assertEqual((again['replayed']['first_success'], again['compare']['last_step']), (first, first))

        self.assertEqual(still, [(0, seen[0][1])]*3)   # off: nothing moves between the calls, and nothing mentions it
        self.assertEqual(off['verdict'], 'unsolved')
        self.assertFalse('thinking_time' in off or any('thinking' in row for row in rows_off))
        self.assertEqual(spec['limits'].pop('clock'), CLOCK_RUNS_TEXT)
        self.assertEqual(spec, spec_off)
        self.assertEqual([a['name'] for a, b in zip(tools, tools_off, strict=True) if a != b],
                         ['ars_run_command'] if any(t['name'] == 'ars_run_command' for t in tools) else [])


if __name__ == '__main__':
    unittest.main()
