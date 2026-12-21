"""Several arms in one evaluated session, as two or three robots and as two TCP frames of one robot, on a CPU worker."""
import asyncio
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp

from ars.env import EnvConfig, open_env
from ars.front.cli.eval_episode import solve
from ars.front.cli.eval_plumbing import rpc
from ars.front.cli.eval_suite import Agent, Case

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT/'third_party/mujoco_menagerie'


def robot(name, pack, y=0.):
    return dict(name=name, pack=str(pack), position=[0, y, 0], source_root=str(MENAGERIE))


def write_task(folder, robots, arms):
    scene = json.loads((ROOT/'examples/playground/rl-reach/scene.json').read_text())
    (folder/'scene.json').write_text(json.dumps(dict(scene, robots=robots)))
    task = dict(schema='ars.task.v2', name='two-arms', scene='scene.json', text='Hold still.', instructions=['Hold still.'], seed=1,
                scene_sha256=hashlib.sha256((folder/'scene.json').read_bytes()).hexdigest(), max_steps=2000,
                goal=dict(kind='body_axis', subject='box', index=2, lower=.5, upper=.6), terminate_on_success=True,
                roles=[dict(role='student', tier=3)], budgets={}, policy=dict(arms=arms))
    (folder/'task.json').write_text(json.dumps(task))
    return folder/'task.json'


def undeclared_hands(folder):
    """The ALOHA pack without the notes which gripper belongs to which TCP, as in the humanoid packs."""
    pack = ROOT/'content/robots/assemblies/aloha'
    semantics = json.loads((pack/'semantics.json').read_text())
    for frame in semantics['tcp_frames'].values():
        frame.pop('gripper')
    (folder/'semantics.json').write_text(json.dumps(semantics))
    manifest = dict(json.loads((pack/'manifest.json').read_text()),
                    semantics_sha256=hashlib.sha256((folder/'semantics.json').read_bytes()).hexdigest())
    (folder/'manifest.json').write_text(json.dumps(manifest))
    return folder/'manifest.json'


class TwoArmTests(unittest.TestCase):
    def session(self, folder, task, script, after=lambda env: None):
        config = Agent('codex', 'unused', 'medium', 1800, 100, 1000, None, time.monotonic()+1800)
        result, steps = dict(first_success=None), []
        with open_env(task, EnvConfig(device='cpu', use_cuda_graph=False)) as env:
            observation, _ = env.reset(1)
            exchange = env.worker.client.exchange

            def audited(kind, *args, **kwargs):
                if kind == 'command' and args and args[0]['name'] == 'step':
                    steps.append(args[0])
                return exchange(kind, *args, **kwargs)

            async def agent(_, episode, config, workspace):
                async with aiohttp.ClientSession(headers={'Authorization': 'Bearer '+episode.token}) as client:
                    async def call(name, **args):
                        reply = await rpc(client, episode, 'tools/call', dict(name=name, arguments=args))
                        return json.loads(reply['content'][0]['text'])
                    call.workspace, call.steps, call.env = workspace, steps, env
                    call.tools = {row['name']: row for row in (await rpc(client, episode, 'tools/list', {}))['tools']}
                    await script(call)
                return 'finished'

            with patch.object(env.worker.client, 'exchange', audited), patch('ars.front.cli.eval_episode.CodexAgent.solve', agent):
                asyncio.run(solve(env, observation, config, Case('two', task, 1, 1, None, 'cpu'), folder, False, result))
                after(env)
        return [json.loads(line) for line in (folder/'transcript.jsonl').read_text().splitlines()]

    async def moves(self, call, frames):
        """Both arms move in one timed call; an arm left out keeps its target; each command stays on its own arm."""
        def reached(state):
            return {arm: (row['tcp'][frames[arm]] if isinstance(row['tcp'], dict) else row['tcp'])[2] for arm, row in state['arms'].items()}
        self.assertEqual(set(call.tools['ars_act_for']['inputSchema']['properties']), {'left', 'right', 'duration_s'})
        begin = await call('ars_robot_state')
        start = reached(begin)
        data = await call('ars_act_for', duration_s=.3, left=dict(delta_position=[0, 0, .08]), right=dict(delta_position=[0, 0, -.08]))
        self.assertEqual((data['steps_advanced'], len(call.steps)), (30, 1))
        self.assertEqual(data['step'], begin['step']+30)
        self.assertGreater(reached(data)['left'], start['left'])
        self.assertLess(reached(data)['right'], start['right'])
        self.assertIn('left: TCP', data['warning'])
        self.assertIn('right: TCP', data['warning'])
        data = await call('ars_act_for', duration_s=1, right=dict(delta_position=[0, 0, 0]))
        self.assertEqual([arm for arm, row in data['arms'].items() if 'target' in row], ['right'])
        self.assertGreater(reached(data)['left'], start['left']+.005)

        step = call.env._sample()['step']
        for args, reason in ((dict(), 'at least one arm'), (dict(box=dict(delta_position=[0, 0, 0])), "no argument 'box'"),
                             (dict(left=dict(delta_position=[0, 0, .01]), right=dict(delta_position=[0])), 'right: '),
                             (dict(left=dict(robot='box', delta_position=[0, 0, 0])), 'left: ')):
            with self.assertRaisesRegex(ValueError, reason):
                await call('ars_act_for', duration_s=.1, **args)
        with self.assertRaisesRegex(ValueError, 'arm'):
            await call('ars_robot_state', arm='box')
        self.assertEqual(call.env._sample()['step'], step)

    async def controllers(self, call, own, other):
        """`own`: an actuator of the left arm; `other`: one that is not."""
        (call.workspace/'hold.py').write_text(
            "def init(ctx): return dict(arms=sorted(ctx['arms']))\n"
            "def step(obs, mem): return {'left': {'actuators': {'values': {'%s': 0.05}}}}, None\n" % own)
        data = await call('ars_run_controller', path='hold.py', duration_s=.03)
        self.assertEqual((data['steps_advanced'], data['mem']['arms']), (3, ['left', 'right']))
        for command in ({'left': {'actuators': {'values': {other: 0}}}}, {'actuators': {'values': {own: 0}}},
                        {'left': {'actuators': {'instance': 'box', 'values': {own: 0}}}}):
            (call.workspace/'bad.py').write_text(f'def step(obs, mem): return {command!r}, None\n')
            with self.assertRaisesRegex(ValueError, 'command refused'):
                await call('ars_run_controller', path='bad.py', duration_s=.03)

    def test_two_robots(self):
        async def script(call):
            await self.moves(call, dict(left='default', right='default'))
            await self.controllers(call, 'actuator1', 'finger')
            row = dict(name='near', arm='right', kind='tcp', every=5)
            await call('ars_watch', action='add', watchers=[row])
            data = await call('ars_act_for', duration_s=.1, left=dict(delta_rotation=[0, 0, .05]))
            self.assertEqual(len(data['watch']['proprio']['near']['rows']), 2)

        with tempfile.TemporaryDirectory() as work:
            folder, pack = Path(work), ROOT/'content/robots/arms/franka-panda/manifest.json'
            task = write_task(folder, [robot('a', pack, .5), robot('b', pack, -.5)], dict(left=dict(robot='a'), right=dict(robot='b')))
            rows = self.session(folder, task, script)
        moved = next(row for row in rows if row['tool'] == 'ars_act_for')
        self.assertEqual(set(moved['arguments']), {'duration_s', 'left', 'right'})
        self.assertEqual(moved['result']['steps_advanced'], 30)
        self.assertIn('def step', next(row for row in rows if row['tool'] == 'ars_run_controller')['code'])

    def test_three_arms_with_different_ends(self):
        """A gripper, no end effector, and a hand without an arm: one call moves all, each with its own fields and limits."""
        async def script(call):
            act = call.tools['ars_act_for']
            fields = {arm: set(row.get('properties', ())) for arm, row in act['inputSchema']['properties'].items()}
            move = {'delta_position', 'delta_rotation'}
            self.assertEqual(fields, dict(claw={*move, 'gripper', 'end_effector'}, bare=move, fingers={'end_effector'}, duration_s=set()))
            self.assertRegex(act['description'], 'For `claw`:.* gripper .*For `bare`:.* arm .*For `fingers`:.* hand ')
            self.assertNotIn('both arms', json.dumps(call.tools))
            start = await call('ars_robot_state')
            data = await call('ars_act_for', duration_s=.5, claw=dict(delta_position=[0, 0, .02]), bare=dict(delta_position=[0, 0, 2]),
                              fingers=dict(end_effector=dict(hand={'if_mcp': .4})))
            self.assertEqual(len(call.steps), 1)
            for arm in ('claw', 'bare'):
                self.assertGreater(data['arms'][arm]['tcp'][2], start['arms'][arm]['tcp']['default'][2]+.001)
            self.assertAlmostEqual(data['arms']['fingers']['end_effector']['hand'][0], .4, delta=.05)
            self.assertIn('bare: ', data['warning'])
            with self.assertRaisesRegex(ValueError, "fingers: .*no argument 'delta_position'"):
                await call('ars_act_for', duration_s=.1, fingers=dict(delta_position=[0, 0, .01]))

        with tempfile.TemporaryDirectory() as work:
            folder, packs = Path(work), ROOT/'content/robots'
            hand = packs/'hands/leap-hand-right'
            robots = [robot('a', packs/'arms/franka-panda/manifest.json', 1.), robot('b', packs/'arms/ur5e/manifest.json', -1.),
                      dict(robot('c', hand/'manifest.json'), source_root=str(hand))]
            self.session(folder, write_task(folder, robots, dict(claw=dict(robot='a'), bare=dict(robot='b'), fingers=dict(robot='c'))), script)

    def test_two_frames_of_one_robot(self):
        async def script(call):
            channels = call.tools['ars_act_for']['inputSchema']['properties']
            self.assertIn('left_gripper', json.dumps(channels['left']))
            self.assertNotIn('right_gripper', json.dumps(channels['left']))
            await self.moves(call, dict(left='left', right='right'))
            await self.controllers(call, 'left/waist', 'right/waist')

        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            arms = {arm: dict(robot='a', tcp=arm, effectors=[f'{arm}_gripper']) for arm in ('left', 'right')}
            self.session(folder, write_task(folder, [robot('a', undeclared_hands(folder))], arms), script)


if __name__ == '__main__':
    unittest.main()
