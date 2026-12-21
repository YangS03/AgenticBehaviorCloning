"""Exercise the live adapter's MCP surface on a checkpoint branch."""
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import aiohttp

from ars.base.contracts.world_frame import compose_pose
from ars.env import EnvConfig, open_env
from ars.front.cli.eval_branch import probe_branch
from ars.front.cli.eval_episode import solve
from ars.front.cli.eval_plumbing import rpc
from ars.front.cli.eval_suite import Agent, Case


def snapshot(env):
    state = env.worker.client.exchange("display")["data"]
    return json.dumps([state, asdict(env.evaluate())], sort_keys=True).encode()


def exercise(case, folder):
    config = Agent("codex", "unused", "medium", 1800, 100, 1000, None, time.monotonic()+1800)
    matrix = []
    with open_env(case.source, EnvConfig(device=case.device, use_cuda_graph=False)) as primary:
        primary.reset(case.seed)
        before = snapshot(primary)
        with probe_branch(primary, case.source) as (branch, observation, _):
            robot = branch.spec()["robots"][0]
            result = dict(first_success=None)
            step_calls = []
            exchange = branch.worker.client.exchange

            def audited(kind, *args, **kwargs):
                if kind == "command" and args and args[0]["name"] == "step":
                    step_calls.append(args[0]["name"])
                return exchange(kind, *args, **kwargs)

            async def agent(_, episode, config, workspace):
                controller = workspace/"matrix.py"
                controller.write_text("def init(ctx): return ctx['params']\n"
                                      "def step(obs, mem): return mem['cmd'], None\n")
                async with aiohttp.ClientSession(headers={"Authorization": "Bearer "+episode.token}) as client:
                    async def call(name, **args):
                        reply = await rpc(client, episode, "tools/call", dict(name=name, arguments=args))
                        return json.loads(reply["content"][0]["text"])

                    names = {row["name"] for row in (await rpc(client, episode, "tools/list", {}))["tools"]}
                    assert {"ars_act_for", "ars_run_controller", "ars_finish", "ars_give_up"} <= names
                    hz = branch.task.scene.control_hz
                    for hidden in ("ars_play", "ars_pause", "ars_act", "ars_eval_status", "ars_set_state"):
                        assert hidden not in names
                        with unittest.TestCase().assertRaises(ValueError):
                            await call(hidden)
                    start = branch._sample()["step"]
                    for duration in (0, 1.5/hz, 61):
                        with unittest.TestCase().assertRaises(ValueError):
                            await call("ars_act_for", duration_s=duration, delta_position=[0, 0, 0])
                    assert branch._sample()["step"] == start
                    data = await call("ars_act_for", duration_s=2/hz, delta_position=[.12, 0, 0])
                    assert data['steps_advanced'] == 2 and data['step'] == start+2, data
                    assert 'limited' in data['warning'], data
                    assert 'ars_base_state' not in names   # the base of this arm is fixed
                    sample = branch._sample()
                    inputs = next(r['inputs'] for r in sample['model_robots'] if r['instance'] == robot)
                    actuator = next(iter(branch.spec()['limits'][robot]['arm_actuators']))
                    cmd = dict(actuators=dict(instance=robot, values={actuator: inputs[actuator]}))
                    data = await call("ars_run_controller", path=controller.name, duration_s=3/hz, params=dict(cmd=cmd))
                    assert data['commands_applied'] == 3 and data['steps_advanced'] == 3, data
                    await asyncio.sleep(.1)
                    assert branch._sample()['step'] == start+5
                    await rpc(client, episode, 'tools/call', dict(name='ars_finish', arguments={}))
                    assert episode.verdict == 'finished'
                    matrix.extend([2, 3])
                return episode.verdict

            with patch.object(branch.worker.client, "exchange", audited), \
                 patch("ars.front.cli.eval_episode.CodexAgent.solve", agent):
                asyncio.run(solve(branch, observation, config, case, folder, False, result))
            assert step_calls == ["step"], step_calls
        assert before == snapshot(primary), "primary episode state changed during branch probe"
    return matrix


class ClockTests(unittest.TestCase):
    def test_policy_matrix_and_branch_isolation(self):
        root = Path(__file__).resolve().parents[2]/"examples/playground/rl-reach"
        case = Case("reach", (root/"scene.json", root/"task.json"), None, 1, None, "cpu")
        with tempfile.TemporaryDirectory() as work:
            self.assertEqual(len(exercise(case, Path(work))), 2)
