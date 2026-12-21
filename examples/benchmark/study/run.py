"""Run a fresh study episode using its policy-tier headless MCP endpoint."""
import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

import aiohttp

from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.session.headless import attach_mcp


def split(points, limit):
    # Knot batches of at most `limit` control ticks (the tool's call duration bound) and 24 knots; each later batch
    # starts by holding the previous batch's last target for one tick.
    batches, batch, duration = [], [], 0
    for point in points:
        if batch and (duration + point['steps'] > limit or len(batch) >= 24):
            batches.append(batch)
            batch = [dict(steps=1, values=batch[-1]['values'])]
            duration = 1
        batch.append(point)
        duration += point['steps']
    batches.append(batch)
    return batches


async def run_episode(folder, device, motion='motion.json'):
    task = json.loads((folder / 'task.json').read_text())
    points = json.loads((folder/motion).read_bytes())
    names = list(points[0]['values'])
    control_hz = json.loads((folder/'scene.json').read_text())['control_hz']
    config = EnvConfig(tier='policy', device=device)
    with open_env((folder/'scene.json', folder/'task.json'), config) as env:
        env.reset()
        async with attach_mcp(env, workspace=folder.parent) as endpoint:
            async with aiohttp.ClientSession(headers={'Authorization': 'Bearer '+endpoint.token},
                    timeout=aiohttp.ClientTimeout(total=None)) as session:
                async with session.post(endpoint.url, json=dict(jsonrpc='2.0', id=0, method='tools/list', params={})) as response:
                    tools = (await response.json())['result']['tools']
                schema = next(tool['inputSchema'] for tool in tools if tool['name'] == 'ars_run_controller')
                timed = schema['properties'].get('duration_s')
                batches = split(points, int(timed['maximum'] * control_hz + 1e-9) if timed else 4500)
                durations = []
                grasp_path = folder / 'grasp.json'
                grasp = json.loads(grasp_path.read_bytes()) if grasp_path.exists() else None
                adjustment = None
                elapsed = 0
                for index, batch in enumerate(batches):
                    params = dict(actuators=names, knots=[[p['steps'], *[p['values'][n] for n in names]] for p in batch])
                    if adjustment is not None:
                        for knot, row in enumerate(params['knots']):
                            blend = min(1, knot / grasp['blend_knots']) if elapsed == grasp['sample_tick'] else 1
                            for number, gain in enumerate(grasp['arm'], 1):
                                row[1 + names.index(f'actuator{number}')] += blend * gain * adjustment
                    arguments = dict(path='joint_path.py', params=params, wall_s=540,
                                     max_steps=sum(p['steps'] for p in batch))
                    elapsed += arguments['max_steps']
                    measure_grasp = grasp and elapsed == grasp['sample_tick']
                    if measure_grasp:
                        arguments['observe'] = [dict(name='fingers', kind='joint', entity='left_arm',
                                                     joints=grasp['joints'], values=['q'])]
                    duration_s = arguments['max_steps'] / control_hz
                    durations.append(duration_s)
                    if 'duration_s' in schema['properties']:
                        arguments = {k: v for k, v in arguments.items() if k in schema['properties']}
                        arguments['duration_s'] = duration_s
                    request = dict(jsonrpc='2.0', id=index+1, method='tools/call',
                                   params=dict(name='ars_run_controller', arguments=arguments))
                    async with session.post(endpoint.url, json=request) as response:
                        reply = (await response.json())['result']
                    if reply['isError']:
                        raise RuntimeError(reply['content'][0]['text'])
                    outcome = json.loads(reply['content'][0]['text'])
                    if outcome.get('stopped_by') == 'error':
                        raise RuntimeError(outcome['reason'])
                    if outcome.get('status') == 'INTERRUPTED':
                        break
                    if measure_grasp:
                        fingers = outcome['trajectories']['proprio']['fingers']['rows'][-1][1:]
                        pitch = sum(weight * (q - ref) for weight, q, ref
                                    in zip(grasp['weights'], fingers, grasp['reference']))
                        adjustment = min(grasp['limit'], max(-grasp['limit'], pitch))
                if any(tool['name'] == 'ars_finish' for tool in tools):
                    finish = dict(jsonrpc='2.0', id=len(batches)+1, method='tools/call',
                                  params=dict(name='ars_finish', arguments={}))
                    async with session.post(endpoint.url, json=finish) as response:
                        reply = (await response.json())['result']
                        if reply['isError']:
                            raise RuntimeError(reply['content'][0]['text'])
        verdict = env.evaluate()
        samples = env.worker.client.exchange('trial', payload=dict(action='replay_evidence'), timeout=None)['data']
        result = dict(task=task['name'], success=verdict.success, done=verdict.done,
                      step=verdict.step, reason=verdict.reason, command_durations_s=durations, samples=samples)
        result['start_state'] = env.start_state
        return result


async def episode(folder, device, output, motion='motion.json'):
    started = monotonic()
    try:
        result = await run_episode(folder, device, motion)
    except Exception as exc:
        result = dict(task=folder.name, success=False, done=True,
                      reason='fault', cause=f'{type(exc).__name__}: {exc}')
        output.write_text(json.dumps(result, indent=2)+'\n')
        raise
    result['wall_s'] = round(monotonic() - started, 3)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['bulb', 'lipstick', 'laptop', 'card', 'coin'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--motion', default='motion.json', help='recorded joint path in the task folder')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(episode(Path(__file__).resolve().parent/args.task, args.device, args.out, args.motion))
