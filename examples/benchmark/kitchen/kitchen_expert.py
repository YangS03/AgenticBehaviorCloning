"""Run a kitchen task's recorded expert in a fresh episode through the policy-tier MCP endpoint."""
import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
import shutil
from time import monotonic

import aiohttp

from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.session.headless import attach_mcp
from ars.front.cli.eval_plumbing import rpc

ROOT = Path(__file__).resolve().parent
KNOTS = 24  # 23 actuator targets per knot fit the tool's 16 KiB parameter limit
LIMITS = dict(wall_s=540, step_timeout_s=30)  # the tool's longest wall times, for a busy machine


def calls(motion, limit):
    """Controller arguments that play ``motion`` ({names, start, knots: [[ticks, *targets]]}) in calls of at most
    ``limit`` control ticks, each starting from the target the previous one ended on."""
    start, batch, ticks = motion['start'], [], 0
    for knot in motion['knots']:
        if batch and (len(batch) == KNOTS or ticks + knot[0] > limit):
            yield ticks, dict(names=motion['names'], start=start, knots=batch)
            start, batch, ticks = batch[-1][1:], [], 0
        batch.append(knot)
        ticks += knot[0]
    yield ticks, dict(names=motion['names'], start=start, knots=batch)


async def drive(env, motion, directory, control_hz):
    workspace = directory/'agent'
    workspace.mkdir()
    shutil.copyfile(ROOT/'controller.py', workspace/'controller.py')
    async with attach_mcp(env, workspace=workspace) as endpoint:
        async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + endpoint.token},
                                         timeout=aiohttp.ClientTimeout(total=None)) as client:
            tools = (await rpc(client, endpoint, 'tools/list', {}))['tools']
            timed = next(t for t in tools if t['name'] == 'ars_run_controller')['inputSchema']['properties']['duration_s']
            with (directory/'commands.jsonl').open('w') as log:
                for ticks, params in calls(motion, int(timed['maximum']*control_hz + 1e-9)):
                    call = dict(name='ars_run_controller', arguments=dict(
                        path='controller.py', duration_s=ticks/control_hz, params=params, **LIMITS))
                    log.write(json.dumps(call) + '\n')
                    receipt = json.loads((await rpc(client, endpoint, 'tools/call', call))['content'][0]['text'])
                    if receipt.get('stopped_by') == 'error':
                        raise RuntimeError(receipt['reason'])
                    if env.evaluate().done:
                        return
                await rpc(client, endpoint, 'tools/call', dict(name='ars_finish', arguments={}))


def run(task_dir, motion_path, device, out, video):
    from ars.base.project.loading import load_project
    from ars.base.tasks.definition import load_task
    task_path = task_dir/'task.json'
    task = load_task(task_path)
    motion = json.loads(motion_path.read_bytes())
    directory = out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    os.environ['ARS_RENDER_APPEARANCE'] = str(Path(task.scene_path).parent/'appearance.json')
    started = monotonic()
    try:
        with open_env((task.scene_path, task_path), EnvConfig(tier='policy', device=device, camera_renderer='nyx_reference')) as env:
            env.reset(task.seed)
            asyncio.run(drive(env, motion, directory, task.scene.control_hz))
            verdict = env.evaluate()
            samples = Path(env.worker.client.exchange('trial', payload=dict(action='replay_evidence'), timeout=None)['data'])
            record = dict(task=task.name, seed=task.seed, start_state=env.start_state, evaluation=asdict(verdict),
                          sim_s=verdict.step/task.scene.control_hz, wall_s=monotonic() - started, samples=str(samples))
            cameras, cache = env.spec()['cameras'], env.context.cache
    except Exception as error:
        (directory/'fault.json').write_text(json.dumps(dict(
            task=task.name, seed=task.seed, error=type(error).__name__, cause=str(error), wall_s=monotonic() - started), indent=2))
        raise
    (directory/'result.json').write_text(json.dumps(record, indent=2))
    if video:
        from ars.agent_workflows_verified.scene_tools import final_video
        from ars.app.runtime.media.recording import render_recording
        from ars.base.project.media import Video
        final_video.render(task.scene_path, samples, directory/'video', profile='nyx', render_recording=render_recording,
                           video_writer=Video, load_project=load_project, device='cuda:0', cache=cache, cameras=cameras)
    print(json.dumps(record))
    return verdict.success


def main(task_dir):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--motion', type=Path, default=task_dir/'motion.json')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    raise SystemExit(0 if run(task_dir, args.motion, args.device, args.out, args.video) else 1)
