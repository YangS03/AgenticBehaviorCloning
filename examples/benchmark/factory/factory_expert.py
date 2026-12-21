"""Run a recorded two-arm factory motion in a fresh worker through the evaluated agent's own tools."""
import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
import shutil
from time import monotonic

import aiohttp
import numpy as np

from ars.env import EnvConfig, open_env
from ars.front.agent_terminal.session.headless import attach_mcp
from ars.front.cli.eval_plumbing import rpc

ROOT = Path(__file__).resolve().parent
CALL_KNOTS = 32  # 57 targets per knot must fit the 16 KiB parameter limit of one controller call.


def calls(knots, ticks, control_hz):
    for first in range(0, len(knots) - 1, CALL_KNOTS - 1):
        part = knots[first:first + CALL_KNOTS]
        yield dict(path='controller.py', duration_s=(len(part) - 1) * ticks / control_hz,
                   params=dict(ticks=ticks, knots=np.round(part.astype(float), 4).tolist()))


async def drive(env, motion, workspace):
    workspace.mkdir()
    shutil.copyfile(ROOT / 'controller.py', workspace / 'controller.py')
    async with attach_mcp(env, workspace=workspace) as endpoint:
        async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + endpoint.token},
                                         timeout=aiohttp.ClientTimeout(total=None)) as client:
            for arguments in calls(motion['knots'], int(motion['ticks']), env.task.scene.control_hz):
                response = await rpc(client, endpoint, 'tools/call', dict(name='ars_run_controller', arguments=arguments))
                receipt = json.loads(response['content'][0]['text'])
                if receipt.get('stopped_by') == 'error':
                    raise RuntimeError(receipt['reason'])
                if env.evaluate().done:
                    return
            await rpc(client, endpoint, 'tools/call', dict(name='ars_finish', arguments={}))


def run(task_dir, out, device, video):
    out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    with np.load(task_dir / 'expert.npz') as data:
        motion = dict(data)
    with open_env((task_dir / 'scene.json', task_dir / 'task.json'), EnvConfig(tier='policy', device=device, checkpoints=False)) as env:
        env.reset()
        asyncio.run(drive(env, motion, out / 'agent'))
        status, hz = env.evaluate(), env.task.scene.control_hz
        record = dict(task=env.task.name, seed=env.seed, start_state=env.start_state, evaluation=asdict(status), health=env.health(),
                      sim_s=status.step / hz, wall_s=round(monotonic() - started, 1), samples=str(env.samples))
        cache, samples = env.context.cache, env.samples
        cameras = [camera.id for camera in env.task.scene.camera_rig.cameras]
    (out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))
    if video and status.success:
        from ars.agent_workflows_verified.scene_tools import final_video
        from ars.app.runtime.media.recording import render_recording
        from ars.base.project.loading import load_project
        from ars.base.project.media import Video
        final_video.render(task_dir / 'scene.json', samples, out / 'video', profile='nyx', render_recording=render_recording,
                           video_writer=Video, load_project=load_project, device=device, cache=cache, cameras=cameras)
    return status.success


def main(task_dir):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    raise SystemExit(0 if run(task_dir, args.out.resolve(), args.device, args.video) else 1)
