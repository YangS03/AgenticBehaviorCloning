"""Multi-world MuJoCo C on the CPU (MuJoCo 4.1 mujoco.batch): N copies of the mujoco4-pid rig, each lifting its lever
to its own target angle, stepped as one N-world execution and, for comparison, one world after another.

Checks that every world matches its sequential run bit for bit and times both. Writes <out>/report.json and, with
--render, <out>/cpu-worlds.mp4: four of the worlds rendered with Nyx and tiled 2 x 2."""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ = 100
SECONDS = 3.
TILES = 4   # rendered worlds


def rig():
    spec = importlib.util.spec_from_file_location('mujoco4_pid', HERE.parent / 'mujoco4-pid/run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def targets(worlds):
    return np.linspace(math.radians(15), math.radians(90), worlds).astype(np.float32)


def state(execution, world, worlds):
    q, qd = execution.state_0.joint_q.numpy(), execution.state_0.joint_qd.numpy()
    n, m = len(q) // worlds, len(qd) // worlds
    return np.concatenate([q[world * n:(world + 1) * n], qd[world * m:(world + 1) * m]])


def run(out, *, worlds=64, render=None):
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-cpu-worlds', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = rig().scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    goal, steps = targets(worlds), round(SECONDS * CONTROL_HZ)
    shown = np.linspace(0, worlds - 1, TILES).round().astype(int).tolist()

    # Sequential: one single-world execution, each target from a reset start (compile once, not timed).
    single = compile_scene(config, device='cpu', use_cuda_graph=False, cache=context.cache)
    sequential, elapsed = [], 0.
    try:
        for world in range(worlds):
            single.reset()
            begin = time.perf_counter()
            for _ in range(steps):
                single.robots.set_actuator_controls('rig', {'pid': float(goal[world]), 'servo': float(goal[world])})
                single.step()
            elapsed += time.perf_counter() - begin
            sequential.append(state(single, 0, 1))
    finally:
        single.close()

    # Multi-world: one execution, every world stepped together by mujoco.batch.
    execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=context.cache, num_worlds=worlds)
    samples = {world: [] for world in shown}
    try:
        controls = wp.array(np.stack([goal, goal], 1), device='cpu')
        threads = execution.solver.batch.nthread
        if render is not None:
            snapshots = execution.snapshots()
            for world in shown:
                samples[world].append(snapshots[world])
        batched = 0.
        for step in range(steps):
            begin = time.perf_counter()
            execution.set_controls(controls)
            execution.step()
            batched += time.perf_counter() - begin
            if render is not None and step % 2:
                snapshots = execution.snapshots()
                for world in shown:
                    samples[world].append(snapshots[world])
        final = [state(execution, world, worlds) for world in range(worlds)]
    finally:
        execution.close()
    pid = [float(f[0]) for f in final]   # the PID joint comes first in the rig
    report = dict(worlds=worlds, threads=threads, control_steps=steps, substeps=config.substeps,
                  bit_identical_worlds=sum(bool(np.array_equal(a, b)) for a, b in zip(final, sequential)),
                  sequential_s=elapsed, batched_s=batched, speedup=elapsed / batched,
                  sequential_world_steps_per_s=worlds * steps / elapsed, batched_world_steps_per_s=worlds * steps / batched,
                  target_deg=[math.degrees(g) for g in goal], pid_error_deg=[math.degrees(p - g) for p, g in zip(pid, goal)])
    report['max_pid_error_deg'] = max(abs(e) for e in report['pid_error_deg'])
    if render is not None:
        report['video'] = tile(out, context, scene_path, samples, render, write_samples)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


def tile(out, context, scene_path, samples, render, write_samples):
    """Render each shown world with Nyx and tile the four videos 2 x 2 into <out>/cpu-worlds.mp4."""
    import av
    from ars.app.runtime.media.recording import render_recording
    from ars.base.project.media import Video
    clips = []
    for world, rows in samples.items():
        folder = context.path / f'world-{world}'
        folder.mkdir()
        write_samples(folder / 'episode-video-samples.npz', rows)
        clip = out / f'world-{world}.mp4'
        rendered = render_recording(folder, clip, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=30,
                                    size=(640, 360), device=render, cache=context.cache)
        if rendered['status'] != 'PASS':
            raise RuntimeError(f'world {world}: {rendered["problems"][:3]}')
        with av.open(str(clip)) as container:
            clips.append([frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)])
    video = out / 'cpu-worlds.mp4'
    frames = min(len(c) for c in clips)
    height, width, _ = clips[0][0].shape
    writer = Video(video, (2 * width, 2 * height), fps=30)
    for i in range(frames):
        writer.write(np.vstack([np.hstack([clips[0][i], clips[1][i]]), np.hstack([clips[2][i], clips[3][i]])]))
    writer.close()
    for world in samples:
        os.remove(out / f'world-{world}.mp4')
    return dict(path=str(video), worlds=list(samples), frames=frames, bytes=video.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--worlds', type=int, default=64)
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    args = parser.parse_args()
    result = run(args.out, worlds=args.worlds, render=args.render)
    print(json.dumps({k: v for k, v in result.items() if k not in ('target_deg', 'pid_error_deg')}, indent=1))
