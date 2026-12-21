"""MuJoCo 4 sleeping: a tabletop of resting boxes, without and with solver_options.sleep (MuJoCo-Warp, cuda).

The boxes drop onto a table and settle; with sleeping their kinematic trees fall asleep and stop being integrated, so a
control step costs less. A late box lands on the sleeping pile at about 2.3 s and wakes the boxes it touches.
Writes <out>/report.json and, with --render, <out>/sleeping.mp4 (Nyx, off | on side by side)."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 50, 4
TABLE_TOP = .4
HALF = .03   # 6 cm boxes
GRID, LAYERS = 12, 2   # 12 x 12 x 2 = 288 boxes
LATE_DROP = 25.   # the late box starts 25 m above the table: lands at ~2.3 s
SECONDS = 5.
MEASURE_S = 1.   # step time: mean over the last second (all asleep but the late box's neighbours)


def scene(out, *, sleep, camera=True):
    from scipy.spatial.transform import Rotation
    pitch = 2 * HALF + .012
    offset = (GRID - 1) * pitch / 2
    rng = np.random.default_rng(7)
    bodies = []
    for layer in range(LAYERS):
        for i in range(GRID * GRID):
            x, y = (i % GRID) * pitch - offset, (i // GRID) * pitch - offset
            z = TABLE_TOP + HALF + .02 + layer * (2 * HALF + .03)
            yaw = float(rng.uniform(-.4, .4))
            bodies.append(dict(name=f'box_{layer}_{i}', position=[x + float(rng.uniform(-.004, .004)), y, z], half_extents=[HALF] * 3,
                               quaternion=[0., 0., float(np.sin(yaw / 2)), float(np.cos(yaw / 2))], density=600.))
    bodies.append(dict(name='late', position=[.05, .03, TABLE_TOP + LATE_DROP], half_extents=[HALF * 1.5] * 3, density=600.))
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=0, bodies=bodies,
                    statics=[dict(name='table', kind='box', position=[0., 0., TABLE_TOP / 2], half_extents=[.6, .6, TABLE_TOP / 2])],
                    solver_options=dict(sleep=True) if sleep else {})
    if camera:
        centre, eye = np.array([0., 0., .45]), np.array([1.35, -1.55, 1.45])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=480, height=400, intrinsics=dict(fx=420., fy=420., cx=239.5, cy=199.5),
            mount=dict(kind='world', position=eye.tolist(),
                       quaternion=Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()))])
    path = out / ('scene-on.json' if sleep else 'scene-off.json')
    path.write_text(json.dumps(document, indent=1))
    return path


def simulate(out, *, sleep, device, graph, render, context):
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    scene_path = scene(out, sleep=sleep, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=graph, cache=context.cache)
    samples, awake, times = [execution.snapshot()], [], []
    try:
        rigid = execution.solver
        steps = round(SECONDS * CONTROL_HZ)
        for step in range(steps):
            start = time.perf_counter()
            execution.step()
            execution.settle()
            wp.synchronize_device(execution.model.device)
            times.append(time.perf_counter() - start)
            if sleep:
                awake.append(int(rigid.mjw_data.ntree_awake.numpy()[0]))
            if render is not None and step % 2:
                samples.append(execution.snapshot())
        body_q = execution.state_0.body_q.numpy()
        trees = int(rigid.mj_model.ntree)
    finally:
        execution.close()
    measured = times[-round(MEASURE_S * CONTROL_HZ):]
    run = dict(sleep=sleep, graph=graph, trees=trees, step_ms=round(1e3 * float(np.mean(measured)), 3),
               step_ms_first_second=round(1e3 * float(np.mean(times[5:CONTROL_HZ])), 3),
               pile_top_z=round(float(body_q[:-1, 2].max()), 4), late_z=round(float(body_q[-1, 2]), 4),
               fallen_off_table=int((body_q[:-1, 2] < TABLE_TOP).sum()))
    if sleep:
        run['awake_trees'] = dict((f'{t:.1f}s', awake[round(t * CONTROL_HZ) - 1]) for t in (.5, 1., 1.5, 2., 2.3, 2.5, 3., 4., 5.))
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        folder = context.path / ('on' if sleep else 'off')
        folder.mkdir(parents=True, exist_ok=True)
        write_samples(folder / 'episode-video-samples.npz', samples)
        video = out / f'sleeping-{"on" if sleep else "off"}.mp4'
        rendered = render_recording(folder, video, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=25,
                                    size=(480, 400), device=render, cache=context.cache)
        run['video'] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'))
    return run


def side_by_side(paths, labels, out):
    """One mp4 with the videos next to each other, each labelled (the shorter one holds its last frame)."""
    import av
    from PIL import Image, ImageDraw
    from ars.base.project.media import Video
    frames = []
    for path in paths:
        with av.open(str(path)) as container:
            frames.append([f.to_ndarray(format='rgb24') for f in container.decode(video=0)])
    first = [f[0] for f in frames]
    video = Video(out, (sum(f.shape[1] for f in first), first[0].shape[0]), fps=25)
    for i in range(max(map(len, frames))):
        panels = []
        for label, panel in zip(labels, frames):
            image = Image.fromarray(panel[min(i, len(panel) - 1)])
            ImageDraw.Draw(image).text((10, 40), label, fill=(20, 20, 20))
            panels.append(np.asarray(image))
        video.write(np.hstack(panels))
    video.close()


def run(out, *, device='cuda:0', graph=True, render=None):
    from ars.base.records.artifacts import RunContext
    from ars.base.contracts.scene.solver import UnsupportedSolverOption
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-sleeping', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    report = dict(device=device, boxes=GRID * GRID * LAYERS + 1, control_hz=CONTROL_HZ, substeps=SUBSTEPS)
    report['off'] = simulate(out, sleep=False, device=device, graph=graph, render=render, context=context)
    try:
        report['on'] = simulate(out, sleep=True, device=device, graph=graph, render=render, context=context)
        report['speedup'] = round(report['off']['step_ms'] / report['on']['step_ms'], 2)
    except UnsupportedSolverOption as refusal:
        report['on'] = dict(refused=dict(option=refusal.option, backend=refusal.backend, reason=refusal.reason))
    if render is not None and 'video' in report['on']:
        video = out / 'sleeping.mp4'
        side_by_side([report['off']['video']['path'], report['on']['video']['path']], ['sleep off', 'sleep on'], video)
        report['video'] = dict(path=str(video), bytes=video.stat().st_size)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda:0', help='physics device (cuda:0; cpu shows the refusal)')
    parser.add_argument('--no-graph', action='store_true', help='step without CUDA graph capture')
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    args = parser.parse_args()
    print(json.dumps(run(args.out, device=args.device, graph=not args.no_graph, render=args.render), indent=1))
