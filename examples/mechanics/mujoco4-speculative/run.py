"""MuJoCo 4 speculative contacts: thin tiles dropped onto a 1 mm sheet, without and with solver_options.speculative.

Without it the fast tiles pass through the sheet between two physics substeps and land on the floor; with it MuJoCo C
adds the contact before the tiles reach the sheet and every tile stays on it. MuJoCo-Warp (cuda) refuses the option.
Writes <out>/report.json and, with --render, <out>/speculative.mp4 (Nyx, off | on side by side)."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 50, 4   # ARS scene defaults: 5 ms physics substep
SHEET_Z, SHEET_HALF = .3, .0005   # 1 mm sheet
TILE_HALF = (.04, .04, .002)   # 8 x 8 cm, 4 mm thick tiles
DROPS = (.05, .2, .5, 1., 1.6)   # drop heights above the sheet (m)
SECONDS = 1.6


def impact_speed(height):
    return math.sqrt(2 * 9.81 * height)


def scene(out, *, speculative, camera=True):
    from scipy.spatial.transform import Rotation
    xs = np.linspace(-.24, .24, len(DROPS))
    bodies = [dict(name=f'tile_{i}', position=[float(x), 0., SHEET_Z + SHEET_HALF + TILE_HALF[2] + h], half_extents=list(TILE_HALF),
                   density=2700.) for i, (x, h) in enumerate(zip(xs, DROPS))]
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, bodies=bodies,
                    statics=[dict(name='sheet', kind='box', position=[0., 0., SHEET_Z], half_extents=[.32, .2, SHEET_HALF])],
                    solver_options=dict(speculative=True) if speculative else {})
    if camera:
        centre, eye = np.array([0., 0., .42]), np.array([0., -1.45, .75])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=480, height=540, intrinsics=dict(fx=400., fy=400., cx=239.5, cy=269.5),
            mount=dict(kind='world', position=eye.tolist(),
                       quaternion=Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()))])
    path = out / ('scene-on.json' if speculative else 'scene-off.json')
    path.write_text(json.dumps(document, indent=1))
    return path


def simulate(out, *, speculative, device, render, context):
    from ars.base.project.loading import load_project
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    scene_path = scene(out, speculative=speculative, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    samples = [execution.snapshot()]
    try:
        names = [f'tile_{i}' for i in range(len(DROPS))]
        for step in range(round(SECONDS * CONTROL_HZ)):
            execution.step()
            samples.append(execution.snapshot())
        body_q = execution.state_0.body_q.numpy()
    finally:
        execution.close()
    tiles = []
    for i, height in enumerate(DROPS):
        z = float(body_q[i, 2])
        tiles.append(dict(name=names[i], drop_m=height, impact_speed_m_s=round(impact_speed(height), 3),
                          travel_per_substep_mm=round(1e3 * impact_speed(height) / (CONTROL_HZ * SUBSTEPS), 1),
                          final_z_m=round(z, 4), on_sheet=bool(z > SHEET_Z)))
    run = dict(speculative=speculative, tiles=tiles, on_sheet=sum(t['on_sheet'] for t in tiles))
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        folder = context.path / ('on' if speculative else 'off')
        folder.mkdir(parents=True, exist_ok=True)
        write_samples(folder / 'episode-video-samples.npz', samples)
        video = out / f'speculative-{"on" if speculative else "off"}.mp4'
        rendered = render_recording(folder, video, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=25, speed=.5,
                                    size=(480, 540), device=render, cache=context.cache)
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


def run(out, *, device='cpu', render=None):
    from ars.base.records.artifacts import RunContext
    from ars.base.contracts.scene.solver import UnsupportedSolverOption
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-speculative', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    report = dict(device=device, control_hz=CONTROL_HZ, substeps=SUBSTEPS, sheet_thickness_mm=2e3 * SHEET_HALF,
                  tile_thickness_mm=2e3 * TILE_HALF[2])
    report['off'] = simulate(out, speculative=False, device=device, render=render, context=context)
    try:
        report['on'] = simulate(out, speculative=True, device=device, render=render, context=context)
    except UnsupportedSolverOption as refusal:
        report['on'] = dict(refused=dict(option=refusal.option, backend=refusal.backend, reason=refusal.reason))
    if render is not None and 'video' in report['on']:
        video = out / 'speculative.mp4'
        side_by_side([report['off']['video']['path'], report['on']['video']['path']], ['speculative off', 'speculative on'], video)
        report['video'] = dict(path=str(video), bytes=video.stat().st_size)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu', help='physics device (cpu; cuda:0 shows the refusal)')
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    args = parser.parse_args()
    print(json.dumps(run(args.out, device=args.device, render=args.render), indent=1))
