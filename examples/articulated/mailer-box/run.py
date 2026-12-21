"""RETF mailer box folded from a flat B-flute blank by scripted paddles: plastic creases (MuJoCo 4 springyield) next to
the same box with elastic creases.

Both blanks go through the same assembly: walls, ears, side walls, roll strips, inner side walls, tuck and lid flaps,
lid with the tuck pushed inside the front wall. Then every paddle lets go. The plastic box keeps its folds and stays
closed; the elastic one springs open. Writes <out>/report.json and, with --render, <out>/mailer-box.mp4 (Nyx)."""
import argparse
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_spec = importlib.util.spec_from_file_location('mailer_box_model', HERE / 'mailer.py')
mailer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mailer)

CONTROL_HZ, SUBSTEPS = 100, 10   # 1 ms physics step (the model's timestep)
SETTLE_S = 6.                    # watched after every paddle is parked
DURATION_S = mailer.RELEASE_S + SETTLE_S
BOXES = ('plastic', 'elastic')
VIDEO = (1280, 720)
# MuJoCo's own defaults (pyramidal cone, impratio 1, 100 iterations) instead of ARS's grasp-oriented ones (elliptic,
# impratio 10, 4 iterations): the paddles hold thin panels edge-on against each other, which 4 iterations cannot resolve,
# and with the elliptic cone the inner side walls slip off the ears while they are folded (inner wall rests at 61 deg).
SOLVER = dict(solver_iterations=100, solver_options=dict(cone='pyramidal', impratio=1.))


def scene(out, camera=True):
    from scipy.spatial.transform import Rotation
    manifest = HERE / 'manifest.json'
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=0,
                    implicit_ground=False, bodies=[], **SOLVER,
                    robots=[dict(name='rig', pack=str(manifest), source_root=str(HERE),
                                 position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    if camera:
        centre, eye = np.array([0., .03, .05]), np.array([0., -.78, .58])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        width, height = VIDEO
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=width, height=height,
            intrinsics=dict(fx=.62 * width, fy=.62 * width, cx=(width - 1) / 2, cy=(height - 1) / 2),
            mount=dict(kind='world', position=eye.tolist(),
                       quaternion=Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()))])
    path = out / 'scene.json'
    path.write_text(json.dumps(document, indent=1))
    return path


def controls(t):
    """Actuator targets [rad] at time t: every arm's scheduled angle, measured from its park angle."""
    return {f'{box}_arm_{name}': math.radians(mailer.arm_angle(name, t) - mailer.park(name))
            for box in BOXES for name in mailer.arms()}


def run(out, *, device='cpu', render=None):
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mailer-box', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=device != 'cpu', cache=context.cache)
    samples, trace = [], []
    try:
        rigid = execution.solver
        m = rigid.mj_model
        named = lambda kind, count, name: next(i for i in range(count) if m.__getattribute__(kind)(i).name.endswith(name))
        joints = {box: {n: m.joint(named('joint', m.njnt, f'{box}_{n}')) for n in mailer.PANELS} for box in BOXES}
        bodies = {box: {n: named('body', m.nbody, f'{box}_{n}') for n in ('front', 'lid', 'tuck')} for box in BOXES}
        edge = {'front': mailer.H, 'lid': mailer.LLID, 'tuck': mailer.HT}   # panel length: crease to far edge

        def read():
            d = rigid.mj_data if rigid.use_mujoco_cpu else None
            qpos, plastic, xpos, xquat = ((d.qpos, d.plastic, d.xpos, d.xquat) if d is not None else
                                          (rigid.mjw_data.qpos.numpy()[0], rigid.mjw_data.plastic.numpy()[0],
                                           rigid.mjw_data.xpos.numpy()[0], rigid.mjw_data.xquat.numpy()[0]))
            row = {}
            for box in BOXES:
                row[box] = {n: math.degrees(float(qpos[j.qposadr[0]])) for n, j in joints[box].items()}
                # far edges (inner face) of the front wall, lid and tuck: z of body origin + R @ (0, length, 0); R[2, 1] of
                # the body quaternion (w, x, y, z) is 2 (y z + w x)
                z = {n: float(xpos[b][2] + 2 * (xquat[b][2] * xquat[b][3] + xquat[b][0] * xquat[b][1]) * edge[n])
                     for n, b in bodies[box].items()}
                row[f'{box}_lid_gap_mm'] = 1e3 * (z['lid'] - z['front'])          # lid's front edge above the front wall
                row[f'{box}_tuck_depth_mm'] = 1e3 * (z['front'] - z['tuck'])      # tuck edge below the front wall's top
            row['plastic_rest'] = {n: math.degrees(float(plastic[m.jnt_plasticadr[j.id]]))
                                   for n, j in joints['plastic'].items()}
            return row

        samples.append(execution.snapshot())
        for step in range(round(DURATION_S * CONTROL_HZ)):
            execution.robots.set_actuator_controls('rig', controls(step / CONTROL_HZ))
            execution.step()
            trace.append(dict(t=round((step + 1) / CONTROL_HZ, 4), **read()))
            if render is not None and step % 3 == 0:
                samples.append(execution.snapshot())
    finally:
        execution.close()
    final = trace[-1]
    after = [r for r in trace if r['t'] >= mailer.RELEASE_S]
    report = dict(device=device, yield_deg=mailer.YIELD_DEG, hold_end_s=mailer.HOLD_END, release_s=mailer.RELEASE_S,
                  duration_s=DURATION_S)
    for box in BOXES:
        creases = {}
        for n in mailer.PANELS:
            peak = max(r[box][n] for r in trace)
            entry = dict(peak_deg=peak, final_deg=final[box][n], springback_deg=peak - final[box][n])
            if box == 'plastic':
                entry['rest_deg'] = final['plastic_rest'][n]
            creases[n] = entry
        held = next(r for r in trace if r['t'] >= mailer.HOLD_END)[f'{box}_lid_gap_mm']
        gaps = [r[f'{box}_lid_gap_mm'] for r in after]
        report[box] = dict(creases=creases, lid_gap_mm=dict(held=held, parked=gaps[0], max_after=max(gaps), final=gaps[-1]),
                           tuck_depth_mm_final=final[f'{box}_tuck_depth_mm'])
    report['trace'] = [dict(t=r['t'], **{f'{box}_{k}': r[box][k] for box in BOXES for k in ('lid', 'tuck', 'front', 'side_l')},
                            **{k: r[k] for k in r if k.endswith('_mm')}) for r in trace[::10]]
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        write_samples(context.path / 'episode-video-samples.npz', samples)
        video = out / 'mailer-box.mp4'
        rendered = render_recording(context.path, video, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=30,
                                    size=VIDEO, device=render, cache=context.cache)
        report['video'] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                               problems=rendered['problems'][:3], bytes=video.stat().st_size if video.is_file() else 0)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu', help='physics device (cpu or cuda:0)')
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    args = parser.parse_args()
    result = run(args.out, device=args.device, render=args.render)
    print(json.dumps({k: v for k, v in result.items() if k != 'trace'}, indent=1))
