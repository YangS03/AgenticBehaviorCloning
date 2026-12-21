"""Elasto-plastic wire (MuJoCo 4 joint springyield) next to the same elastic wire: a presser bends both tips down and lifts.

The plastic wire keeps the bend (each joint's spring rest moved by peak deflection minus the yield angle); the elastic one
springs back to its gravity sag. Writes <out>/report.json and, with --render, <out>/plasticity.mp4 (Nyx)."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 100, 4
DURATION_S = 4.
DEPTH = .2  # presser travel [m]; the pad meets the wire after 0.054 m


def press(t):
    """Presser target [m] (negative = down): settle 0.3 s, press over 1 s, hold 0.5 s, lift over 0.5 s, then watch."""
    if t < 1.3:
        return -DEPTH * max(0., t - .3)
    if t < 1.8:
        return -DEPTH
    return -DEPTH * max(0., (2.3 - t) / .5)


def scene(out, camera=True):
    from scipy.spatial.transform import Rotation
    manifest = HERE / 'manifest.json'
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=0, bodies=[],
                    robots=[dict(name='rig', pack=str(manifest), source_root=str(HERE),
                                 position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    if camera:
        centre, eye = np.array([.2, 0., .45]), np.array([.75, -.95, .75])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=640, height=360, intrinsics=dict(fx=430., fy=430., cx=319.5, cy=179.5),
            mount=dict(kind='world', position=eye.tolist(),
                       quaternion=Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()))])
    path = out / 'scene.json'
    path.write_text(json.dumps(document, indent=1))
    return path


def run(out, *, device='cpu', render=None):
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-plasticity', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    samples, trace = [], []
    try:
        rigid = execution.solver
        m = rigid.mj_model
        wires = {w: [m.joint(j) for j in range(m.njnt) if m.joint(j).name.endswith(tuple(f'{w}_j{i}' for i in range(6)))]
                 for w in ('plastic', 'elastic')}
        yields = np.degrees([float(m.jnt_springyield[j.id]) for j in wires['plastic']])

        def read():
            qpos, plastic = ((rigid.mj_data.qpos, rigid.mj_data.plastic) if rigid.use_mujoco_cpu else
                             (rigid.mjw_data.qpos.numpy()[0], rigid.mjw_data.plastic.numpy()[0]))
            row = {w: [math.degrees(float(qpos[j.qposadr[0]])) for j in js] for w, js in wires.items()}
            row['plastic_rest'] = [math.degrees(float(plastic[m.jnt_plasticadr[j.id]])) for j in wires['plastic']]
            return row

        samples.append(execution.snapshot())
        for step in range(round(DURATION_S * CONTROL_HZ)):
            target = press(step / CONTROL_HZ)
            execution.robots.set_actuator_controls('rig', {'press_plastic': target, 'press_elastic': target})
            execution.step()
            trace.append(dict(t=(step + 1) / CONTROL_HZ, press_m=target, **read()))
            if render is not None and step % 2:
                samples.append(execution.snapshot())
    finally:
        execution.close()
    final = trace[-1]
    peak = np.max([r['plastic'] for r in trace], axis=0)
    expected_rest = np.where(peak > yields, peak - yields, 0.)  # monotone loading, unloading within the yield band
    tip = lambda angles: float(sum(.06 * math.sin(math.radians(a)) for a in np.cumsum(angles)))  # tip drop [m]
    report = dict(device=device, yield_deg=yields.tolist(), stiffness_Nm_per_rad=2.,
                  plastic=dict(peak_deg=peak.tolist(), final_deg=final['plastic'], rest_deg=final['plastic_rest'],
                               expected_rest_deg=expected_rest.tolist(),
                               rest_error_deg=float(np.max(np.abs(np.array(final['plastic_rest']) - expected_rest))),
                               tip_drop_m=tip(final['plastic'])),
                  elastic=dict(peak_deg=np.max([r['elastic'] for r in trace], axis=0).tolist(), final_deg=final['elastic'],
                               tip_drop_m=tip(final['elastic'])),
                  trace=trace[::5])
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        write_samples(context.path / 'episode-video-samples.npz', samples)
        video = out / 'plasticity.mp4'
        rendered = render_recording(context.path, video, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=30,
                                    size=(640, 360), device=render, cache=context.cache)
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
