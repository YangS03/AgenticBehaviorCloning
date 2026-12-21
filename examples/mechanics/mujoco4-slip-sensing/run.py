"""Contact slip sensing (MuJoCo 4 contact linvel/angvel) on a 20 deg ramp: a high-friction box sticks, a low-friction one slides.

Every control step reads the solver contacts (world.physics.probes.contact_forces, the agent's ars_contact_forces) and
records each box's slip speed against the analytic sliding speed g (sin a - mu cos a) t. Writes <out>/report.json and,
with --render, <out>/slip.mp4 (Nyx)."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 100, 4
DURATION_S = .6   # the sliding box starts pitching after ~0.6 s (README, limits)
ANGLE = math.radians(20.)
G = 9.81
RAMP = dict(centre=np.array([0., 0., .3]), half=np.array([.6, .35, .02]), friction=.05)
HALF = np.array([.06, .06, .025])   # box half extents [m]: flat, so it slides without rocking
BOXES = dict(stick=dict(friction=.6, y=-.15), slide=dict(friction=.15, y=.15))   # MuJoCo takes the larger friction


def analytic_speed(t, friction):
    """Sliding speed down the ramp from rest; 0 while static friction holds (tan a <= mu)."""
    return max(0., G * (math.sin(ANGLE) - friction * math.cos(ANGLE)) * t)


def scene(out, camera=True):
    from scipy.spatial.transform import Rotation
    tilt = Rotation.from_euler('y', ANGLE)   # +x end down: the slope runs along the ramp's +x
    quaternion = tilt.as_quat().tolist()
    bodies = []
    for name, box in BOXES.items():
        local = np.array([-.45, box['y'], RAMP['half'][2] + HALF[2] + 1e-4])
        bodies.append(dict(name=name, position=(RAMP['centre'] + tilt.apply(local)).tolist(), half_extents=HALF.tolist(),
                           quaternion=quaternion, density=500., friction=box['friction']))
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=.002,
                    bodies=bodies, robots=[], statics=[dict(name='ramp', kind='box', position=RAMP['centre'].tolist(),
                    quaternion=quaternion, half_extents=RAMP['half'].tolist(), friction=RAMP['friction'])])
    if camera:
        centre, eye = np.array([0., 0., .3]), np.array([.35, -1.6, .75])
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


def box_slip(reading):
    """Per box (relative to the ramp): mean slip velocity and point of its contacts, angular velocity, contact count."""
    result = {}
    for name in BOXES:
        slips, points, spins = [], [], []
        for c in reading['contacts']:
            labels = [s['body'] for s in c['shapes']]
            if name not in labels:
                continue
            sign = 1. if labels[1] == name else -1.   # velocities are of shapes[1] relative to shapes[0]
            slips.append(sign * np.array(c['slip_velocity_world_mps']))
            points.append(c['point_world_m'])
            spins.append(sign * np.array(c['angular_velocity_world_radps']))
        result[name] = dict(contacts=len(slips), slip=np.mean(slips, axis=0) if slips else np.zeros(3),
                            point=np.mean(points, axis=0) if points else None, spin=spins[0] if spins else np.zeros(3))
    return result


def run(out, *, device='cpu', render=None):
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.physics.probes.contact_forces import read_contact_forces
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-slip-sensing', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    downhill = np.array([math.cos(ANGLE), 0., -math.sin(ANGLE)])
    samples, trace = [], []
    try:
        labels = list(execution.model.body_label)
        index = {name: labels.index(name) for name in BOXES}
        samples.append(execution.snapshot())
        for step in range(round(DURATION_S * CONTROL_HZ)):
            execution.step()
            with execution.read_state() as state:
                reading = read_contact_forces(execution, state, max_contacts=64)
                body_q, body_qd = state.body_q.numpy(), state.body_qd.numpy()
            assert reading['sample_valid'], reading.get('reason')
            t = (step + 1) / CONTROL_HZ
            row = dict(t=t)
            for name, sensed in box_slip(reading).items():
                # The contact sample is the last substep's start: compare with the analytic speed at that time.
                t_sample = t - 1 / (CONTROL_HZ * SUBSTEPS)
                slip, b = sensed['slip'], index[name]
                # Independent check of the sensed slip from the body state: centre-of-mass velocity plus angular velocity
                # about the contact patch centre (the box com is its origin; the ramp is static). The state is one
                # substep later than the contact sample.
                rigid_body = body_qd[b, :3] + (np.cross(body_qd[b, 3:], sensed['point'] - body_q[b, :3])
                                               if sensed['contacts'] else 0.)
                row[name] = dict(contacts=sensed['contacts'], slip_downhill_mps=float(slip @ downhill),
                                 rigid_body_downhill_mps=float(rigid_body @ downhill),
                                 spin_radps=float(np.linalg.norm(sensed['spin'])), spin_world_radps=sensed['spin'].tolist(),
                                 slip_speed_mps=float(np.linalg.norm(slip)),
                                 body_downhill_mps=float(body_qd[index[name], :3] @ downhill),
                                 analytic_mps=analytic_speed(t_sample, max(BOXES[name]['friction'], RAMP['friction'])))
            trace.append(row)
            if render is not None:   # every control step (the video plays at 1/5 speed)
                samples.append(execution.snapshot())
    finally:
        execution.close()
    settled = [r for r in trace if r['t'] >= .2]   # past the contact settling of the first steps

    def errors(name, other):
        return [abs(r[name]['slip_downhill_mps'] - r[name][other]) for r in settled if r[name]['contacts']]

    summary = {name: dict(friction=max(box['friction'], RAMP['friction']),
                          final_slip_mps=trace[-1][name]['slip_downhill_mps'], final_analytic_mps=trace[-1][name]['analytic_mps'],
                          final_body_mps=trace[-1][name]['body_downhill_mps'],
                          samples_without_contact=sum(not r[name]['contacts'] for r in settled),
                          max_error_vs_analytic_mps=max(errors(name, 'analytic_mps')),
                          mean_error_vs_analytic_mps=float(np.mean(errors(name, 'analytic_mps'))),
                          max_error_vs_body_mps=max(errors(name, 'body_downhill_mps')),
                          max_error_vs_rigid_body_mps=max(errors(name, 'rigid_body_downhill_mps')),
                          max_body_error_vs_analytic_mps=max(abs(r[name]['body_downhill_mps'] - r[name]['analytic_mps'])
                                                             for r in settled),
                          max_spin_radps=max(r[name]['spin_radps'] for r in settled),
                          max_slip_speed_mps=max(r[name]['slip_speed_mps'] for r in settled))
               for name, box in BOXES.items()}
    report = dict(device=device, ramp_deg=math.degrees(ANGLE), tan_angle=math.tan(ANGLE), boxes=summary, trace=trace[::3])
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        write_samples(context.path / 'episode-video-samples.npz', samples)
        video = out / 'slip.mp4'
        rendered = render_recording(context.path, video, scene=scene_path, renderer='nyx_fast', cameras=['view'], fps=30, speed=.2,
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
