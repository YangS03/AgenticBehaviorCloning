"""DC motor (MuJoCo 4 <dcmotor>) next to the classic position servo: both lift the same 4 kg lever load to horizontal.

The geared maxon RE 40 stalls where gravity equals its current-limited torque; the force-unlimited servo lifts anything.
Writes <out>/report.json and, with --render, <out>/dc-motor.mp4 (Nyx)."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 100, 4
SETTLE_S, RAMP_S, LIFT_S = .3, 1.5, 3.7   # the target ramps to horizontal over RAMP_S, like a planned motion
TARGET = math.pi / 2   # joint angle: horizontal arm
G = 9.81


def scene(out, camera=True):
    from scipy.spatial.transform import Rotation
    manifest = HERE / 'manifest.json'
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=0, bodies=[],
                    robots=[dict(name='rig', pack=str(manifest), source_root=str(HERE),
                                 position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    if camera:
        centre, eye = np.array([.12, 0., .45]), np.array([1.25, -1.45, .95])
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


def analytic():
    """Stall angle from the datasheet rating and the lever's gravity moment (rod 0.5 kg at 0.2 m, load 4 kg at 0.4 m)."""
    import mujoco
    from ars.world.robots.actuators.dc_motor import rating
    model = mujoco.MjModel.from_xml_path(str(HERE / 'rig/model.xml'))
    motor = rating(model, model.actuator('dc').id)
    moment = (.5 * .2 + 4. * .4) * G
    return dict(motor, gravity_moment_Nm=moment, stall_angle_rad=math.asin(motor['joint_torque_limit'] / moment))


def run(out, *, device='cpu', render=None):
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-dc-motor', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    expected = analytic()
    samples, trace = [], []
    try:
        rigid = execution.solver
        names = [rigid.mj_model.joint(j).name for j in range(rigid.mj_model.njnt)]
        joints = {name: rigid.mj_model.joint(next(n for n in names if n.endswith(f'_{name}_joint'))) for name in ('dc', 'servo')}

        def read():
            qpos, qvel, qfrc = ((getattr(rigid.mj_data, f) for f in ('qpos', 'qvel', 'qfrc_actuator')) if rigid.use_mujoco_cpu else
                                (getattr(rigid.mjw_data, f).numpy()[0] for f in ('qpos', 'qvel', 'qfrc_actuator')))
            return {name: dict(angle=float(qpos[j.qposadr[0]]), speed=float(qvel[j.dofadr[0]]), torque=float(qfrc[j.dofadr[0]]))
                    for name, j in joints.items()}

        samples.append(execution.snapshot())
        for step in range(round((SETTLE_S + LIFT_S) * CONTROL_HZ)):
            target = TARGET * min(1., max(0., (step / CONTROL_HZ - SETTLE_S) / RAMP_S))
            # The DC motor's position input is the motor shaft angle (gear x joint angle); the servo takes the joint angle.
            execution.robots.set_actuator_controls('rig', {'dc': expected['gear'] * target, 'servo': target})
            execution.step()
            trace.append(dict(t=(step + 1) / CONTROL_HZ, **read()))
            if render is not None and step % 2:
                samples.append(execution.snapshot())
    finally:
        execution.close()
    final = trace[-1]
    report = dict(device=device, datasheet='maxon RE 40 148877 (24 V), 43:1 gear, 10 A current limit', analytic=expected,
                  dc=dict(final_angle_deg=math.degrees(final['dc']['angle']), stall_angle_deg=math.degrees(expected['stall_angle_rad']),
                          stall_error_deg=math.degrees(final['dc']['angle'] - expected['stall_angle_rad']),
                          joint_torque_Nm=final['dc']['torque'], motor_torque_Nm=final['dc']['torque'] / expected['gear'],
                          peak_speed_rad_s=max(abs(r['dc']['speed']) for r in trace)),
                  servo=dict(final_angle_deg=math.degrees(final['servo']['angle']), joint_torque_Nm=final['servo']['torque']),
                  trace=trace[::5])
    if render is not None:
        from ars.app.runtime.media.recording import render_recording
        write_samples(context.path / 'episode-video-samples.npz', samples)
        video = out / 'dc-motor.mp4'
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
    print(json.dumps({k: v for k, v in result.items() if k not in ('trace', 'analytic')}, indent=1))
