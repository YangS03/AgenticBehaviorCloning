"""Winch on a MuJoCo 4.1 tendon spool: a drum winds a pull-only cable that lifts a 2 kg load, holds it, then pays out
until the load is back on the floor and the cable hangs slack.

The cable (spatial tendon, springlength "0 L") runs from an anchor on the drum, around the drum by its hinge angle
(turns="3"), over a fairlead to the load's hook. Spools run on MuJoCo C only (cpu); cuda is refused. Writes
<out>/report.json and, with --render, <out>/winch.mp4: Nyx on the left, MuJoCo's own renderer (which draws the cable)
on the right."""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

os.environ.setdefault('MUJOCO_GL', 'egl')   # headless MuJoCo renderer for the right half of the video

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ, SUBSTEPS = 100, 4
RADIUS, MASS, G = .03, 2., 9.81   # drum radius (m), load mass (kg); rig/model.xml
# (end time s, drum target rad at that time): rest, wind in (a positive drum angle winds the cable on), hold, pay out,
# rest; linear in between.
PLAN = ((.5, 0.), (4.5, 16.), (6., 16.), (10.5, -2.), (11.5, -2.))
SIZE = (640, 360)


def scene(out, camera=True, pack=HERE, name='scene.json'):
    from scipy.spatial.transform import Rotation
    manifest = pack / 'manifest.json'
    document = dict(schema_version=1, solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, contact_gap=0, bodies=[],
                    robots=[dict(name='rig', pack=str(manifest), source_root=str(pack),
                                 position=[0, 0, 0], quaternion=[0, 0, 0, 1])])
    if camera:
        centre, eye = np.array([.18, 0., .5]), np.array([.75, -1.55, .8])
        forward = (centre - eye) / np.linalg.norm(centre - eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        document['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='view', model='pinhole', width=SIZE[0], height=SIZE[1], intrinsics=dict(fx=430., fy=430., cx=319.5, cy=179.5),
            mount=dict(kind='world', position=eye.tolist(),
                       quaternion=Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()))])
    path = out / name
    path.write_text(json.dumps(document, indent=1))
    return path


def render_scene(out):
    """The scene Nyx draws the recorded poses in. Nyx compiles it on CUDA, which refuses the spool and the damped cable
    (MuJoCo-Warp 4.1.0 runs neither), so its pack copy has a plain cylinder wrap and an undamped cable: same bodies,
    joints and looks, and the poses come from the CPU run."""
    import shutil
    pack = out / 'render-pack'
    shutil.rmtree(pack, ignore_errors=True)
    shutil.copytree(HERE, pack, ignore=shutil.ignore_patterns('*.py', '*.md', '__pycache__'))
    xml = (pack / 'rig/model.xml').read_text()
    (pack / 'rig/model.xml').write_text(xml.replace(' turns="3"', '').replace('damping="100"', 'damping="0"'))
    return scene(out, pack=pack, name='render-scene.json')


def target(t):
    previous = (0., 0.)
    for end, value in PLAN:
        if t <= end:
            return previous[1] + (value - previous[1]) * (t - previous[0]) / (end - previous[0])
        previous = (end, value)
    return PLAN[-1][1]


def run(out, *, device='cpu', render=None):
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.scene.compiler import compile_scene
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    context = RunContext.create(task_id='mujoco4-tendon-spool', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    scene_path = scene(out, camera=render is not None)
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    samples, frames, trace = [], [], []
    try:
        rigid = execution.solver
        model, data = rigid.mj_model, rigid.mj_data
        joint = {name: model.joint(next(j for j in range(model.njnt) if model.joint(j).name.endswith(name)))
                 for name in ('drum', 'lift')}
        rest = float(model.tendon_lengthspring[0][1])
        native = render is not None and _native(model)

        def read(t):
            return dict(t=t, target=target(t), drum=float(data.qpos[joint['drum'].qposadr[0]]),
                        lift=float(data.qpos[joint['lift'].qposadr[0]]), length=float(data.ten_length[0]),
                        tension=float(data.qfrc_passive[joint['lift'].dofadr[0]]))   # the lift joint has no damping

        if render is not None:
            samples.append(execution.snapshot())
            frames.append(native(data))
        for step in range(round(PLAN[-1][0] * CONTROL_HZ)):
            t = (step + 1) / CONTROL_HZ
            execution.robots.set_actuator_controls('rig', {'winch': target(t)})
            execution.step()
            trace.append(read(t))
            if render is not None and step % 2:
                samples.append(execution.snapshot())
                frames.append(native(data))
    finally:
        execution.close()
    report = dict(device=device, cable_rest_length_m=rest, **measure(trace, rest), trace=trace[::5])
    if render is not None:
        report['video'] = _video(out, context, scene_path, samples, frames, render, write_samples)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    return report


def measure(trace, rest):
    """Lift per drum radian while the cable is taut, holding tension, and the slack cable's force."""
    rows = {k: np.array([r[k] for r in trace]) for k in trace[0]}
    t = rows['t']
    lifting = (t > 1.5) & (t < 4.5)   # winding, load off the floor
    slope = np.polyfit(rows['drum'][lifting], rows['lift'][lifting], 1)[0]
    hold = (t > 5.5) & (t <= 6.)
    slack = rows['length'] < rest
    paying = (t > 6.) & slack
    return dict(lift_per_rad_m=float(slope), drum_radius_m=RADIUS,
                peak_lift_m=float(rows['lift'].max()), drum_angle_at_hold_rad=float(rows['drum'][hold].mean()),
                hold_tension_N=float(rows['tension'][hold].mean()), load_weight_N=MASS * G,
                slack_samples=int(paying.sum()), slack_max_abs_force_N=float(np.abs(rows['tension'][paying]).max()) if paying.any() else None,
                final_slack_m=float(rest - rows['length'][-1]), final_lift_m=float(rows['lift'][-1]),
                slack_from_s=float(t[paying][0]) if paying.any() else None)


def _native(model):
    """Frames of MuJoCo's own renderer, which draws the cable: the pack compiled by MuJoCo (plus a floor and a light),
    posed at each step's joint angles, looking at the rig like the Nyx camera."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(HERE / 'rig/model.xml'))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], rgba=[.6, .62, .66, 1])
    spec.worldbody.add_light(pos=[.4, -1.2, 2.5], dir=[0, .4, -1], diffuse=[.8, .8, .8])
    native = spec.compile()
    shown = mujoco.MjData(native)
    pairs = [(native.joint(j).qposadr[0], model.joint(next(k for k in range(model.njnt)
                                                           if model.joint(k).name.endswith(native.joint(j).name))).qposadr[0])
             for j in range(native.njnt)]
    renderer = mujoco.Renderer(native, SIZE[1], SIZE[0])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (.18, 0., .5)
    camera.distance, camera.azimuth, camera.elevation = 1.75, 70., -10.

    def frame(data):
        for mine, theirs in pairs:
            shown.qpos[mine] = data.qpos[theirs]
        mujoco.mj_forward(native, shown)
        renderer.update_scene(shown, camera)
        return renderer.render().copy()
    return frame


def _video(out, context, scene_path, samples, frames, render, write_samples):
    """Nyx (left) next to MuJoCo's renderer (right) as <out>/winch.mp4."""
    import av
    from ars.app.runtime.media.recording import render_recording
    from ars.base.project.media import Video
    write_samples(context.path / 'episode-video-samples.npz', samples)
    nyx = out / 'nyx.mp4'
    rendered = render_recording(context.path, nyx, scene=render_scene(out), renderer='nyx_fast', cameras=['view'], fps=30,
                                size=SIZE, device=render, cache=context.cache, overlay=False)
    if rendered['status'] != 'PASS':
        raise RuntimeError(f'nyx: {rendered["problems"][:3]}')
    with av.open(str(nyx)) as container:
        left = [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
    video = out / 'winch.mp4'
    picks = json.loads(Path(f'{nyx}.json').read_text())['frame_samples']   # the recorded sample each Nyx frame shows
    writer = Video(video, (2 * SIZE[0], SIZE[1]), fps=30)
    for image, sample in zip(left, picks):
        writer.write(np.hstack([image, frames[sample]]))
    writer.close()
    count = min(len(left), len(picks))
    os.remove(nyx)
    os.remove(f'{nyx}.json')
    return dict(path=str(video), frames=count, bytes=video.stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu', help='physics device (spools: cpu only)')
    parser.add_argument('--render', default=None, help='render device for the video (e.g. cuda:0); omitted: no video')
    args = parser.parse_args()
    result = run(args.out, device=args.device, render=args.render)
    print(json.dumps({k: v for k, v in result.items() if k != 'trace'}, indent=1))
