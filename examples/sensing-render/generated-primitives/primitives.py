"""Generated primitives on a table: pack every shape of shapes.json as a kind "primitives" object (ars.world.assets.shapes.primitives),
drop them a few centimetres with a small tilt onto a table, record the run and render it with `ars video` (640x360,
with the geometry check). Prints one JSON line: paths, final tilt and speed per object, timings. See README.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOP_Z = .40                       # table top height, metres
TABLE = [.32, .25, .02]           # table top half extents
GRID = (.15, .13)                 # object spacing in x and y
CAMERA = dict(id='front', size=(640, 338), eye=[0., -.62, .78], target=[0., .01, .41], fx=560.)  # + 22-row bar = 360


def look_at(eye, target):
    """xyzw quaternion of an optical camera (x right, y down, z forward) at eye looking at target, world Z up."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward))).as_quat().tolist()


def table_geoms():
    leg = (TOP_Z - 2 * TABLE[2]) / 2
    wood = [.55, .4, .28, 1]
    return [dict(type='box', size=TABLE, pos=[0, 0, TOP_Z - TABLE[2]], rgba=wood, name='table_top')] + [
        dict(type='box', size=[.02, .02, leg], pos=[sx * (TABLE[0] - .03), sy * (TABLE[1] - .03), leg], rgba=wood,
             name=f'table_leg{i}') for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))]


def build_scene(out, *, drop_m=.03, tilt_deg=8., seed=0):
    """Scene root `out` (scene.json, source/ Git repository, packs/): the table and every shapes.json object above it,
    tilted by `tilt_deg` about a seeded horizontal axis, its lowest point `drop_m` above the top."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ars.world.assets.build.pack import build
    from ars.world.assets.shapes.primitives import shape
    spec = json.loads((HERE / 'shapes.json').read_text(encoding='utf-8'))
    out = Path(out)
    source, staging = out / 'source', out / 'staging'
    rng = np.random.default_rng(seed)
    objects = []

    def pack(name, geoms, **options):
        report = build(staging / name, name, dict(kind='primitives', geoms=geoms, **options))
        shutil.copytree(staging / name / name, source / name)
        shutil.copytree(staging / name / 'packs' / name, out / 'packs' / name)
        manifest = out / report['pack']
        return dict(name=name, pack=report['pack'], pack_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    source_root='source')

    objects.append(dict(pack('table', table_geoms(), free=False), position=[0, 0, 0], quaternion=[0, 0, 0, 1]))
    for k, row in enumerate(spec['objects']):
        geom = row['geom']
        params = {key: value for key, value in geom.items() if key not in ('type', 'rgba')}
        axis = rng.normal(size=2)
        rotation = Rotation.from_rotvec(math.radians(tilt_deg) * np.r_[axis / np.linalg.norm(axis), 0])
        low = rotation.apply(shape(geom['type'], params).visual.vertices)[:, 2].min()
        x, y = GRID[0] * (k % 3 - 1), GRID[1] * (1 - k // 3)
        objects.append(dict(pack(row['name'], [geom], density=spec['density']), position=[x, y, TOP_Z + drop_m - low],
                            quaternion=rotation.as_quat().tolist()))
    shutil.rmtree(staging)
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'generated primitives']):
        subprocess.run([*git, *args], check=True)
    (w, h), f = CAMERA['size'], CAMERA['fx']
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=4, solver_iterations=50,
                 ground_height=0, contact_gap=0, objects=objects,
                 camera_rig=dict(schema='ars.camera-rig.v1', cameras=[dict(
                     id=CAMERA['id'], model='pinhole', width=w, height=h,
                     intrinsics=dict(fx=f, fy=f, cx=(w - 1) / 2, cy=(h - 1) / 2),
                     mount=dict(kind='world', position=CAMERA['eye'], quaternion=look_at(CAMERA['eye'], CAMERA['target'])))]))
    path = out / 'scene.json'
    path.write_text(json.dumps(scene, indent=2) + '\n', encoding='utf-8')
    return path


def run(scene, device, seconds=4., every=2):
    """Step the scene, keep every `every`-th control step; returns (samples path, {object: final tilt deg, speeds},
    timings). Tilt: angle between the object's +Z axis and world +Z; mass as compiled."""
    import mujoco
    import numpy as np
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.physics.probes.inspection import MuJoCoReadback
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    config, _ = load_project(scene)
    ctx = RunContext.create(task_id='generated-primitives', candidate_commit='0' * 40)
    clock = time.perf_counter()
    e = compile_scene(config, device=device, use_cuda_graph=device != 'cpu', cache=ctx.cache)
    compile_s = time.perf_counter() - clock
    try:
        samples, steps = [e.snapshot()], round(seconds * config.control_hz)
        clock = time.perf_counter()
        for step in range(steps):
            e.step(1)
            if (step + 1) % every == 0:
                samples.append(e.snapshot())
        step_ms = (time.perf_counter() - clock) / steps * 1e3
        readback = MuJoCoReadback(e)
        m, data = readback.mj_model, readback.data()
        objects = [row['name'] for row in json.loads(Path(scene).read_text(encoding='utf-8'))['objects']]
        final = {}
        for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            joint = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)  # "<object>_<object>_worldbody_..." in the scene
            name = max((o for o in objects if joint == o or joint.startswith(o + '_')), key=len)
            a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
            w, x, y, z = data.qpos[a + 3:a + 7]
            up_z = 1 - 2 * (x * x + y * y) / (w * w + x * x + y * y + z * z)
            final[name] = dict(tilt_deg=round(math.degrees(math.acos(max(-1., min(1., up_z)))), 3),
                               height_m=round(float(data.qpos[a + 2]), 5),
                               speed_m_s=round(float(np.linalg.norm(data.qvel[v:v + 3])), 6),
                               spin_deg_s=round(math.degrees(float(np.linalg.norm(data.qvel[v + 3:v + 6]))), 4),
                               mass_kg=round(float(m.body_mass[m.jnt_bodyid[j]]), 6))
    finally:
        e.close()
    (scene.parent / 'run').mkdir(exist_ok=True)
    path = scene.parent / 'run' / 'episode-samples.npz'
    write_samples(path, samples)
    return path, final, dict(compile_s=round(compile_s, 2), step_ms=round(step_ms, 3), steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='new directory outside the checkout')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seconds', type=float, default=4.)
    parser.add_argument('--tilt', type=float, default=8., help='release tilt in degrees')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error('--out must be outside the checkout')
    if out.exists() and any(out.iterdir()):
        parser.error('--out must be a new or empty directory')
    scene = build_scene(out, tilt_deg=args.tilt, seed=args.seed)
    samples, final, timing = run(scene, args.device, args.seconds)
    result = dict(folder=str(out), scene=str(scene), samples=str(samples), final=final, **timing)
    if not args.no_video:
        common = [str(samples), '--scene', str(scene), '--camera', CAMERA['id'], '--height', str(CAMERA['size'][1]),
                  '--device', args.device]
        video = out / 'generated-primitives.mp4'
        subprocess.run([sys.executable, '-m', 'ars', 'video', *common, '--out', str(video), '--check-geometry',
                        '--still', f'{args.seconds - .1:g}'], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        physics = out / 'physics-view.mp4'
        subprocess.run([sys.executable, '-m', 'ars', 'video', *common, '--out', str(physics), '--view', 'physics',
                        '--still', f'{args.seconds - .1:g}', '--no-video'], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        summary = json.loads(Path(str(video) + '.json').read_text(encoding='utf-8'))
        result.update(video=str(video), physics_still=sorted(str(p) for p in out.glob('physics-view-*.png')),
                      geometry=summary.get('geometry'))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
