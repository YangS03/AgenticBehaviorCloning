"""Build the scene root: composed UR5e + Robotiq 2F-85, the cabinet / tape / remote object packs over a pinned Git
source, the behaviour sidecar, scene.json and one ars.task.v2 per mechanism.

    PYTHONPATH=src python examples/articulated/robot-mechanisms/build.py --out <new directory outside the checkout>

Layout: the card-index cabinet stands on the floor, front towards -y; the tape measure sits on its top at the front
edge (the hook overhangs it) and the remote lies on its top to the right. The arm stands on the floor in front and to
the right. Returns/prints the scene and task paths. See README.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import mechanisms as mech  # noqa: E402

CONTROL_HZ = 100
SUBSTEPS = 4
CABINET_TOP = 0.25
ROBOT_XY, ROBOT_YAW = (0.40, -0.62), math.pi / 2       # base on the floor, facing +y
PLACES = {'cabinet': ((0., 0., 0.), 0.),
          'tape': ((-0.075, -0.2 + mech.CASE[1] / 2, CABINET_TOP), 0.),
          'remote': ((0.075, 0.03, CABINET_TOP + 0.0002), 0.)}
# Goals (see README): the drawer's total extension 0.30 m with the rail at its stop; the tape paid out 250 mm and
# locked for 1 s, then unlocked and back at rest; the code 1234 submitted with #.
DRAWER = 'upper'
DRAWER_TARGET_M, DRAWER_TOL_M = 0.30, 0.01
TAPE_TARGET_MM, TAPE_TOL_MM = 250., 5.
CODE = 1234
CAMERAS = {'overview': dict(eye=[0.62, -1.28, 0.78], target=[0.05, -0.22, 0.17], fx=1100.),
           'drawer': dict(eye=[-0.62, -0.95, 0.42], target=[0.0, -0.30, 0.15], fx=1200.),
           'tape': dict(eye=[-0.42, -0.72, 0.48], target=[-0.075, -0.36, 0.25], fx=1500.),
           'remote': dict(eye=[0.30, -0.30, 0.62], target=[0.075, 0.02, 0.26], fx=1700.)}


def look_at(eye, target):
    """xyzw quaternion of an optical camera (x right, y down, z forward) at eye looking at target, world Z up."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward))).as_quat().tolist()


def camera(name, spec, width=1280, height=720):
    f = spec['fx']
    return dict(id=name, model='pinhole', width=width, height=height, intrinsics=dict(fx=f, fy=f, cx=(width - 1) / 2, cy=(height - 1) / 2),
                mount=dict(kind='world', position=spec['eye'], quaternion=look_at(spec['eye'], spec['target'])))


def yaw_quat(yaw):
    return [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]


def goals():
    """{task name: (text, Goal)}."""
    outer, inner = f'cabinet/{DRAWER}_outer', f'cabinet/{DRAWER}_inner'
    stop = mech.STAGE_TRAVEL_M
    rest = DRAWER_TARGET_M - stop
    drawer = dict(kind='hold_for', seconds=.3, of=[dict(kind='all', of=[
        dict(kind='object_joint', subject=outer, lower=stop - mech.SEQUENCE_MARGIN_M, upper=stop + .005),
        dict(kind='object_joint', subject=inner, lower=rest - DRAWER_TOL_M, upper=rest + DRAWER_TOL_M)])])
    locked = dict(kind='hold_for', seconds=1., of=[dict(kind='all', of=[
        dict(kind='object_state', subject='tape_out_mm', lower=TAPE_TARGET_MM - TAPE_TOL_MM, upper=TAPE_TARGET_MM + TAPE_TOL_MM),
        dict(kind='object_state', subject='tape_locked', lower=1, upper=1)])])
    tape = dict(kind='all', of=[dict(kind='once', of=[locked]), dict(kind='hold_for', seconds=.3, of=[dict(kind='all', of=[
        dict(kind='object_state', subject='tape_out_mm', lower=0, upper=2.),
        dict(kind='object_state', subject='tape_locked', lower=0, upper=0)])])])
    keypad = dict(kind='object_state', subject='submitted', lower=CODE, upper=CODE)
    return {
        'drawer': (f'Pull the top drawer of the card-index cabinet out to {DRAWER_TARGET_M:.2f} m. It runs on two-stage '
                   'telescopic slides: the rail stage must be fully out and the drawer stage out the rest of the way.', drawer),
        'tape': (f'Pull the tape measure hook out to {TAPE_TARGET_MM / 10:.0f} cm, lock the blade with the lock button, let '
                 'go, then unlock it so that the blade retracts.', tape),
        'keypad': (f'Type the code {CODE} on the remote and confirm it with the # key.', keypad)}


def write_source(source):
    report = mech.write_all(source)
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'robot mechanisms']):
        subprocess.run([*git, *args], check=True)
    return report


def build(out, *, menagerie=None, max_steps=3000, with_robot=True):
    """Scene root `out`: pack/ (robot), source/ (Git), packs/, behavior.json + behavior.py, scene.json, task-<name>.json.
    Returns (scene path, {task name: task path})."""
    out = Path(out).resolve()
    if out.is_relative_to(REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    robots = []
    if with_robot:
        from ars.world.robots.parts.compose import compose_tree
        pack = out / 'pack'
        if not (pack / 'manifest.json').is_file():
            compose_tree(json.loads((HERE / 'ur5e-2f85.json').read_bytes()), pack, repo=REPO,
                         source_root=Path(menagerie or REPO / 'third_party/mujoco_menagerie'), cache_root=out / 'cache',
                         control_hz=CONTROL_HZ)
        manifest = pack / 'manifest.json'
        robots.append(dict(name='robot', pack=str(manifest),
                           source_root=str(pack), position=[*ROBOT_XY, 0.], quaternion=yaw_quat(ROBOT_YAW),
                           ik=dict(backend='mink'), speed_fraction=1.))
    source = out / 'source'
    if source.exists():
        shutil.rmtree(source)
    entries = write_source(source)
    objects = []
    for name, entry in entries.items():
        folder = out / 'packs' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        document = dict(schema_version=2, id=f'mech-{name}', source='robot-mechanisms-example', entry=entry,
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        position, yaw = PLACES[name]
        objects.append(dict(name=name, pack=f'packs/{name}/manifest.json', source_root='source', position=list(position),
                            quaternion=yaw_quat(yaw), pack_sha256=hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest()))
    (out / 'behavior.json').write_text(json.dumps(mech.behavior(), indent=1) + '\n', encoding='utf-8')
    shutil.copyfile(HERE / 'behavior.py', out / 'behavior.py')
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 contact_gap=0, robots=robots, objects=objects, behavior='behavior.json',
                 camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera(k, v) for k, v in CAMERAS.items()]))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    tasks = {}
    for name, (text, goal) in goals().items():
        task = dict(schema='ars.task.v2', name=f'robot-mechanisms-{name}', scene='scene.json',
                    scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(), text=text, instructions=[text],
                    roles=[dict(role='expert', tier=1)], goal=goal, max_steps=max_steps, seed=0, terminate_on_success=True)
        tasks[name] = out / f'task-{name}.json'
        tasks[name].write_text(json.dumps(task, indent=1) + '\n', encoding='utf-8')
    return scene_path, tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--menagerie', type=Path, default=None, help='mujoco_menagerie checkout (default: the submodule)')
    args = parser.parse_args()
    scene, tasks = build(args.out, menagerie=args.menagerie)
    print(json.dumps(dict(scene=str(scene), tasks={k: str(v) for k, v in tasks.items()})))
