"""Build the nut-threading scene root: composed UR5e + Robotiq 2F-85 pack, board and nut packs, scene.json, task.json.

    PYTHONPATH=src python examples/playground/sgs-nut/build.py --out <new directory outside the checkout>

Everything goes through public paths: `compose_tree` for the robot, v2 object packs over a pinned Git source for the
board and the nut, an ars.task.v2 with the success Goal. Prints the scene and task paths. See README.md.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import nutbolt  # noqa: E402

CONTROL_HZ = 100
SUBSTEPS = 4                               # 2.5 ms physics step (must be even)
# MuJoCo-Warp contact pool per world (declared, so ars.world.physics.core.assembly.mujoco_capacity does not size it). MuJoCo-Warp puts
# the broadphase candidate pairs in this pool too, and the auto size (4 x collision shapes on moving bodies with several
# worlds) does not count the 120 static stud thread pieces: with the pool too small pairs are dropped and the nut falls
# through the thread and the plate (README.md, GPU capacity). A nut deep on the thread has up to 240 candidate pairs
# (measured on cuda, last expert time bin; 470 when the body was 24 sectors and the pool 1024); contacts peak at 24 on
# the plate. 640 is 2.7 x that peak; the pool is what most of the GPU memory per world goes to.
MJWARP_NCONMAX = 640
ROBOT_XY = (-.16, .45)                       # UR5e base behind the board (the clip camera looks along +y)
ROBOT_YAW = -math.pi / 2
NUT_START = (.075, -.15)                   # the nut lies flat on the plate, 95 mm left of the stud as in the clip
# Arm start (absolute joint positions): TCP 0.1 m above the nut start, tool down, jaws along y. Wrist on the far side
# of the tool (wrist_2 = +90 deg) as in the gear task.
ARM_START = dict(zip(('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'),
                     (-2.9779, -.6378, .7647, 1.4441, 1.5708, 1.7345)))
SEAT_XY_M = .0025                          # lateral gate (Factory/IsaacLab: 2.5 mm)
SEAT_Z_M = .0005                           # depth gate: bottom face within 0.5 mm of the plate, a quarter turn of thread
UPRIGHT_COS = math.cos(math.radians(5.))   # orientation gate
CLIP_CAMERA = dict(id='clip', width=960, height=540, fx=1200., eye=[-.01, -.96, .39], target=[.047, .052, .08])
VIEW_CAMERA = dict(id='view', width=960, height=540, fx=1700., eye=[.47, -.50, .26], target=[.15, -.15, .05])


def look_at(eye, target):
    """xyzw quaternion of an optical camera (x right, y down, z forward) at eye looking at target, world Z up."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward))).as_quat().tolist()


def camera(spec):
    w, h, f = spec['width'], spec['height'], spec['fx']
    return dict(id=spec['id'], model='pinhole', width=w, height=h, intrinsics=dict(fx=f, fy=f, cx=(w - 1) / 2, cy=(h - 1) / 2),
                mount=dict(kind='world', position=spec['eye'], quaternion=look_at(spec['eye'], spec['target'])))


def goal():
    """Threaded down and seated: the nut's origin (axis, bottom face) is on the stud axis within SEAT_XY_M, its bottom
    face within SEAT_Z_M of the plate and its axis within 5 deg of vertical, held for 0.2 s. The stud's thread reaches
    10 mm above the plate, so this depth is only reached by turning the nut about 3.5 turns down the thread."""
    x, y = nutbolt.STUD_XY
    leaf = lambda **k: dict(kind='object_link_axis', subject='nut/nut', **k)
    return dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=[
        leaf(index=0, lower=x - SEAT_XY_M, upper=x + SEAT_XY_M),
        leaf(index=1, lower=y - SEAT_XY_M, upper=y + SEAT_XY_M),
        leaf(index=2, lower=nutbolt.PLATE_TOP - .001, upper=nutbolt.PLATE_TOP + SEAT_Z_M),
        leaf(index=2, axis=2, lower=UPRIGHT_COS, upper=1.)])])


def build(out, *, nut_xy=NUT_START, nut_yaw=0., arm_start=ARM_START, max_steps=3000):
    """Scene root `out`: pack/ (robot), source/ (Git), packs/, scene.json, task.json. Returns (scene, task) paths."""
    from ars.world.robots.parts.compose import compose_tree
    out = Path(out).resolve()
    if out.is_relative_to(REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    pack = out / 'pack'
    if not (pack / 'manifest.json').is_file():
        compose_tree(json.loads((HERE / 'ur5e-2f85.json').read_bytes()), pack, repo=REPO,
                     source_root=REPO / 'third_party/mujoco_menagerie', cache_root=out / 'cache', control_hz=CONTROL_HZ)
    manifest = pack / 'manifest.json'
    source = out / 'source'
    report = nutbolt.write_all(source)
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'sgs nut']):
        subprocess.run([*git, *args], check=True)
    objects = []
    for name in report:
        folder = out / 'packs' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        document = dict(schema_version=2, id=name, source='sgs-nut-example', entry=f'{name}/{name}.xml',
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        position, yaw = ([0., 0., 0.], 0.) if name == 'board' else ([*nut_xy, nutbolt.PLATE_TOP + .0003], nut_yaw)
        objects.append(dict(name=name, pack=f'packs/{name}/manifest.json', source_root='source', position=position,
                            pack_sha256=hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest(),
                            quaternion=[0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]))
    robot = dict(name='robot', pack=str(manifest),
                 source_root=str(pack), position=[*ROBOT_XY, 0.],
                 quaternion=[0., 0., math.sin(ROBOT_YAW / 2), math.cos(ROBOT_YAW / 2)], ik=dict(backend='mink'),
                 speed_fraction=1.)  # scene-level (expert and RL policy share it). LEGACY: 1.0 only so old recorded trajectories/fixtures replay; new RL specs set their own fraction (>= 0.2) and re-record experts at it
    if arm_start is not None:
        robot['initial_joints'] = arm_start
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 mujoco_nconmax=MJWARP_NCONMAX, ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects,
                 camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera(CLIP_CAMERA), camera(VIEW_CAMERA)]))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    task = dict(schema='ars.task.v2', name='sgs-nut-thread', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='An M16 nut lies on the plate next to a threaded stud. Put the nut on the stud and thread it down until it sits on the plate.',
                instructions=['Pick up the nut, put it on the stud and turn it clockwise until it is seated on the plate.'],
                roles=[dict(role='expert', tier=1)], goal=goal(), max_steps=max_steps, seed=0, terminate_on_success=True)
    task_path = out / 'task.json'
    task_path.write_text(json.dumps(task, indent=1) + '\n', encoding='utf-8')
    (out / 'build-report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return scene_path, task_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps([str(p) for p in build(args.out)]))
