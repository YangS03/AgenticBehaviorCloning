"""Build the rod-in-hole scene root: composed UR5e + Robotiq 2F-85 pack, board and rod packs, scene.json, task.json.

    PYTHONPATH=src python examples/playground/sgs-rod/build.py --out <new directory outside the checkout>

Everything goes through public paths: `compose_tree` for the robot, v2 object packs over a pinned Git source for the
board and the rod (as examples/articulated/special-objects), an ars.task.v2 with the success Goal. Prints the scene and
task paths. See README.md.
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
import board  # noqa: E402

CONTROL_HZ = 100
SUBSTEPS = 4                               # 2.5 ms physics step (must be even)
ROBOT_XY = (-.12, .42)                     # UR5e base behind the board, left of its centre (the clip camera looks along +y)
ROBOT_YAW = -math.pi / 2
# Arm start (absolute joint positions): TCP at (-0.10, -0.08, 0.16), tool down, jaws along y. The wrist is on the far
# side of the tool (wrist_2 = +90 deg), as in the clip.
ARM_START = dict(zip(('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'),
                     (-3.3727, -1.0480, 1.3854, 1.2335, 1.5708, 1.3397)))
PAD_FRICTION = 2.                          # finger pads: the paper's value (its sim trains only with sticky pads)
BOARD_FRAME = 'board/board'                # goals are read in the board frame: they hold for any board pose
SEAT_XY_M = .0025                          # lateral gate: rod centre on the hole axis
SEAT_Z_M = .0015                           # depth gate: rod within 1.5 mm of standing on the base sheet (22 mm deep)
UPRIGHT_SIN = math.sin(math.radians(5.)) / math.sqrt(2.)   # orientation gate on each horizontal component of the rod axis
CLIP_CAMERA = dict(id='clip', width=960, height=540, fx=1612., eye=[.006, -.984, .385], target=[-.007, .116, .025])
VIEW_CAMERA = dict(id='view', width=960, height=540, fx=1300., eye=[-.48, -.62, .36], target=[-.01, -.08, .04])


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
    """Seated: the rod centre is on the hole axis within SEAT_XY_M, within SEAT_Z_M of the seated height (the rod
    standing on the base sheet under the plate) and the rod axis is within 5 deg of vertical (either end up), held for
    0.2 s. These are the orientation, lateral-position and insertion-depth gates of the paper (its numbers are not given)."""
    x, y = board.HOLE_XY
    leaf = lambda **k: dict(kind='object_link_axis', subject='rod/rod', frame=BOARD_FRAME, **k)
    return dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=[
        leaf(index=0, lower=x - SEAT_XY_M, upper=x + SEAT_XY_M),
        leaf(index=1, lower=y - SEAT_XY_M, upper=y + SEAT_XY_M),
        leaf(index=2, lower=board.SEATED_Z - .001, upper=board.SEATED_Z + SEAT_Z_M),
        leaf(index=0, axis=2, lower=-UPRIGHT_SIN, upper=UPRIGHT_SIN),
        leaf(index=1, axis=2, lower=-UPRIGHT_SIN, upper=UPRIGHT_SIN)])])


def lying(xy, yaw):
    """(position, xyzw quaternion) of the rod lying on the plate with its axis (local +z) along the heading `yaw`."""
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler('z', yaw) * Rotation.from_euler('y', 90, degrees=True)
    return [xy[0], xy[1], board.PLATE_TOP + board.ROD_R + .0003], rotation.as_quat().tolist()


def build(out, *, rod_xy=board.ROD_START, rod_yaw=board.ROD_START_YAW, arm_start=ARM_START, max_steps=1500):
    """Scene root `out`: pack/ (robot), source/ (Git), packs/, scene.json, task.json. Returns (scene, task) paths."""
    from ars.world.robots.parts.compose import add_overrides, compose_tree
    out = Path(out).resolve()
    if out.is_relative_to(REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    pack = out / 'pack'
    if not (pack / 'manifest.json').is_file():
        compose_tree(json.loads((HERE / 'ur5e-2f85.json').read_bytes()), pack, repo=REPO,
                     source_root=REPO / 'third_party/mujoco_menagerie', cache_root=out / 'cache', control_hz=CONTROL_HZ)
        add_overrides(pack, [dict(kind='geom', name=f'gripper__{side}_pad{k}', field='friction', value=[PAD_FRICTION, .005, .0001],
                                  reason='SGS paper: pad friction 2') for side in ('left', 'right') for k in (1, 2)])
    manifest = pack / 'manifest.json'
    source = out / 'source'
    report = board.write_all(source)
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'sgs rod in hole']):
        subprocess.run([*git, *args], check=True)
    objects = []
    for name in report:
        folder = out / 'packs' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        document = dict(schema_version=2, id=name, source='sgs-rod-example', entry=f'{name}/{name}.xml',
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        position, quaternion = ([0., 0., 0.], [0., 0., 0., 1.]) if name == 'board' else lying(rod_xy, rod_yaw)
        objects.append(dict(name=name, pack=f'packs/{name}/manifest.json', source_root='source', position=position,
                            pack_sha256=hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest(), quaternion=quaternion))
    robot = dict(name='robot', pack=str(manifest),
                 source_root=str(pack), position=[*ROBOT_XY, 0.],
                 quaternion=[0., 0., math.sin(ROBOT_YAW / 2), math.cos(ROBOT_YAW / 2)], ik=dict(backend='mink'),
                 speed_fraction=1.)  # scene-level (expert and RL policy share it). LEGACY: 1.0 only so old recorded trajectories/fixtures replay; new RL specs set their own fraction (>= 0.2) and re-record experts at it
    if arm_start is not None:
        robot['initial_joints'] = arm_start
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects,
                 camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera(CLIP_CAMERA), camera(VIEW_CAMERA)]))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    task = dict(schema='ars.task.v2', name='sgs-rod-in-hole', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='A 16 mm steel rod lies on the plate. Stand it up, pick it up and insert it into the hole of the plate until it is seated.',
                instructions=['Stand the rod on its end, grasp it from above and seat it in the hole.'],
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
