"""Build the gear-mesh scene root: composed UR5e + Robotiq 2F-85 pack, board and gear packs, scene.json, task.json.

    PYTHONPATH=src python examples/playground/sgs-gear/build.py --out <new directory outside the checkout>

Everything goes through public paths: `compose_tree` for the robot, v2 object packs over a pinned Git source for the
board and gears (as examples/articulated/special-objects), an ars.task.v2 with the success Goal. Returns/prints the
scene and task paths. See README.md.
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
import gears  # noqa: E402

CONTROL_HZ = 100
SUBSTEPS = 4                               # 2.5 ms physics step (must be even)
ROBOT_XY = (0., .50)                       # UR5e base behind the board (the clip camera looks along +y)
ROBOT_YAW = -math.pi / 2
BEARING_GAP = .0003                        # the hinged gears ride this far above the plate (shaft shoulder)
GEAR_START = (.015, .0)                    # medium gear start: where the human sets it down in the clip, hub DOWN
# Arm start (absolute joint positions): TCP at (0.02, 0, 0.16), tool down, jaws along y. The wrist is on the far side
# of the tool (wrist_2 = +90 deg), so that it rises when the tool tips forward to level; on the near side it would dip
# into the board.
ARM_START = dict(zip(('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'),
                     (-3.3727, -1.0480, 1.3854, 1.2335, 1.5708, 1.3397)))
BOARD_FRAME = 'board/board'                # goals are read in the board frame: they hold for any board pose
SEAT_XY_M = .0025                          # lateral gate (Factory/IsaacLab gear-mesh: 2.5 mm)
SEAT_Z_M = .0015                           # depth gate: the gear's bottom face within 1.5 mm of the plate
UPRIGHT_COS = math.cos(math.radians(5.))   # orientation gate
CLIP_CAMERA = dict(id='clip', width=960, height=540, fx=3300., eye=[.0, -1.83, .44], target=[.0, -.02, -.01])
VIEW_CAMERA = dict(id='view', width=960, height=540, fx=1500., eye=[-.42, -.62, .36], target=[.01, -.03, .04])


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
    """Seated and meshed: the medium gear's origin (axis, bottom face) is on the target shaft axis within SEAT_XY_M,
    its bottom face within SEAT_Z_M of the plate, and its axis within 5 deg of vertical, held for 0.2 s. With the
    10 mm tooth faces of all three gears at the same height and centre distances of 30.5 / 50.5 mm, this depth can
    only be reached with the teeth interleaved, so the depth gate is also the meshing gate."""
    x, y = gears.shaft_positions()['medium']
    subject = 'gear_medium/gear_medium'
    leaf = lambda **k: dict(kind='object_link_axis', subject=subject, frame=BOARD_FRAME, **k)
    return dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=[
        leaf(index=0, lower=x - SEAT_XY_M, upper=x + SEAT_XY_M),
        leaf(index=1, lower=y - SEAT_XY_M, upper=y + SEAT_XY_M),
        leaf(index=2, lower=gears.PLATE_TOP - .001, upper=gears.PLATE_TOP + SEAT_Z_M),
        leaf(index=2, axis=2, lower=UPRIGHT_COS, upper=1.)])])


def build(out, *, gear_xy=GEAR_START, gear_yaw=0., arm_start=ARM_START, max_steps=1600):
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
    report = gears.write_all(source)
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', 'sgs gear mesh']):
        subprocess.run([*git, *args], check=True)
    shafts = gears.shaft_positions()
    objects = []
    for name in report:
        folder = out / 'packs' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        document = dict(schema_version=2, id=name.replace('_', '-'), source='sgs-gear-example', entry=f'{name}/{name}.xml',
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        if name == 'board':
            position, yaw = [0., 0., 0.], 0.
        elif name == 'gear_medium':
            # Upside down as in the clip (teeth up, standing on its hub): Rz(yaw) Rx(180 deg).
            height = gears.GEARS['medium']['height']
            objects.append(dict(name=name, pack=f'packs/{name}/manifest.json', source_root='source',
                                position=[gear_xy[0], gear_xy[1], gears.PLATE_TOP + height + .0005],
                                pack_sha256=hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest(),
                                quaternion=[math.cos(gear_yaw / 2), math.sin(gear_yaw / 2), 0., 0.]))
            continue
        else:
            # Half a tooth pitch on the large gear puts a tooth space of both neighbours towards the medium shaft.
            kind = name.split('_')[1]
            position = [*shafts[kind], gears.PLATE_TOP + BEARING_GAP]
            yaw = math.pi / gears.GEARS[kind]['teeth'] if kind == 'small' else math.pi + math.pi / gears.GEARS[kind]['teeth']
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
                 ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects,
                 camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera(CLIP_CAMERA), camera(VIEW_CAMERA)]))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    task = dict(schema='ars.task.v2', name='sgs-gear-mesh', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='The medium gear lies upside down on the plate. Turn it over and seat it on the empty shaft so that it meshes with the small and the large gear.',
                instructions=['Turn the medium gear hub-up and seat it on the empty shaft, meshed with both neighbours.'],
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
