"""YAM version of the SGS gear-mesh task: scene/task build and a scripted expert.

    PYTHONPATH=src python examples/playground/sgs-yam/gear.py --out <dir outside the checkout> [--trials 4] [--trace]

The board is the shared printable baseplate (board/sgs_board.py: gear set, rod hole and nut stud on one plate); the
gears, their shaft positions, the Goal and the cameras are sgs-gear's (gears.py, build.goal). See README.md for the adaptations.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sgs-gear'))
import yam  # noqa: E402
import gears  # noqa: E402
import build as ur5e_build  # noqa: E402  (sgs-gear/build.py: Goal, cameras, constants)
import perturb  # noqa: E402  (sgs-gear/perturb.py: trial start perturbations)
sys.path.insert(0, str(HERE / 'board'))
import sgs_board  # noqa: E402  (the shared printable baseplate)

CONTROL_HZ, SUBSTEPS = ur5e_build.CONTROL_HZ, yam.SUBSTEPS
ROBOT_XY = sgs_board.ROBOT_XY  # (0, 0.27); UR5e: (0, 0.50). YAM reaches less far; gear and shaft are 0.27-0.33 m out
ROBOT_YAW = sgs_board.ROBOT_YAW
MJWARP_NJMAX, MJWARP_NCONMAX = 3072, 160  # MuJoCo-Warp per-world capacity at 4096 worlds: 96 overflows under joint-delta exploration, 256 does not fit a 48 GB card (31 GB peak at 160)
ARM_START = None               # filled from the first probe (tool down above the gear)
SIDE_CAMERA = dict(id='side', width=1280, height=720, fx=1700., eye=[.42, -.36, .17], target=[.0, -.05, .04])
MEDIUM = gears.GEARS['medium']
TIP_R = gears.MODULE * MEDIUM['teeth'] / 2 + gears.MODULE


def build(out, *, gear_xy=ur5e_build.GEAR_START, gear_yaw=0., arm_start=ARM_START, max_steps=5000):
    """Scene root `out`: source/ (Git), packs/, scene.json, task.json. Returns (scene, task) paths."""
    out = Path(out).resolve()
    if out.is_relative_to(yam.REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    report = sgs_board.write_parts(source, 'gear')
    yam.git_commit(source, 'sgs gear mesh')
    objects = []
    for name, (pack, sha) in yam.object_packs(out, source, report, 'sgs-gear-yam-example').items():
        if name == 'gear_medium':
            position = [gear_xy[0], gear_xy[1], gears.PLATE_TOP + MEDIUM['height'] + .0005]
            quaternion = [math.cos(gear_yaw / 2), math.sin(gear_yaw / 2), 0., 0.]     # hub down, as in sgs-gear
        else:
            position, quaternion = sgs_board.fixture_pose(name)
        objects.append(dict(name=name, pack=pack, source_root='source', position=position, pack_sha256=sha, quaternion=quaternion))
    robot = yam.robot_entry([*ROBOT_XY, 0.], ROBOT_YAW, arm_start, out)
    cameras = [ur5e_build.camera(ur5e_build.CLIP_CAMERA), ur5e_build.camera(ur5e_build.VIEW_CAMERA), yam.camera(SIDE_CAMERA), yam.camera(sgs_board.TOP_CAMERA)]
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 mujoco_njmax=MJWARP_NJMAX, mujoco_nconmax=MJWARP_NCONMAX,
                 ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects, camera_rig=dict(schema='ars.camera-rig.v1', cameras=cameras))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    import hashlib
    task = dict(schema='ars.task.v2', name='sgs-gear-mesh-yam', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='The medium gear lies upside down on the plate. Turn it over and seat it on the empty shaft so that it meshes with the small and the large gear.',
                instructions=['Turn the medium gear hub-up and seat it on the empty shaft, meshed with both neighbours.'],
                roles=[dict(role='expert', tier=1)], goal=yam.release_goal(ur5e_build.goal(), sgs_board.PLATE_TOP), max_steps=max_steps, seed=0, terminate_on_success=True)
    task_path = out / 'task.json'
    task_path.write_text(json.dumps(task, indent=1) + '\n', encoding='utf-8')
    return scene_path, task_path


# ---------------------------------------------------------------------------------------------------------------- expert
# Same strategy as sgs-gear/run.py (ring grasp, lean, hub regrasp, turn in the air, lower over the shaft, push + twist);
# the 2F-85 linkage numbers are replaced by the linear_4310's (parallel rails: pad tips at a fixed tool depth).
RING = yam.hold(2 * TIP_R)    # across the tooth tips; like every hold on this gripper it runs at the 50 N per pad limit
HUB = yam.hold(2 * MEDIUM['hub_r'])
RELEASE = yam.rail(.057)       # as sgs-gear: pad gap 57 mm lets go of the 42 mm tooth ring and the 30 mm hub
PUSH = yam.rail(.012)          # pad gap 12 mm: the two pad tips land on the hub's end face, either side of the bore
_RIM = (TIP_R - MEDIUM['hub_r'], MEDIUM['height'] - gears.FACE)
LEAN_DEG = math.degrees(math.atan2(_RIM[0], _RIM[1]))
LEAN_PIVOT_Z = (TIP_R * _RIM[1] + gears.FACE / 2 * _RIM[0]) / math.hypot(*_RIM)
LEAN_XY = (.0, .02)            # board frame: 80 mm in front of the empty shaft, clear of the two board gears
CARRY_Z = .055
PAD_RING_GAP = .0012
HUB_TIP_PAST = .003
# The fingers widen from the tips towards the hand (FINGER_FLARE_DEG per side) and the hub is only 12 mm long, so a
# finger square to the gear axis lands its edges on the tooth tips and never reaches the hub. The hub grasp leans the
# hand back from the tooth ring by HUB_TILT_DEG and holds the hub as far from the ring as the finger edge needs.
HUB_TILT_DEG = 16.            # more sets the wrist camera down on the plate


def hub_axial():
    """Distance from the tooth face to the pad centre line on the hub that keeps the finger edge PAD_RING_GAP clear of
    the tooth ring, from the pad tips up to where the fingers leave the tooth circle."""
    tilt, flare = math.radians(HUB_TILT_DEG), math.tan(math.radians(yam.FINGER_FLARE_DEG))
    reach = (0., HUB_TIP_PAST + math.sqrt(TIP_R ** 2 - MEDIUM['hub_r'] ** 2))     # along the finger, from the pad tips
    return gears.FACE + PAD_RING_GAP + max((yam.FINGER_TIP_HALF + d * flare) * math.cos(tilt) - (d - HUB_TIP_PAST) * math.sin(tilt)
                                           for d in reach)


SEAT_TILT_DEG = 8.
MESH_TWIST_DEG = 360. / MEDIUM['teeth']
SEAT_DEPTH = .003
TURN_Z = .10                   # TCP height above the plate while the hand turns with the gear (the soft wrist sags on the way)
# Seconds per move. The wrist servos (kp 10, kd 1.5) follow a turning target 0.15 s late, so the two turns with the gear
# in hand are slow and high above the plate; every move that ends next to a part is followed by a trim.
PHASES = (('reach', .8), ('descend', .5), ('close', .3), ('lift', .6), ('tilt', 2.), ('set_down', .8), ('open', .15),
          ('back_off', .4), ('reach_hub', 1.), ('advance', .6), ('close_hub', .3), ('lift_hub', 1.2), ('turn', 3.),
          ('carry', 1.), ('lower', 1.), ('let_go', .15), ('clear', .4), ('over', .8), ('push', .5), ('mesh', .9), ('hold', .2), ('retreat', .4))
XY_JITTER_M = .015
ROOTS = ('board', 'gear_small', 'gear_large')     # non-free roots moved with the board (root-frame API)
MOVED = ('board', 'gear_small', 'gear_large', 'gear_medium')     # everything on the board
# Hand-frame start: tool down, jaw axis along world -y (as sgs-gear).
DOWN = Rotation.from_matrix(np.column_stack(([0., -1., 0.], [-1., 0., 0.], [0., 0., -1.])))


def about_x(degrees):
    return Rotation.from_euler('x', degrees, degrees=True)


class GearExpert(yam.Expert):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gear = self.body('gear_medium')
        self.down = DOWN

    def gear_pose(self):
        """(origin = bottom face centre, axis = unit vector from the tooth face towards the hub end)."""
        p, r = self.body_pose(self.gear)
        return p, r.apply([0., 0., 1.])

    def mark(self, phase):
        origin, axis = self.gear_pose()
        self.record(phase, gear=[round(float(v), 5) for v in origin], axis=[round(float(v), 3) for v in axis],
                    gear_tilt_deg=round(math.degrees(math.acos(max(-1., min(1., float(axis[2]))))), 2))

    def run(self):
        t = dict(PHASES)
        plate = self.board([0., 0., gears.PLATE_TOP])[2]
        shaft = self.board([*gears.shaft_positions()['medium'], gears.PLATE_TOP + gears.SHAFT_H])
        lean = self.board([*LEAN_XY, 0.])[:2]
        down, up = self.down, np.array([0., 0., 1.])
        tip = yam.PAD_TIP
        self.grip(yam.OPEN, .1)
        self.mark('start')

        origin, axis = self.gear_pose()
        ring = origin + axis * gears.FACE / 2
        across = Rotation.from_euler('z', 90, degrees=True) * down
        grasp = ring + up * (tip - .008)
        self.move([ring[0], ring[1], plate + CARRY_Z + .03], across, seconds=t['reach'], within=yam.TRANSIT_M); self.trim(); self.mark('reach')
        self.move(grasp, seconds=t['descend']); self.trim(); self.mark('descend')
        self.grip(RING, t['close']); self.mark('close')
        origin, axis = self.gear_pose()
        held = self.in_tool(origin + axis * gears.FACE / 2)
        self.move([*lean, plate + TURN_Z], seconds=t['lift'], carried=held, within=yam.TRANSIT_M); self.mark('lift')
        leaning = about_x(-(90 - LEAN_DEG)) * across
        self.move([*lean, plate + TURN_Z], leaning, seconds=t['tilt'], carried=held); self.trim(); self.mark('tilt')
        self.move([*lean, plate + LEAN_PIVOT_Z + .001], seconds=t['set_down'], carried=held); self.mark('set_down')
        self.grip(RELEASE, t['open'], wider=2 * TIP_R + .008); self.mark('open')
        self.move(self.goal_p - leaning.apply([0., 0., .03]) + up * .07, seconds=t['back_off'], within=yam.TRANSIT_M); self.mark('back_off')

        origin, axis = self.gear_pose()
        approach = -up + (up @ axis) * axis
        approach /= np.linalg.norm(approach)
        lean_back = about_x(HUB_TILT_DEG)
        side = Rotation.from_matrix(np.column_stack((np.cross(axis, approach), axis, approach))) * lean_back
        approach = side.apply([0., 0., 1.])
        grasp = origin + axis * hub_axial() + approach * (HUB_TIP_PAST - tip)
        self.move(grasp - approach * .09, side, seconds=t['reach_hub'], within=yam.TRANSIT_M); self.trim(); self.mark('reach_hub')
        self.move(grasp - approach * .02, seconds=t['advance']); self.trim()
        self.move(grasp, seconds=.3); self.trim(); self.mark('advance')
        self.grip(HUB, t['close_hub']); self.mark('close_hub')
        origin, axis = self.gear_pose()
        mouth = self.in_tool(origin)
        seat = about_x(-(90 - SEAT_TILT_DEG)) * across * lean_back
        high = plate + gears.SHAFT_H + .035
        # Turn over the shaft, not over the lean spot: there the level tool would fold the arm onto its joint 2/3 stops.
        self.move([shaft[0], shaft[1], plate + TURN_Z], seconds=t['lift_hub'], carried=mouth, within=yam.TRANSIT_M); self.mark('lift_hub')
        self.move([shaft[0], shaft[1], plate + TURN_Z], seat, seconds=t['turn'], carried=mouth); self.trim(); self.mark('turn')
        mouth = self.in_tool(self.gear_pose()[0])
        self.move([shaft[0], shaft[1], high], seconds=t['carry'], carried=mouth); self.trim(); self.mark('carry')
        mouth = self.in_tool(self.gear_pose()[0])
        self.move(shaft - up * SEAT_DEPTH, seconds=t['lower'], carried=mouth); self.mark('lower')
        self.grip(RELEASE, t['let_go'], wider=2 * MEDIUM['hub_r'] + .012); self.mark('let_go')
        self.move(self.goal_p - seat.apply([0., 0., .04]) + up * .04, seconds=t['clear'], within=yam.TRANSIT_M); self.mark('clear')

        self.execute('actuators', instance='robot', values={yam.GRIPPER: PUSH})
        seated = plate + MEDIUM['height'] + tip
        self.move([shaft[0], shaft[1], seated + .05], down, seconds=t['over'], within=yam.TRANSIT_M); self.trim(); self.mark('over')
        self.move([shaft[0], shaft[1], seated - .0005], seconds=t['push']); self.mark('push')
        for angle in (MESH_TWIST_DEG, -MESH_TWIST_DEG, 0.):
            self.move([shaft[0], shaft[1], seated - .0005], Rotation.from_euler('z', angle, degrees=True) * down,
                      seconds=t['mesh'] / 3, within=1.)
        self.mark('mesh')
        # Still tooth on tooth and tilted: the two fingertips only straighten a tilt across the jaw axis, so lift and
        # push again with the jaws turned a quarter turn (then back), twisting 1.5 tooth pitches.
        for attempt, yaw in enumerate((90., 0., 90.)):
            origin, axis = self.gear_pose()
            if (origin[2] < plate + ur5e_build.SEAT_Z_M and axis[2] > ur5e_build.UPRIGHT_COS
                    and np.linalg.norm(origin[:2] - shaft[:2]) < ur5e_build.SEAT_XY_M):
                break
            turned = Rotation.from_euler('z', yaw, degrees=True) * down
            self.move([shaft[0], shaft[1], seated + .012], seconds=.3, within=1.)
            self.move([shaft[0], shaft[1], seated + .012], turned, seconds=.4, within=1.)
            self.move([shaft[0], shaft[1], seated - .0005], seconds=t['push']); self.mark(f'push{attempt + 2}')
            for angle in (1.5 * MESH_TWIST_DEG, -1.5 * MESH_TWIST_DEG, 0.):
                self.move([shaft[0], shaft[1], seated - .0005], Rotation.from_euler('z', yaw + angle, degrees=True) * down,
                          seconds=t['mesh'] / 3, within=1.)
            self.mark(f'mesh{attempt + 2}')
        self.step(round(t['hold'] * self.hz)); self.mark('hold')
        self.move([shaft[0], shaft[1], plate + CARRY_Z + .03], seconds=t['retreat'], within=yam.TRANSIT_M); self.mark('retreat')
        self.step(30); self.mark('end')
        self.finish(plate)
        return self.trace


def place_gear(execution, start):
    """Start state: the medium gear at start['xy'] upside down, turned by start['yaw'] (both in the board frame), and
    the two board gears turned by start['neighbour_phase_deg'] on their hinges."""
    yaw = start['yaw']
    quaternion = (perturb.yaw_rotation(start) * Rotation.from_quat([math.cos(yaw / 2), math.sin(yaw / 2), 0., 0.])).as_quat()
    perturb.set_start(execution, joints=perturb.phase_joints(start['neighbour_phase_deg']),
                      free=('gear_medium_free', perturb.to_world(start, start['xy']), quaternion))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--trials', type=int, default=4)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--debug', action='store_true')
    yam.add_board_args(parser)
    args = parser.parse_args()
    out = args.out.resolve()
    scene, task = out / 'scene.json', out / 'task.json'
    if not scene.is_file():
        scene, task = build(out)
    head = subprocess.run(['git', '-C', str(yam.REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    results = []
    global ROOT_FRAME_API
    from ars.world.physics.core.execution.execution import Execution
    ROOT_FRAME_API = hasattr(Execution, 'set_root_frames')
    for index in range(args.first, args.first + args.trials):
        rng = np.random.default_rng([args.seed, index])
        start = dict(xy=list(ur5e_build.GEAR_START), yaw=0.)
        if index:
            start = dict(xy=(np.array(ur5e_build.GEAR_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                         yaw=float(rng.uniform(-math.pi, math.pi)))
        start['neighbour_phase_deg'] = perturb.neighbour_phase(rng)
        start.update(yam.board_start(args, rng, perturb))

        def prepare(execution, start=start):
            assert perturb.set_board_pose(execution, start, ROOTS) or not ROOT_FRAME_API
            place_gear(execution, start)
            return start
        make = lambda e, s, task_, hz, keep: GearExpert(e, s, task_, hz=hz, keep=keep, debug=args.debug)
        trial_scene = scene if ROOT_FRAME_API else perturb.board_scene(scene, start, MOVED)
        results.append(yam.run_trial(out, trial_scene, task, index, name='sgs-gear-yam', device=args.device, head=head,
                                     make_expert=make, prepare=prepare))
        if args.trace:
            for row in results[-1]['trace']:
                print(json.dumps(row), flush=True)
        print(json.dumps({k: v for k, v in results[-1].items() if k != 'trace'}), flush=True)
    report = dict(trials=len(results), successes=sum(r['success'] for r in results), results=results)
    (out / f'report-{args.first}.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(trials=report['trials'], successes=report['successes'])))


if __name__ == '__main__':
    main()
