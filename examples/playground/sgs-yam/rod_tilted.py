"""YAM version of the SGS rod-in-hole task: scene/task build and a scripted tilted-grasp expert
(alternative to rod.py, which pokes the rod upright as in the SGS clip). Targets follow the board pose (--board).

    PYTHONPATH=src python examples/playground/sgs-yam/rod_tilted.py --out <dir outside the checkout> [--trials 4] [--trace]

The board is the shared printable baseplate (board/sgs_board.py: gear set, rod hole and nut stud on one plate);
the rod, its hole and the Goal have sgs-rod's dimensions and gates (board.py, build.goal) at that plate's hole.
No pad-friction override: the YAM pads keep their own friction (1).

Expert (contact only, nothing welded or attached):

    grasp      tool down, jaws across the lying rod next to one end (pads overhang the end face by 2 mm), close
    stand up   lift, turn the hand in the air until the rod hangs vertically below the grip and the tool is level,
               pointing away from the robot base
    enter      the lower rod end goes over the hole and 8 mm into it; open, back off
    push       closed fingertips come down on the top end face and press the rod onto the base sheet

The UR5e expert stands the rod up with one finger (pad friction 2) and regrasps it from above; the YAM wrist is not
stiff enough for that push (wrist servos kp 10-40), and its gripper is short enough for the level-tool carry instead.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sgs-rod'))
import yam  # noqa: E402
import board  # noqa: E402
import build as ur5e_build  # noqa: E402  (sgs-rod/build.py: Goal, cameras, lying pose)
sys.path.append(str(HERE.parent / 'sgs-gear'))
import perturb  # noqa: E402  (sgs-gear/perturb.py: trial start perturbations)
sys.path.insert(0, str(HERE / 'board'))
import sgs_board  # noqa: E402  (the shared printable baseplate)

CONTROL_HZ, SUBSTEPS = ur5e_build.CONTROL_HZ, yam.SUBSTEPS
ROBOT_XY = sgs_board.ROBOT_XY  # (0, 0.27), shared by the three tasks; UR5e: (-0.12, 0.42)
ROBOT_YAW = sgs_board.ROBOT_YAW
ARM_START = None               # the YAM pack's home pose
SIDE_CAMERA = dict(id='side', width=1280, height=720, fx=1500., eye=[.40, -.42, .16], target=[.02, -.09, .05])


def build(out, *, rod_xy=sgs_board.ROD_START, rod_yaw=sgs_board.ROD_START_YAW, arm_start=ARM_START, max_steps=3000):
    out = Path(out).resolve()
    if out.is_relative_to(yam.REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    report = sgs_board.write_parts(source, 'rod')
    yam.git_commit(source, 'sgs rod in hole')
    objects = []
    for name, (pack, sha) in yam.object_packs(out, source, report, 'sgs-rod-yam-example').items():
        position, quaternion = ur5e_build.lying(rod_xy, rod_yaw) if name == 'rod' else sgs_board.fixture_pose(name)
        objects.append(dict(name=name, pack=pack, source_root='source', position=position, pack_sha256=sha, quaternion=quaternion))
    robot = yam.robot_entry([*ROBOT_XY, 0.], ROBOT_YAW, arm_start, out)
    cameras = [ur5e_build.camera(ur5e_build.CLIP_CAMERA), ur5e_build.camera(ur5e_build.VIEW_CAMERA), yam.camera(SIDE_CAMERA), yam.camera(sgs_board.TOP_CAMERA)]
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects, camera_rig=dict(schema='ars.camera-rig.v1', cameras=cameras))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    task = dict(schema='ars.task.v2', name='sgs-rod-in-hole-yam', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='A 16 mm rod lies on the plate. Pick it up and insert it into the hole of the plate until it is seated.',
                instructions=['Pick up the rod, stand it upright and seat it in the hole.'],
                roles=[dict(role='expert', tier=1)], goal=yam.release_goal(sgs_board.rod_goal(), sgs_board.PLATE_TOP), max_steps=max_steps, seed=0, terminate_on_success=True)
    task_path = out / 'task.json'
    task_path.write_text(json.dumps(task, indent=1) + '\n', encoding='utf-8')
    return scene_path, task_path


# ---------------------------------------------------------------------------------------------------------------- expert
HOLD = yam.hold(2 * board.ROD_R)     # like every hold on this gripper it runs at the 50 N per pad limit
PREOPEN = yam.rail(.040)       # pad gap before coming down next to the rod
RELEASE = yam.rail(.035)
PUSH = yam.rail(0.)            # fingertips together on the top end face
GRIP_FROM_END = .010           # pad centre this far from the grasped end face
TILT_DEG = 40.                 # tool below level while it carries the upright rod (wrist and D405 clear the plate)
TIP_CLEAR = .0015              # pad tips above the plate at the grasp
CAMERA_CLEAR = .03             # wrist camera centre beyond the plate edge at the grasp (camera body 42 mm wide)
LIFT_Z = .16                   # hand turned at this TCP height
ENTER_DEPTH = .008             # lower rod end below the plate top when it is let go
CARRY_CLEAR = .012
# Seconds per move. The wrist servos (kp 10, kd 1.5) follow a turning target 0.15 s late, so the turn with the rod in
# hand is slow; every move that ends next to the rod or the hole is followed by a trim.
PHASES = (('reach', .8), ('descend', .5), ('close', .3), ('lift', .5), ('turn', 3.), ('carry', 1.), ('align', .5), ('enter', .6),
          ('open', .2), ('back_off', .4), ('over', .8), ('push', .6), ('hold', .3), ('retreat', .4))
XY_JITTER_M = .015
YAW_JITTER = math.radians(30.)
ROOTS = ('board', 'gear_small', 'gear_large')     # non-free roots moved with the board (root-frame API)
MOVED = (*ROOTS, 'rod')
DOWN = Rotation.from_matrix(np.column_stack(([0., -1., 0.], [-1., 0., 0.], [0., 0., -1.])))


class RodExpert(yam.Expert):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rod = self.body('rod')

    def rod_pose(self):
        p, r = self.body_pose(self.rod)
        return p, r.apply([0., 0., 1.])

    def mark(self, phase):
        centre, axis = self.rod_pose()
        self.record(phase, rod=[round(float(v), 5) for v in centre], axis=[round(float(v), 3) for v in axis],
                    rod_tilt_deg=round(math.degrees(math.acos(min(1., abs(float(axis[2]))))), 2))

    def run(self):
        t = dict(PHASES)
        plate, up, half = self.board([0., 0., board.PLATE_TOP])[2], np.array([0., 0., 1.]), board.ROD_L / 2
        self.grip(yam.OPEN, .1)
        self.mark('start')
        centre, axis = self.rod_pose()
        u = np.array([axis[0], axis[1], 0.]) / math.hypot(axis[0], axis[1])
        base = np.array([*ROBOT_XY])
        tilt = math.radians(TILT_DEG)
        low = yam.PAD_TIP * math.cos(tilt) + yam.PAD_WIDTH / 2 * math.sin(tilt)      # lowest pad corner below the TCP
        camera = self.in_tool(self.body_pose(self.body('wrist_camera'))[0])            # D405, on one side of the gripper
        board_p, board_r = self.body_pose(self.body('board'))

        def grasp_at(u):
            """(hand rotation, TCP position, camera centre beyond the plate edge) for the grasp at the rod end on the u
            side: tool tilted TILT_DEG about the jaw axis towards the other end. Of the two jaw directions the one
            that puts the wrist camera on the grasped-end side: after the turn that side is up, clear of the plate."""
            jaw = np.cross(up, u)
            if np.sign(camera[1]) * np.cross(-up, jaw) @ u < 0:
                jaw = -jaw
            vertical = Rotation.from_matrix(np.column_stack((jaw, np.cross(-up, jaw), -up)))
            r = min((Rotation.from_rotvec(jaw * s * tilt) * vertical for s in (1, -1)), key=lambda r: r.apply([0., 0., 1.]) @ u)
            point = centre + u * (half - GRIP_FROM_END)
            p = np.array([point[0], point[1], max(centre[2], plate + TIP_CLEAR + low)])
            x, y, _ = board_r.inv().apply(p + r.apply(camera) - board_p)
            x0, x1, y0, y1 = sgs_board.FOOTPRINT
            return r, p, max(x0 - x, x - x1, y0 - y, y - y1)
        # Grasp the end nearer the robot base (after the turn the rod hangs vertically and the tool points away from
        # the base, TILT_DEG below level) if the camera, the lowest part of the tilted hand, then hangs beyond the plate
        # edge; over the plate it lands on the plate or the nut stud before the pads are down at the rod.
        ends = sorted((u, -u), key=lambda v: np.linalg.norm(centre[:2] + v[:2] * half - base))
        u = next((v for v in ends if grasp_at(v)[2] > CAMERA_CLEAR), max(ends, key=lambda v: grasp_at(v)[2]))
        grasp_r, grasp, _ = grasp_at(u)
        self.move(grasp + up * .08, grasp_r, seconds=t['reach'], within=yam.TRANSIT_M); self.mark('reach')
        self.grip(PREOPEN, .2); self.trim()
        # Down in two trimmed stages: a TCP that is 11 mm off across the rod puts a pad on top of it (12 mm a side).
        self.move(grasp + up * .02, seconds=t['descend']); self.trim()
        self.move(grasp, seconds=.3); self.trim(); self.mark('descend')
        self.grip(HOLD, t['close']); self.mark('close')
        if self.pad_gap() < 2 * board.ROD_R - .003:
            raise RuntimeError('rod not between the pads after closing')
        self.move(self.goal_p + up * (LIFT_Z - self.goal_p[2]), seconds=t['lift'], within=yam.TRANSIT_M); self.mark('lift')

        # Stand up in the air: the rod (grasped end up) vertical, the tool level and pointing from the base to the hole.
        centre, axis = self.rod_pose()
        rod_up = axis if axis @ u > 0 else -axis                                   # towards the grasped end
        hand = Rotation.from_quat(self.tcp_pose()[3:])
        r_h, z_h = hand.inv().apply(rod_up), np.array([0., 0., 1.])
        hole = self.board([*sgs_board.HOLE_XY, sgs_board.PLATE_TOP])
        d = np.array([*(hole[:2] - base), 0.])
        d /= np.linalg.norm(d)
        level, _ = Rotation.align_vectors([up, d * math.cos(tilt) - up * math.sin(tilt)], [r_h, z_h], weights=[1e3, 1.])
        self.move(self.goal_p, level, seconds=t['turn'], carried=self.in_tool(centre)); self.trim(); self.mark('turn')

        def lower_end():
            c, a = self.rod_pose()
            return c - a * math.copysign(half, a[2])
        held = self.in_tool(lower_end())
        self.move(hole + up * (CARRY_CLEAR + .03), seconds=t['carry'], carried=held); self.trim(); self.mark('carry')
        held = self.in_tool(lower_end())
        self.move(hole + up * CARRY_CLEAR, seconds=t['align'], carried=held); self.trim(); self.mark('align')
        held = self.in_tool(lower_end())
        self.move(hole - up * ENTER_DEPTH, seconds=t['enter'], carried=held); self.mark('enter')
        self.grip(RELEASE, t['open'], wider=2 * board.ROD_R + .01); self.mark('open')
        self.move(self.goal_p - level.apply([0., 0., .05]) + up * .03, seconds=t['back_off'], within=yam.TRANSIT_M); self.mark('back_off')

        # Push the rod down onto the base sheet with the closed fingertips.
        self.execute('actuators', instance='robot', values={yam.GRIPPER: PUSH})
        c, a = self.rod_pose()
        top_seated = self.board([0., 0., sgs_board.SEATED_Z])[2] + half
        down = Rotation.from_matrix(np.column_stack((d, np.cross(-up, d), -up)))
        self.move([hole[0], hole[1], top_seated + yam.PAD_TIP + .04], down, seconds=t['over'], within=yam.TRANSIT_M); self.trim(); self.mark('over')
        self.move([hole[0], hole[1], top_seated + yam.PAD_TIP - .0005], seconds=t['push']); self.mark('push')
        self.step(round(t['hold'] * self.hz)); self.mark('hold')
        self.move([hole[0], hole[1], top_seated + .08], seconds=t['retreat'], within=yam.TRANSIT_M); self.mark('retreat')
        self.step(30); self.mark('end')
        self.finish(plate)
        return self.trace


def place_rod(execution, start):
    """Start state: the rod lying at start['xy'], its axis at start['yaw'] (board frame)."""
    position, quaternion = ur5e_build.lying(start['xy'], start['yaw'])
    quaternion = (perturb.yaw_rotation(start) * Rotation.from_quat(quaternion)).as_quat()
    perturb.set_start(execution, free=('rod_free', perturb.to_world(start, position), quaternion))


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
    from ars.world.physics.core.execution.execution import Execution
    root_frame_api = hasattr(Execution, 'set_root_frames')
    for index in range(args.first, args.first + args.trials):
        rng = np.random.default_rng([args.seed, index])
        start = dict(xy=list(sgs_board.ROD_START), yaw=sgs_board.ROD_START_YAW)
        if index:
            start = dict(xy=(np.array(sgs_board.ROD_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                         yaw=sgs_board.ROD_START_YAW + float(rng.uniform(-YAW_JITTER, YAW_JITTER)))
        start.update(yam.board_start(args, rng, perturb))

        def prepare(execution, start=start):
            assert perturb.set_board_pose(execution, start, ROOTS) or not root_frame_api
            place_rod(execution, start)
            return start
        make = lambda e, s, task_, hz, keep: RodExpert(e, s, task_, hz=hz, keep=keep, debug=args.debug)
        trial_scene = scene if root_frame_api else perturb.board_scene(scene, start, MOVED)
        results.append(yam.run_trial(out, trial_scene, task, index, name='sgs-rod-yam', device=args.device, head=head,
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
