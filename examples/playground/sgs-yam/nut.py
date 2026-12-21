"""YAM version of the SGS nut-on-stud task: scene/task build and a scripted expert.

    PYTHONPATH=src python examples/playground/sgs-yam/nut.py --out <dir outside the checkout> [--trials 4] [--trace]
        [--board DX DY YAW | --board-random]

The board is the shared printable baseplate (board/sgs_board.py: gear set, rod hole and nut stud on one plate); the
stud and the nut are sgs-nut's (nutbolt.py, same thread and collision pieces). The Goal is the sgs-nut one written in
the board frame ('board/board') about STUD_XY, so it follows the board; the expert reads the board pose at run time.

Expert (contact only, no screw joint or constraint): grasp the nut across two flats from above, set it on the thread
start, then turn it down in regrasp cycles: hold and turn the wrist clockwise (120 or 180 deg) while following the
lead, open, turn back with the pads clear of the corners, close on flats again. The UR5e expert instead flicks the nut
round with one finger 14 times. The YAM wrist roll (joint6) covers +-120 deg, so every cycle starts with joint6 near
-85 deg; a cycle that starts on the wrong side of the range runs into the joint stop (README.md).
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
sys.path.insert(0, str(HERE.parent / 'sgs-nut'))
sys.path.append(str(HERE.parent / 'sgs-gear'))
import yam  # noqa: E402
import nutbolt  # noqa: E402
import build as ur5e_build  # noqa: E402  (sgs-nut/build.py: cameras, constants)
import perturb  # noqa: E402  (sgs-gear/perturb.py: board pose)
sys.path.insert(0, str(HERE / 'board'))
import sgs_board  # noqa: E402  (the shared printable baseplate)

CONTROL_HZ, SUBSTEPS = ur5e_build.CONTROL_HZ, yam.SUBSTEPS
ROBOT_XY = sgs_board.ROBOT_XY  # (0, 0.27), one base for the three tasks; nut and stud are 0.40 m out
ROBOT_YAW = sgs_board.ROBOT_YAW
SIDE_CAMERA = dict(id='side', width=1280, height=720, fx=2000., eye=[.34, -.37, .15], target=[.04, -.12, .04])
BOARD_FRAME = 'board/board'
STUD_XY = sgs_board.STUD_XY    # stud axis in the board frame; the Goal and the expert both take it from here
NUT_START = sgs_board.NUT_START    # board frame, 55 mm left of the stud; +-15 mm (sgs_board.NUT_ZONE) stays on free plate
ROOTS = ('board', 'gear_small', 'gear_large')     # non-free roots moved with the board (root-frame API)
MOVED = ('board', 'gear_small', 'gear_large', 'nut')     # everything on the board


def goal(stud_xy=STUD_XY):
    """sgs-nut's Goal (seated on the plate, on the stud axis, upright, for 0.2 s) in the board frame about `stud_xy`."""
    x, y = stud_xy
    leaf = lambda **k: dict(kind='object_link_axis', subject='nut/nut', frame=BOARD_FRAME, **k)
    return dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=[
        leaf(index=0, lower=x - ur5e_build.SEAT_XY_M, upper=x + ur5e_build.SEAT_XY_M),
        leaf(index=1, lower=y - ur5e_build.SEAT_XY_M, upper=y + ur5e_build.SEAT_XY_M),
        leaf(index=2, lower=nutbolt.PLATE_TOP - .001, upper=nutbolt.PLATE_TOP + ur5e_build.SEAT_Z_M),
        leaf(index=2, axis=2, lower=ur5e_build.UPRIGHT_COS, upper=1.)])])


def build(out, *, nut_xy=NUT_START, nut_yaw=0., arm_start=None, max_steps=5000):
    out = Path(out).resolve()
    if out.is_relative_to(yam.REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    report = sgs_board.write_parts(source, 'nut')
    pieces = {k: (v, sgs_board.PLA * (1. if k.startswith('thread') else nutbolt.BODY_FILL), nutbolt.ZINC) for k, v in nutbolt.nut_pieces().items()}
    report['nut'] = nutbolt.write_model(source / 'nut', 'nut', pieces, free=True, friction=sgs_board.PLA_FRICTION, visuals=nutbolt.nut_visuals())
    yam.git_commit(source, 'sgs nut')
    objects = []
    for name, (pack, sha) in yam.object_packs(out, source, report, 'sgs-nut-yam-example').items():
        if name == 'nut':
            position, quaternion = [*nut_xy, sgs_board.PLATE_TOP + .0003], [0., 0., math.sin(nut_yaw / 2), math.cos(nut_yaw / 2)]
        else:
            position, quaternion = sgs_board.fixture_pose(name)
        objects.append(dict(name=name, pack=pack, source_root='source', position=position, pack_sha256=sha, quaternion=quaternion))
    robot = yam.robot_entry([*ROBOT_XY, 0.], ROBOT_YAW, arm_start, out)
    cameras = [ur5e_build.camera(ur5e_build.CLIP_CAMERA), ur5e_build.camera(ur5e_build.VIEW_CAMERA), yam.camera(SIDE_CAMERA), yam.camera(sgs_board.TOP_CAMERA)]
    scene = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=CONTROL_HZ, substeps=SUBSTEPS, solver_iterations=50,
                 mujoco_nconmax=ur5e_build.MJWARP_NCONMAX, ground_height=-.75, contact_gap=0,
                 statics=[dict(name='table', kind='box', position=[0., .3, -.02], half_extents=[1., .95, .02], friction=.6)],
                 robots=[robot], objects=objects, camera_rig=dict(schema='ars.camera-rig.v1', cameras=cameras))
    scene_path = out / 'scene.json'
    scene_path.write_text(json.dumps(scene, indent=1) + '\n', encoding='utf-8')
    task = dict(schema='ars.task.v2', name='sgs-nut-thread-yam', scene='scene.json',
                scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                text='An M16 nut lies on the plate next to a threaded stud. Put the nut on the stud and thread it down until it sits on the plate.',
                instructions=['Pick up the nut, put it on the stud and turn it clockwise until it is seated on the plate.'],
                roles=[dict(role='expert', tier=1)], goal=yam.release_goal(goal(), sgs_board.PLATE_TOP), max_steps=max_steps, seed=0, terminate_on_success=True)
    task_path = out / 'task.json'
    task_path.write_text(json.dumps(task, indent=1) + '\n', encoding='utf-8')
    return scene_path, task_path


# ---------------------------------------------------------------------------------------------------------------- expert
GRIPPER_KP = 2000.             # N/m, the linear_4310 rail servo; its force is shared by the two pads
PAD_FORCE_N = 10.              # per pad on the nut: turns it (0.24 N m at mu 1) and still lets it settle on the thread
HOLD = yam.rail(nutbolt.NUT_FLATS) - 2 * PAD_FORCE_N / GRIPPER_KP
OPEN_AROUND = yam.rail(.036)   # pads clear of the 27.7 mm corner diameter
TIP_CLEAR = .0015              # pad tips above the plate (or above the nut's bottom face) when grasping
J6_START_DEG = -85.            # wrist roll at the start of a cycle (flats are 60 deg apart: -115 .. -55)
J6_MAX_DEG = 114.              # a held turn ends below this (joint stop at 120)
J6_MIN_DEG = -116.
TURN_DEG_S = 150.              # wrist speed of a held turn
BACK_DEG_S = 220.              # ... and of the way back with the gripper open
LEAD = nutbolt.PITCH
PRESS_M = .0002                # the held turn goes down this much more than the lead
TOUCH_SLIP_M = .0003           # the nut has met the thread when it has slid this far up in the pads
SEATED_M = .0003               # nut bottom this close to the plate: stop turning
HOVER_STAGES_M = (.009, .004)  # TCP heights above the grasp at which the descent stops to trim
CYCLES = 16
PHASES = (('reach', 1.5), ('descend', .5), ('close', .3), ('lift', .5), ('carry', .9), ('lower', .9), ('open', .2),
          ('regrip', .3), ('release', .3), ('retreat', .5))
XY_JITTER_M = .015
DOWN = Rotation.from_matrix(np.column_stack(([0., -1., 0.], [-1., 0., 0.], [0., 0., -1.])))


def jaw(heading_deg):
    """Tool-down hand orientation with the jaw axis at `heading_deg` from world +x."""
    return Rotation.from_euler('z', heading_deg + 90., degrees=True) * DOWN


class NutExpert(yam.Expert):
    def __init__(self, *args, stud_xy=STUD_XY, **kwargs):
        super().__init__(*args, **kwargs)
        self.nut = self.body('nut')
        self.stud_xy = stud_xy
        self.heading = 0.              # jaw heading of the last target, deg, continuous

    def nut_pose(self):
        return self.body_pose(self.nut)

    def joint6(self):
        return math.degrees(float(self.e.snapshot()['joint_q'][5]))

    def mark(self, phase):
        p, r = self.nut_pose()
        axis = r.apply([0., 0., 1.])
        self.record(phase, nut=[round(float(v), 5) for v in p], nut_yaw_deg=round(float(r.as_euler('zyx', degrees=True)[0]), 1),
                    nut_tilt_deg=round(math.degrees(math.acos(max(-1., min(1., float(axis[2]))))), 2), joint6_deg=round(self.joint6(), 1),
                    bias_mm=[round(float(v) * 1e3, 2) for v in self.bias])

    def start_heading(self):
        """Jaw heading across two flats of the nut as it lies now for which joint6 is nearest J6_START_DEG. With the
        tool down, joint6 goes up by as much as the heading goes down."""
        yaw = self.nut_pose()[1].as_euler('zyx', degrees=True)[0]
        wanted = self.heading + self.joint6() - J6_START_DEG
        heading = yaw + 60. * round((wanted - yaw) / 60.)
        if self.joint6() - (heading - self.heading) < J6_MIN_DEG:
            heading -= 60.
        return heading

    def swing(self, position, heading, *, seconds, stop=None):
        """TCP on a straight line to `position` while the jaw heading goes linearly to `heading` (the long way round
        if that is what the number says: joint6 follows the heading, a shortest-path turn could cross its stop).
        `stop()` true ends the move where it is. Returns the part done (0..1)."""
        p0, h0, p1 = self.goal_p.copy(), self.heading, np.asarray(position, float)
        steps = max(2, round(seconds * self.hz))
        u = 0.
        for k in range(2, steps + 1, 2):
            u = yam.minimum_jerk(min(1., k / steps + yam.SERVO_LAG_S / seconds))
            self.goal_p, self.heading = p0 + (p1 - p0) * u, h0 + (heading - h0) * u
            self.goal_r = jaw(self.heading)
            self.target(self.goal_p, self.goal_r)
            self.step(2)
            if stop is not None and stop():
                return u
        self.step(round(yam.SERVO_LAG_S * self.hz))
        return u

    def run(self):
        t = dict(PHASES)
        up = np.array([0., 0., 1.])
        plate = self.board([0., 0., nutbolt.PLATE_TOP])[2]
        stud = self.board([*self.stud_xy, nutbolt.PLATE_TOP])
        grip_z = TIP_CLEAR + yam.PAD_TIP          # TCP above the nut's bottom face while holding it
        seated = lambda: self.nut_pose()[0][2] < plate + SEATED_M
        self.grip(yam.OPEN, .1)
        self.mark('start')

        # Reach the nut tool down, then turn the wrist to the start of its range before picking the nut up.
        p, _ = self.nut_pose()
        above = np.array([p[0], p[1], plate + .045])
        base = self.body_pose(self.body('arm'))[0]
        self.heading = math.degrees(math.atan2(p[1] - base[1], p[0] - base[0])) + 90.     # jaws across the arm: joint6 near 0
        self.move(above, jaw(self.heading), seconds=t['reach'], within=yam.TRANSIT_M); self.mark('reach')
        heading = self.start_heading()
        self.swing(above, heading, seconds=max(.4, abs(heading - self.heading) / BACK_DEG_S)); self.mark('wrist')
        # Jaws to 36 mm while still above the nut (4 mm a side to its corners), then down in short trimmed stages: a
        # TCP that is 5 mm off along the jaw axis puts a pad on the nut's top edge and tips it onto a flat.
        self.grip(OPEN_AROUND, .4); self.trim()
        for z in (nutbolt.NUT_HEIGHT + .004, *HOVER_STAGES_M, 0.):
            self.move([p[0], p[1], p[2] + grip_z + z], seconds=.25); self.trim()
        self.mark('descend')
        self.grip(HOLD, t['close']); self.mark('close')
        top = stud[2] + nutbolt.STUD_THREAD + nutbolt.PILOT_H
        self.move([p[0], p[1], top + .008 + grip_z], seconds=t['lift'], within=yam.TRANSIT_M); self.mark('lift')
        held = self.in_tool(self.nut_pose()[0])
        self.move(stud + up * (top - stud[2] + .004), seconds=t['carry'], carried=held); self.trim()
        held = self.in_tool(self.nut_pose()[0])
        self.move(stud + up * (top - stud[2] + .004), seconds=.3, carried=held); self.trim(); self.mark('carry')

        # Down over the pilot until the nut meets the thread start (it slides up in the pads).
        slack = self.nut_pose()[0][2] - self.tcp_pose()[2]
        touched = lambda: self.nut_pose()[0][2] - self.tcp_pose()[2] - slack > TOUCH_SLIP_M
        over = self.goal_p.copy()
        self.swing([over[0], over[1], over[2] - (top - stud[2] + .004) + nutbolt.STUD_THREAD - .004], self.heading,
                   seconds=t['lower'], stop=touched)
        self.mark('lower')

        for cycle in range(CYCLES):
            if seated():
                break
            # Held clockwise turn (right-hand thread) about the stud axis, going down with the lead.
            p, _ = self.nut_pose()
            turn = min(180., 60. * math.floor((J6_MAX_DEG - self.joint6()) / 60.))
            if turn >= 60.:
                self.goal_p = np.array([stud[0], stud[1], p[2] + grip_z])
                low = max(plate + grip_z - .0005, self.goal_p[2] - LEAD * turn / 360. - PRESS_M)
                self.swing([stud[0], stud[1], low], self.heading - turn, seconds=turn / TURN_DEG_S, stop=seated)
            self.mark(f'turn{cycle}')
            if seated():
                break
            self.grip(OPEN_AROUND, t['open'], wider=.033)
            p, _ = self.nut_pose()
            heading = self.start_heading()
            self.swing([p[0], p[1], max(p[2], plate) + grip_z], heading, seconds=max(.3, abs(heading - self.heading) / BACK_DEG_S))
            self.trim()
            self.grip(HOLD, t['regrip']); self.mark(f'regrip{cycle}')
        self.step(20)
        self.grip(OPEN_AROUND, t['release'], wider=.033); self.mark('release')
        self.move(self.goal_p + up * .06, seconds=t['retreat'], within=yam.TRANSIT_M); self.mark('retreat')
        self.step(30); self.mark('end')
        self.finish(plate)
        return self.trace


def place_nut(execution, start):
    """Start state: the nut flat at start['xy'], turned by start['yaw'] (both in the board frame)."""
    quaternion = (perturb.yaw_rotation(start) * Rotation.from_euler('z', start['yaw'])).as_quat()
    perturb.set_start(execution, free=('nut_free', perturb.to_world(start, start['xy']), quaternion))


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
        start = dict(xy=list(NUT_START), yaw=0.)
        if index:
            start = dict(xy=(np.array(NUT_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                         yaw=float(rng.uniform(-math.pi, math.pi)))
        start.update(yam.board_start(args, rng, perturb))

        def prepare(execution, start=start):
            assert perturb.set_board_pose(execution, start, ROOTS) or not root_frame_api
            place_nut(execution, start)
            return start
        make = lambda e, s, task_, hz, keep: NutExpert(e, s, task_, hz=hz, keep=keep, debug=args.debug)
        trial_scene = scene if root_frame_api else perturb.board_scene(scene, start, MOVED)
        results.append(yam.run_trial(out, trial_scene, task, index, name='sgs-nut-yam', device=args.device, head=head,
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
