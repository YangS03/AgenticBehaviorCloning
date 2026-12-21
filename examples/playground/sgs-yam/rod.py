"""YAM version of the SGS rod-in-hole task: scene/task build and a scripted expert.

    PYTHONPATH=src python examples/playground/sgs-yam/rod.py --out <dir outside the checkout> [--trials 4] [--trace]

The board is the shared printable baseplate (board/sgs_board.py: gear set, rod hole and nut stud on one plate);
the rod, its hole and the Goal have sgs-rod's dimensions and gates (board.py, build.goal) at that plate's hole.
The rod is printed PLA by default (--rod-density, --rod-plate-mu; --steel-rod is the clip's steel rod).
No pad-friction override: the YAM pads keep their own friction (1), also against the rod.

Expert (contact only, nothing welded or attached): one fingertip (jaws open) presses on the top of the lying rod next
to one end and pulls it up about that end's lower rim by pad friction, closed-loop on the measured rod angle and rim
position (RodExpert.poke); then grasp from above, carry, lower into the hole with the measured lower end kept on the
hole axis, open, push down if the rod has not dropped. A poke that stalls or drops the rod is started again
(TIP_TRIES). All targets are taken from the board and rod poses read at run time. --debug prints, per control step
of the poke, the rod angle, the rim's slip, the pad edge's place on the rod and the pad and plate forces.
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
ROBOT_XY_ARR = np.array(ROBOT_XY)
ROBOT_YAW = -math.pi / 2
ROD_DENSITY = 1200.            # printed PLA rod, 100 % infill: 11.9 g
ROD_PLATE_MU = .25             # PLA rod on the PLA plate and in its bore (range 0.12-0.38)
ARM_START = None               # the YAM pack's home pose
SIDE_CAMERA = dict(id='side', width=1280, height=720, fx=1500., eye=[.40, -.42, .16], target=[.02, -.09, .05])


def build(out, *, rod_xy=sgs_board.ROD_START, rod_yaw=sgs_board.ROD_START_YAW, arm_start=ARM_START, max_steps=3000,
          rod_density=ROD_DENSITY, rod_plate_friction=ROD_PLATE_MU):
    """Scene and task files under `out`. rod_density (kg/m3). rod_plate_friction: PLA on PLA, set on the rod and on
    the board (a pair takes the larger of its two values); None = a steel rod (0.5) on the board as it is."""
    out = Path(out).resolve()
    if out.is_relative_to(yam.REPO):
        raise ValueError('out must be outside the checkout')
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    if rod_plate_friction is not None:
        sgs_board.PLA_FRICTION = rod_plate_friction
    report = sgs_board.write_parts(source, 'rod', rod_density=rod_density, rod_friction=.5 if rod_plate_friction is None else None)
    yam.git_commit(source, 'sgs rod in hole')
    objects = []
    for name, (pack, sha) in yam.object_packs(out, source, report, 'sgs-rod-yam-example').items():
        position, quaternion = ur5e_build.lying(rod_xy, rod_yaw) if name == 'rod' else sgs_board.fixture_pose(name)
        objects.append(dict(name=name, pack=pack, source_root='source', position=position, pack_sha256=sha, quaternion=quaternion))
    robot = yam.robot_entry([*ROBOT_XY, 0.], ROBOT_YAW, arm_start, out)
    cameras = [ur5e_build.camera(ur5e_build.CLIP_CAMERA), ur5e_build.camera(ur5e_build.VIEW_CAMERA), yam.camera(SIDE_CAMERA), yam.camera(sgs_board.TOP_CAMERA), yam.WRIST_CAMERA]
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
# Poke the rod upright (the action in the SGS clip), then grasp it from above and put it in the hole.
# Friction: pads 1 (pack, rubber) against everything; PLA rod on the PLA plate ROD_PLATE_MU (steel rod: 0.5).
# Nothing is pinned or attached.
GRASP = yam.hold(2 * board.ROD_R)   # at the 50 N per pad limit, like every hold on this gripper
RELEASE = yam.rail(.035)       # pad gap 35 mm: lets go of the 16 mm rod without sweeping the fingers wide
PUSH = yam.rail(0.)            # fingertips together on the rod's top face
EDGE_BACK = .001               # the target follows the measured pad edge, but no nearer the end than the landing point less this
EDGE_MU = .75                  # ... and at most this part of 2R * foot mu
EDGE_FROM_END = .003           # poke: the pad edge lands this far from the rod end, along the rod
PRESS = .012                   # poke: TCP target this far into the rod, along the rod's normal (the soft arm turns it into force)
PRESS_END = .003               # ... and this far once the rod is at PRESS_END_DEG
PRESS_HOLD_DEG, PRESS_END_DEG = 25., 65.
TURN_DEG_S = 40.               # the target goes round the rod end's lower rim at this rate,
LEAD_MAX_DEG = 28.             # at most this far ahead of the measured rod angle
FOOT_REF_N = .25               # the rod's weight holds its foot against a sideways pad force: lean = atan(foot mu * weight / this)
LEAD_MIN_DEG = 4.              # ... and at least this far. Past about 25 deg a light rod's foot lets go and the rod swings up
                               # faster than TURN_DEG_S; a target left behind lets it fall back onto the pad at 40-50 deg
PAD_RATIO = .8                 # most pad friction asked for, as a part of the normal force (pad mu is 1)
PRESS_MIN = .005               # least press while the rod is below PRESS_HOLD_DEG (then down to PRESS_MIN_END at PRESS_END_DEG):
PRESS_MIN_END = .001            # a press of a few mm keeps the force direction right in spite of 1 mm of position error
STALL_S = 1.2                  # the rod has not come up by 1 deg in this time: lift and start again
PRESS_TRACK = .3               # press: the target is shifted by this part of the pad edge's horizontal offset from its landing point, per step
SIDE_GAIN = .15                # the target is shifted across the rod by this part of the pad's offset from the rod's top line, per step
SLIP_ABORT = .004              # pivot slid this far along the plate: lift and start again
TIP_END_DEG = 87.
TURN_S = 6.                    # time limit of one poke
HOVER = .006                   # pad edge above the rod when the TCP offset is trimmed
TRIM_M = .0004                 # TCP offset left after trimming
STUD_CLEAR = .018
TIP_TRIES = 5
EDGE_STEPS = (0., -.0005, .0005, 0., -.0005)    # landing point per try, added to EDGE_FROM_END
PRESS_STEPS = (1., 1.3, 1.3, 1.6, 1.6)          # press depth factor per try
WRIST_X = np.array([math.cos(math.radians(-20.)), math.sin(math.radians(-20.))])   # preferred hand x (world) for the poke
GRASP_HEIGHT = .025            # pad tips above the lower end of the standing rod
CARRY_CLEAR = .012
ENTER_DEPTH = .008             # lower rod end below the plate top when it is let go
ENTER_MM_S = .04               # speed of the way down into the hole (m/s)
PHASES = (('reach', .8), ('hover', .4), ('press', .4), ('rise', .3), ('centre', .6), ('close', .3), ('lift', .4),
          ('carry', .9), ('enter', .5), ('open', .2), ('over', .5), ('push', .6), ('retreat', .4))
XY_JITTER_M = .015
ROOTS = ('board', 'gear_small', 'gear_large')     # non-free roots moved with the board (root-frame API)
MOVED = (*ROOTS, 'rod')
YAW_JITTER = math.radians(30.)
DOWN = Rotation.from_matrix(np.column_stack(([0., -1., 0.], [-1., 0., 0.], [0., 0., -1.])))
UP = np.array([0., 0., 1.])


class RodExpert(yam.Expert):
    def __init__(self, *args, rod_mass=ROD_DENSITY * math.pi * board.ROD_R ** 2 * board.ROD_L, foot_mu=ROD_PLATE_MU, **kwargs):
        super().__init__(*args, **kwargs)
        self.lean = math.atan(foot_mu * rod_mass * 9.81 / FOOT_REF_N)   # pad force may lean this far towards the turn (rad)
        self.foot_mu = foot_mu
        self.rod = self.body('rod')
        self.down = DOWN
        self.log = []                  # per-step poke rows (--debug)

    def rod_pose(self):
        p, r = self.body_pose(self.rod)
        return p, r.apply([0., 0., 1.])

    def mark(self, phase, **extra):
        centre, axis = self.rod_pose()
        self.record(phase, rod=[round(float(v), 5) for v in centre], axis=[round(float(v), 3) for v in axis],
                    rod_tilt_deg=round(math.degrees(math.acos(min(1., abs(float(axis[2]))))), 2), **extra)

    def trim(self, rounds=8):
        """yam.Expert.trim with this expert's wider bound (15 mm) and TRIM_M."""
        for _ in range(rounds):
            error = self.goal_p - self.tcp_pose()[:3]
            if np.linalg.norm(error) < TRIM_M:
                break
            self.bias = np.clip(self.bias + .7 * error, -.015, .015)
            self.target(self.goal_p, self.goal_r)
            self.step(12)

    def lying(self):
        centre, axis = self.rod_pose()
        u = np.array([axis[0], axis[1], 0.]) / math.hypot(axis[0], axis[1])
        return centre, (u if u[0] >= 0 else -u)

    def rod_forces(self):
        """Diagnostics (cpu MuJoCo only): world force on the rod from the robot and from the board, and the robot
        geoms that touch it. None on other backends."""
        data = self.e._mujoco_c_data()
        if data is None:
            return None
        import mujoco
        model = getattr(self.e.solver, 'rigid', self.e.solver).mj_model
        if not hasattr(self, '_rod_bodies'):
            names = [model.body(i).name for i in range(model.nbody)]
            self._rod_bodies = {i for i, n in enumerate(names) if n.endswith('_rod')}
            self._robot_bodies = {i for i, n in enumerate(names) if 'robot' in n}
        robot, plate, geoms, wrench = np.zeros(3), np.zeros(3), set(), np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if (b1 in self._rod_bodies) == (b2 in self._rod_bodies):
                continue
            mujoco.mj_contactForce(model, data, i, wrench)
            force = np.asarray(c.frame).reshape(3, 3).T @ wrench[:3]          # on geom2
            other, sign = (b1, 1.) if b2 in self._rod_bodies else (b2, -1.)
            if other in self._robot_bodies:
                robot += sign * force
                geoms.add(model.geom(int(c.geom1 if sign > 0 else c.geom2)).name)
            else:
                plate += sign * force
        return robot, plate, sorted(geoms)

    def poke(self, t, edge_from_end, press):
        """Stand the lying rod on one end with one fingertip (jaws open). The inner lower edge of the pad on the hand's
        +x side lands on the rod's top line, edge_from_end from one end, and the TCP target goes `press` into the rod
        (the soft arm turns that into force). The target then runs ahead of the measured rod angle on the circle the
        contact point makes about the measured lower rim: the lead pulls the pad along the rod (friction, lever 2R,
        the only thing that raises the rod), the press gives the normal force (lever: edge from end, against).
        The press is cut back so that the pad force leans no more than `lean` from straight down towards the turn:
        a light rod on a slippery plate has nothing but the pad's own downward force to hold its rim, a heavy one
        adds its weight. Past about atan(edge/2R) + atan(foot mu) a light rod's rim slides back under the pad
        anyway; the target follows the measured rim and the rod still comes up. The press is taken off as the rod
        rises, and the rod ends standing against the pad's inner face. Returns (stood, hand orientation)."""
        plate, radius, half = self.board([0., 0., board.PLATE_TOP])[2], board.ROD_R, board.ROD_L / 2
        centre, u = self.lying()
        gap = self.pad_gap()
        studs = [(self.board([*xy, 0.])[:2], r) for xy, r, _ in sgs_board.OBSTACLES.values()]
        feet = lambda u: [centre[:2] + u[:2] * (half - edge_from_end + offset) for offset in (.004, -gap - .004)]
        clear = lambda u: all(np.linalg.norm(foot - xy) > r + STUD_CLEAR for foot in feet(u) for xy, r in studs)
        u = u if clear(u) or not clear(-u) else -u
        # Either pad can press; take the one that keeps the wrist nearest the yaw that suits the arm here
        # (joint6 covers +-120 deg only).
        side = 1. if u[:2] @ WRIST_X > 0 else -1.
        along = Rotation.from_euler('z', math.atan2(side * u[1], side * u[0]) + math.pi / 2) * self.down      # hand x = side*u
        edge = along.apply([side * gap / 2, 0., yam.PAD_TIP])      # TCP -> contact edge, world
        sign = 1. if self.rod_pose()[1] @ u > 0 else -1.           # body axis -> pressed end

        def frame(u_last):
            """(angle the rod has come up, horizontal unit vector to the pressed end, lower rim point of that end)."""
            c, axis = self.rod_pose()
            g = sign * axis
            a = math.asin(max(-1., min(1., -float(g[2]))))
            flat = math.hypot(g[0], g[1])
            v = np.array([g[0], g[1], 0.]) / flat if flat > .3 else u_last
            return a, v, c + g * half - radius * (math.sin(a) * v + math.cos(a) * UP)

        def contact(a, v, pivot, e=edge_from_end):
            return pivot + 2 * radius * (math.sin(a) * v + math.cos(a) * UP) - e * (math.cos(a) * v - math.sin(a) * UP)

        a, v, pivot = frame(u)
        top = contact(0., v, pivot)
        self.move(top + UP * .05 - edge, along, seconds=t['reach'], within=yam.TRANSIT_M)
        self.trim()                                                # before coming near the rod: the untrimmed TCP hangs several mm low
        self.move(top + UP * HOVER - edge, seconds=t['hover'])
        self.trim(); self.mark('hover', bias_mm=[round(float(b) * 1e3, 1) for b in self.bias])
        a, v, pivot = frame(u)
        start, v0 = pivot.copy(), v.copy()
        steps = round(t['press'] * self.hz)
        shift = np.zeros(3)
        for k in range(2, steps + 1, 2):                           # down onto the rod and into the press
            # Near the edge of the arm's reach the TCP drifts sideways by several mm on the way down and the pad
            # lands beside the rod: hold the pad edge over its landing point.
            pose = self.tcp_pose()
            tip = pose[:3] + Rotation.from_quat(pose[3:]).apply([side * gap / 2, 0., yam.PAD_TIP])
            shift[:2] = np.clip(shift[:2] + PRESS_TRACK * (contact(0., v, pivot) - tip)[:2], -.01, .01)
            self.goal_p = contact(0., v, pivot) + UP * (HOVER - (HOVER + press) * k / steps) - edge + shift
            self.target(self.goal_p, along)
            self.step(2)
        self.mark('press')
        ahead, best, across, stood, mark = None, 0., 0., False, (0, -1.)
        for k in range(round(TURN_S * self.hz / 2)):
            a, v, pivot = frame(v)
            deg = math.degrees(a)
            slip = float((pivot - start) @ v0)
            best = max(best, deg)
            if deg > mark[1] + 1.:
                mark = (k, deg)
            rise = min(1., max(0., (deg - PRESS_HOLD_DEG) / (PRESS_END_DEG - PRESS_HOLD_DEG)))
            least = PRESS_MIN + (PRESS_MIN_END - PRESS_MIN) * rise
            wanted = min(max(math.tan(a - self.lean), 1e-3), PAD_RATIO)        # pad friction / normal force for a force `lean` from straight down
            if ahead is None:                                      # start with the least press pointing straight down
                ahead = deg + math.degrees(least * wanted / (2 * radius))
            ahead = min(90., deg + LEAD_MAX_DEG, max(ahead + TURN_DEG_S * 2 / self.hz, deg + LEAD_MIN_DEG))
            if abs(slip) > SLIP_ABORT and deg < 15. or (k - mark[0]) * 2 / self.hz > STALL_S or deg < best - 15.:
                break
            depth = press + (PRESS_END - press) * rise
            # The lead pulls the pad along the rod (friction), the press pushes it into the rod (normal force). Their
            # sum should point straight down, so that the rim is not loaded sideways: press = lead / tan(angle),
            # within the pad's friction and the press limits. While the rod lies this is the full press, and the
            # growing lead tilts the force forward until the rod starts to turn.
            pull = 2 * radius * math.radians(max(0., ahead - deg))
            depth = min(depth, max(least, pull / wanted))
            normal, w = math.sin(a) * v + math.cos(a) * UP, np.cross(UP, v)
            pose = self.tcp_pose()
            tip = pose[:3] + Rotation.from_quat(pose[3:]).apply([side * gap / 2, 0., yam.PAD_TIP])
            across -= SIDE_GAIN * float((tip - pivot) @ w)
            where = min(.006, max(edge_from_end - EDGE_BACK, -float((tip - pivot) @ (math.cos(a) * v - math.sin(a) * UP))))      # pad edge from the end, measured
            self.goal_p = contact(math.radians(ahead), v, pivot, where) - depth * normal + across * w - edge + shift
            self.target(self.goal_p, along)
            self.step(2)
            if self.debug:
                forces = self.rod_forces()
                on_rod = (tip - pivot) @ (math.cos(a) * v - math.sin(a) * UP)        # pad edge from the end, along the rod
                row = dict(k=k, state='turn', deg=round(deg, 1), ahead=round(ahead, 1), slip_mm=round(slip * 1e3, 2),
                           side_mm=round(float((pivot - start) @ np.cross(UP, v0)) * 1e3, 2), shear_mm=round(across * 1e3, 1),
                           edge_from_end_mm=round(-float(on_rod) * 1e3, 1))
                if forces is not None:
                    f = forces[0]
                    along_rod, normal = math.cos(a) * v - math.sin(a) * UP, math.sin(a) * v + math.cos(a) * UP
                    row.update(pad_N=[round(float(f @ v), 2), round(float(f @ np.cross(UP, v)), 2), round(float(f[2]), 2)],
                               pad_from_vertical_deg=round(math.degrees(math.atan2(float(f @ v), -float(f[2]))), 1) if f[2] < -.05 else None,
                               pad_friction_ratio=round(float(f @ along_rod) / max(1e-6, -float(f @ normal)), 2),
                               plate_N=[round(float(forces[1] @ v), 2), round(float(forces[1][2]), 2)], geoms=forces[2])
                self.log.append(row)
                print(json.dumps(row), flush=True)
            if deg > TIP_END_DEG:
                stood = True
                break
        self.mark('tip')
        if stood:                                                  # take the pad off the standing rod before rising
            self.move(self.goal_p + v * .004 + UP * .002, seconds=.2, within=yam.TRANSIT_M)
            self.step(20)
        else:
            self.move(self.goal_p + UP * (.03 + press), seconds=t['rise'], within=yam.TRANSIT_M)
        return abs(self.rod_pose()[1][2]) > .98, along

    def servo(self, point, goal, rounds=10, tolerance=.0004):
        """Shift the TCP until `point()` (a measured point that moves with the tool) is at `goal`."""
        for _ in range(rounds):
            error = np.asarray(goal, float) - point()
            if np.linalg.norm(error) < tolerance:
                break
            self.goal_p = self.goal_p + .7 * error
            self.target(self.goal_p, self.goal_r)
            self.step(10)

    def run(self):
        t = dict(PHASES)
        plate = self.board([0., 0., board.PLATE_TOP])[2]
        radius, half = board.ROD_R, board.ROD_L / 2
        self.grip(yam.OPEN, .1)
        self.mark('start')
        for attempt in range(TIP_TRIES):
            # The pad friction (lever 2R) has to beat the pad's normal force (lever: edge from end) with the foot holding
            # at foot_mu: the edge lands nearer the end on a slippery plate.
            land = min(EDGE_FROM_END, EDGE_MU * 2 * radius * self.foot_mu)
            stood, grasp_r = self.poke(t, land + EDGE_STEPS[attempt % len(EDGE_STEPS)], PRESS * PRESS_STEPS[attempt % len(PRESS_STEPS)])
            if stood:
                break
        else:
            raise RuntimeError('the rod is not standing')
        centre, axis = self.rod_pose()
        hold = np.array([centre[0], centre[1], centre[2] - half + GRASP_HEIGHT + yam.PAD_TIP])
        self.move(hold, grasp_r, seconds=t['centre'])
        self.trim(); self.mark('centre')
        self.grip(GRASP, t['close']); self.mark('close')

        def lower_end():
            c, a = self.rod_pose()
            return c - a * math.copysign(half, a[2])
        hole = self.board([*sgs_board.HOLE_XY, sgs_board.PLATE_TOP])
        held = self.in_tool(lower_end())
        start = self.goal_p + self.goal_r.apply(held)
        self.move([start[0], start[1], plate + CARRY_CLEAR + .01], seconds=t['lift'], carried=held, within=yam.TRANSIT_M); self.mark('lift')
        self.move(hole + UP * CARRY_CLEAR, seconds=t['carry'], carried=held)
        self.servo(lower_end, hole + UP * CARRY_CLEAR); self.mark('carry')
        # Down into the hole, the lower end kept over the hole axis all the way (the TCP offset changes with height).
        for _ in range(round(3 * t['enter'] * self.hz / 4)):
            end = lower_end()
            if end[2] < hole[2] - ENTER_DEPTH:
                break
            error = hole[:2] - end[:2]
            self.goal_p = self.goal_p + np.array([*(.5 * error), -min(ENTER_MM_S * 4 / self.hz, max(0., self.goal_p[2] - self.tcp_pose()[2] + .004))])
            self.target(self.goal_p, self.goal_r)
            self.step(4)
        self.mark('enter')
        self.grip(RELEASE, t['open'], wider=2 * radius + .01); self.mark('open')

        # Push the rod down onto the base sheet with the closed fingertips if it has not dropped by itself.
        seated = self.board([0., 0., sgs_board.SEATED_Z])[2]
        self.move(self.goal_p + UP * (seated + half + .04 + yam.PAD_TIP - self.goal_p[2]), seconds=t['over'], within=yam.TRANSIT_M)
        if self.rod_pose()[0][2] > seated + .0005:
            self.execute('actuators', instance='robot', values={yam.GRIPPER: PUSH})
            c, _ = self.rod_pose()
            self.move([c[0], c[1], self.goal_p[2]], seconds=t['over'], within=yam.TRANSIT_M); self.mark('over')
            self.move([c[0], c[1], seated + half + yam.PAD_TIP - .001], seconds=t['push'])
            for _ in range(20):
                if self.rod_pose()[0][2] < seated + .0005:
                    break
                self.goal_p = self.goal_p - UP * .001
                self.target(self.goal_p, self.goal_r)
                self.step(5)
            self.mark('push')
        self.move(self.goal_p + UP * .08, seconds=t['retreat'], within=yam.TRANSIT_M); self.mark('retreat')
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
    parser.add_argument('--rod-density', type=float, default=ROD_DENSITY, help='kg/m3')
    parser.add_argument('--rod-plate-mu', type=float, default=ROD_PLATE_MU, help='rod against the plate and the bore')
    parser.add_argument('--steel-rod', action='store_true', help='the steel rod of the clip (7850 kg/m3, 78 g; friction 0.5)')
    parser.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE', help='override an expert constant (tuning)')
    args = parser.parse_args()
    for item in args.set:
        name, value = item.split('=')
        globals()[name] = type(globals().get(name, 0.))(value)
    if args.set:
        globals()['PHASES'] = tuple((k, float(globals().get(f'T_{k.upper()}', v))) for k, v in PHASES)
    out = args.out.resolve()
    scene, task = out / 'scene.json', out / 'task.json'
    if not scene.is_file():
        scene, task = build(out, rod_density=board.STEEL if args.steel_rod else args.rod_density,
                            rod_plate_friction=None if args.steel_rod else args.rod_plate_mu)
    density = board.STEEL if args.steel_rod else args.rod_density
    mass, foot_mu = density * math.pi * board.ROD_R ** 2 * board.ROD_L, .5 if args.steel_rod else args.rod_plate_mu
    head = subprocess.run(['git', '-C', str(yam.REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    results = []
    global ROOT_FRAME_API
    from ars.world.physics.core.execution.execution import Execution
    ROOT_FRAME_API = hasattr(Execution, 'set_root_frames')
    for index in range(args.first, args.first + args.trials):
        rng = np.random.default_rng([args.seed, index])
        start = dict(xy=list(sgs_board.ROD_START), yaw=sgs_board.ROD_START_YAW)
        if index:
            start = dict(xy=(np.array(sgs_board.ROD_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                         yaw=sgs_board.ROD_START_YAW + float(rng.uniform(-YAW_JITTER, YAW_JITTER)))
        start.update(yam.board_start(args, rng, perturb))

        def prepare(execution, start=start):
            assert perturb.set_board_pose(execution, start, ROOTS) or not ROOT_FRAME_API
            place_rod(execution, start)
            return start
        make = lambda e, s, task_, hz, keep: RodExpert(e, s, task_, hz=hz, keep=keep, debug=args.debug, rod_mass=mass, foot_mu=foot_mu)
        trial_scene = scene if ROOT_FRAME_API else perturb.board_scene(scene, start, MOVED)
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
