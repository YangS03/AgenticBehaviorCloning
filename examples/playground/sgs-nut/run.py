"""Scripted expert for the nut-threading task, following the SGS clip `ur5e-real-nut-1` step by step.

    PYTHONPATH=src python examples/playground/sgs-nut/run.py --out <dir outside the checkout> [--device cpu]
        [--trials 6] [--seed 0] [--render cuda:0]

The M16 nut lies on the plate beside the threaded stud. As the robot in the clip does:

    pick         jaws across two flats; with the nut in hand the wrist turns a quarter (the clip starts here)
    place        lift, carry over the stud, lower the nut over the stud's pilot until it meets the thread, let go
    start        jaws across two flats again, a held quarter turn clockwise that follows the thread's lead, let go
    swipes       open gripper, 14 loops: the inner face of one finger pad meets a corner of the hexagon behind the nut
                 and carries it round the stud, the pads lift and come back; once the nut sits on the plate the
                 remaining loops pass clear of it
    tighten      a last grasp and a short turn, let go, back off

Contact only: nothing welds, pins or attaches the nut to the gripper, and nothing drives the nut down the thread
except the contact of its thread lugs with the stud's ridge (nutbolt.py). Public paths only: CommandService commands
(`tcp_target` IK on the mink backend, `actuators`, `step`), the task Goal through `OnlineEvaluator`,
`ars.app.learning.init_state.trajectories.write` for the expert trajectories (ars.trajectory.v1, one per successful trial) and
`render_recording` for video. Trial 0 starts from the scene's own state; later trials move the nut start by up to
+-15 mm and any yaw.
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
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import build as scene_build  # noqa: E402
import nutbolt  # noqa: E402

GRIPPER = 'gripper__fingers_actuator'
RELEASE = 90.                  # pad gap 56 mm, the opening the clip's gripper keeps between grasps
OPEN_GAP = .0561
GRIP = 205.                    # commanded past the 24 mm flats (reached at about 183): the pads stop on the nut
# 2F-85 linkage, measured on the composed model: (gap between the pad faces m, pad tips beyond the TCP along the tool
# axis m). The pads are 37.5 mm long and 22 mm wide.
PAD_TIP = ((.0004, .0320), (.0178, .0320), (.0288, .0314), (.0360, .0307), (.0536, .0280), (.0852, .0188))
PAD_BODY_GAP = .0148           # distance between the two pad bodies with the pad faces touching
PAD_WIDTH = .022
TIP_CLEARANCE = .0015          # pad tips above the plate
SEATED_M = .00015              # the nut's bottom face this close to the plate: seated, no more pushing
CARRY_Z = .020                 # nut bottom above the plate while it is carried (the stud is 14 mm tall)
HOLD_LIFT = .002               # ... and while the wrist turns before the carry
HOLD_YAW_DEG = 90.             # wrist turn with the nut in hand before the carry (anticlockwise; the held turn unwinds it)
START_TURN_DEG = 90.           # held clockwise turn that starts the thread
TIGHTEN_TURN_DEG = 20.
TOUCH_SLIP_M = .00015          # the nut has met the thread when it has slid this far up in the pads
SWIPES = 14                    # as many as the clip shows
SWIPE_PERIOD_S = .95
SWIPE_YAW_DEG = 90.            # jaws along x: the pusher pad passes behind the nut (+y side) going right, as in the clip
SWIPE_RADIUS = .0126           # the pusher pad's leading inner corner from the stud axis on the arc: between
                               # the hexagon's 12.0 mm across-flats radius and its 13.86 mm corner radius
SWIPE_ENTER_DEG = 45.          # the corner comes straight in to this angle before the passing point ...
SWIPE_EXIT_DEG = -20.          # ... follows the circle to this angle after it (further on the pad's side would cut into a flat)
SWIPE_LEAD_IN = .030           # straight run before the arc
SWIPE_TURN_R = .012            # radius of the turn away from the nut after the arc
SWIPE_PEAK = -.5               # speed along the loop = mean * (1 + SWIPE_PEAK * cos): slowest in the middle of the arc, 0.09 m/s
SWIPE_CLEAR = .003             # once the nut is seated the loops pass this much further out
SWIPE_LIFT = .008              # the pads rise this much on the way back
# (name, seconds): nominal durations of the moves. The clip runs 22 s from the first closed grasp.
PHASES = (('reach', .4), ('descend', .4), ('close', .4), ('hold_turn', 1.3), ('carry', .5), ('lower', .12), ('touch', .15),
          ('release', .25), ('hover', .5), ('regrasp', .2), ('start', .45), ('to_swipe', .12), ('tighten', .5), ('retreat', .6))
XY_JITTER_M = .015
SETTLE_STEPS, SETTLE_M, TRANSIT_M = 40, .001, .004
SERVO_LAG_S = .2               # kv / kp of the arm's joint servos: targets lead the wanted path by this much


def minimum_jerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def pad_tip(gap):
    gaps, tip = zip(*PAD_TIP)
    return float(np.interp(gap, gaps, tip))


def about_z(degrees):
    return Rotation.from_euler('z', degrees, degrees=True)


def nearest_flat_yaw(nut_yaw_deg, wanted_deg):
    """Tool yaw (deg, about the vertical, 0 = jaws along y) closest to `wanted_deg` that puts the jaws across two flats
    of a nut turned by `nut_yaw_deg` (flat normals at nut yaw + k * 60 deg)."""
    base = nut_yaw_deg + 30.
    return base + 60. * round((wanted_deg - base) / 60.)


class Expert:
    def __init__(self, execution, service, task, *, hz, keep=None):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.world.robots.tcp import TcpSolver
        self.e, self.service, self.hz = execution, service, hz
        self.tcp = TcpSolver(execution, 'robot').description
        self.evaluator = OnlineEvaluator(task.goal)
        self.samples, self.keep, self.verdict, self.trace, self.count = [], keep, None, [], 0
        names = execution.snapshot()['body_names']
        self.nut = next(i for i, n in enumerate(names) if n.endswith('/nut'))
        self.pads = [next(i for i, n in enumerate(names) if n.endswith(f'gripper__{side}_pad')) for side in ('left', 'right')]
        pose = self.tcp_pose()
        # Start orientation: tool z down, tool x (the jaw axis) along world -y, the clip camera axis.
        self.goal_p, self.down = pose[:3], Rotation.from_quat(pose[3:])
        self.yaw = 0.                                       # tool yaw about the vertical, deg, relative to `down`
        self.turned = 0.                                    # nut rotation so far, deg, clockwise positive
        self.last_yaw = self.nut_pose()[1]
        self.clip0 = 0                                      # step at which the clip starts (first closed grasp)

    def tcp_pose(self):
        from ars.world.robots.tcp import pose
        return np.array(pose(self.e, self.tcp))

    def nut_pose(self):
        """(origin = bottom face centre, yaw deg, tilt deg)."""
        q = np.array(self.e.snapshot()['body_q'][self.nut])
        r = Rotation.from_quat(q[3:])
        x, z = r.apply([1., 0., 0.]), r.apply([0., 0., 1.])
        return q[:3], math.degrees(math.atan2(x[1], x[0])), math.degrees(math.acos(max(-1., min(1., abs(float(z[2]))))))

    def execute(self, name, **payload):
        self.count += 1
        result = self.service.execute(dict(schema='ars.command.v1', request_id=f'c{self.count}', generation=self.e.generation,
                                           name=name, payload=payload))
        if result['status'] != 'APPLIED':
            raise RuntimeError(f'{name}: {result["status"]} {result.get("error")}')
        return result.get('data') or {}

    def step(self, count=1):
        for _ in range(count):
            self.service.advance_steps(1)
            sample = self.service.publish_state()
            if self.keep is None or self.e.step_count % self.keep == 0:
                self.samples.append(sample)
            yaw = self.nut_pose()[1]
            self.turned -= (yaw - self.last_yaw + 180.) % 360. - 180.
            self.last_yaw = yaw
            verdict = self.evaluator(sample)
            if verdict['done'] and self.verdict is None:
                self.verdict = dict(verdict, goal_results=self.evaluator.goal_results)

    def pad_gap(self):
        q = self.e.snapshot()['body_q']
        return float(np.linalg.norm(np.subtract(q[self.pads[0]][:3], q[self.pads[1]][:3]))) - PAD_BODY_GAP

    def grip(self, value, seconds, settle=True):
        """Command the fingers and wait `seconds`, then (`settle`, at most 1 s more) until they have stopped. The input
        moves to `value` at the gripper's rated speed and the fingers stand still until it passes their contact point,
        so they count as stopped only once the input is there."""
        self.execute('actuators', instance='robot', values={GRIPPER: value})
        self.step(round(seconds * self.hz))
        for _ in range(20 if settle else 0):
            gap = self.pad_gap()
            self.step(5)
            if abs(self.gripper_input() - value) < 1. and abs(self.pad_gap() - gap) < 1e-4:
                break

    def gripper_input(self):
        return next(r for r in self.e.snapshot()['model_robots'] if r['instance'] == 'robot')['inputs'][GRIPPER]

    def follow(self, path, *, seconds, within=SETTLE_M, stop=None):
        """Send `path(u)` -> (position, tool yaw deg), u = minimum-jerk 0..1 over `seconds`, as one IK target every 2
        control steps, SERVO_LAG_S early so that the arm is on the path on time. `stop()` true ends the move where it
        is. The next phase starts once the TCP is `within` reach of the last target."""
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            p, yaw = path(minimum_jerk(min(1., k / steps + SERVO_LAG_S / seconds)))
            self.execute('tcp_target', instance='robot', position=np.asarray(p, float).tolist(),
                         quaternion=(about_z(yaw) * self.down).as_quat().tolist(), ik=dict(max_residual_m=.003))
            self.goal_p, self.yaw = np.asarray(p, float), yaw
            self.step(2)
            if stop is not None and stop():
                return
        for _ in range(SETTLE_STEPS):   # the joint servos lag the stream; wait for the TCP before the next phase
            if np.linalg.norm(self.tcp_pose()[:3] - self.goal_p) < within:
                break
            self.step(1)

    def move(self, position, yaw=None, *, seconds, within=SETTLE_M, stop=None):
        """Straight TCP line to `position` while the tool yaw goes to `yaw`."""
        p0, y0 = self.goal_p.copy(), self.yaw
        p1, y1 = np.asarray(position, float), y0 if yaw is None else yaw
        self.follow(lambda u: (p0 + (p1 - p0) * u, y0 + (y1 - y0) * u), seconds=seconds, within=within, stop=stop)

    def mark(self, phase):
        origin, yaw, tilt = self.nut_pose()
        self.trace.append(dict(phase=phase, step=self.e.step_count, clip_s=round((self.e.step_count - self.clip0) / self.hz, 2), nut=[round(float(v), 5) for v in origin], nut_tilt_deg=round(tilt, 2),
                               turned_deg=round(self.turned, 1), tcp=[round(float(v), 5) for v in self.tcp_pose()[:3]],
                               pad_gap_mm=round(self.pad_gap() * 1e3, 2)))

    def grasp_height(self, nut_z):
        """TCP height that puts the pad tips TIP_CLEARANCE above the plate, or level with a nut that sits higher."""
        return max(nutbolt.PLATE_TOP + TIP_CLEARANCE, nut_z) + pad_tip(nutbolt.NUT_FLATS)

    def swipe_path(self):
        """One loop of the pusher pad's leading inner corner, as an (n, 3) table per control step in the stud's frame
        turned by SWIPE_YAW_DEG (x = radial at the passing point, the stroke runs in -y, z = lift), and the index range
        of the arc. Straight in at x = r cos(enter), round the circle of radius SWIPE_RADIUS from `enter` to `exit`,
        a turn away from the nut, back outside it, a U-turn to the start."""
        r, a0, a1 = SWIPE_RADIUS, math.radians(SWIPE_ENTER_DEG), math.radians(SWIPE_EXIT_DEG)
        arc = lambda centre, radius, start, end, n=40: [(centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a))
                                                        for a in np.linspace(start, end, n)]
        x_in, y_in = r * math.cos(a0), r * math.sin(a0)
        heading = a1 - math.pi / 2                           # direction of travel at the end of the arc
        away = (r * math.cos(a1) + SWIPE_TURN_R * math.cos(heading + math.pi / 2), r * math.sin(a1) + SWIPE_TURN_R * math.sin(heading + math.pi / 2))
        x_back = away[0] + SWIPE_TURN_R
        u_turn = (x_back - x_in) / 2
        points = [(x_in, y_in + SWIPE_LEAD_IN), *arc((0., 0.), r, a0, a1),
                  *arc(away, SWIPE_TURN_R, heading - math.pi / 2, 0.)[1:],
                  *arc((x_in + u_turn, y_in + SWIPE_LEAD_IN), u_turn, 0., math.pi)[:-1]]
        points = np.array(points + points[:1])
        along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        total, s_in, s_out = along[-1], SWIPE_LEAD_IN, SWIPE_LEAD_IN + r * (a0 - a1)
        steps = round(SWIPE_PERIOD_S * self.hz)
        time = np.linspace(-1., 2., 12001)                   # distance along the loop against time, fastest at mid-arc
        distance = time + SWIPE_PEAK / (2 * math.pi) * np.sin(2 * math.pi * time)
        start = np.interp(-(s_in + s_out) / 2 / total, distance, time)
        s = (np.interp(start + np.arange(steps) / steps, time, distance) * total + (s_in + s_out) / 2) % total
        lift = np.where(s > s_out, SWIPE_LIFT * (1 - np.cos(2 * math.pi * (s - s_out) / (total - s_out))) / 2, 0.)
        table = np.c_[np.interp(s, along, points[:, 0]), np.interp(s, along, points[:, 1]), lift]
        slowest = (steps // 2) // 2 * 2                      # the loop starts where it is slowest, half a period from mid-arc
        return np.roll(table, -slowest, axis=0), np.flatnonzero(np.roll((s > s_in) & (s < s_out), -slowest))

    def swipe_loop(self, stud, z, count):
        """`count` loops of the open gripper beside the stud (swipe_path). The pusher pad's inner face meets a corner
        of the hexagon and carries it round the stud; the nut spins on after the pad has left. The targets lead the
        path by SERVO_LAG_S times its velocity; the arm's steady offset on the arc is measured every loop and taken
        out of the next one."""
        table, on_arc = self.swipe_path()
        steps = len(table)
        velocity = (np.roll(table, -1, axis=0) - np.roll(table, 1, axis=0)) * self.hz / 2
        turn = about_z(SWIPE_YAW_DEG)
        corner = np.array([PAD_WIDTH / 2, -self.opening / 2, 0.])           # the TCP from the pad's leading inner corner
        world = lambda local: np.array([stud[0], stud[1], z]) + turn.apply(local)
        t = dict(PHASES)
        first = world(table[0] + corner)
        self.move([self.goal_p[0], self.goal_p[1], z + .016], seconds=t['to_swipe'], within=TRANSIT_M)
        self.move([first[0], first[1], z + .016], SWIPE_YAW_DEG, seconds=3 * t['to_swipe'], within=TRANSIT_M)
        self.move(first, seconds=t['to_swipe'], within=TRANSIT_M); self.mark('swipe_ready')
        quaternion = (turn * self.down).as_quat().tolist()
        bias, clear = np.zeros(3), np.zeros(3)
        for n in range(count):
            seen = []
            if self.nut_pose()[0][2] - stud[2] < SEATED_M:   # seated: the remaining loops pass clear of the nut
                clear = np.array([SWIPE_CLEAR, 0., 0.])
            for k in range(0, steps, 2):
                p = world(table[k] + corner + SERVO_LAG_S * velocity[k] + bias + clear)
                self.execute('tcp_target', instance='robot', position=p.tolist(), quaternion=quaternion, ik=dict(max_residual_m=.003))
                self.step(2)
                if k in on_arc:
                    local = turn.inv().apply(self.tcp_pose()[:3] - [stud[0], stud[1], z]) - corner
                    seen.append([math.hypot(local[0], local[1]) - SWIPE_RADIUS, local[2] - table[k][2]])
            error = np.mean(seen, axis=0) - [clear[0], 0.]
            self.arc_error.append([n, *(error * 1e3).round(2).tolist()])
            bias = np.clip(bias - .6 * np.array([error[0], 0., error[1]]), -.004, .004)
            self.mark(f'swipe{n + 1}')
        self.goal_p, self.yaw = world(table[0] + corner), SWIPE_YAW_DEG

    def run(self):
        """One episode from the current state. Returns the phase trace; self.verdict holds the Goal verdict."""
        t = dict(PHASES)
        plate, up = nutbolt.PLATE_TOP, np.array([0., 0., 1.])
        stud = np.array([*nutbolt.STUD_XY, plate])
        self.arc_error = []
        self.grip(RELEASE, .1)
        self.mark('start')

        # Pick: jaws across the two flats nearest to the start orientation. The clip starts here, gripper closed.
        origin, yaw, _ = self.nut_pose()
        pick = nearest_flat_yaw(yaw, 0.)
        low = self.grasp_height(origin[2])
        high = plate + CARRY_Z + pad_tip(nutbolt.NUT_FLATS)
        self.move([origin[0], origin[1], high + .02], pick, seconds=t['reach'], within=TRANSIT_M); self.mark('reach')
        self.move([origin[0], origin[1], low], seconds=t['descend']); self.mark('descend')
        self.grip(GRIP, t['close']); self.clip0 = self.e.step_count; self.mark('close')
        # The wrist turns a quarter with the nut in hand, just clear of the plate.
        self.move([origin[0], origin[1], low + HOLD_LIFT], pick + HOLD_YAW_DEG, seconds=t['hold_turn']); self.mark('hold_turn')
        held = self.nut_pose()[0] - self.tcp_pose()[:3]                        # the nut's origin from the TCP
        p0, p1, y0 = self.goal_p.copy(), np.array([stud[0] - held[0], stud[1] - held[1], high]), self.yaw
        rise = lambda u: min(1., 2.5 * u)                                      # up first, then across
        self.follow(lambda u: ([*(p0 + (p1 - p0) * u)[:2], p0[2] + (p1[2] - p0[2]) * rise(u)], y0), seconds=t['carry']); self.mark('carry')

        # Onto the stud: down over the pilot until the nut meets the ridge (it slides up in the pads), then let go.
        held = self.nut_pose()[0] - self.tcp_pose()[:3]
        touched = lambda: self.nut_pose()[0][2] - self.tcp_pose()[2] - held[2] > TOUCH_SLIP_M
        over = np.array([stud[0] - held[0], stud[1] - held[1], 0.])
        self.move(over + up * (plate + nutbolt.STUD_THREAD - .0015 - held[2]), seconds=t['lower'], within=TRANSIT_M); self.mark('lower')
        self.move(over + up * (plate + .0062 - held[2]), seconds=t['touch'], within=1., stop=touched); self.mark('touch')
        self.goal_p = self.tcp_pose()[:3]
        self.grip(RELEASE, t['release'], settle=False); self.mark('release')

        # Open over the nut for a moment, then the jaws close across two flats again and a held clockwise turn, going
        # down with the thread's lead, starts the thread.
        origin, yaw, _ = self.nut_pose()
        self.move([origin[0], origin[1], self.grasp_height(origin[2])], nearest_flat_yaw(yaw, self.yaw), seconds=t['hover'])
        self.step(max(0, self.clip0 + 365 - self.e.step_count)); self.mark('hover')
        self.grip(GRIP, t['regrasp']); self.mark('regrasp')
        p0, y0 = self.goal_p.copy(), self.yaw
        drop = START_TURN_DEG / 360. * nutbolt.PITCH + .0003
        self.follow(lambda u: (p0 - up * drop * u, y0 - START_TURN_DEG * u), seconds=t['start']); self.mark('started')
        self.grip(RELEASE, t['release'], settle=False); self.mark('release_again')

        # Swipes with the open gripper.
        self.opening = OPEN_GAP
        self.swipe_loop(stud, plate + TIP_CLEARANCE + pad_tip(self.opening), SWIPES)

        # Tighten: last grasp and a short turn, as at the end of the clip; then let go and back off.
        origin, yaw, _ = self.nut_pose()
        height = self.grasp_height(origin[2])
        self.move([self.goal_p[0], self.goal_p[1], height + .016], seconds=.1, within=TRANSIT_M)
        self.move([origin[0], origin[1], height + .016], nearest_flat_yaw(yaw, self.yaw), seconds=.2, within=TRANSIT_M)
        self.move([origin[0], origin[1], height], seconds=.15); self.mark('regrasp_last')
        self.grip(GRIP, t['regrasp'])
        p0, y0 = self.goal_p.copy(), self.yaw
        self.follow(lambda u: (p0, y0 - TIGHTEN_TURN_DEG * u), seconds=t['tighten']); self.mark('tightened')
        self.grip(RELEASE, t['release'], settle=False); self.mark('release_last')
        self.move(self.goal_p + up * .05, seconds=t['retreat'], within=TRANSIT_M); self.mark('retreat')
        self.step(max(30, self.clip0 + 2200 - self.e.step_count)); self.mark('end')
        return self.trace


def place_nut(execution, xy, yaw):
    """Rewrite the start state with the nut at `xy`, flat on the plate and turned by `yaw` (its free joint is the last
    7 coordinates, quaternion xyzw)."""
    state = execution.snapshot()
    q = [float(v) for v in state['joint_q']]
    q[-7:] = [float(xy[0]), float(xy[1]), q[-5], 0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    execution.reset()
    execution.robots.apply_carry([(0, q)])


def trial(out, scene, task_path, index, *, device, rng, head, keep=None):
    from ars.base.records.artifacts import RunContext
    from ars.app.learning.init_state import trajectories
    from ars.base.project.loading import load_project
    from ars.app.runtime.session.commands import CommandService
    from ars.world.scene.compiler import compile_scene
    from ars.base.tasks.definition import load_task
    task = load_task(task_path)
    config, _ = load_project(scene)
    context = RunContext.create(task_id=f'sgs-nut-trial-{index}', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    start = dict(xy=list(scene_build.NUT_START), yaw=0.)
    if index:
        start = dict(xy=(np.array(scene_build.NUT_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                     yaw=float(rng.uniform(-math.pi, math.pi)))
        place_nut(execution, start['xy'], start['yaw'])
    service = CommandService(execution, context)
    error = None
    try:
        expert = Expert(execution, service, task, hz=config.control_hz, keep=keep)
        expert.samples.append(service.publish_state())
        try:
            expert.run()
        except RuntimeError as exc:      # an IK target the arm cannot reach: the trial fails, the record is kept
            error = str(exc)
            expert.mark('error')
        trace = expert.trace
    finally:
        service.close()
        execution.close()
    verdict = expert.verdict or dict(done=False, success=False, reason=error or 'not seated', coord=dict(step=expert.samples[-1]['step']),
                                     goal_results=expert.evaluator.goal_results)
    result = dict(trial=index, start=start, success=bool(verdict['success']), reason=verdict['reason'],
                  success_step=verdict['coord']['step'] if verdict['success'] else None, steps=expert.samples[-1]['step'],
                  final_nut=trace[-1]['nut'], final_tilt_deg=trace[-1]['nut_tilt_deg'], turned_deg=trace[-1]['turned_deg'],
                  seated_s=next((row['clip_s'] for row in trace if row['nut'][2] - nutbolt.PLATE_TOP < SEATED_M and row['phase'].startswith('swipe')), None),
                  arc_error_mm=expert.arc_error, error=error,
                  run=str(context.path), trace=trace)
    from ars.base.records.samples import write_samples
    write_samples(context.path / 'episode-video-samples.npz', expert.samples)
    if verdict['success']:
        scene_sha = hashlib.sha256(Path(scene).read_bytes()).hexdigest()
        metadata = dict(scene_file_id=scene_sha, scene_sha256=scene_sha, task_sha256=hashlib.sha256(Path(task_path).read_bytes()).hexdigest(),
                        plan_id=None, code_commit=head, control_dt_s=1. / config.control_hz,
                        source=dict(kind='agent', tier=1, role='expert', usage={}, episode_id=index),
                        outcome=dict(state='succeeded', reason='success', step=verdict['coord']['step'],
                                     goal_results=verdict['goal_results']))
        result['trajectory'] = trajectories.write(out / 'trajectories' / f'trial-{index}', expert.samples, metadata)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--render', default=None, help='render device (e.g. cuda:0): writes trial 0 as sgs-nut-<camera>.mp4')
    parser.add_argument('--trace', action='store_true', help='print the phase trace of every trial')
    args = parser.parse_args()
    out = args.out.resolve()
    scene, task = out / 'scene.json', out / 'task.json'
    if not scene.is_file():
        scene, task = scene_build.build(out)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    results = []
    for index in range(args.first, args.first + args.trials):
        results.append(trial(out, scene, task, index, device=args.device, rng=np.random.default_rng([args.seed, index]), head=head))
        if args.trace:
            for row in results[-1]['trace']:
                print(json.dumps(row), flush=True)
        print(json.dumps({k: v for k, v in results[-1].items() if k != 'trace'}), flush=True)
    report = dict(trials=len(results), successes=sum(r['success'] for r in results), results=results)
    if args.render and results and results[0]['trial'] == 0:
        from ars.app.runtime.media.recording import render_recording
        for camera in ('clip', 'view'):
            video = out / f'sgs-nut-{camera}.mp4'
            rendered = render_recording(Path(results[0]['run']), video, scene=scene, renderer='nyx_fast', cameras=[camera], fps=30,
                                        speed=1., size=(960, 540), device=args.render, cache=out / 'cache', overlay=False)
            report.setdefault('videos', {})[camera] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                                                          problems=rendered['problems'][:3])
    (out / f'report-{args.first}.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(trials=report['trials'], successes=report['successes'], videos=report.get('videos'))))


if __name__ == '__main__':
    main()
