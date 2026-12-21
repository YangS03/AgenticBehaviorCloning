"""Scripted expert for the gear-mesh task, following the SGS clip `ur5e-real-gear-mesh-4` step by step.

    PYTHONPATH=src python examples/playground/sgs-gear/run.py --out <dir outside the checkout> [--device cpu]
        [--trials 6] [--seed 0] [--render cuda:0]

The gear starts upside down (hub on the plate). The robot turns it over with one put-down and one regrasp, as the
robot in the clip does, then seats it:

    ring grasp   jaws across the tooth ring, lift
    lean         tilt the gear about the jaw axis and set it down leaning on its hub rim and tooth tips, open
    hub grasp    jaws across the hub of the leaning gear, lift, turn it hub-up in the air
    lower        bore over the shaft tip until the shaft holds the gear, let go
    push         closed fingers press the hub down until the gear is seated and meshed

Contact only: nothing welds, pins or attaches the gear to the gripper. Public paths only: CommandService commands
(`tcp_target` IK on the mink backend, `actuators`, `step`), the task Goal through `OnlineEvaluator`,
`ars.app.learning.init_state.trajectories.write` for the expert trajectories (ars.trajectory.v1, one per successful trial, usable by
the `trajectory` / `trajectory_grasp` reset families) and `render_recording` for video. Trial 0 starts from the
scene's own state; later trials move the gear start by up to +-15 mm and any yaw.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import build as scene_build  # noqa: E402
import gears  # noqa: E402

GRIPPER = 'gripper__fingers_actuator'
OPEN, CLOSED = 0., 255.
RELEASE = 90.                  # pad gap 57 mm: lets go of the 42 mm tooth ring and of the 30 mm hub
PUSH = 215.                    # pad gap 12 mm: the two pad tips land on the hub's end face, either side of the bore
# 2F-85 linkage, measured on the composed model: (gap between the pad faces m, pad tips beyond the TCP along the tool
# axis m). The pads are 37.5 mm long and 22 mm wide and stay parallel to the tool axis within 2 deg.
PAD_TIP = ((.0004, .0320), (.0178, .0320), (.0288, .0314), (.0360, .0307), (.0536, .0280), (.0852, .0188))
MEDIUM = gears.GEARS['medium']
TIP_R = gears.MODULE * MEDIUM['teeth'] / 2 + gears.MODULE          # tooth tip radius
# Leaning rest pose (hub rim and tooth tips on the plate): axis this far from level, ring centre this high.
_RIM = (TIP_R - MEDIUM['hub_r'], MEDIUM['height'] - gears.FACE)
LEAN_DEG = math.degrees(math.atan2(_RIM[0], _RIM[1]))
LEAN_PIVOT_Z = (TIP_R * _RIM[1] + gears.FACE / 2 * _RIM[0]) / math.hypot(*_RIM)
LEAN_XY = (.0, .02)            # where the gear is set down, on the plate
CARRY_Z = .055                 # above the plate
PAD_BODY_GAP = .0148           # distance between the two pad bodies with the pad faces touching
PAD_WIDTH = .022               # 2F-85 pad, across the finger
PAD_RING_GAP = .0015           # hub grasp: pad edge above the tooth ring
HUB_TIP_PAST = .006            # hub grasp: finger tips this far past the gear axis
SEAT_TILT_DEG = 8.             # tool below level (= gear axis from vertical) when the bore goes over the shaft tip:
                               # keeps the wrist clear of the plate
MESH_TWIST_DEG = 360. / MEDIUM['teeth']
SEAT_DEPTH = .003              # bore mouth centre below the shaft tip when the fingers open
# (name, seconds). The clip's robot part runs 1.7 s -> 8.5 s.
PHASES = (('reach', .4), ('descend', .3), ('close', .3), ('lift', .3), ('tilt', .4), ('set_down', .3), ('open', .15),
          ('back_off', .3), ('reach_hub', .6), ('advance', .4), ('close_hub', .3), ('lift_hub', .3), ('turn', 1.8),
          ('carry', .4), ('lower', .4), ('let_go', .15), ('clear', .3), ('over', .7), ('push', .4), ('mesh', .9), ('hold', .2), ('retreat', .4))
XY_JITTER_M = .015
SETTLE_STEPS, SETTLE_M, TRANSIT_M = 40, .001, .004
SERVO_LAG_S = .2               # kv / kp of the arm's joint servos: targets lead the wanted path by this much


def minimum_jerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def pad_tip(gap):
    gaps, tip = zip(*PAD_TIP)
    return float(np.interp(gap, gaps, tip))


def about_x(degrees):
    return Rotation.from_euler('x', degrees, degrees=True)


class Expert:
    def __init__(self, execution, service, task, *, hz, keep=None):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.world.robots.tcp import TcpSolver
        self.e, self.service, self.hz = execution, service, hz
        self.tcp = TcpSolver(execution, 'robot').description
        self.evaluator = OnlineEvaluator(task.goal)
        self.samples, self.keep, self.verdict, self.trace, self.count = [], keep, None, [], 0
        names = execution.snapshot()['body_names']
        self.gear = next(i for i, n in enumerate(names) if n.endswith('/gear_medium'))
        self.pads = [next(i for i, n in enumerate(names) if n.endswith(f'gripper__{side}_pad')) for side in ('left', 'right')]
        pose = self.tcp_pose()
        # Start orientation: tool z down, tool x (the jaw axis) along world -y, the clip camera axis.
        self.goal_p, self.goal_r = pose[:3], Rotation.from_quat(pose[3:])
        self.down = self.goal_r

    def tcp_pose(self):
        from ars.world.robots.tcp import pose
        return np.array(pose(self.e, self.tcp))

    def gear_pose(self):
        """(origin = bottom face centre, axis = unit vector from the tooth face towards the hub end)."""
        q = np.array(self.e.snapshot()['body_q'][self.gear])
        return q[:3], Rotation.from_quat(q[3:]).apply([0., 0., 1.])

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
            verdict = self.evaluator(sample)
            if verdict['done'] and self.verdict is None:
                self.verdict = dict(verdict, goal_results=self.evaluator.goal_results)

    def pad_gap(self):
        q = self.e.snapshot()['body_q']
        return float(np.linalg.norm(np.subtract(q[self.pads[0]][:3], q[self.pads[1]][:3])))

    def grip(self, value, seconds, wider=None):
        """Command the fingers and wait `seconds`, then (at most 1 s more) until they have stopped or, with `wider`,
        until the pad faces are that far apart. The input moves to `value` at the gripper's rated speed and the fingers
        stand still until it passes their contact point, so they count as stopped only once the input is there."""
        self.execute('actuators', instance='robot', values={GRIPPER: value})
        self.step(round(seconds * self.hz))
        for _ in range(20):
            gap = self.pad_gap()
            if wider is not None and gap - PAD_BODY_GAP > wider:
                break
            self.step(5)
            if abs(self.gripper_input() - value) < 1. and abs(self.pad_gap() - gap) < 1e-4:
                break

    def gripper_input(self):
        return next(r for r in self.e.snapshot()['model_robots'] if r['instance'] == 'robot')['inputs'][GRIPPER]

    def move(self, position, rotation=None, *, seconds, carried=None, within=SETTLE_M):
        """Minimum-jerk TCP move, one IK target every 2 control steps (sent SERVO_LAG_S early, so the arm is on the path
        on time): a straight line to `position` with the tool turning to `rotation`. With `carried` (a point in the tool frame) it is that point that travels the straight
        line to `position`, so the tool can turn about what it holds. The next phase starts once the TCP is `within` reach
        of the end."""
        r0, r1 = self.goal_r, self.goal_r if rotation is None else rotation
        turn = Slerp([0., 1.], Rotation.concatenate([r0, r1]))
        offset = np.zeros(3) if carried is None else np.asarray(carried, float)
        start, end = self.goal_p + r0.apply(offset), np.asarray(position, float)
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            u = minimum_jerk(min(1., k / steps + SERVO_LAG_S / seconds))
            r = turn(u)
            p = start + (end - start) * u - r.apply(offset)
            self.execute('tcp_target', instance='robot', position=p.tolist(), quaternion=r.as_quat().tolist(),
                         ik=dict(max_residual_m=.003))
            self.step(2)
        self.goal_p, self.goal_r = end - r1.apply(offset), r1
        for _ in range(SETTLE_STEPS):   # the joint servos lag the stream; wait for the TCP before the next phase
            if np.linalg.norm(self.tcp_pose()[:3] - self.goal_p) < within:
                break
            self.step(1)

    def in_tool(self, point):
        pose = self.tcp_pose()
        return Rotation.from_quat(pose[3:]).inv().apply(np.asarray(point) - pose[:3])

    def mark(self, phase):
        origin, axis = self.gear_pose()
        self.trace.append(dict(phase=phase, step=self.e.step_count, gear=[round(float(v), 5) for v in origin],
                               tcp=[round(float(v), 5) for v in self.tcp_pose()[:3]], axis=[round(float(v), 3) for v in axis],
                               gear_tilt_deg=round(math.degrees(math.acos(max(-1., min(1., float(axis[2]))))), 2)))

    def run(self):
        """One episode from the current state. Returns the phase trace; self.verdict holds the Goal verdict."""
        t = dict(PHASES)
        plate = gears.PLATE_TOP
        shaft = np.array([*gears.shaft_positions()['medium'], plate + gears.SHAFT_H])   # tip centre
        down, up = self.down, np.array([0., 0., 1.])
        self.grip(OPEN, .1)
        self.mark('start')

        # Ring grasp: jaws along x across the tooth ring, pad tips 8 mm below the ring's mid-plane.
        origin, axis = self.gear_pose()
        ring = origin + axis * gears.FACE / 2
        across = Rotation.from_euler('z', 90, degrees=True) * down
        grasp = ring + up * (pad_tip(2 * TIP_R) - .008)
        self.move([ring[0], ring[1], plate + CARRY_Z + .03], across, seconds=t['reach'], within=TRANSIT_M); self.mark('reach')
        self.move(grasp, seconds=t['descend']); self.mark('descend')
        self.grip(CLOSED, t['close']); self.mark('close')
        origin, axis = self.gear_pose()
        held = self.in_tool(origin + axis * gears.FACE / 2)
        self.move([*LEAN_XY, plate + CARRY_Z], seconds=t['lift'], carried=held, within=TRANSIT_M); self.mark('lift')
        # Lean: turn about the jaw axis until the hub points down and towards the camera, lower onto hub rim + tooth tips.
        leaning = about_x(-(90 - LEAN_DEG)) * across
        self.move([*LEAN_XY, plate + CARRY_Z], leaning, seconds=t['tilt'], carried=held); self.mark('tilt')
        self.move([*LEAN_XY, plate + LEAN_PIVOT_Z + .001], seconds=t['set_down'], carried=held); self.mark('set_down')
        self.grip(RELEASE, t['open'], wider=2 * TIP_R + .008); self.mark('open')
        # Back and up, high enough for the pads to cross over the leaning gear on the way to its hub side.
        self.move(self.goal_p - leaning.apply([0., 0., .03]) + up * .07, seconds=t['back_off'], within=TRANSIT_M); self.mark('back_off')

        # Hub grasp on the leaning gear: jaws across the hub, pad width along the gear axis, tool in the vertical plane
        # of that axis. The pads start PAD_RING_GAP above the tooth ring and overhang the hub end.
        origin, axis = self.gear_pose()
        approach = -up + (up @ axis) * axis
        approach /= np.linalg.norm(approach)
        side = Rotation.from_matrix(np.column_stack((np.cross(axis, approach), axis, approach)))
        pads = origin + axis * (gears.FACE + PAD_RING_GAP + PAD_WIDTH / 2)
        grasp = pads + approach * (HUB_TIP_PAST - pad_tip(2 * MEDIUM['hub_r']))
        self.move(grasp - approach * .09, side, seconds=t['reach_hub'], within=TRANSIT_M); self.mark('reach_hub')
        self.move(grasp, seconds=t['advance']); self.mark('advance')
        self.grip(CLOSED, t['close_hub']); self.mark('close_hub')
        origin, axis = self.gear_pose()
        mouth = self.in_tool(origin)
        # Turn it hub-up in the air (tool nearly level, pointing at the camera), carry it over the shaft.
        seat = about_x(-(90 - SEAT_TILT_DEG)) * across
        high = plate + gears.SHAFT_H + .035
        self.move([origin[0], origin[1], high], seconds=t['lift_hub'], carried=mouth, within=TRANSIT_M); self.mark('lift_hub')
        self.move([origin[0], origin[1], high], seat, seconds=t['turn'], carried=mouth); self.mark('turn')
        mouth = self.in_tool(self.gear_pose()[0])        # the gear creeps in the pads while the wrist turns
        self.move([shaft[0], shaft[1], high], seconds=t['carry'], carried=mouth); self.mark('carry')
        mouth = self.in_tool(self.gear_pose()[0])
        # Lower the bore over the shaft tip until the shaft holds the gear, let go, pull the fingers back.
        self.move(shaft - up * SEAT_DEPTH, seconds=t['lower'], carried=mouth); self.mark('lower')
        self.grip(RELEASE, t['let_go'], wider=2 * MEDIUM['hub_r'] + .012); self.mark('let_go')
        self.move(self.goal_p - seat.apply([0., 0., .04]) + up * .04, seconds=t['clear'], within=TRANSIT_M); self.mark('clear')

        # Push: nearly closed finger tips on the hub's end face, down to 0.5 mm below the seated height.
        self.execute('actuators', instance='robot', values={GRIPPER: PUSH})
        seated = plate + MEDIUM['height'] + pad_tip(.012)
        self.move([shaft[0], shaft[1], seated + .05], down, seconds=t['over'], within=TRANSIT_M); self.mark('over')
        self.move([shaft[0], shaft[1], seated - .0005], seconds=t['push']); self.mark('push')
        # Teeth can land on teeth: keep pushing and twist the wrist one tooth pitch each way, the pads turn the gear.
        for angle in (MESH_TWIST_DEG, -MESH_TWIST_DEG, 0.):
            self.move([shaft[0], shaft[1], seated - .0005], Rotation.from_euler('z', angle, degrees=True) * down,
                      seconds=t['mesh'] / 3, within=1.)
        self.mark('mesh')
        self.step(round(t['hold'] * self.hz)); self.mark('hold')
        self.move([shaft[0], shaft[1], plate + CARRY_Z + .03], seconds=t['retreat'], within=TRANSIT_M); self.mark('retreat')
        self.step(30); self.mark('end')
        return self.trace


def place_gear(execution, xy, yaw):
    """Rewrite the start state with the medium gear at `xy`, upside down and turned by `yaw` (its free joint is the
    last 7 coordinates)."""
    state = execution.snapshot()
    q = [float(v) for v in state['joint_q']]
    q[-7:] = [float(xy[0]), float(xy[1]), q[-5], math.cos(yaw / 2), math.sin(yaw / 2), 0., 0.]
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
    context = RunContext.create(task_id=f'sgs-gear-trial-{index}', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    start = dict(xy=list(scene_build.GEAR_START), yaw=0.)
    if index:
        start = dict(xy=(np.array(scene_build.GEAR_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                     yaw=float(rng.uniform(-math.pi, math.pi)))
        place_gear(execution, start['xy'], start['yaw'])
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
        final = execution.snapshot()
        names = final['body_names']
        spins = {n.rsplit('/', 1)[1]: q for n, q in zip(names, final['body_q']) if n.endswith(('gear_small', 'gear_large'))}
    finally:
        service.close()
        execution.close()
    verdict = expert.verdict or dict(done=False, success=False, reason=error or 'not seated', coord=dict(step=expert.samples[-1]['step']),
                                     goal_results=expert.evaluator.goal_results)
    result = dict(trial=index, start=start, success=bool(verdict['success']), reason=verdict['reason'],
                  success_step=verdict['coord']['step'] if verdict['success'] else None, steps=expert.samples[-1]['step'],
                  final_gear=trace[-1]['gear'], final_tilt_deg=trace[-1]['gear_tilt_deg'], run=str(context.path),
                  neighbour_yaw_deg={k: round(math.degrees(2 * math.atan2(q[5], q[6])), 3) for k, q in spins.items()}, trace=trace)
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
    parser.add_argument('--render', default=None, help='render device (e.g. cuda:0): writes trial 0 as sgs-gear-<camera>.mp4')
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
            video = out / f'sgs-gear-{camera}.mp4'
            rendered = render_recording(Path(results[0]['run']), video, scene=scene, renderer='nyx_fast', cameras=[camera], fps=30,
                                        speed=1., size=(960, 540), device=args.render, cache=out / 'cache', overlay=False)
            report.setdefault('videos', {})[camera] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                                                          problems=rendered['problems'][:3])
    (out / f'report-{args.first}.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(trials=report['trials'], successes=report['successes'], videos=report.get('videos'))))


if __name__ == '__main__':
    main()
