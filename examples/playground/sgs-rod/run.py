"""Scripted expert for the rod-in-hole task, following the SGS clip `ur5e-real-rod-5` step by step.

    PYTHONPATH=src python examples/playground/sgs-rod/run.py --out <dir outside the checkout> [--device cpu]
        [--trials 6] [--seed 0] [--render cuda:0]

The rod starts lying on the plate. The robot stands it up with one finger, as the robot in the clip does, then picks it
up and inserts it:

    tip up     open gripper, jaws along the rod; the inner edge of one pad presses on the top of the rod next to its end
               and travels a quarter circle about the end's lower rim: pad friction turns the rod onto its end face
    grasp      rise, centre the jaws on the standing rod, come down, close on its upper half
    carry      lift, move over the hole
    insert     lower the rod into the hole until it stands on the base sheet, open, retreat

Contact only: nothing welds, pins or attaches the rod to the gripper. Public paths only: CommandService commands
(`tcp_target` IK on the mink backend, `actuators`, `step`), the task Goal through `OnlineEvaluator`,
`ars.app.learning.init_state.trajectories.write` for the expert trajectories (ars.trajectory.v1, one per successful trial, usable by
the `trajectory` / `trajectory_grasp` reset families) and `render_recording` for video. Trial 0 starts from the
scene's own state; later trials move the rod start by up to +-15 mm and turn it by up to +-30 deg.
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
import board  # noqa: E402
import build as scene_build  # noqa: E402

GRIPPER = 'gripper__fingers_actuator'
OPEN = 0.
GRASP = 255.                   # closing command on the rod
RELEASE = 150.                 # pad gap about 35 mm: lets go of the 16 mm rod without sweeping the fingers wide
# 2F-85 linkage, measured on the composed model: (gap between the pad faces m, pad tips beyond the TCP along the tool
# axis m). The pads are 37.5 mm long, 22 mm wide and 8 mm thick and stay parallel to the tool axis within 2 deg.
PAD_TIP = ((.0004, .0320), (.0178, .0320), (.0288, .0314), (.0360, .0307), (.0536, .0280), (.0852, .0188))
PAD_BODY_GAP = .0132           # distance between the two pad bodies minus the gap between the pad faces
EDGE_FROM_END = .003           # tip up: the pad edge sits this far from the rod end, along the rod
PRESS = .004                   # tip up: the pad edge is commanded this far into the rod surface at the start,
PRESS_END = -.001              # and this far once the rod has turned PRESS_RAMP_DEG (a hard push there kicks its foot away)
PRESS_RAMP_DEG = 60.
TIP_END_DEG = 88.              # the commanded quarter circle stops here; the pad then stands next to the rod
STUD_CLEAR = .018             # pad centres stay this far from the side of every bolt on the plate
TIP_TRIES = 3                  # a missed tip up is repeated from the rod's new pose
GRASP_HEIGHT = .025            # pad tips above the lower end of the standing rod
CARRY_CLEAR = .012             # lower rod end above the plate while it is carried
ENTER_DEPTH = .006             # first lowering: the rod end this far below the plate top
# (name, seconds). The clip's robot part runs 0.3 s -> 4.9 s.
PHASES = (('reach', .7), ('touch', .5), ('tip', .3), ('rise', .3), ('centre', .3), ('descend', .3), ('close', .3), ('lift', .3),
          ('carry', .7), ('enter', .4), ('insert', .6), ('open', .2), ('retreat', .4))
XY_JITTER_M = .015
YAW_JITTER = math.radians(30.)
SETTLE_STEPS, SETTLE_M, TRANSIT_M = 40, .001, .004
SERVO_LAG_S = .2               # kv / kp of the arm's joint servos: targets lead the wanted path by this much


def minimum_jerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def pad_tip(gap):
    gaps, tip = zip(*PAD_TIP)
    return float(np.interp(gap, gaps, tip))


class Expert:
    def __init__(self, execution, service, task, *, hz, keep=None, debug=False, until=None):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.world.robots.tcp import TcpSolver
        self.e, self.service, self.hz, self.debug, self.until = execution, service, hz, debug, until
        self.tcp = TcpSolver(execution, 'robot').description
        self.evaluator = OnlineEvaluator(task.goal)
        self.samples, self.keep, self.verdict, self.trace, self.count = [], keep, None, [], 0
        names = execution.snapshot()['body_names']
        self.rod = next(i for i, n in enumerate(names) if n.endswith('/rod'))
        self.pads = [next(i for i, n in enumerate(names) if n.endswith(f'gripper__{side}_pad')) for side in ('left', 'right')]
        pose = self.tcp_pose()
        # Start orientation: tool z down, tool x (the jaw axis) along world -y, the clip camera axis.
        self.goal_p, self.goal_r = pose[:3], Rotation.from_quat(pose[3:])
        self.down = self.goal_r

    def tcp_pose(self):
        from ars.world.robots.tcp import pose
        return np.array(pose(self.e, self.tcp))

    def rod_pose(self):
        """(centre, unit axis)."""
        q = np.array(self.e.snapshot()['body_q'][self.rod])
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
            if self.debug and self.e.step_count % 5 == 0:
                centre, axis = self.rod_pose()
                print('  ', self.e.step_count, 'rod', np.round(centre, 4).tolist(), 'axis', np.round(axis, 3).tolist(),
                      'tcp', np.round(self.tcp_pose()[:3], 4).tolist(), 'gap', round(self.pad_gap(), 4), flush=True)

    def pad_gap(self):
        q = self.e.snapshot()['body_q']
        return float(np.linalg.norm(np.subtract(q[self.pads[0]][:3], q[self.pads[1]][:3]))) - PAD_BODY_GAP

    def grip(self, value, seconds, wider=None):
        """Command the fingers and wait `seconds`, then (at most 1 s more) until they have stopped or, with `wider`,
        until the pad faces are that far apart. The input moves to `value` at the gripper's rated speed and the fingers
        stand still until it passes their contact point, so they count as stopped only once the input is there."""
        self.execute('actuators', instance='robot', values={GRIPPER: value})
        self.step(round(seconds * self.hz))
        for _ in range(20):
            gap = self.pad_gap()
            if wider is not None and gap > wider:
                break
            self.step(5)
            if abs(self.gripper_input() - value) < 1. and abs(self.pad_gap() - gap) < 1e-4:
                break

    def gripper_input(self):
        return next(r for r in self.e.snapshot()['model_robots'] if r['instance'] == 'robot')['inputs'][GRIPPER]

    def target(self, position, rotation):
        self.execute('tcp_target', instance='robot', position=np.asarray(position, float).tolist(), quaternion=rotation.as_quat().tolist(),
                     ik=dict(max_residual_m=.003))

    def move(self, position, rotation=None, *, seconds, carried=None, within=SETTLE_M):
        """Minimum-jerk TCP move, one IK target every 2 control steps (sent SERVO_LAG_S early, so the arm is on the path
        on time): a straight line to `position` with the tool turning to `rotation`. With `carried` (a point in the tool
        frame) it is that point that travels the straight line to `position`. The next phase starts once the TCP is
        `within` reach of the end."""
        r0, r1 = self.goal_r, self.goal_r if rotation is None else rotation
        turn = Slerp([0., 1.], Rotation.concatenate([r0, r1]))
        offset = np.zeros(3) if carried is None else np.asarray(carried, float)
        start, end = self.goal_p + r0.apply(offset), np.asarray(position, float)
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            u = minimum_jerk(min(1., k / steps + SERVO_LAG_S / seconds))
            r = turn(u)
            self.target(start + (end - start) * u - r.apply(offset), r)
            self.step(2)
        self.goal_p, self.goal_r = end - r1.apply(offset), r1
        for _ in range(SETTLE_STEPS):   # the joint servos lag the stream; wait for the TCP before the next phase
            if np.linalg.norm(self.tcp_pose()[:3] - self.goal_p) < within:
                break
            self.step(1)

    def follow(self, path, *, seconds):
        """Stream the TCP along `path(u)`, u from 0 to 1 at constant speed, tool orientation unchanged."""
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            self.target(path(min(1., k / steps + SERVO_LAG_S / seconds)), self.goal_r)
            self.step(2)
        self.goal_p = np.asarray(path(1.), float)
        self.step(round(SERVO_LAG_S * self.hz))

    def in_tool(self, point):
        pose = self.tcp_pose()
        return Rotation.from_quat(pose[3:]).inv().apply(np.asarray(point) - pose[:3])

    def mark(self, phase):
        centre, axis = self.rod_pose()
        self.trace.append(dict(phase=phase, step=self.e.step_count, rod=[round(float(v), 5) for v in centre],
                               tcp=[round(float(v), 5) for v in self.tcp_pose()[:3]], axis=[round(float(v), 3) for v in axis],
                               rod_tilt_deg=round(math.degrees(math.acos(min(1., abs(float(axis[2]))))), 2), gap=round(self.pad_gap(), 4)))
        if self.debug:
            print(json.dumps(self.trace[-1]), flush=True)
        if phase == self.until:
            raise RuntimeError(f'stopped after {phase}')

    def lying(self):
        """(centre, u): the lying rod's centre and its horizontal direction towards its +x end."""
        centre, axis = self.rod_pose()
        u = np.array([axis[0], axis[1], 0.]) / math.hypot(axis[0], axis[1])
        return centre, (u if u[0] >= 0 else -u)

    def finger_tip_up(self, t):
        """Stand the lying rod on its end with one finger, as in the clip. Jaws along the rod; the inner lower edge of
        the pad on the +x side presses on the rod's top line next to that end and travels a quarter circle about the
        end's lower rim. Only pad friction turns the rod, so the press is eased off as the rod comes up. Returns the
        tool orientation."""
        plate, up, radius = board.PLATE_TOP, np.array([0., 0., 1.]), board.ROD_R
        centre, u = self.lying()
        gap = self.pad_gap()
        # Press the +x end as in the clip, unless a finger would then come down on a bolt of the board.
        feet = lambda u: [centre[:2] + u[:2] * (board.ROD_L / 2 - EDGE_FROM_END + offset) for offset in (.004, -gap - .004)]
        clear = lambda u: all(np.linalg.norm(foot - xy) > r + STUD_CLEAR for foot in feet(u) for xy, r, _ in board.STUDS.values())
        u = u if clear(u) or not clear(-u) else -u
        along = Rotation.from_euler('z', math.atan2(u[1], u[0]) + math.pi / 2) * self.down      # tool x = u
        edge = np.array([gap / 2, 0., pad_tip(gap)])            # the contact edge in the tool frame
        pivot = np.array([centre[0], centre[1], plate]) + u * board.ROD_L / 2      # lower rim of the pressed end
        top = pivot + up * 2 * radius - u * EDGE_FROM_END       # on the rod's top line
        self.move(top + up * .06 - along.apply(edge), along, seconds=t['reach'], within=TRANSIT_M); self.mark('reach')
        self.move(top - up * PRESS - along.apply(edge), seconds=t['touch']); self.mark('touch')

        def arc(s):
            a = math.radians(TIP_END_DEG) * s
            surface = pivot + 2 * radius * (math.sin(a) * u + math.cos(a) * up) + EDGE_FROM_END * (-math.cos(a) * u + math.sin(a) * up)
            press = PRESS + (PRESS_END - PRESS) * min(1., math.degrees(a) / PRESS_RAMP_DEG)
            return surface - press * (math.sin(a) * u + math.cos(a) * up) - along.apply(edge)
        self.follow(arc, seconds=t['tip']); self.mark('tip')
        self.move(self.goal_p + up * .03, seconds=t['rise'], within=TRANSIT_M); self.mark('rise')
        return along

    def run(self):
        """One episode from the current state. Returns the phase trace; self.verdict holds the Goal verdict."""
        t = dict(PHASES)
        plate, up = board.PLATE_TOP, np.array([0., 0., 1.])
        radius, length = board.ROD_R, board.ROD_L
        self.grip(OPEN, .1)
        self.mark('start')

        for attempt in range(TIP_TRIES):     # a missed tip up leaves the rod lying: measure it again and repeat
            grasp_r = self.finger_tip_up(t)
            if abs(self.rod_pose()[1][2]) > .9:
                break

        # Grasp the standing rod from above.
        centre, axis = self.rod_pose()
        foot = centre - up * length / 2
        hold = np.array([centre[0], centre[1], foot[2] + GRASP_HEIGHT + pad_tip(2 * radius)])
        self.move([hold[0], hold[1], self.goal_p[2]], grasp_r, seconds=t['centre'], within=TRANSIT_M); self.mark('centre')
        self.move(hold, seconds=t['descend']); self.mark('descend')
        self.grip(GRASP, t['close']); self.mark('close')

        # Carry: the rod's lower end travels to a point above the hole.
        def lower_end():
            centre, axis = self.rod_pose()
            return centre - axis * math.copysign(length / 2, axis[2])
        hole = np.array([*board.HOLE_XY, plate])
        held = self.in_tool(lower_end())
        start = self.goal_p + self.goal_r.apply(held)
        self.move([start[0], start[1], plate + CARRY_CLEAR + .01], seconds=t['lift'], carried=held, within=TRANSIT_M); self.mark('lift')
        self.move(hole + up * CARRY_CLEAR, seconds=t['carry'], carried=held); self.mark('carry')
        held = self.in_tool(lower_end())
        self.move(hole - up * ENTER_DEPTH, seconds=t['enter'], carried=held); self.mark('enter')
        held = self.in_tool(lower_end())
        self.move([hole[0], hole[1], board.BASE_TOP + .0003], seconds=t['insert'], carried=held); self.mark('insert')
        self.grip(RELEASE, t['open'], wider=2 * radius + .01); self.mark('open')
        self.move(self.goal_p + up * .08, seconds=t['retreat'], within=TRANSIT_M); self.mark('retreat')
        self.step(30); self.mark('end')
        return self.trace


def place_rod(execution, xy, yaw):
    """Rewrite the start state with the rod lying at `xy` with heading `yaw` (its free joint is the last 7 coordinates,
    position then xyzw quaternion)."""
    state = execution.snapshot()
    q = [float(v) for v in state['joint_q']]
    position, quaternion = scene_build.lying(xy, yaw)
    q[-7:] = [*position, *quaternion]
    execution.reset()
    execution.robots.apply_carry([(0, q)])


def trial(out, scene, task_path, index, *, device, rng, head, keep=None, debug=False, until=None):
    from ars.base.records.artifacts import RunContext
    from ars.app.learning.init_state import trajectories
    from ars.base.project.loading import load_project
    from ars.app.runtime.session.commands import CommandService
    from ars.world.scene.compiler import compile_scene
    from ars.base.tasks.definition import load_task
    task = load_task(task_path)
    config, _ = load_project(scene)
    context = RunContext.create(task_id=f'sgs-rod-trial-{index}', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    start = dict(xy=list(board.ROD_START), yaw=board.ROD_START_YAW)
    if index:
        start = dict(xy=(np.array(board.ROD_START) + rng.uniform(-XY_JITTER_M, XY_JITTER_M, 2)).tolist(),
                     yaw=board.ROD_START_YAW + float(rng.uniform(-YAW_JITTER, YAW_JITTER)))
        place_rod(execution, start['xy'], start['yaw'])
    service = CommandService(execution, context)
    error = None
    try:
        expert = Expert(execution, service, task, hz=config.control_hz, keep=keep, debug=debug, until=until)
        expert.samples.append(service.publish_state())
        try:
            expert.run()
        except RuntimeError as exc:      # an IK target the arm cannot reach: the trial fails, the record is kept
            error = str(exc)
            if not error.startswith('stopped after'):
                expert.mark('error')
        trace = expert.trace
    finally:
        service.close()
        execution.close()
    verdict = expert.verdict or dict(done=False, success=False, reason=error or 'not seated', coord=dict(step=expert.samples[-1]['step']),
                                     goal_results=expert.evaluator.goal_results)
    result = dict(trial=index, start=start, success=bool(verdict['success']), reason=verdict['reason'],
                  success_step=verdict['coord']['step'] if verdict['success'] else None, steps=expert.samples[-1]['step'],
                  final_rod=trace[-1]['rod'], final_tilt_deg=trace[-1]['rod_tilt_deg'], run=str(context.path), trace=trace)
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
    parser.add_argument('--render', default=None, help='render device (e.g. cuda:0): writes trial 0 as sgs-rod-<camera>.mp4')
    parser.add_argument('--trace', action='store_true', help='print the phase trace of every trial')
    parser.add_argument('--debug', action='store_true', help='print the rod and TCP every 5 control steps')
    parser.add_argument('--until', default=None, help='stop each trial after this phase')
    args = parser.parse_args()
    out = args.out.resolve()
    scene, task = out / 'scene.json', out / 'task.json'
    if not scene.is_file():
        scene, task = scene_build.build(out)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    results = []
    for index in range(args.first, args.first + args.trials):
        results.append(trial(out, scene, task, index, device=args.device, rng=np.random.default_rng([args.seed, index]), head=head,
                             debug=args.debug, until=args.until))
        if args.trace:
            for row in results[-1]['trace']:
                print(json.dumps(row), flush=True)
        print(json.dumps({k: v for k, v in results[-1].items() if k != 'trace'}), flush=True)
    report = dict(trials=len(results), successes=sum(r['success'] for r in results), results=results)
    if args.render and results and results[0]['trial'] == 0:
        from ars.app.runtime.media.recording import render_recording
        for camera in ('clip', 'view'):
            video = out / f'sgs-rod-{camera}.mp4'
            rendered = render_recording(Path(results[0]['run']), video, scene=scene, renderer='nyx_fast', cameras=[camera], fps=30,
                                        speed=1., size=(960, 540), device=args.render, cache=out / 'cache', overlay=False)
            report.setdefault('videos', {})[camera] = dict(path=str(video), status=rendered['status'], frames=rendered.get('frames'),
                                                          problems=rendered['problems'][:3])
    (out / f'report-{args.first}.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(trials=report['trials'], successes=report['successes'], videos=report.get('videos'))))


if __name__ == '__main__':
    main()
