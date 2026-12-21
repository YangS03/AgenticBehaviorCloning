"""YAM robot entry and the scripted-expert machinery shared by the YAM versions of the SGS gear, rod and nut tasks.

The robot is one line (ROBOT_PACK). It names an ARS robot pack whose arm channel is the six YAM joints and whose gripper
channel is one linear_4310 servo (target = rail travel per finger, m). Swapping to another YAM pack with the same
gripper only changes that line; a pack with a different gripper also needs the GRIPPER_* constants below.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

# plain YAM (yam_v1 gains) + linear_4310 + D405, matched to the real controller; YAM_PACK swaps the pack for a comparison
ROBOT_PACK = os.environ.get('YAM_PACK', 'content/robots/arms/yam-v1-linear-4310')
# Share of the pack datasheet joint speeds (control stack L3) for the expert AND the RL policy (rl-task
# action.joint.speed_fraction, rl/make_specs.py): one value, so the expert never moves faster than the policy can follow.
SPEED_FRACTION = .2
SUBSTEPS = 6   # 1.667 ms physics step at 100 Hz control: the timestep the pack is verified at (timestep_checks.json)
ROBOT_SOURCE = 'third_party/mujoco_menagerie'

# linear_4310 gripper: one position servo on the left rail, the right rail follows (joint equality). Rail travel 0 is
# closed (pads 0.4 mm apart), 0.0475 m open (96 mm between the pad faces); targets past the closed stop squeeze with up
# to the 100 N force limit (manifest ctrlrange override). Pads are 14.4 mm wide x 16.4 mm long, friction 1.
GRIPPER = 'gripper'
OPEN = .0475
SQUEEZE = -.0052               # grasp: the rail servo (374,695 N/m) saturates 0.27 mm into the part: 50 N per pad, as the
                               # real SDK's force limit; the command range ends at -5.267 mm
PADS = ('left_pad', 'right_pad')
PAD_GEOM = (0., -.0017, -.1362)  # pad box centre in its body frame; the inner face is the body's local y = 0 plane
PAD_HALF_THICK = .0017
PAD_TIP = .0097                # pad tips beyond the TCP along the tool axis (pad centre +1.5 mm, half length 8.2 mm)
PAD_WIDTH = .0144              # across the finger
FINGER_TIP_HALF = .0078        # half width of the finger at the pad tips, with the pad edge pieces
FINGER_FLARE_DEG = 21.6        # each finger edge leans out by this much from the tips towards the hand
# Hand frame used by the experts: x = jaw axis (left pad -> right pad side), z = tool axis (out of the fingers).
# On this pack the jaw axis is the TCP frame's y, so the hand frame is the TCP frame turned +90 deg about z.
HAND = Rotation.from_euler('z', 90, degrees=True)


def rail(gap):
    """Rail target (m per finger) for a gap of `gap` between the pad faces."""
    return gap / 2

SETTLE_STEPS, SETTLE_M, TRANSIT_M = 60, .001, .004
TRIM_M = .0003                 # TCP offset left after trimming
HOLD_PAST = .002               # hold(): rail target this far inside the part surface, per finger
SERVO_LAG_S = .1               # YAM servos (kv/kp 5/80 = 0.06 s on the big joints): targets lead the path by this much


def hold(width):
    """Rail target that holds a part `width` wide at the gripper's force limit: HOLD_PAST inside the part on each side.
    The rail servo is stiff (374,695 N/m), so any target more than 0.27 mm inside the part gives the full 50 N per pad,
    as the real SDK's force limit does; a softer hold cannot be commanded by position. If the part is lost the jaws
    stop 2 * HOLD_PAST narrower than the part instead of slamming shut."""
    return rail(width) - HOLD_PAST


RELEASE_HOLD_S = .5            # all terms together, so a released part that settles out of tolerance does not count
OPEN_MIN = .035                # left pad travel in link_6 (= rail q): pads 70 mm apart, 14 mm a side beyond the widest
                               # grasp (42 mm gear ring), 74 % of full open (0.0475)
TCP_FROM_LINK6 = .1347         # the pack's TCP (grasp_site) on the link_6 z axis, 134.7 mm out of the flange
TOOL_DOWN_COS = math.cos(math.radians(45.))   # link_6 z (tool axis) within 45 deg of straight down: the wrist camera
                               # and every link then sit above the pad tips, so the height terms bound all robot geometry
SAFE_ABOVE_PLATE = (.10, .25)  # TCP height above the plate (m): 10 cm keeps the pad tips >= 4 cm above the tallest
                               # seated part (rod top 28 mm over the plate) at any allowed tilt, i.e. no robot-part
                               # contact; 25 cm caps the zone so its progress term stays a few tolerance units
FINISH_ABOVE_PLATE = .15       # the experts' end height inside that zone
FINISH_BACK_M = .03            # experts back out along the tool axis this far before rising


def release_goal(part_goal, plate_top, frame='board/board', robot='robot'):
    """hold_for RELEASE_HOLD_S of: the part leaves of `part_goal` (hold_for of all), the jaws open (OPEN_MIN), the tool
    pointing down within 45 deg and the TCP SAFE_ABOVE_PLATE over the plate. The TCP height is measured on the link_6
    origin raised by TCP_FROM_LINK6: exact with the tool straight down, and it keeps the TCP at least that high at any
    allowed tilt. Part leaves come first (sgs-rl's drop rule reads the part's x, y, z leaves)."""
    (part,) = part_goal['of']
    link = lambda name, **k: dict(kind='object_link_axis', subject=f'{robot}/{name}', **k)
    low, high = (plate_top + h + TCP_FROM_LINK6 for h in SAFE_ABOVE_PLATE)
    return dict(kind='hold_for', seconds=RELEASE_HOLD_S, of=[dict(kind='all', of=[
        *part['of'],
        link('left_pad', frame=f'{robot}/link_6', index=0, lower=OPEN_MIN, upper=.05),
        link('link_6', frame=frame, index=2, axis=2, lower=-1., upper=-TOOL_DOWN_COS),
        link('link_6', frame=frame, index=2, lower=low, upper=high)])])


def minimum_jerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def robot_entry(position, yaw, initial_joints=None, out=None):
    """scene.json robot entry for ROBOT_PACK at `position` (x, y, z) turned by `yaw` about z, mink IK. With the scene
    root `out` the entry names the pack through two links in it (robot_pack, robot_source), so scene.json reads the
    same on every host: a reset set built on one host loads on another once the links point at that host's checkout."""
    manifest = REPO / ROBOT_PACK / 'manifest.json'
    pack, source = str(manifest), str(REPO / ROBOT_SOURCE)
    if out is not None:
        for name, target in (('robot_pack', REPO / ROBOT_PACK), ('robot_source', REPO / ROBOT_SOURCE)):
            fresh = Path(out) / (name + '.new')
            fresh.symlink_to(target, target_is_directory=True)
            os.replace(fresh, Path(out) / name)
        pack, source = 'robot_pack/manifest.json', 'robot_source'
    robot = dict(name='robot', pack=pack,
                 source_root=source, position=list(position),
                 quaternion=[0., 0., math.sin(yaw / 2), math.cos(yaw / 2)], ik=dict(backend='mink'),
                 speed_fraction=SPEED_FRACTION)
    if initial_joints is not None:
        robot['initial_joints'] = dict(initial_joints)
    return robot


def look_at(eye, target):
    """xyzw quaternion of an optical camera (x right, y down, z forward) at eye looking at target, world Z up."""
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack((right, np.cross(forward, right), forward))).as_quat().tolist()


# The pack's wrist D405 (wrist_cam on link_6): pose and intrinsics come from the pack.
WRIST_CAMERA = dict(id='wrist', mount=dict(kind='sensor', instance='robot', sensor='wrist_cam', stream='color'))


def camera(spec):
    w, h, f = spec['width'], spec['height'], spec['fx']
    return dict(id=spec['id'], model='pinhole', width=w, height=h, intrinsics=dict(fx=f, fy=f, cx=(w - 1) / 2, cy=(h - 1) / 2),
                mount=dict(kind='world', position=spec['eye'], quaternion=look_at(spec['eye'], spec['target'])))


def object_packs(out, source, report, example):
    """v2 object pack folders under out/packs for every model `report` names. Returns {name: (pack path, sha256)}."""
    packs = {}
    for name in report:
        folder = out / 'packs' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'semantics.json').write_text('{}\n', encoding='utf-8')
        document = dict(schema_version=2, id=name.replace('_', '-'), source=example, entry=f'{name}/{name}.xml',
                        semantics='semantics.json', semantics_sha256=hashlib.sha256(b'{}\n').hexdigest())
        (folder / 'manifest.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        packs[name] = (f'packs/{name}/manifest.json', hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest())
    return packs


def git_commit(source, message):
    import subprocess
    git = ['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source)]
    for args in (['init', '-q'], ['config', 'core.autocrlf', 'false'], ['add', '-A'],
                 ['-c', 'user.name=ars-example', '-c', 'user.email=example@invalid', 'commit', '-q', '-m', message]):
        subprocess.run([*git, *args], check=True)


class Expert:
    """Streams TCP targets through the public command path and evaluates the task Goal every control step.

    Every recorded sample also carries the control stack's command for the step that starts from it (world 0):
    `joint_target` (the projected waypoint, channels `joint_target_channels`: the arm joints and the gripper, as
    world.physics.control.setpoints names them) and `control_state` (the interpolation state start/goal/step/steps/q/v
    after that command, before the step). The last sample holds the command in effect when the trial ended. BC labels
    are this stream at the policy period (world.physics.control.actions.from_joint_target)."""

    def __init__(self, execution, service, task, *, hz, keep=None, debug=False):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.world.robots.tcp import TcpSolver
        self.e, self.service, self.hz, self.debug = execution, service, hz, debug
        self.tcp = TcpSolver(execution, 'robot').description
        self.evaluator = OnlineEvaluator(task.goal)
        self.samples, self.keep, self.verdict, self.trace, self.count = [], keep, None, [], 0
        self.names = execution.snapshot()['body_names']
        self.pads = [self.body(n) for n in PADS]
        pose = self.tcp_pose()
        self.goal_p, self.goal_r = pose[:3], Rotation.from_quat(pose[3:])
        self.bias = np.zeros(3)        # added to every TCP target: takes out the arm's steady offset (trim)
        from ars.world.physics.control.stack import ControlStack
        self.setpoints = ControlStack.of(execution).joints('robot')
        self.arm = np.array([n != GRIPPER for n in self.setpoints.names])
        self.wanted, self.governed = None, self.setpoints.target_numpy(0).astype(float)

    def body(self, suffix):
        return next(i for i, n in enumerate(self.names) if n.endswith('/' + suffix))

    def body_pose(self, index):
        q = np.array(self.e.snapshot()['body_q'][index])
        return q[:3], Rotation.from_quat(q[3:])

    def tcp_pose(self):
        """TCP position + hand-frame xyzw quaternion."""
        from ars.world.robots.tcp import pose
        p = np.array(pose(self.e, self.tcp))
        return np.concatenate([p[:3], (Rotation.from_quat(p[3:]) * HAND).as_quat()])

    def execute(self, name, **payload):
        self.count += 1
        result = self.service.execute(dict(schema='ars.command.v1', request_id=f'c{self.count}', generation=self.e.generation,
                                           name=name, payload=payload))
        if result['status'] != 'APPLIED':
            raise RuntimeError(f'{name}: {result["status"]} {result.get("error")}')
        return result.get('data') or {}

    def stamp(self):
        """Write the stack's current command into the newest sample if it is the present state (see the class doc)."""
        sample = self.samples[-1] if self.samples else None
        if sample is None or sample['step'] != self.e.step_count:
            return
        sample['joint_target_channels'] = list(self.setpoints.names)
        sample['joint_target'] = [float(v) for v in self.setpoints.target_numpy(0)]
        sample['control_state'] = {k: v.reshape(self.setpoints.worlds, -1)[0].tolist() for k, v in self.setpoints.state().items()}

    def govern(self):
        """Hold the arm's commanded waypoint to the shared speed limit: before every control step it moves at most
        speed x dt toward the last IK solution (`wanted`), the bound the policy's delta action has (|a| <= 1), and it
        keeps moving there through waits. tcp_target alone would jump the waypoint and leave the ramp to catch up."""
        goal = self.setpoints.target_numpy(0).astype(float)
        if self.wanted is not None:
            reach = self.setpoints.speed_limits / self.hz
            arm = np.clip(self.wanted, self.governed - reach, self.governed + reach)
            if np.abs(arm - goal)[self.arm].max() > 1e-6:
                self.execute('actuators', instance='robot',
                             values={n: float(arm[k]) for k, n in enumerate(self.setpoints.names) if self.arm[k]})
                goal = self.setpoints.target_numpy(0).astype(float)
        self.governed = goal

    def step(self, count=1):
        for _ in range(count):
            self.govern()
            self.stamp()
            self.service.advance_steps(1)
            sample = self.service.publish_state()
            if self.keep is None or self.e.step_count % self.keep == 0:
                self.samples.append(sample)
            verdict = self.evaluator(sample)
            if verdict['done'] and self.verdict is None:
                self.verdict = dict(verdict, goal_results=self.evaluator.goal_results)

    def pad_points(self):
        q = self.e.snapshot()['body_q']
        return [np.array(q[i][:3]) + Rotation.from_quat(q[i][3:]).apply(PAD_GEOM) for i in self.pads]

    def pad_gap(self):
        """Distance between the two pad faces (m)."""
        a, b = self.pad_points()
        return float(np.linalg.norm(a - b)) - 2 * PAD_HALF_THICK

    def grip(self, value, seconds, wider=None):
        """Command the rails and wait `seconds`, then (at most 1 s more) until they have stopped or, with `wider`,
        until the pad faces are that far apart. The rail inputs move to `value` at the rated speed, so the jaws count as
        stopped only once the input is there (1e-5 m)."""
        self.execute('actuators', instance='robot', values={GRIPPER: value})
        self.step(round(seconds * self.hz))
        for _ in range(20):
            gap = self.pad_gap()
            if wider is not None and gap > wider:
                break
            self.step(5)
            if abs(self.gripper_input() - value) < 1e-5 and abs(self.pad_gap() - gap) < 1e-4:
                break

    def gripper_input(self):
        return next(r for r in self.e.snapshot()['model_robots'] if r['instance'] == 'robot')['inputs'][GRIPPER]

    def target(self, position, rotation):
        self.execute('tcp_target', instance='robot', position=(np.asarray(position, float) + self.bias).tolist(),
                     quaternion=(rotation * HAND.inv()).as_quat().tolist(), ik=dict(max_residual_m=.003))
        self.wanted = self.setpoints.target_numpy(0).astype(float)     # the IK solution; govern() paces the waypoint

    def trim(self, rounds=8):
        """Integrate the TCP's steady offset from its goal into `bias`: the joint servos are proportional, and the soft
        wrist (kp 10) leaves the TCP 3-9 mm off. Only with the TCP free: gripper open, or the part held in the air."""
        for _ in range(rounds):
            error = self.goal_p - self.tcp_pose()[:3]
            if np.linalg.norm(error) < TRIM_M:
                break
            self.bias = np.clip(self.bias + .7 * error, -.008, .008)
            self.target(self.goal_p, self.goal_r)
            self.step(12)

    def move(self, position, rotation=None, *, seconds, carried=None, within=SETTLE_M):
        """Minimum-jerk TCP move, one IK target every 2 control steps (sent SERVO_LAG_S early): a straight line to
        `position` with the tool turning to `rotation`. With `carried` (a point in the tool frame) that point travels
        the straight line, so the tool turns about what it holds. The next phase starts once the TCP is `within` reach."""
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
        for _ in range(SETTLE_STEPS):
            if np.linalg.norm(self.tcp_pose()[:3] - self.goal_p) < within:
                break
            self.step(1)

    def finish(self, plate):
        """Release and clear (the release Goal): jaws fully open, the TCP backs out along the tool axis, rises with the
        tool turned straight down to FINISH_ABOVE_PLATE over the plate (height `plate`, world) and holds there until the
        Goal is decided (at most 2 s)."""
        self.grip(OPEN, .3)
        getattr(self, 'mark', self.record)('open_all')
        self.move(self.goal_p - self.goal_r.apply([0., 0., FINISH_BACK_M]), seconds=.4, within=TRANSIT_M)
        getattr(self, 'mark', self.record)('back_out')
        tool = self.goal_r.apply([0., 0., 1.])
        turn = np.cross(tool, [0., 0., -1.])
        angle = math.atan2(np.linalg.norm(turn), float(tool @ [0., 0., -1.]))
        down = self.goal_r if np.linalg.norm(turn) < 1e-9 else Rotation.from_rotvec(turn / np.linalg.norm(turn) * angle) * self.goal_r
        self.move([self.goal_p[0], self.goal_p[1], plate + FINISH_ABOVE_PLATE], down, seconds=1., within=TRANSIT_M)
        getattr(self, 'mark', self.record)('rise')
        for _ in range(round(2. * self.hz) // 10):
            if self.verdict is not None:
                break
            self.step(10)
        getattr(self, 'mark', self.record)('hold')

    def board(self, local):
        """World point of a point given in the board frame (the board body's pose read now; nominal = world)."""
        p, r = self.body_pose(self.body('board'))
        return p + r.apply(np.asarray(local, float))

    def board_yaw(self):
        return float(self.body_pose(self.body('board'))[1].as_euler('zyx')[0])

    def follow(self, path, *, seconds):
        """Stream the TCP along `path(u)`, u from 0 to 1 at constant speed, hand orientation unchanged."""
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            self.target(path(min(1., k / steps + SERVO_LAG_S / seconds)), self.goal_r)
            self.step(2)
        self.goal_p = np.asarray(path(1.), float)
        self.step(round(SERVO_LAG_S * self.hz))

    def follow_pose(self, path, *, seconds):
        """Stream the TCP along `path(u)` -> (position, hand rotation), u from 0 to 1 at constant speed."""
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            self.target(*path(min(1., k / steps + SERVO_LAG_S / seconds)))
            self.step(2)
        self.goal_p, self.goal_r = path(1.)
        self.goal_p = np.asarray(self.goal_p, float)
        self.step(round(SERVO_LAG_S * self.hz))

    def in_tool(self, point):
        pose = self.tcp_pose()
        return Rotation.from_quat(pose[3:]).inv().apply(np.asarray(point) - pose[:3])

    def record(self, phase, **extra):
        row = dict(phase=phase, step=self.e.step_count, tcp=[round(float(v), 5) for v in self.tcp_pose()[:3]],
                   gap=round(self.pad_gap(), 4), **extra)
        self.trace.append(row)
        if self.debug:
            print(json.dumps(row), flush=True)


def add_board_args(parser):
    parser.add_argument('--board', nargs=3, type=float, metavar=('DX_M', 'DY_M', 'YAW_DEG'), help='the same board pose for every trial')
    parser.add_argument('--board-random', action='store_true', help='board pose uniform within +-5 cm / +-15 deg, per trial')


def board_start(args, rng, perturb):
    if args.board:
        return dict(board_xy_m=list(args.board[:2]), board_yaw_deg=args.board[2])
    return perturb.board_pose(rng) if args.board_random else {}


def run_trial(out, scene, task_path, index, *, name, device, head, make_expert, prepare=None, keep=None):
    """One expert episode: compile, optional start change `prepare(execution)`, run, write samples and (on success) an
    ars.trajectory.v1. Returns the result row."""
    from ars.app.learning.init_state import trajectories
    from ars.app.runtime.session.commands import CommandService
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.base.tasks.definition import load_task
    from ars.world.scene.compiler import compile_scene
    task = load_task(task_path)
    config, _ = load_project(scene)
    context = RunContext.create(task_id=f'{name}-trial-{index}', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    start = prepare(execution) if prepare else None
    service = CommandService(execution, context)
    error = None
    try:
        expert = make_expert(execution, service, task, config.control_hz, keep)
        expert.samples.append(service.publish_state())
        try:
            expert.run()
        except RuntimeError as exc:      # an IK target the arm cannot reach: the trial fails, the record is kept
            error = str(exc)
            expert.record('error', error=error[:200])
        expert.stamp()
    finally:
        service.close()
        execution.close()
    verdict = expert.verdict or dict(done=False, success=False, reason=error or 'not seated',
                                     coord=dict(step=expert.samples[-1]['step']), goal_results=expert.evaluator.goal_results)
    result = dict(trial=index, start=start, success=bool(verdict['success']), reason=verdict['reason'],
                  success_step=verdict['coord']['step'] if verdict['success'] else None, steps=expert.samples[-1]['step'],
                  run=str(context.path), trace=expert.trace)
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
