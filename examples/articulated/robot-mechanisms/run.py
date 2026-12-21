"""Scripted UR5e + 2F-85 expert for the three mechanism tasks (drawer, tape, keypad).

    PYTHONPATH=src python examples/articulated/robot-mechanisms/run.py --out <dir outside the checkout>
        [--tasks drawer tape keypad] [--device cpu] [--render cuda:0] [--menagerie <mujoco_menagerie checkout>]

    drawer   jaws closed vertically around the top drawer's pull bar, pull 0.30 m along -y: the slide's rail stage runs
             out to its stop first, then the drawer stage (the sequencing comes from the `lock` mechanisms).
    tape     closed fingers press the lock button (the blade brake engages), the jaws pinch the hook's side plates and
             pull it out 250 mm against the brake, let go (the brake holds the blade), wait, press the button again: the
             brake lets go and the spring winds the blade back in.
    keypad   closed fingers tap 1, 2, 3, 4 and # on the remote; each tap is one key event in the behaviour script.

Contact only: nothing welds the gripper to a part. Public paths only: CommandService commands (`tcp_target` IK on the
mink backend, `actuators`), the task Goal through `OnlineEvaluator` and `render_recording` for video. Each task runs
from a freshly compiled scene and writes runs/<id>/episode-video-samples.npz; the report is report-<tasks>.json.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import build as scene_build  # noqa: E402
import mechanisms as mech  # noqa: E402

GRIPPER = 'gripper__fingers_actuator'
OPEN, CLOSED = 0., 255.
TAP = 215.                     # pad gap 12 mm: two parallel pad tips press a key or button. Fully closed, the pads
                               # touch, and the IK's self-collision check then rejects every pose
# 2F-85 linkage, measured on the composed model (examples/playground/sgs-gear/run.py): (gap between the pad faces m,
# pad tips beyond the TCP along the tool axis m). The pads are 37.5 mm long and 22 mm wide.
PAD_TIP = ((.0004, .0320), (.0178, .0320), (.0288, .0314), (.0360, .0307), (.0536, .0280), (.0852, .0188))
SETTLE_STEPS, SETTLE_M, TRANSIT_M = 40, .001, .004
SERVO_LAG_S = .2               # kv / kp of the arm's joint servos: targets lead the wanted path by this much
# Tool frames (columns: tool x = jaw axis, tool y, tool z = approach).
DOWN = Rotation.from_matrix(np.column_stack(((1., 0., 0.), (0., -1., 0.), (0., 0., -1.))))     # jaws along world x
DOWN_Y = Rotation.from_euler('z', 90, degrees=True) * DOWN                                    # jaws along world y
FORWARD = Rotation.from_matrix(np.column_stack(((0., 0., -1.), (-1., 0., 0.), (0., 1., 0.))))  # pointing +y, jaws vertical
TAP_DEPTH_M = .0032            # pad tips this far below a key top at the bottom of a tap (a press registers at 2.2 mm,
                               # the key bottoms out at 3 mm)
BUTTON_DEPTH_M = .005          # the lock button registers at 3 mm and bottoms out at 4 mm; it stands 5.5 mm proud
TAP_GAP_M = .012
HOVER_M = .015


def minimum_jerk(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def pad_tip(gap):
    gaps, tip = zip(*PAD_TIP)
    return float(np.interp(gap, gaps, tip))


class Expert:
    def __init__(self, execution, service, task, *, hz):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.app.runtime.control.articulation import describe_articulations
        from ars.base.contracts.scene.rules import resolve
        from ars.world.robots.tcp import TcpSolver
        self.e, self.service, self.hz = execution, service, hz
        self.tcp = TcpSolver(execution, 'robot').description
        articulations = describe_articulations(execution)
        self.joints = [j for entity in articulations['entities'] for j in entity['joints']]
        self.labels = [j['label'] for j in self.joints]
        self.resolve = resolve
        self.evaluator = OnlineEvaluator(task.goal, articulations=articulations)
        self.samples, self.verdict, self.trace, self.count = [], None, [], 0
        self.names = execution.snapshot()['body_names']
        pose = self.tcp_pose()
        self.goal_p, self.goal_r = pose[:3], Rotation.from_quat(pose[3:])

    def tcp_pose(self):
        from ars.world.robots.tcp import pose
        return np.array(pose(self.e, self.tcp))

    def q(self, joint):
        return float(self.e.snapshot()['joint_q'][self.joints[self.resolve(self.labels, joint)]['q_start']])

    def body(self, name):
        return np.array(self.e.snapshot()['body_q'][self.resolve(self.names, name)])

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
            self.samples.append(sample)
            verdict = self.evaluator(sample)
            if verdict['done'] and self.verdict is None:
                self.verdict = dict(verdict, goal_results=self.evaluator.goal_results)

    def wait(self, seconds):
        self.step(round(seconds * self.hz))

    def grip(self, value, seconds):
        self.execute('actuators', instance='robot', values={GRIPPER: value})
        self.wait(seconds)

    def move(self, position, rotation=None, *, seconds, within=SETTLE_M):
        """Minimum-jerk straight-line TCP move with the tool turning to `rotation`, one IK target every 2 control steps
        (sent SERVO_LAG_S early); the next phase starts once the TCP is `within` reach of the end."""
        r0, r1 = self.goal_r, self.goal_r if rotation is None else rotation
        turn = Slerp([0., 1.], Rotation.concatenate([r0, r1]))
        start, end = self.goal_p, np.asarray(position, float)
        steps = max(2, round(seconds * self.hz))
        for k in range(2, steps + 1, 2):
            u = minimum_jerk(min(1., k / steps + SERVO_LAG_S / seconds))
            self.execute('tcp_target', instance='robot', position=(start + (end - start) * u).tolist(),
                         quaternion=turn(u).as_quat().tolist(), ik=dict(max_residual_m=.003))
            self.step(2)
        self.goal_p, self.goal_r = end, r1
        for _ in range(SETTLE_STEPS):
            if np.linalg.norm(self.tcp_pose()[:3] - self.goal_p) < within:
                break
            self.step(1)

    def mark(self, phase, **values):
        state = self.e.snapshot()['object_states']
        self.trace.append(dict(phase=phase, step=self.e.step_count, tcp=[round(float(v), 4) for v in self.tcp_pose()[:3]],
                               **{k: round(float(v), 4) for k, v in values.items()},
                               **{k: state[k] for k in ('tape_out_mm', 'tape_locked', 'entry', 'submitted', 'key_presses')}))

    def tap(self, top, *, depth=TAP_DEPTH_M, down=.25, dwell=.1, up=.2):
        """Closed finger tips down `depth` below the top (at `top`) of a key or button, and back up."""
        hover = top + np.array([0., 0., HOVER_M + pad_tip(TAP_GAP_M)])
        self.move(hover - [0., 0., HOVER_M + depth], seconds=down)
        self.wait(dwell)
        self.move(hover, seconds=up, within=TRANSIT_M)

    # ---- tasks
    def drawer(self):
        outer, inner = f'cabinet/{scene_build.DRAWER}_outer', f'cabinet/{scene_build.DRAWER}_inner'
        bar = np.array([0., mech.HANDLE_Y, mech.HANDLE[scene_build.DRAWER]])
        reach = pad_tip(2 * mech.HANDLE_R) - .010          # pad tips 10 mm past the bar axis, short of the drawer front
        grasp = bar - [0., reach, 0.]
        self.grip(OPEN, .1)
        self.move(grasp - [0., .08, 0.], FORWARD, seconds=1.6, within=TRANSIT_M); self.mark('reach')
        self.move(grasp, seconds=.5); self.mark('advance')
        self.grip(CLOSED, .5); self.mark('close')
        self.move(grasp - [0., scene_build.DRAWER_TARGET_M, 0.], seconds=3.); self.mark('pull', outer=self.q(outer), inner=self.q(inner))
        self.wait(.6); self.mark('hold', outer=self.q(outer), inner=self.q(inner))
        self.grip(OPEN, .4)
        self.move(self.goal_p + [0., -.05, .08], seconds=.8, within=TRANSIT_M); self.mark('retreat', outer=self.q(outer), inner=self.q(inner))
        # Sequencing: how far the drawer stage had moved while the rail was still short of its stop.
        rows = [self.joints[self.resolve(self.labels, j)]['q_start'] for j in (outer, inner)]
        early = [s['joint_q'][rows[1]] for s in self.samples if s['joint_q'][rows[0]] < mech.STAGE_TRAVEL_M - mech.SEQUENCE_MARGIN_M]
        self.mark('sequence', inner_before_rail_stop=max(early))

    def tape(self):
        button = self.body('tape/button')[:3] + [0., 0., mech.BUTTON[2]]
        hook = self.body('tape/hook')[:3]
        out = lambda: self.e.snapshot()['object_states']['tape_out_mm']
        # Lock first: the brake then holds the blade wherever it is let go.
        self.grip(TAP, .3)
        self.move(button + [0., 0., HOVER_M + pad_tip(TAP_GAP_M)], DOWN_Y, seconds=1.6, within=TRANSIT_M); self.mark('over_button')
        self.tap(button, depth=BUTTON_DEPTH_M); self.mark('lock')
        # Pinch the hook's side plates (jaws along x), pad tips just above the hook's lower edge.
        width = mech.HOOK_W
        pads = hook + [0., -mech.HOOK_L / 2 - .002, mech.HOOK_T - mech.HOOK_H + .0015]
        grasp = pads + [0., 0., pad_tip(width)]
        self.grip(OPEN, .3)
        self.move(grasp + [0., 0., .04], DOWN, seconds=.8, within=TRANSIT_M); self.mark('over_hook')
        self.move(grasp, seconds=.4); self.mark('descend')
        self.grip(CLOSED, .5); self.mark('pinch')
        target = scene_build.TAPE_TARGET_MM / 1000.
        self.move(grasp - [0., target, 0.], seconds=2.5); self.mark('pull')
        for _ in range(3):                                     # make up for the hook slipping in the pads
            short = target - out() / 1000.
            if abs(short) < .001:
                break
            self.move(self.goal_p - [0., short, 0.], seconds=.4)
        self.mark('paid_out')
        self.grip(OPEN, .4)
        self.move(self.goal_p + [0., 0., .05], seconds=.5, within=TRANSIT_M); self.mark('let_go')
        self.wait(1.2); self.mark('held')
        self.grip(TAP, .3)
        self.move(button + [0., 0., HOVER_M + pad_tip(TAP_GAP_M)], seconds=1.2, within=TRANSIT_M)
        self.tap(button, depth=BUTTON_DEPTH_M); self.mark('unlock')
        self.wait(1.5); self.mark('retracted')

    def keypad(self):
        remote = self.body('remote/remote')
        top = lambda key: remote[:3] + [*mech.KEYS[key], mech.REMOTE[2] - mech.KEY_SINK_M + mech.KEY[2]]
        self.grip(TAP, .3)
        keys = [*str(scene_build.CODE), 'hash']
        self.move(top(keys[0]) + [0., 0., HOVER_M + pad_tip(TAP_GAP_M)], DOWN, seconds=1.6, within=TRANSIT_M); self.mark('over_keys')
        for key in keys:
            self.move(top(key) + [0., 0., HOVER_M + pad_tip(TAP_GAP_M)], seconds=.3, within=TRANSIT_M)
            self.tap(top(key)); self.mark('key_' + key)
        self.wait(.3)
        self.move(self.goal_p + [0., 0., .06], seconds=.5, within=TRANSIT_M); self.mark('retreat')


def trial(out, scene, task_path, name, *, device, head):
    from ars.base.records.artifacts import RunContext
    from ars.base.project.loading import load_project
    from ars.app.runtime.session.commands import CommandService
    from ars.world.scene.compiler import compile_scene
    from ars.base.tasks.definition import load_task
    from ars.base.records.samples import write_samples
    task = load_task(task_path)
    config, _ = load_project(scene)
    context = RunContext.create(task_id=f'robot-mechanisms-{name}', candidate_commit=head, root=out / 'runs', cache=out / 'cache')
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    service = CommandService(execution, context)
    error = None
    try:
        expert = Expert(execution, service, task, hz=config.control_hz)
        expert.samples.append(service.publish_state())
        try:
            getattr(expert, name)()
        except RuntimeError as exc:      # an IK target the arm cannot reach: the trial fails, the record is kept
            error = str(exc)
            expert.mark('error')
    finally:
        service.close()
        execution.close()
    verdict = expert.verdict or dict(success=False, reason=error or 'goal not reached', coord=dict(step=None))
    write_samples(context.path / 'episode-video-samples.npz', expert.samples)
    return dict(task=name, success=bool(verdict['success']), reason=verdict['reason'],
                success_step=verdict['coord']['step'] if verdict['success'] else None, steps=expert.samples[-1]['step'],
                run=str(context.path), trace=expert.trace)


CLIP_CAMERAS = {'drawer': ('drawer', 'overview'), 'tape': ('tape', 'overview'), 'keypad': ('remote', 'overview')}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tasks', nargs='+', default=['drawer', 'tape', 'keypad'], choices=['drawer', 'tape', 'keypad'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--render', default=None, help='render device (e.g. cuda:0): robot-mechanisms-<task>-<camera>.mp4')
    parser.add_argument('--renderer', default='nyx_reference')
    parser.add_argument('--menagerie', type=Path, default=None, help='mujoco_menagerie checkout (default: the submodule)')
    args = parser.parse_args()
    out = args.out.resolve()
    scene = out / 'scene.json'
    if not scene.is_file():
        scene_build.build(out, menagerie=args.menagerie)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or '0' * 40
    results = []
    for name in args.tasks:
        results.append(trial(out, scene, out / f'task-{name}.json', name, device=args.device, head=head))
        for row in results[-1]['trace']:
            print(json.dumps(row), flush=True)
        print(json.dumps({k: v for k, v in results[-1].items() if k != 'trace'}), flush=True)
    report = dict(tasks=len(results), successes=sum(r['success'] for r in results), results=results)
    if args.render:
        from ars.app.runtime.media.recording import render_recording
        for result in results:
            for camera in CLIP_CAMERAS[result['task']]:
                video = out / f'robot-mechanisms-{result["task"]}-{camera}.mp4'
                rendered = render_recording(Path(result['run']), video, scene=scene, renderer=args.renderer, cameras=[camera], fps=30,
                                            speed=1., size=(1280, 720), device=args.render, cache=out / 'cache', overlay=False)
                report.setdefault('videos', {})[video.name] = dict(status=rendered['status'], frames=rendered.get('frames'),
                                                                   problems=rendered['problems'][:3])
    (out / f'report-{"-".join(args.tasks)}.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(dict(tasks=report['tasks'], successes=report['successes'], videos=report.get('videos'))))


if __name__ == '__main__':
    main()
