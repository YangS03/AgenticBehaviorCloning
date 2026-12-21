"""Shared-env sanity (rl-unify S3): the scripted expert, started from the late rows of its own trajectory (dynamic rows,
ctrl restored), reaches a normal success within each row's time limit (RL-SETTINGS 3). A regression in resets,
ramp resume, action labels, row limits or success masking that stops an expert from succeeding fails here.

A tiny Panda + cube scene on CPU: the expert drives the arm to a joint target; the goal is the hand held near the
position that target gives, so the expert succeeds by construction."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORLDS, CHUNK, HOLD_S, TOL_M = 6, 10, .1, .02
MOVE = {1: -.35, 3: .4, 5: .3}           # arm joint -> offset (rad) of the expert's target from the initial pose
POLICY = dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint')


def write_task(root, name, goal):
    task = dict(schema='ars.task.v1', name=name, scene='scene.json',
                scene_sha256=hashlib.sha256((root / 'scene.json').read_bytes()).hexdigest(), goal=goal, max_steps=400,
                seed=0, instructions=['reach'], terminate_on_success=True)
    (root / f'{name}.json').write_text(json.dumps(task))
    return root / f'{name}.json'


def write_scene(root):
    scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100, ground_height=0.,
                 contact_gap=0., bodies=[dict(name='cube', position=[.5, .3, .025], half_extents=[.025] * 3, density=500.,
                                              friction=.8)],
                 robots=[dict(name='arm', pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'),
                              source_root=str(ROOT / 'third_party/mujoco_menagerie'), position=[0, 0, 0])])
    (root / 'scene.json').write_text(json.dumps(scene))


def hand_goal(position):
    near = [dict(kind='body_axis', subject='arm/hand', index=i, lower=p - TOL_M, upper=p + TOL_M) for i, p in enumerate(position)]
    return dict(kind='hold_for', seconds=HOLD_S, of=[dict(kind='all', of=near)])


def record(task, cache):
    """The expert's trajectory: snapshots every CHUNK control steps, their times, hand positions, arm target, layout."""
    from ars.app.evaluation.fleet import FleetEnv
    from ars.base.contracts.learning.reset_set import StateLayout
    from ars.world.physics.probes.inspection import state_names
    from ars.base.contracts.scene.rules import resolve
    fleet = FleetEnv(task, num_worlds=1, device='cpu', cache=cache)
    try:
        e = fleet.execution
        e.reset()
        hand = resolve(e.snapshots()[0]['body_names'], 'arm/hand')
        ctrl = e.observe_tensors()['ctrl'].clone()
        for joint, offset in MOVE.items():
            ctrl[:, joint] += offset
        e.set_controls(ctrl)
        snapshots, times, hands = [], [], []
        for i in range(1, 31):
            e.step(CHUNK)
            snapshots += e.snapshots()
            times.append(i * CHUNK / float(e.config.control_hz))
            hands.append(e.observe_tensors()['body_q'][0, hand, :3].double().tolist())
        layout = StateLayout(bodies=e.layout.bodies, coords=e.layout.coords, dofs=e.layout.dofs, actuators=e.actuators,
                             names=state_names(e))
        return snapshots, np.array(times), np.array(hands), ctrl[0, :7].clone(), layout
    finally:
        fleet.close()


def build_reset_set(task, snapshots, layout, provenance, out):
    from ars.app.learning.init_state.reset_sets import write_npz
    from ars.base.contracts.learning.reset_set import COLUMNS, SCHEMA, state_row, validate_reset_set
    rows = np.array([state_row(s, layout) for s in snapshots], np.float32)
    arrays, start = {}, 0
    for column, _, _ in COLUMNS:
        arrays[column] = rows[:, start:start + layout.width(column)]
        start += layout.width(column)
    out.mkdir(parents=True, exist_ok=True)
    digest = write_npz(out / 'states.npz', arrays)
    n = len(rows)
    manifest = validate_reset_set(dict(
        schema=SCHEMA, scene_sha256=task.scene_file_sha256, task_sha256=task.task_sha256, seed=0, layout=layout.to_dict(),
        families={'reaching': dict(count=n, params=dict(gripper=dict(open={'actuator8': 255.}, closed={'actuator8': 0.})))},
        validation=dict(max_initial_penetration_m=.001, settle_steps=0, finite=True),
        states=dict(path='states.npz', sha256=digest, count=n),
        index=[dict(id=i, family='reaching', state='dynamic', provenance=p) for i, p in enumerate(provenance)],
        rejections={}))
    (out / 'reset_set.json').write_text(json.dumps(manifest))
    return out / 'reset_set.json'


class ExpertNearGoal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.base.records.artifacts import RunContext
        from ars.base.tasks.definition import load_task
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ctx = RunContext.create(task_id='rl-expert', candidate_commit='0' * 40, repository=ROOT)
        write_scene(root)
        probe = load_task(write_task(root, 'probe', dict(kind='body_axis', subject='cube', index=2, lower=0., upper=1.)))
        snapshots, times, hands, cls.target, layout = record(probe, cls.ctx.cache)
        # success time of the expert: the first time the hand stays within TOL_M of its final position, plus the hold
        inside = (np.abs(hands - hands[-1]) < TOL_M * .5).all(1)
        first = next(i for i in range(len(inside)) if inside[i:].all())
        cls.success_s = times[first] + HOLD_S
        assert times[-1] > cls.success_s and first > 4, (first, times[-1])
        cls.task_path = write_task(root, 'reach', hand_goal(hands[-1].tolist()))
        cls.task = load_task(cls.task_path)
        keep = [i for i, t in enumerate(times) if .5 <= t / cls.success_s < 1.]        # the late (near-goal) rows
        cls.tau = [times[i] / cls.success_s for i in keep]
        provenance = [dict(trajectory_id='expert', t_s=float(times[i]), tau=float(times[i] / cls.success_s)) for i in keep]
        cls.reset_path = build_reset_set(cls.task, [snapshots[i] for i in keep], layout, provenance, root / 'set')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_expert(self, mode, horizon):
        import torch
        from ars.app.learning.ppo.bc import arm_action
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        joint = dict(mode='delta', max_delta_rad=.05) if mode == 'delta' else dict(mode='absolute')
        fields = dict(horizon_steps=horizon, decimation=2, action=dict(POLICY, joint=joint),
                      observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'goal.error']),
                                       critic=dict(tags=['proprio', 'world'], fields=['joints.q', 'goal.error'])))
        reset_set = ResetSet(self.reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=dict(sampler=dict(kind='uniform')),
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=3)
        try:
            rows, limits = env.state_of.clone(), env.limit.clone()
            # every world starts on a trajectory row whose limit is below the horizon (RL-SETTINGS 3, not the cap)
            self.assertTrue(bool((limits < horizon * env.decimation).all()), limits)
            target = self.target.to(torch.float32).expand(WORLDS, -1)
            first = torch.full((WORLDS,), -1, dtype=torch.long)
            outcome = {}
            for step in range(horizon):
                arm, _ = arm_action(env, target, env.backend.view())
                hold = torch.zeros((WORLDS, env.num_actions - arm.shape[1]))     # delta gripper: 0 holds
                if mode != 'delta':
                    hold[:] = ((env.setpoints.target[:, env.grip_ch] - env.grip_ref) / env.grip_half).mean(-1, keepdim=True)
                _, reward, done, extras = env.step(torch.cat((arm, hold), 1))
                for w in torch.nonzero(done & (first < 0)).flatten().tolist():
                    first[w] = step + 1
                    outcome[w] = (bool(extras['success'][w]), bool(extras['time_outs'][w]), float(reward[w]))
                if bool((first >= 0).all()):
                    break
            return rows, limits, first, outcome, env.decimation
        finally:
            env.close()

    def check(self, mode):
        rows, limits, first, outcome, decimation = self.run_expert(mode, horizon=400)
        self.assertTrue(bool((first > 0).all()), f'{mode}: an expert episode never ended: {first.tolist()}')
        for w in range(WORLDS):
            with self.subTest(mode=mode, world=w, row=int(rows[w]), tau=self.tau[int(rows[w])]):
                success, time_out, reward = outcome[w]
                self.assertTrue(success, f'expert from row {int(rows[w])} ended without success after {int(first[w])} steps')
                self.assertFalse(time_out)
                self.assertLessEqual(int(first[w]) * decimation, int(limits[w]))
                self.assertGreater(reward, .5)   # the success term (default weight 1) was paid, not masked as abnormal

    def test_delta_expert_succeeds_within_the_row_limit(self):
        self.check('delta')

    def test_absolute_expert_succeeds_within_the_row_limit(self):
        self.check('absolute')


if __name__ == '__main__':
    unittest.main()
