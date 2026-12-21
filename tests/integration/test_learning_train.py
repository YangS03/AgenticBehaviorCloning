"""learning on a CUDA fleet (Panda + cube): the device goal agrees with GoalEvaluator on simulated states, and a tiny
rsl_rl PPO run on a reset set completes with its outputs. Multi-world MJCF is CUDA only; the PPO case also needs rsl_rl."""
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.learning.reset_set import COLUMNS, SCHEMA, StateLayout, state_row, validate_reset_set
from ars.world.physics.probes.inspection import state_names
from ars.base.tasks.definition import load_task

ROOT = Path(__file__).resolve().parents[2]
HEAD = '0' * 40
GOAL = dict(kind='all', of=[
    dict(kind='body_axis', subject='cube', index=0, lower=.45, upper=.55),
    dict(kind='body_axis', subject='arm/hand', index=0, lower=.3, upper=.6),
    dict(kind='hold_for', seconds=.05, of=[dict(kind='body_axis', subject='arm/hand', index=2, lower=.2, upper=.6)]),
    dict(kind='relative_pose', subject='cube', frame='arm/hand', position=[0., 0., .5], quaternion=[0., 0., 0., 1.],
         position_tolerance=.35, angle_tolerance=3.)])


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def learning_spec(sampler=None, budget=None, ppo=None, **task):
    """An ars.rl-task.v3 learning spec (no task definition, no reset set) from its task fields and method parts."""
    task['reward'] = dict(kind='terms', **task.get('reward', {}))   # this module pins the terms reward and its ends
    out = dict(schema='ars.rl-task.v3', task=task, init_state={}, method=dict(kind='ppo', budget=budget))
    if sampler is not None:
        out['init_state']['sampler'] = sampler
    if ppo is not None:
        out['method']['config'] = ppo
    return out


def task_files(root):
    scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100, ground_height=0.,
                 contact_gap=0., bodies=[dict(name='cube', position=[.5, 0., .025], half_extents=[.025] * 3, density=500.,
                                              friction=.8)],
                 robots=[dict(name='arm', pack=str(ROOT / 'content/robots/arms/franka-panda/manifest.json'),
                              source_root=str(ROOT / 'third_party/mujoco_menagerie'), position=[0, 0, 0])])
    (root / 'scene.json').write_text(json.dumps(scene))
    task = dict(schema='ars.task.v1', name='learning-fleet', scene='scene.json',
                scene_sha256=hashlib.sha256((root / 'scene.json').read_bytes()).hexdigest(), goal=GOAL, max_steps=200,
                seed=0, instructions=['reach'], terminate_on_success=True)
    (root / 'task.json').write_text(json.dumps(task))
    return root / 'task.json'


@unittest.skipUnless(cuda(), 'CUDA unavailable')
class LearningFleet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from ars.app.evaluation.fleet import FleetEnv
        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ctx = RunContext.create(task_id='learning-fleet', candidate_commit=HEAD, repository=ROOT)
        cls.task_path = task_files(cls.root)
        cls.task = load_task(cls.task_path)
        cls.fleet = FleetEnv(cls.task, num_worlds=8, device='cuda:0', cache=cls.ctx.cache)

    @classmethod
    def tearDownClass(cls):
        cls.fleet.close()
        cls.tmp.cleanup()

    def drive(self, seed):
        """Random arm targets per world, then a few control steps: varied hand poses, some touching the cube."""
        e, torch = self.fleet.execution, self.torch
        e.reset()
        ctrl = e.observe_tensors()['ctrl'].clone()
        ctrl[:, :7] += torch.empty_like(ctrl[:, :7]).uniform_(-.6, .6, generator=torch.Generator('cuda:0').manual_seed(seed))
        e.set_controls(ctrl)

    def test_device_goal_matches_goal_evaluator(self):
        from ars.base.tasks.goals import GoalEvaluator
        from ars.app.learning.tasks.goal.rewards import GoalProgram
        e, torch = self.fleet.execution, self.torch
        outcomes = set()
        for seed in range(3):
            self.drive(seed)
            program = GoalProgram(self.task.goal, e.snapshots()[0], 8, 'cuda:0')
            evaluators = [GoalEvaluator(self.task.goal) for _ in range(8)]
            for _ in range(12):
                e.step(5)
                view = e.observe_tensors()
                time_s = torch.tensor(np.asarray(e.world_steps) / e.config.control_hz, device='cuda:0')  # as the host
                result = program(view['body_q'], view['joint_q'], time_s, view['joint_qd'])
                verdicts = [ev(s) for ev, s in zip(evaluators, e.snapshots())]
                self.assertEqual(result.success.tolist(), [v.success for v in verdicts])
                np.testing.assert_allclose(result.reward.cpu().numpy(), [v.reward for v in verdicts], rtol=0, atol=1e-12)
                outcomes |= {round(v.reward, 3) for v in verdicts}
        self.assertGreater(len(outcomes), 2)  # several partial outcomes, not one constant

    def reset_set(self, out, gripper=None, state='rest', provenance=None):
        """Eight states of this scene (moving: the arm is still driven towards its targets) as an ars.reset-set.v4 (the
        R1 builder's row format), every row of the given index[].state."""
        from ars.app.learning.init_state.reset_sets import write_npz
        e = self.fleet.execution
        self.drive(7)
        e.step(60)
        snapshots = e.snapshots()
        layout = StateLayout(bodies=e.layout.bodies, coords=e.layout.coords, dofs=e.layout.dofs, actuators=e.actuators,
                             names=state_names(e))
        rows = np.array([state_row(s, layout) for s in snapshots], np.float32)
        arrays, start = {}, 0
        for column, _, _ in COLUMNS:
            width = layout.width(column)
            arrays[column] = rows[:, start:start + width]
            start += width
        out.mkdir(parents=True, exist_ok=True)
        digest = write_npz(out / 'states.npz', arrays)
        manifest = validate_reset_set(dict(
            schema=SCHEMA, scene_sha256=self.task.scene_file_sha256, task_sha256=self.task.task_sha256, seed=0,
            layout=layout.to_dict(), families={'reaching': dict(count=8, params=dict(
                gripper=gripper if gripper is not None else dict(open={'actuator8': 255.}, closed={'actuator8': 0.})))},
            validation=dict(max_initial_penetration_m=.001, settle_steps=0, finite=True),
            states=dict(path='states.npz', sha256=digest, count=8),
            index=[dict(id=i, family='reaching', state=state, provenance=provenance[i] if provenance else {}) for i in range(8)],
            rejections={}))
        (out / 'reset_set.json').write_text(json.dumps(manifest))
        return out / 'reset_set.json'

    def ppo_inputs(self):
        path = self.reset_set(self.root / 'set')
        spec = learning_spec(horizon_steps=40, decimation=4,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='delta', max_delta_rad=.05)),
                    observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'tcp.pose', 'goal.error', 'prev_action']),
                                     critic=dict(tags=['proprio', 'world'], fields=['joints.q', 'joints.qd', 'goal.subjects', 'goal.error'])),
                    sampler=dict(kind='sgs'), budget=dict(iterations=2, gpu_hours=.1, worlds=8),
                    ppo=dict(num_steps_per_env=12, policy=dict(actor_hidden_dims=[32], critic_hidden_dims=[32])))
        return spec, path

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_heteroscedastic_ppo_stop(self):
        import signal
        from unittest.mock import patch
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from ars.app.learning.ppo import runner as ppo
        spec, path = self.ppo_inputs()
        spec['method']['config']['policy'].update(noise_std_type='heteroscedastic', init_noise_std=.5)
        context = RunContext.create(task_id='learning-stop', candidate_commit=HEAD, root=self.root / 'runs', cache=self.ctx.cache)
        runner = ppo._runner_class()
        log = runner.log

        def stop_after_log(instance, *args):
            log(instance, *args)
            instance.writer.flush()
            signal.raise_signal(signal.SIGTERM)

        with patch.object(ppo, '_runner_class', return_value=runner), patch.object(runner, 'log', stop_after_log):
            ppo.train(self.task, json.loads(self.task_path.read_text()), spec, path, context, device='cuda:0')
        summary = json.loads((context.path / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'STOPPED')
        self.assertEqual(summary['ppo']['policy']['class_name'], 'HeteroscedasticActorCritic')
        it = summary['last']['iteration']
        self.assertTrue((context.path / 'rsl_rl' / f'model_{it}.pt').exists())
        events = EventAccumulator(str(context.path / 'rsl_rl')).Reload()
        self.assertAlmostEqual(events.Scalars('Policy/mean_noise_std')[0].value, .5, delta=.05)

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_heteroscedastic_update_with_nonfinite_world(self):
        from unittest.mock import patch
        import torch
        from ars.app.learning.ppo.runner import train
        from ars.app.learning.tasks.goal.env import RLEnv
        spec, path = self.ppo_inputs()
        spec['method']['config']['policy']['noise_std_type'] = 'heteroscedastic'
        spec['task']['reward'] = dict(kind='terms', fault='truncate')
        spec['task']['observation']['actor']['fields'].append('joints.qd')
        context = RunContext.create(task_id='learning-fault', candidate_commit=HEAD, root=self.root / 'runs', cache=self.ctx.cache)
        step = RLEnv.step
        injected = False

        def inject_once(env, actions):
            nonlocal injected
            if injected:
                return step(env, actions)
            injected = True
            observe = env.execution.observe_tensors

            def bad_sensor():
                view = observe()
                qd = view['joint_qd'].clone()
                qd[0, env.dofs[0]] = float('inf')
                return {**view, 'joint_qd': qd}

            with patch.object(env.execution, 'observe_tensors', bad_sensor):
                return step(env, actions)

        with patch.object(RLEnv, 'step', inject_once):
            summary = train(self.task, json.loads(self.task_path.read_text()), spec, path, context,
                            device='cuda:0', iterations=1, use_cuda_graph=False, capacity=dict(mode='fixed'))
        self.assertEqual(summary['last']['abnormal_nonfinite'], 1)
        checkpoint = torch.load(context.path / 'rsl_rl/model_0.pt', weights_only=True)
        for key in ('model_state_dict', 'obs_norm_state_dict', 'privileged_obs_norm_state_dict'):
            self.assertTrue(all(torch.isfinite(v).all() for v in checkpoint[key].values()), key)

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_ppo_smoke(self):
        from ars.app.learning.ppo.runner import train
        spec, path = self.ppo_inputs()
        context = RunContext.create(task_id='learning-ppo', candidate_commit=HEAD, root=self.root / 'runs', cache=self.ctx.cache)
        summary = train(self.task, json.loads(self.task_path.read_text()), spec, path, context, device='cuda:0', seed=1)
        self.assertEqual((summary['status'], summary['iterations'], summary['actions']), ('COMPLETE', 2, 8))
        curves = [json.loads(line) for line in (context.path / 'curves.jsonl').read_text().splitlines()]
        self.assertEqual([c['iteration'] for c in curves], [0, 1])
        self.assertGreaterEqual(sum(c['episodes'] for c in curves), 16)  # every world ends 2+ episodes of <= 10 policy steps
        self.assertTrue((context.path / 'rl_task.json').exists() and list((context.path / 'rsl_rl').glob('model_*.pt')))
        with self.assertRaises(ValueError):  # the budget caps the CLI values
            train(self.task, json.loads(self.task_path.read_text()), spec, path, context, device='cuda:0', worlds=16)

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_ars_train_evaluates_checkpoints(self):
        """`ars train --eval-device cuda:0 --eval-every 1`: the evaluator (ars.app.learning.ppo.evaluate, inputs from
        <run>/inputs.json) evaluates checkpoint 0 and the last one on the evaltau rows of the run's own reset set and
        writes their JSON and TensorBoard scalars into <run>/eval; the trainer does not wait for it."""
        import os
        import subprocess
        import sys
        import time
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        spec, _ = self.ppo_inputs()
        path = self.reset_set(self.root / 'timed', provenance=[dict(trajectory_id='t', tau=k / 7, t_s=k * .1) for k in range(8)])
        (self.root / 'timed-spec.json').write_text(json.dumps(spec))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), os.environ.get('PYTHONPATH', '')]))
        result = subprocess.run([sys.executable, '-m', 'ars', 'train', str(self.task_path), '--spec', str(self.root / 'timed-spec.json'),
                                 '--reset-set', str(path), '--device', 'cuda:0', '--candidate', HEAD, '--output-root',
                                 str(self.root / 'runs'), '--cache-root', str(self.ctx.cache), '--eval-device', 'cuda:0',
                                 '--eval-every', '1', '--eval-worlds', '20'],
                                capture_output=True, text=True, env=env, timeout=1800)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
        lines = result.stdout.rstrip().splitlines()
        run = Path(json.loads("\n".join(lines[max(i for i, line in enumerate(lines) if line.startswith('{')):]))['artifact_path'])
        self.assertEqual(json.loads((run / 'inputs.json').read_text())['reset_set'], str(path.resolve()))
        deadline = time.time() + 1800
        while time.time() < deadline:   # the evaluator writes each JSON, then its scalars
            events = EventAccumulator(str(run / 'eval')).Reload()
            if len(events.Scalars('eval/sr_overall') if 'eval/sr_overall' in events.Tags()['scalars'] else []) == 2:
                break
            time.sleep(5)
        log = (run / 'eval' / 'watch.log').read_text()
        self.assertEqual(sorted(p.name for p in (run / 'eval').glob('model_*.json')), ['model_0.json', 'model_1.json'], log)
        doc = json.loads((run / 'eval' / 'model_1.json').read_text())
        self.assertEqual(doc['rows'], 8)                       # one row per group of tau that has rows
        self.assertEqual(sorted(doc['by_bin']), sorted(f'bin{min(19, int(k / 7 * 20))}' for k in range(8)))
        self.assertEqual(len(doc['episodes']), 8)
        events = EventAccumulator(str(run / 'eval')).Reload()
        self.assertEqual([e.step for e in events.Scalars('eval/sr_overall')], [0, 1])

    def test_reset_prev_action_holds_the_reset_inputs(self):
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-prev-action'), 'cuda:0')
        spec = learning_spec(horizon_steps=40, decimation=1,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint',
                                joint=dict(mode='absolute')),
                    observation=dict(actor=dict(tags=['proprio'], fields=['prev_action', 'action.reference']),
                                     critic=dict(tags=['proprio'], fields=['prev_action', 'action.reference'])),
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=2, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=2)
        self.addCleanup(env.close)
        mask = torch.tensor([True, False], device='cuda:0')
        for mode in ('absolute', 'delta'):
            env.joint_mode = mode
            for endpoint, expected in ((env.grip_range[:, 0], -1.), (env.grip_range[:, 1], 1.)):
                reset_set.columns['ctrl'][:, env.grip] = endpoint
                for masked in (False, True):
                    with self.subTest(mode=mode, expected=expected, masked=masked):
                        env.prev_action.fill_(.25)
                        untouched = env.prev_action[1].clone()
                        if masked:
                            env._reset_where(mask)
                            torch.testing.assert_close(env.prev_action[1], untouched)
                        else:
                            env.reset()
                        # delta mode: the gripper is a delta too, its hold action is 0
                        self.assertEqual(env.prev_action[0, -1].item(), expected if mode == 'absolute' else 0.)
                        torch.testing.assert_close(env.prev_action[0, :-1], torch.zeros_like(env.prev_action[0, :-1]))
                        before = env.setpoints.target[0].clone()   # the hold action keeps the held joint_target
                        env.step(env.prev_action.clone())
                        torch.testing.assert_close(env.setpoints.target[0], before)

    def test_dynamic_rows_restore_the_whole_row(self):
        """A reset (index or masked) restores a row bitwise: state and ctrl. A dynamic row's arm command is the action
        reference and the control stack holds the row's ctrl as joint_target, so the hold action (arm prev_action 0)
        keeps that command; a rest row keeps the measured arm joints as reference (unchanged behaviour)."""
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        spec = learning_spec(horizon_steps=40, decimation=1,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint',
                                joint=dict(mode='absolute')),
                    observation=dict(actor=dict(tags=['proprio'], fields=['prev_action', 'action.reference']),
                                     critic=dict(tags=['proprio'], fields=['prev_action', 'action.reference'])),
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        mask = torch.tensor([True, False] * 4, device='cuda:0')
        for state in ('dynamic', 'rest'):
            reset_set = ResetSet(self.reset_set(self.root / f'set-{state}', state=state), 'cuda:0')
            self.assertEqual(reset_set.dynamic.tolist(), [state == 'dynamic'] * 8)
            self.assertGreater(reset_set.columns['joint_qd'].abs().max().item(), 0.)   # moving states
            env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                        worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=3)
            self.addCleanup(env.close)
            for masked in (False, True):
                with self.subTest(state=state, masked=masked):
                    if masked:
                        env.step(torch.full_like(env.prev_action, .3))   # leave the reset state first
                        env._reset_where(mask)
                        worlds = mask.nonzero().flatten()
                    else:
                        env.reset()
                        worlds = torch.arange(8, device='cuda:0')
                    rows = env.state_of[worlds]
                    view = env.execution.observe_tensors()
                    for column, values in reset_set.columns.items():
                        self.assertTrue(torch.equal(view[column][worlds].reshape(len(worlds), -1),
                                                    values[rows].reshape(len(worlds), -1)), column)
                    stored, measured = reset_set.columns['ctrl'][rows][:, env.arm], view['joint_q'][worlds][:, env.arm_coords]
                    self.assertFalse(torch.equal(stored, measured))   # the two references differ for these rows
                    self.assertTrue(torch.equal(env.q_ref[worlds], stored if state == 'dynamic' else measured))
                    if state == 'dynamic':
                        held, stored_ctrl = env.setpoints.target[worlds], reset_set.columns['ctrl'][rows]
                        self.assertTrue(torch.equal(held[:, env.arm_ch], stored_ctrl[:, env.arm]))
                        self.assertTrue(torch.equal(held[:, env.grip_ch], stored_ctrl[:, env.grip]))
                    self.assertTrue(torch.equal(env.prev_action[worlds, :env.arm_actions],
                                                torch.zeros((len(worlds), env.arm_actions), device='cuda:0')))
                    before = env.setpoints.target[worlds].clone()
                    env.step(env.prev_action.clone())
                    torch.testing.assert_close(env.setpoints.target[worlds], before)

    def test_fixed_body_pose_moves_base_and_carried_cube(self):
        """init_state.fixed_body_pose on the fixed robot base: every (masked) reset moves the base per world, the cube
        keeps its pose in the base frame, and fixed_body.pose reports the base in its own frame."""
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-fixed-pose'), 'cuda:0')
        spec = learning_spec(horizon_steps=8, decimation=2,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='absolute')),
                    observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'fixed_body.pose']),
                                     critic=dict(tags=['proprio', 'world'], fields=['joints.q', 'fixed_body.pose'])),
                    sampler=dict(kind='uniform'), budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        spec['init_state']['fixed_body_pose'] = [dict(bodies=['arm'], carry=['cube'], x_m=[-.05, .05], y_m=[-.05, .05],
                                                      yaw_deg=[-20, 20])]
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=4)
        self.addCleanup(env.close)
        names = env.execution.snapshots()[0]['body_names']
        base, cube = env.robot_base, names.index('cube')
        identity = torch.tensor([0., 0., 0., 0., 0., 0., 1.], device='cuda:0').expand(8, 7)

        def check():
            body_q = env.execution.observe_tensors()['body_q']
            rows = reset_set.columns['body_q'][env.state_of]
            for w in range(8):
                pose = lambda q, b: (q[w, b, :3].cpu().numpy(), Rotation.from_quat(q[w, b, 3:].cpu().numpy()))
                (pb, rb), (pc, _), (nb, nr), (nc, _) = pose(body_q, base), pose(body_q, cube), pose(rows, base), pose(rows, cube)
                np.testing.assert_allclose(rb.inv().apply(pc - pb), nr.inv().apply(nc - nb), atol=1e-4)
            torch.testing.assert_close(env.obs[:, -7:], identity, atol=1e-5, rtol=0)
            return body_q[:, base].clone()

        first = check()
        self.assertGreater((first[:, :2] - first[:1, :2]).abs().max().item(), 1e-3)   # worlds differ
        mask = torch.tensor([True, False] * 4, device='cuda:0')
        env._reset_where(mask)
        env.obs, env.critic_obs = env._observe(env.execution.observe_tensors())
        second = check()
        torch.testing.assert_close(second[~mask], first[~mask])
        self.assertGreater((second[mask] - first[mask]).abs().max().item(), 1e-4)
        for _ in range(6):   # episodes end and reset through the graph-captured step path
            env.step(torch.zeros((8, env.num_actions), device='cuda:0'))
        self.assertTrue(torch.isfinite(env.obs).all())

    def test_randomization(self):
        """task.randomization: the drawn per-world parameters reach the model inside their ranges, the actor observation
        carries the sensor errors and the critic's does not, delayed targets and episode ends run through the step."""
        import torch
        from unittest.mock import patch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-randomization'), 'cuda:0')
        fields = ['joints.q', 'joints.qd']
        spec = learning_spec(horizon_steps=12, decimation=4,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='delta', max_delta_rad=.05)),
                    observation=dict(actor=dict(tags=['proprio'], privileged=[], fields=fields),
                                     critic=dict(tags=['proprio'], fields=fields)),
                    sampler=dict(kind='uniform'), budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        spec['task']['randomization'] = dict(
            robot=dict(kp_scale=[.8, 1.2], kd_scale={'actuator1': [.5, .6]}, force_limit_scale=[.85, .9], joint_damping_scale=[1.5, 2.],
                       joint_armature_scale=[.7, 1.3], joint_friction_scale=[.5, 2.], link_mass_scale=[.9, 1.1], link_com_m=.01,
                       payload=dict(body='hand', mass_kg=[.1, .3]), gravity_comp_scale={'joint2': [.9, 1.1]}),
            objects=dict(mass_scale=[.5, .6], friction_scale=[.5, .6], shape_friction=[dict(shapes=r'/link0/[^/]+$', mu=[.2, .3])]),
            observation=dict(joint_position_lsb_rad=.01, joint_position_offset_rad={'joint2': .05}, noise={'joints.qd': .05}),
            action=dict(delay_control_steps=[1, 2], redraw='step'))
        nominal = self.fleet.execution.world_params()
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=4)
        self.addCleanup(env.close)
        e, binding = env.execution, env.binding
        drawn, labels = e.world_params(), e.world_param_labels()

        def ratio(name, columns, *index):
            a, b = (x[name][:, columns][(slice(None), slice(None), *index)] for x in (drawn, nominal))
            keep = b[0] != 0
            return (a / b)[:, keep]

        actuators, dofs = list(binding.actuators.values()), list(binding.dofs.values())
        robot = [i for i, name in enumerate(labels['bodies']) if name.startswith('arm/')]
        hand = next(i for i in robot if labels['bodies'][i].endswith('/hand'))
        cube = next(i for i, name in enumerate(labels['bodies']) if name.rsplit('/', 1)[-1] == 'cube')
        links = [i for i in robot if i != hand]
        group_shapes = [i for i, name in enumerate(labels['shapes']) if re.search(r'/link0/[^/]+$', name)]
        other_shapes = [i for i in range(e.layout.shapes) if i not in group_shapes]
        self.assertTrue(group_shapes and other_shapes, labels['shapes'])
        mu = drawn['shape_mu'][:, group_shapes]
        self.assertTrue(((mu >= .2 - 1e-6) & (mu <= .3 + 1e-6)).all().item())   # shape_friction replaces the scaled value
        torch.testing.assert_close(mu, env.randomization.values['shape_friction'].expand_as(mu))   # one draw per group and world
        for values, low, high in ((ratio('actuator_gainprm', actuators, 0), .8, 1.2), (ratio('actuator_biasprm', actuators, 1), .8, 1.2),
                                  (ratio('actuator_biasprm', [binding.actuators['actuator1']], 2), .5, .6),
                                  (ratio('actuator_forcerange', actuators), .85, .9), (ratio('joint_damping', dofs), 1.5, 2.),
                                  (ratio('joint_armature', dofs), .7, 1.3), (ratio('body_mass', links), .9, 1.1),
                                  (ratio('body_inertia', links), .9, 1.1), (ratio('body_mass', [cube]), .5, .6),
                                  (ratio('shape_mu', other_shapes), .5, .6)):
            self.assertGreater(values.numel(), 0)
            self.assertTrue(((values >= low - 1e-5) & (values <= high + 1e-5)).all().item())
            self.assertGreater((values.max() - values.min()).item(), 1e-3)   # worlds differ
        kd = ratio('actuator_biasprm', [a for a in actuators if a != binding.actuators['actuator1']], 2)
        torch.testing.assert_close(kd, torch.ones_like(kd))   # scales by name leave the other names alone
        extra = drawn['body_mass'][:, hand] - nominal['body_mass'][:, hand] * env.randomization.values['link_mass_scale'][:, robot.index(hand)]
        self.assertTrue(((extra > .1 - 1e-4) & (extra < .3 + 1e-4)).all().item())
        self.assertGreater((drawn['body_com'][:, robot] - nominal['body_com'][:, robot]).norm(dim=-1).max().item(), 1e-4)
        self.assertLessEqual((drawn['body_com'][:, robot] - nominal['body_com'][:, robot]).norm(dim=-1).max().item(), .01 + 1e-6)
        torch.testing.assert_close(drawn['body_com'][:, cube], nominal['body_com'][:, cube])
        import warp as wp
        waits, step = [], e.step
        def step_after_set(*args, **kwargs):   # the delay is the ramp's start, set before the policy period's physics
            waits.append((-wp.to_torch(env.setpoints._step).view(8, -1)[:, env.arm_ch], env.randomization.delay * env.substeps))
            return step(*args, **kwargs)
        with patch.object(e, 'set_controls', side_effect=e.set_controls) as controls, patch.object(e, 'step', side_effect=step_after_set) as steps:
            for _ in range(8):   # episodes end and reset on the way
                env.step(torch.full((8, env.num_actions), .5, device='cuda:0'))
        self.assertEqual(controls.call_count, 0)   # the interpolation writes the inputs, every substep
        self.assertEqual([c.args[0] for c in steps.call_args_list], [4] * 8)
        for wait, delay in waits:
            self.assertTrue(((delay >= env.substeps) & (delay <= 2 * env.substeps)).all().item())
            torch.testing.assert_close(wait, delay[:, None].expand_as(wait).to(wait.dtype))
        true_q, true_qd = (env.critic_obs[:, env.actor_slices[f]] for f in fields)
        q, qd = (env.obs[:, env.actor_slices[f]] for f in fields)
        offset = env.randomization.values['joint_position_offset_rad']   # encoder zero error: joint2 only, fixed per world
        column = sorted(binding.coordinates.values()).index(binding.coordinates['joint2'])
        self.assertGreater(offset[:, column].abs().max().item(), 1e-3)
        self.assertLessEqual(offset.abs().max().item(), .05)
        self.assertEqual(offset.abs().sum().item(), offset[:, column].abs().sum().item())
        torch.testing.assert_close(q, torch.round((true_q + offset) / .01) * .01)
        self.assertGreater((qd - true_qd).abs().max().item(), 1e-3)
        self.assertLess((qd - true_qd).abs().max().item(), .5)
        self.assertTrue(torch.isfinite(env.obs).all().item())

    def test_graph_replay_matches_eager(self):
        """The captured reward/obs blocks give what the eager code gives on the same state, and mutate it alike."""
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import EAGER_STEPS, ResetSet, RLEnv
        path = self.reset_set(self.root / 'set-graph')
        spec = learning_spec(horizon_steps=40, decimation=2,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='absolute')),
                    observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'tcp.pose', 'goal.error', 'prev_action', 'action.reference']),
                                     critic=dict(tags=['proprio', 'world'], fields=['joints.qd', 'goal.subjects', 'goal.target', 'action.reference'])),
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        reset_set = ResetSet(path, 'cuda:0')
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=2)
        self.addCleanup(env.close)
        self.assertIn('action.reference', env.actor_fields)
        self.assertIn('action.reference', env.critic_fields)
        env.previous_error.fill_(10000.)
        address = env.previous_error.data_ptr()
        env.reset()
        view = env.execution.observe_tensors()
        expected_error = env.program.interval_error(view['body_q'], view['joint_q'], view['joint_qd'])
        self.assertEqual(env.previous_error.data_ptr(), address)
        torch.testing.assert_close(env.previous_error, expected_error)
        torch.testing.assert_close(env.obs[:, -len(env.arm):], env.q_ref)
        torch.testing.assert_close(env.critic_obs[:, -len(env.arm):], env.q_ref)
        env._post(view)
        self.assertEqual(env.pop_stats()['terms']['progress'], 0.)
        generator = torch.Generator('cuda:0').manual_seed(0)
        for _ in range(EAGER_STEPS + 3):
            env.step(torch.rand((8, env.num_actions), generator=generator, device='cuda:0') * 2 - 1)
        self.assertEqual({name for name, _ in env._graphs}, {'post', 'obs'})
        view = env.execution.observe_tensors()
        mutable = lambda: [env.episode_depth, env.last_fault, env.totals, env.metrics, env.family_totals,
                           env.episode_return, env.previous_error, *env.program._latched.values(), *env.program._since.values()]
        before = [t.clone() for t in mutable()]
        eager = {k: v.clone() for k, v in env._post(view).items()}
        after_eager = [t.clone() for t in mutable()]
        for t, b in zip(mutable(), before):
            t.copy_(b)
        replay = env._run('post', env._post, view)
        for key in eager:
            self.assertTrue(torch.equal(eager[key], replay[key]), key)
        for a, b in zip(after_eager, mutable()):
            if b is env.family_totals:
                torch.testing.assert_close(a[:, :6], b[:, :6], rtol=0, atol=0)
                torch.testing.assert_close(a[:, 6:], b[:, 6:], rtol=1e-12, atol=1e-10)
            else:
                self.assertTrue(torch.equal(a, b))
        for a, b in zip(env._observe(view), env._run('obs', env._observe, view)):
            self.assertTrue(torch.equal(a, b))

    def test_ee_delta_hold_translation_and_world_independence(self):
        from dataclasses import replace
        from unittest.mock import patch
        import torch
        from ars.app.evaluation.fleet import FleetEnv
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        # Use the package's gravity-compensated position servo.
        root = self.root / 'ee-task'
        root.mkdir()
        self.task_path = task_files(root)
        scene_path = root / 'scene.json'
        scene = json.loads(scene_path.read_text())
        pack = ROOT / 'content/robots/assemblies/franka-panda-robotiq-2f85'
        manifest = pack / 'manifest.json'
        scene['robots'][0].update(pack=str(manifest), source_root=str(pack),
                                  quaternion=[0., 0., 2 ** -.5, 2 ** -.5])
        scene_path.write_text(json.dumps(scene))
        task = json.loads(self.task_path.read_text())
        task.update(scene_sha256=hashlib.sha256(scene_path.read_bytes()).hexdigest(),
                    goal=dict(kind='body_axis', subject='cube', index=0, lower=.9, upper=1.))
        self.task_path.write_text(json.dumps(task))
        self.task = load_task(self.task_path)
        self.fleet = FleetEnv(self.task, num_worlds=8, device='cuda:0', cache=self.ctx.cache)
        self.addCleanup(self.fleet.close)
        with patch.object(self, 'drive', lambda seed: self.fleet.execution.reset()):
            reset_set = ResetSet(self.reset_set(self.root / 'set-ee', gripper=dict(
                open={'gripper__fingers_actuator': 0.}, closed={'gripper__fingers_actuator': 255.})), 'cuda:0')
        spec = learning_spec(horizon_steps=2000, decimation=10,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint',
                                arm=dict(mode='ee_delta', clip=False), joint=dict(speed_fraction=1.)),
                    observation=dict(actor=dict(tags=['proprio'], fields=['tcp.pose', 'prev_action']),
                                     critic=dict(tags=['proprio'], fields=['tcp.pose', 'prev_action'])),
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        env = RLEnv(replace(self.task, terminate_on_success=False),
                    rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'])
        self.addCleanup(env.close)
        self.assertEqual(env.num_actions, 7)
        self.assertTrue(torch.equal(env.prev_action[:, :6], torch.zeros((8, 6), device='cuda:0')))
        env._reset_where(torch.arange(8, device='cuda:0') < 4)
        torch.testing.assert_close(env.prev_action[:, 6], -torch.ones(8, device='cuda:0'))   # open: ctrl 0 = -1
        pose = lambda: env.reward.tcp(env.execution.observe_tensors()['body_q']).clone()
        action = torch.zeros((8, 7), device='cuda:0')
        action[:, 6] = -1.
        initial = pose()
        for _ in range(20):
            _, _, done, _ = env.step(action)
            self.assertFalse(done.any())
            self.assertLess(float(torch.linalg.vector_norm(pose() - initial, dim=1).max()), .001)
        for _ in range(4):
            before = pose()
            action[:4, 0] = 1.
            _, _, done, _ = env.step(action)
            self.assertFalse(done.any())
            action[:, 0] = 0.
            # The 0.1 s servo step has lag, and the control stack's ramp with its acceleration limit adds about one more
            # policy period; retain the command while it settles.
            for step in range(5):
                previous = pose()
                env.step(action)
                if step >= 3:
                    self.assertLess(float(torch.linalg.vector_norm(pose() - previous, dim=1).max()), .001)
            delta = pose() - before
            # Base x is world y after the quarter-turn mount rotation.
            torch.testing.assert_close(delta[:4, 1], torch.full((4,), .02, device='cuda:0'), rtol=.1, atol=0.)
            self.assertLess(float(delta[:4, [0, 2]].abs().max()), .002)
            self.assertLess(float(torch.linalg.vector_norm(delta[4:], dim=1).max()), .001)
            q = env.execution.observe_tensors()['joint_q'][:, env.arm_coords]
            self.assertTrue(((q >= env.arm_range[:, 0]) & (q <= env.arm_range[:, 1])).all())
        env.reset()
        initial = pose()
        quat = lambda: env.execution.observe_tensors()['body_q'][:, env.reward.inputs.tcp_body, 3:7].clone()
        q0 = quat()
        action[:4, 5] = 1.
        env.step(action)
        action[:, 5] = 0.
        for _ in range(5):
            env.step(action)
        q1 = quat()
        # World/base z coincide; q1 * conjugate(q0) gives the world-axis rotation.
        vector = -q1[:, 3:] * q0[:, :3] + q0[:, 3:] * q1[:, :3] - torch.linalg.cross(q1[:, :3], q0[:, :3])
        scalar = (q1 * q0).sum(-1)
        angle = 2 * torch.atan2(vector[:, 2], scalar)
        torch.testing.assert_close(angle[:4], torch.full((4,), .2, device='cuda:0'), rtol=.1, atol=0.)
        self.assertLess(float(torch.linalg.vector_norm(pose() - initial, dim=1).max()), .001)
        self.assertLess(float(angle[4:].abs().max()), .001)
        view = env.execution.observe_tensors()
        order = torch.arange(7, -1, -1, device='cuda:0')
        action[:4, 0] = 1.
        arm = env.setpoints.target[:, env.arm_ch].clone()
        delta = env.ee_delta.base_delta(action[:, :6] * env.ee_scale)
        target = env.ee_delta.step(view['joint_q'], arm, delta)
        permuted = env.ee_delta.step(view['joint_q'][order].contiguous(), arm[order], delta[order])
        torch.testing.assert_close(permuted, target[order])
        # Unclipped actions: the joint_target change per policy step stays within speed x period.
        action[:4, 0], action[4:, 0] = 5., -5.
        previous = env.setpoints.target.clone()
        for _ in range(5):
            target = env._joint_target(action, previous)
            self.assertLessEqual(float(((target - previous)[:, env.arm_ch].abs() - env.joint_step).max()), 1e-6)
            previous = target

    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_capacity_rebuild_frees_the_old_env_first(self):
        """A capacity rebuild builds the new env only after the old env and runner are gone: no RLEnv alive and the
        Warp pool back at its level before the first build (the old env holding its memory OOMed 4096-world runs)."""
        import weakref
        from unittest.mock import patch
        from ars.app.learning.ppo import capacity
        from ars.app.learning.ppo.runner import train
        from ars.app.learning.tasks.goal.env import RLEnv
        spec, path = self.ppo_inputs()
        spec['method']['budget']['iterations'] = 3
        context = RunContext.create(task_id='learning-rebuild', candidate_commit=HEAD, root=self.root / 'runs', cache=self.ctx.cache)
        init, alive, builds = RLEnv.__init__, weakref.WeakSet(), []

        def counted(env, *args, **kwargs):
            builds.append((len(alive), wp.get_mempool_used_mem_current('cuda:0')))
            init(env, *args, **kwargs)
            alive.add(env)
            builds[-1] += (wp.get_mempool_used_mem_current('cuda:0'),)

        decisions = iter([{}, {'rows': 'forced'}])   # iteration 1 decides one growth: rebuild before iteration 2
        with patch.object(RLEnv, '__init__', counted), \
                patch.object(capacity.Trigger, 'update', lambda trigger, counts: next(decisions, {})):
            summary = train(self.task, json.loads(self.task_path.read_text()), spec, path, context, device='cuda:0',
                            capacity=dict(mode='grow'))
        self.assertEqual((summary['status'], len(summary['capacity']['resizes'])), ('COMPLETE', 1))
        (live0, before, after), (live1, rebuild, _) = builds
        self.assertEqual((live0, live1), (0, 0))
        self.assertLess(rebuild - before, .1 * (after - before), (before, after, rebuild))

    def test_capacity_overflow_end(self):
        import torch
        from ars.base.contracts.physics.seam import FAULT_NONFINITE
        from ars.app.learning.ppo.runner import rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-overflow'), 'cuda:0')
        spec = learning_spec(horizon_steps=100, action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                    observation={k: dict(tags=['proprio'], fields=['joints.q', 'action.reference']) for k in ('actor', 'critic')},
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        for truncate in (False, True):
            if truncate:
                spec['task']['reward'] = dict(kind='terms', fault='truncate')
            rl = rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256)
            env = RLEnv(self.task, rl, reset_set, worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=.99)
            try:
                e = env.execution
                wp.to_torch(e._mjw.overflow)[0] = 1 | (1 << 9)
                wp.to_torch(e._fault_bits)[1] = FAULT_NONFINITE
                _, reward, done, extra = env.step(env.prev_action)
                self.assertTrue(done[:2].all())
                self.assertEqual(extra['time_outs'][:2].tolist(), [truncate, False])
                self.assertEqual((reward[:2] < -90).tolist(), [not truncate, True])
                stats = env.pop_stats()
                self.assertEqual(stats['truncated_overflow'], int(truncate))
                self.assertEqual(stats['overflow_bit_episodes'][0], 1)
                self.assertGreaterEqual(stats['overflow_bit_episodes'][9], 1)
            finally:
                env.close()

    def test_family_counts_sum_to_totals(self):
        import torch
        from unittest.mock import patch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.rewards import GoalResult
        from ars.app.learning.tasks.goal.env import PEN_M, ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-families'), 'cuda:0')
        reset_set.families = ['reaching', 'near_goal'] * 4
        spec = learning_spec(horizon_steps=40, decimation=2,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                    observation=dict(actor=dict(tags=['proprio'], fields=['joints.q', 'action.reference']),
                                     critic=dict(tags=['proprio'], fields=['joints.q', 'action.reference'])),
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=2)
        self.addCleanup(env.close)
        with patch.object(env.sampler, 'sample_where', return_value=torch.arange(8, device='cuda:0')):
            env._reset_where(torch.ones(8, dtype=torch.bool, device='cuda:0'))
        torch.testing.assert_close(env.family_of, env.sampler.family)
        view = {k: v.clone() for k, v in env.execution.observe_tensors().items()}
        view['joint_qd'].zero_()
        env._box = torch.tensor([[-10.] * 3, [10.] * 3], device='cuda:0')
        env.progress_enabled = False
        hits = torch.zeros(8, dtype=torch.bool, device='cuda:0')
        goal = GoalResult(hits, hits.double(), torch.zeros((8, 1), device='cuda:0'))
        with patch.object(env.backend, 'program', return_value=goal):   # the goal is the backend's
            env.steps.fill_(2)
            first = env._post(view)['reward'].clone()
            self.assertEqual(sum(f['episodes'] for f in env.pop_stats()['families'].values()), 0)
            hits[:2] = True
            env._signals[2:4, 0] = PEN_M * 2
            view['joint_qd'][2, env.reward.dofs[0]] = float('nan')
            view['body_q'][4:6, env.objects, 0] = 20.
            env.steps.fill_(4)
            env.steps[6:] = env.horizon
            second = env._post(view)['reward']
        stats = env.pop_stats()
        self.assertTrue(math.isfinite(stats['joint_velocity_rms']))
        families = list(stats['families'].values())
        self.assertEqual(sum(f['episodes'] for f in families), stats['episodes'])
        self.assertEqual(stats['abnormal_nonfinite'], 1)
        for key in ('abnormal_deep_contact', 'abnormal_workspace', 'abnormal_nonfinite', 'truncated_overflow'):
            self.assertEqual(sum(f[key] for f in families), stats[key])
        for key in ('success_rate', 'timeout_rate'):
            self.assertEqual(sum(f[key] * f['episodes'] for f in families), stats[key] * stats['episodes'])
        for i, name in enumerate(env.sampler.family_names):
            family = stats['families'][name]
            # worlds 4, 5 (object outside the workspace) do not end: a task outcome is no termination (RL-SETTINGS 2)
            self.assertEqual((family['episodes'], family['success_rate'], family['abnormal_deep_contact'],
                              family['abnormal_workspace'], family['timeout_rate']), (3, 1 / 3, 1, 0, 1 / 3))
            ended = (env.family_of == i) & (torch.arange(8, device='cuda:0') // 2 != 2)
            self.assertAlmostEqual(family['mean_return'], float((first + second)[ended].mean()), places=5)
            self.assertAlmostEqual(family['mean_time_to_success_s'], 4 / env.control_hz)
        self.assertTrue(all(f['episodes'] == 0 for f in env.pop_stats()['families'].values()))

    def test_only_sim_faults_end_or_mask(self):
        """RL-SETTINGS 2: a dropped object (free, lifted and far from where it was, outside the workspace) neither ends
        the episode nor sets extras['diverged']; a non-finite state and a diverged speed do both. The per-row time limit
        (row_limit) ends a world as a timeout, never as diverged."""
        import torch
        from unittest.mock import patch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.rewards import GoalResult
        from ars.app.learning.tasks.goal.env import DIVERGED_BODY_V, ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-sim-faults'), 'cuda:0')
        spec = learning_spec(horizon_steps=40, decimation=2,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                    observation={k: dict(tags=['proprio'], fields=['joints.q', 'action.reference']) for k in ('actor', 'critic')},
                    budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=2)
        self.addCleanup(env.close)
        env.row_limit[:] = torch.tensor([40, 40, 40, 40, 40, 40, 4, 40], device='cuda:0')
        with patch.object(env.sampler, 'sample_where', return_value=torch.arange(8, device='cuda:0')):
            env._reset_where(torch.ones(8, dtype=torch.bool, device='cuda:0'))
        self.assertEqual(env.limit.tolist(), [40, 40, 40, 40, 40, 40, 4, 40])
        view = {k: v.clone() for k, v in env.execution.observe_tensors().items()}
        view['joint_qd'].zero_()
        view['body_qd'].zero_()
        env.progress_enabled = False
        cube = int(env.objects[0])
        view['body_q'][0, cube, :3] = torch.tensor([3., 3., 1.], device='cuda:0')   # dropped / thrown far off the table
        view['body_q'][1, cube, 2] = .4                                             # lifted, then let go
        view['joint_qd'][2, env.reward.dofs[0]] = float('nan')                      # non-finite state
        view['body_qd'][3, cube, 0] = 2 * DIVERGED_BODY_V                            # diverged speed
        hits = torch.zeros(8, dtype=torch.bool, device='cuda:0')
        goal = GoalResult(hits, hits.double(), torch.zeros((8, 1), device='cuda:0'))
        with patch.object(env.backend, 'program', return_value=goal):   # the goal is the backend's
            env.steps.fill_(4)
            out = env._post(view)
        self.assertEqual(out['done'].tolist(), [False, False, True, True, False, False, True, False])
        self.assertEqual(env.diverged.tolist(), [False, False, True, True, False, False, False, False])
        self.assertEqual(out['time_outs'].tolist(), [False] * 6 + [True, False])
        self.assertTrue((out['reward'][:2] > -1).all())   # no abnormal penalty for the drop

    def test_masked_reset_matches_index_reset(self):
        import torch
        from unittest.mock import patch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        reset_set = ResetSet(self.reset_set(self.root / 'set-masked'), 'cuda:0')
        spec = learning_spec(horizon_steps=40, decimation=2,
                    action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint', joint=dict(mode='absolute')),
                    observation=dict(actor=dict(tags=['proprio'], privileged=['world'], fields=['joints.q', 'goal.error', 'action.reference']),
                                     critic=dict(tags=['proprio', 'world'], fields=['joints.q', 'goal.error', 'action.reference'])),
                    sampler=dict(kind='sgs', H=2), budget=dict(iterations=1, gpu_hours=.1, worlds=8))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                    worlds=8, device='cuda:0', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=2)
        self.addCleanup(env.close)
        # Include both temporal wrappers, with nonzero state before each reset.
        from ars.app.learning.tasks.goal.rewards import GoalProgram
        from ars.base.tasks.definition import Goal
        leaf = dict(kind='body_axis', subject='cube', index=0, lower=0., upper=1.)
        goal = Goal.parse(dict(kind='all', of=[dict(kind='once', of=[leaf]),
                                             dict(kind='hold_for', seconds=.5, of=[dict(leaf, index=1)])]))
        env.program = GoalProgram(goal, env.execution.snapshots()[0], 8, 'cuda:0')
        view = env.execution.observe_tensors()
        probe = view['body_q'].clone()
        joint_q, joint_qd = view['joint_q'], view['joint_qd']
        body = env.program.subjects[0]
        def seed_goal():
            env.program.reset()
            probe[:, body, :2] = .5
            for time in (0., 1.):
                env.program(probe, joint_q, torch.full((8,), time, device='cuda:0'), joint_qd)
        def goal_outcomes():
            probe[:, body, 0] = 2.
            once = env.program(probe, joint_q, torch.ones(8, device='cuda:0'), joint_qd).reward
            probe[:, body, 0] = .5
            held = env.program(probe, joint_q, torch.ones(8, device='cuda:0'), joint_qd).success
            return once, held
        worlds_all = torch.arange(8, device='cuda:0')
        successes = worlds_all % 2 == 0
        buffers = lambda: [env.state_of, env.family_of, env.episode_return, env.setpoints.target, env.prev_action, env.q_ref,
                           env.previous_error, env.steps, env.episode_length_buf, env.episode_depth, env.last_fault]
        sampler_buffers = lambda: [env.sampler.hits, env.sampler.ptr, env.sampler.fill, env.sampler.episodes, env.sampler.draws]
        for mode in ('absolute', 'delta'):
            env.joint_mode = mode
            for selected in ([], [1, 3, 4, 6], list(range(8))):
                with self.subTest(mode=mode, worlds=selected):
                    worlds = torch.tensor(selected, dtype=torch.long, device='cuda:0')
                    mask = torch.zeros(8, dtype=torch.bool, device='cuda:0')
                    mask[worlds] = True
                    env._reset(worlds_all)
                    for value in buffers():
                        value.fill_(1)
                    seed_goal()
                    initial = {k: v.clone() for k, v in env.execution.observe_tensors().items()}
                    before = [v.clone() for v in buffers()]
                    sampler_before = [v.clone() for v in sampler_buffers()]
                    generator = env.sampler.generator.get_state()
                    # Predict the candidates so both reset paths use the same states.
                    env.sampler.record_where(mask, env.state_of, successes)
                    states = env.sampler.sample_where(mask)
                    for value, saved in zip(sampler_buffers(), sampler_before):
                        value.copy_(saved)
                    env.sampler.generator.set_state(generator)
                    env.sampler.record(env.state_of[worlds], successes[worlds])
                    def sample(n):
                        ids = states[worlds]
                        env.sampler.draws.index_add_(0, ids, torch.ones_like(ids))
                        return ids
                    with patch.object(env.sampler, 'sample', sample):
                        if selected:
                            env._reset(worlds)
                    expected = [v.clone() for v in buffers() + sampler_buffers()]
                    expected_view = {k: v.clone() for k, v in env.execution.observe_tensors().items()}
                    expected_goal = goal_outcomes()
                    for outcome in expected_goal:
                        torch.testing.assert_close(outcome, (~mask).to(outcome.dtype))
                    env.execution.reset(list(range(8)), initial=initial)
                    for value, saved in zip(buffers() + sampler_buffers(), before + sampler_before):
                        value.copy_(saved)
                    addresses = [v.data_ptr() for v in buffers() + sampler_buffers()]
                    seed_goal()
                    env.sampler.record_where(mask, env.state_of, successes)
                    env._reset_where(mask)
                    self.assertEqual(addresses, [v.data_ptr() for v in buffers() + sampler_buffers()])
                    for actual, wanted in zip(buffers() + sampler_buffers(), expected):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                    for key, wanted in expected_view.items():
                        torch.testing.assert_close(env.execution.observe_tensors()[key], wanted, rtol=0, atol=0)
                    for actual, wanted in zip(goal_outcomes(), expected_goal):
                        torch.testing.assert_close(actual, wanted)
                    actor, critic = env._observe(env.execution.observe_tensors())
                    if mode == 'absolute':
                        torch.testing.assert_close(actor[:, -len(env.arm):], env.q_ref)
                        torch.testing.assert_close(critic[:, -len(env.arm):], env.q_ref)
