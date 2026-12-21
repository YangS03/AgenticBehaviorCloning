"""Evaluation checkpoint owner, world transactions and failure protection."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import json
import os
import tempfile
import unittest
from unittest.mock import patch
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal, load_task
from ars.app.evaluation.env import Env
from ars.app.evaluation.fleet import FleetEnv
from ars.app.evaluation.actions import Action
from ars.app.evaluation.checkpoint import reset_execution
from ars.base.contracts.checkpoint import Field
from ars.base.records.checkpoint.store import write_checkpoint, read_checkpoint
from ars.base.sim.checkpoint.composer import source_identity

repo=Path(os.environ.get('ARS_TEST_REPO',str(Path(__file__).resolve().parents[2])))
w=Path(os.environ.get('ARS_TEST_TMP') or tempfile.mkdtemp(prefix='ars-evaluation-checkpoint-'))
w.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('ARS_DATA_ROOT',str(w/'data'))
os.environ.setdefault('ARS_CACHE_ROOT',str(w/'cache'))
args=SimpleNamespace(device=os.environ.get('ARS_TEST_DEVICE','cpu'),graph=os.environ.get('ARS_TEST_GRAPH','0')=='1')
wp.config.enable_cuda=args.device!='cpu'

def task():
    original = load_task(repo / 'tests/fixtures/reach-task.json')
    leaf = dict(kind='joint', subject='tool_blue', index=0, lower=-100., upper=100.)
    goal = Goal.parse(dict(kind='all', of=[dict(kind='once', of=[leaf]),
                         dict(kind='hold_for', seconds=.15, of=[leaf])]))
    return replace(original, goal=goal, max_steps=30, terminate_on_success=False)


def context():
    return RunContext.create(task_id='r29-evaluation', candidate_commit='a' * 40, repository=repo)


def build(fleet=False):
    ctx = context()
    return (FleetEnv(task(), num_worlds=2, device=args.device, cache=ctx.cache, use_cuda_graph=args.graph,
                     checkpoints=True, context=ctx) if fleet else
            Env(task(), device=args.device, cache=ctx.cache, use_cuda_graph=args.graph, checkpoints=True, context=ctx))


def change_context(checkpoint, mutate):
    field = next(field for field in checkpoint.fields if field.name == 'evaluation.context')
    state = json.loads(field.data)
    mutate(state)
    encoded = json.dumps(state, sort_keys=True, separators=(',', ':')).encode()
    changed = Field(field.name, (len(encoded),), field.dtype, encoded)
    return replace(checkpoint, fields=tuple(changed if old.name == field.name else old for old in checkpoint.fields))


class EvaluationCheckpoints(unittest.TestCase):
    def env(self, fleet=False):
        env = build(fleet)
        self.addCleanup(env.close)
        return env

    def test_serial_terminal_latches_timers_and_continuation(self):
        env = self.env();env.reset(7)
        action = Action(commands=(('tool_blue', (.25,)),))
        for _ in range(4):env.step(action)
        point = env.capture_checkpoint()
        self.assertTrue(env.evaluator._latched['goal.0'])
        self.assertGreaterEqual(env.evaluator._since['goal.1'], 0)
        env.step(Action(stop_reason='branch-a'))
        self.assertTrue(env._done)
        env.restore_checkpoint(point)
        self.assertEqual(env.capture_checkpoint(), point)
        self.assertFalse(env._done);self.assertEqual(env.episode, task().episode(7))
        a = [env.step(Action())[1:] for _ in range(3)]
        state = env.capture_checkpoint()
        env.restore_checkpoint(point)
        b = [env.step(Action())[1:] for _ in range(3)]
        self.assertEqual(a, b);self.assertEqual(env.capture_checkpoint(), state)

    def test_file_and_cold_owner_restore_entire_evaluation(self):
        env = self.env();env.reset(9)
        for _ in range(3):env.step(Action())
        point = env.capture_checkpoint()
        service = env._checkpoint_service
        receipt = write_checkpoint(service.context, point, transaction_id='saved',
                                   branch=service.checkpoints.branch, parent=None)
        self.assertEqual(read_checkpoint(receipt['path'])[0], point)
        other = self.env()
        other.restore_checkpoint(receipt['path'])
        self.assertEqual(other.capture_checkpoint(), point)
        self.assertEqual(other.episode, task().episode(9))
        self.assertEqual(other.evaluator._since, env.evaluator._since)
        self.assertFalse(other._done)
        self.assertEqual(other.start_state, env.start_state)

    def test_malformed_context_rejected_before_physical_or_goal_writes(self):
        env = self.env();env.reset();env.step(Action());point = env.capture_checkpoint()
        mutations = [lambda state: state['goals'][0]['since'].update({'goal.1': 999.}),
                     lambda state: state['goals'][0]['latched'].update({'unknown': True}),
                     lambda state: state['episodes'][0].update(seed=999),
                     lambda state: state['done'].__setitem__(0, 1),
                     lambda state: state['starts'].__setitem__(0, 1),
                     lambda state: state.update(unknown=0)]
        for mutate in mutations:
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                env.restore_checkpoint(change_context(point, mutate))
            self.assertEqual(env.capture_checkpoint(), point)

    def test_context_missing_and_task_mismatch_rejected(self):
        env = self.env();env.reset();point = env.capture_checkpoint()
        missing = replace(point, fields=tuple(f for f in point.fields if f.name != 'evaluation.context'))
        with self.assertRaises(ValueError):env.restore_checkpoint(missing)
        changed = replace(task(), seed=100)
        ctx = context()
        other = Env(changed, device=args.device, cache=ctx.cache, use_cuda_graph=args.graph, checkpoints=True, context=ctx)
        self.addCleanup(other.close)
        with self.assertRaises(ValueError):other.restore_checkpoint(point)

    def test_context_failure_rolls_back_physics_and_evaluation(self):
        env = self.env();env.reset();env.step(Action());point = env.capture_checkpoint()
        env.step(Action(stop_reason='old-future'));protection = env.capture_checkpoint()
        owner = env.execution._checkpoints.context;original = owner.restore;calls = []
        def fail_once(fields,step):
            original(fields,step);calls.append(1)
            if len(calls) == 1:raise RuntimeError('injected context copy failure')
        with patch.object(owner, 'restore', fail_once), self.assertRaises(RuntimeError):
            env.restore_checkpoint(point)
        self.assertEqual(env.capture_checkpoint(), protection)
        self.assertTrue(env._done)
        self.assertIsNone(env.execution.fault)

    def test_protection_failure_freezes_execution(self):
        env = self.env();env.reset();point = env.capture_checkpoint()
        owner = env.execution._checkpoints.context
        with patch.object(owner, 'restore', side_effect=RuntimeError('injected permanent failure')):
            with self.assertRaises(RuntimeError):env.restore_checkpoint(point)
        self.assertIsNotNone(env.execution.fault)
        with self.assertRaises(RuntimeError):env.step(Action())

    def test_fleet_world_targets_episode_and_done_restore(self):
        env = self.env(True);env.reset({0: 2, 1: 6})
        for _ in range(3):
            env.step({0: Action(commands=(('tool_blue', (.2,)),)),
                      1: Action(commands=(('tool_blue', (-.2,)),))})
        point = env.capture_checkpoint()
        observations = env.observe()
        self.assertNotEqual(observations[0]['effectors'][0]['targets'], observations[1]['effectors'][0]['targets'])
        env.step({0: Action(stop_reason='done'), 1: Action()})
        self.assertEqual(env.done, [True, False])
        env.restore_checkpoint(point)
        self.assertEqual(env.capture_checkpoint(), point)
        self.assertEqual(env.done, [False, False]);self.assertEqual(env.episodes, [task().episode(2), task().episode(6)])
        with self.assertRaisesRegex(ValueError, 'whole-world'):env.reset({0: 99})
        self.assertEqual(env.capture_checkpoint(), point)

    def test_fleet_whole_world_reset_and_restore_keep_batch_constants(self):
        # Checkpoints on: reset states are refused (RL runs with checkpoints off), the whole-world reset goes through the
        # service, and a restore brings the capture back while WorldExecution's batch constants are never rebound.
        env = self.env(True);env.reset({0: 2, 1: 6});e = env.execution
        for _ in range(3):env.step({0: Action(commands=(('tool_blue', (.2,)),)), 1: Action(commands=(('tool_blue', (-.2,)),))})
        point = env.capture_checkpoint()
        names = ('layout', 'actuators', '_initial_control', '_all_rows', '_ctrl_lower', '_ctrl_upper', '_free', '_robot', '_geom_body')
        constants = {name: getattr(e, name) for name in names if hasattr(e, name)}
        initial_targets = e._initial_control.joint_target_q.numpy().tolist()
        with self.assertRaisesRegex(ValueError, 'initial state only'):reset_execution(env, [0, 1], states={})
        reset_execution(env, [0, 1])
        self.assertEqual((e.world_steps, e.step_count), ([0, 0], 0))
        env.restore_checkpoint(point)
        self.assertEqual(env.capture_checkpoint(), point)
        for name, value in constants.items():self.assertIs(getattr(e, name), value, name)
        self.assertEqual(e._initial_control.joint_target_q.numpy().tolist(), initial_targets)

    def test_transaction_cannot_change_world(self):
        env = self.env(True);env.reset({0: 0, 1: 1});service = env._checkpoint_service
        def call(name, payload):
            return service.execute(dict(schema='ars.command.v2', request_id=name,
                generation=env.execution.generation, name=name, payload=payload))
        action = dict(name='targets', payload=dict(effector_id='tool_blue', values=[.2], world_id=0))
        self.assertEqual(call('interaction_begin', dict(transaction_id='world0', action=action))['status'], 'APPLIED')
        point = env.capture_checkpoint()
        action['payload']['world_id'] = 1
        result = call('interaction_update', dict(transaction_id='world0', sequence=0, action=action))
        self.assertEqual(result['status'], 'REJECTED')
        self.assertEqual(env.capture_checkpoint(), point)

    def test_unknown_owner_state_is_not_silently_omitted(self):
        env = self.env();env.reset();env.evaluator.unknown_history = 1
        with self.assertRaisesRegex(ValueError, 'unadapted'):env.capture_checkpoint()

    def test_checkpoint_off_preserves_normal_evaluation_controls(self):
        ctx = context()
        env = Env(task(), device=args.device, cache=ctx.cache, use_cuda_graph=args.graph)
        self.addCleanup(env.close);env.reset()
        env.step(Action(commands=(('tool_blue', (.2,)),)))
        self.assertFalse(env.execution.checkpoints_enabled)
        with self.assertRaises(ValueError):env.capture_checkpoint()


if __name__ == '__main__':
    unittest.main()
