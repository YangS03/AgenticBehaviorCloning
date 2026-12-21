"""Evaluation's explicit checkpoint owner; physical transactions remain in base.sim.checkpoint (SceneCheckpoints)."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import uuid

from ars.base.contracts.checkpoint import Field, SceneCheckpoint
from ars.base.tasks.goals import GoalEvaluator


class EvaluationCheckpoint:
    """One fixed task and world layout (namespace `evaluation`), with no dynamic state-owner registry."""
    namespace = 'evaluation'
    version = 'ars.evaluation-checkpoint.v3'
    json_fields = frozenset(('evaluation.context',))

    def __init__(self, owner, worlds, *, fleet):
        if type(worlds) is not int or worlds < 1 or type(fleet) is not bool:
            raise ValueError('invalid evaluation checkpoint layout')
        self.owner, self.worlds, self.fleet = owner, worlds, fleet
        self.task = owner.task
        self.evaluators = tuple(owner.evaluators) if fleet else (owner.evaluator,)
        self.fixed = self._identity()
        self.labels = {'once': set(), 'hold_for': set(), 'always': set(), 'during': set(), 'indentation': set(), 'sequence': set(), 'contact_time': set(), 'button_sequence': set()}
        def visit(goal, label):
            if goal.kind in self.labels:self.labels[goal.kind].add(label)
            if goal.kind == 'during':self.labels['during'].update((f'{label}.opened', f'{label}.closed'))
            for index, child in enumerate(goal.of):visit(child, f'{label}.{index}')
        visit(self.task.goal, 'goal')
        self.check_live()

    def identity(self):
        return self.fixed

    def _identity(self):
        task = self.owner.task
        return dict(schema='ars.evaluation-context.v1', worlds=self.worlds, fleet=self.fleet,
                    task_sha256=task.task_sha256, scene_sha256=task.scene.sha256,
                    goal=asdict(task.goal), max_steps=task.max_steps,
                    terminate_on_success=task.terminate_on_success, seed=task.seed,
                    instructions=list(task.instructions))

    def check_live(self):
        # the single-world Env's observation adapter is derived from the fixed task and model: no episode state
        adapter = {'physical_observation', 'articulations', 'containers', 'contacts'}
        # start_state: the drawn start record reset leaves (always None for a fleet, which has no start draw)
        allowed = {'task', 'execution', '_checkpoint_service', 'start_state'} | (
            {'evaluators', 'episodes', 'done'} if self.fleet else {'evaluator', 'episode', '_done'} | adapter)
        if set(vars(self.owner)) - allowed or (self.fleet and getattr(self.owner, 'start_state', None) is not None):
            raise ValueError('unadapted evaluation owner fields')
        evaluators = tuple(self.owner.evaluators) if self.fleet else (self.owner.evaluator,)
        if (self.owner.task is not self.task or self._identity() != self.fixed
                or len(evaluators) != self.worlds or any(a is not b for a, b in zip(evaluators, self.evaluators))):
            raise ValueError('evaluation task, layout or goal owner changed')
        for evaluator in evaluators:
            if (type(evaluator) is not GoalEvaluator or set(vars(evaluator)) != {'goal', '_latched', '_since'}
                    or evaluator.goal != self.task.goal):
                raise ValueError('unadapted goal evaluator state')
        if self.fleet and (type(self.owner.episodes) is not list or type(self.owner.done) is not list
                           or len(self.owner.episodes) != self.worlds or len(self.owner.done) != self.worlds):
            raise ValueError('evaluation world layout changed')

    def capture(self):
        self.check_live()
        episodes = self.owner.episodes if self.fleet else [self.owner.episode]
        done = self.owner.done if self.fleet else [self.owner._done]
        # The episode's drawn start record (single world; a fleet has no start draw) belongs to the episode it restores.
        starts = [None] * self.worlds if self.fleet else [self.owner.start_state]
        state = dict(schema='ars.evaluation-state.v2', episodes=episodes, done=done, starts=starts,
                     goals=[dict(latched=evaluator._latched, since=evaluator._since) for evaluator in self.evaluators])
        encoded = json.dumps(state, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        field = Field('evaluation.context', (len(encoded),), '|u1', encoded)
        step = self.owner.execution.step_count if hasattr(self.owner, 'execution') else 0
        self.validate({field.name: field}, step)
        return (field,)

    def validate(self, fields, step):
        self.check_live()
        if set(fields) != {'evaluation.context'} or type(fields['evaluation.context']) is not Field:
            raise ValueError('evaluation context missing')
        field = fields['evaluation.context']
        if (field.name != 'evaluation.context' or field.dtype != '|u1'
                or field.shape != (len(field.data),) or len(field.data) > 1024 * 1024):
            raise ValueError('evaluation context layout or byte budget mismatch')
        state = json.loads(field.data)
        if (type(state) is not dict or set(state) != {'schema', 'episodes', 'done', 'starts', 'goals'}
                or state['schema'] != 'ars.evaluation-state.v2'
                or any(type(state[key]) is not list or len(state[key]) != self.worlds
                       for key in ('episodes', 'done', 'starts', 'goals'))):
            raise ValueError('evaluation state layout mismatch')
        if any(start is not None and (self.fleet or type(start) is not dict) for start in state['starts']):
            raise ValueError('invalid episode start record')
        now = step / self.task.scene.control_hz
        for episode, done, goal in zip(state['episodes'], state['done'], state['goals'], strict=True):
            if type(done) is not bool or (episode is None and not done):
                raise ValueError('invalid evaluation terminal state')
            if episode is not None:
                if type(episode) is not dict or set(episode) != {'episode_id', 'seed', 'instruction'}:
                    raise ValueError('invalid episode metadata')
                if (type(episode['seed']) is not int or type(episode['instruction']) is not str
                        or episode != self.task.episode(episode['episode_id'])):
                    raise ValueError('episode metadata differs from fixed task')
            if type(goal) is not dict or set(goal) != {'latched', 'since'}:
                raise ValueError('invalid goal state')
            latched, since = goal['latched'], goal['since']
            # Bool latches of once / always / during; an indentation leaf's rest points under '<label>.rest'.
            rests = {f'{label}.rest' for kind in ('indentation','sequence','contact_time','button_sequence') for label in self.labels[kind]}
            if (type(latched) is not dict or set(latched) - self.labels['once'] - self.labels['always'] - self.labels['during'] - rests
                    or any(type(value) is not bool for key, value in latched.items() if key not in rests)
                    or any(type(latched[key]) is not dict for key in rests & set(latched))):
                raise ValueError('invalid goal latches')
            if (type(since) is not dict or set(since) - self.labels['hold_for'] - self.labels['during']
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           or (value != -1 and not 0 <= value <= now) for value in since.values())):
                raise ValueError('invalid goal timer')
            if episode is None and (latched or since):
                raise ValueError('unassigned episode has goal state')
        return state

    def restore(self, fields, step):
        # Core validated the entire scene before writing. Only plain owned values
        # are assigned here; core includes this owner in protection rollback.
        state = json.loads(fields['evaluation.context'].data)
        if self.fleet:
            self.owner.episodes[:] = state['episodes']
            self.owner.done[:] = state['done']
        else:
            self.owner.episode = state['episodes'][0]
            self.owner._done = state['done'][0]
            self.owner.start_state = state['starts'][0]
        for evaluator, goal in zip(self.evaluators, state['goals'], strict=True):
            evaluator._latched = goal['latched']
            evaluator._since = goal['since']


def attach_service(execution, context):
    from ars.app.runtime.session.commands import CommandService
    try:
        return CommandService(execution, context)
    except Exception:
        execution.close()
        raise


def _command(env, name, payload):
    receipt = env._checkpoint_service.execute(dict(schema='ars.command.v2',
        request_id='evaluation-' + uuid.uuid4().hex, generation=env.execution.generation,
        name=name, payload=payload))
    if receipt['status'] != 'APPLIED':
        raise RuntimeError('evaluation checkpoint command failed: ' + str(receipt))
    return receipt


def apply_targets(env, key, values, *, world_id=None):
    if env._checkpoint_service is None:
        env.execution.robots.set_joint_targets(key, values, **({'world_id': world_id} if world_id is not None else {}))
        return
    payload = dict(effector_id=key, values=list(values))
    if world_id is not None:payload['world_id'] = world_id
    action = dict(name='targets', payload=payload)
    transaction = 'evaluation-' + uuid.uuid4().hex
    _command(env, 'interaction_begin', dict(transaction_id=transaction, action=action))
    _command(env, 'interaction_update', dict(transaction_id=transaction, sequence=0, action=action))
    _command(env, 'interaction_end', dict(transaction_id=transaction))


def reset_execution(env, worlds=None, states=None, start=None):
    """Reset; ``start`` ({spec, seed}): then the task's seeded start-state draw (single world only). Returns its owner
    record (app.runtime.session.start_state) or None."""
    if start and (worlds is not None or states is not None):raise ValueError('a start-state draw resets the whole single world')
    if env._checkpoint_service is None:
        env.execution.reset(*((worlds,) if worlds is not None else ()), **({'initial': states} if states is not None else {}))
        if not start:return None
        from ars.app.runtime.session.start_state import apply_start
        env.start_state = apply_start(env.execution, start['spec'], start['seed'])
        return env.start_state
    if states is not None:raise ValueError('checkpoint evaluation resets to the scene initial state only')
    if worlds is not None and set(worlds) != set(range(env.execution.layout.count)):
        raise ValueError('checkpoint evaluation requires whole-world reset')
    receipt = _command(env, 'reset', {'start': start} if start else {})
    env.start_state = receipt.get('data') if start else None
    return env.start_state


def restore_checkpoint(env, checkpoint):
    service = env._checkpoint_service
    if service is None:raise ValueError('checkpoints disabled')
    if type(checkpoint) is SceneCheckpoint:
        # Prevalidation precedes even publication of the supplied memory point.
        env.execution.checkpoints.validate(checkpoint)
        from ars.base.records.checkpoint.store import write_checkpoint
        receipt = write_checkpoint(service.context, checkpoint,
            transaction_id='evaluation-' + uuid.uuid4().hex, branch=service.checkpoints.branch,
            parent=service.checkpoints.parent, kind='evaluation')
        path = receipt['path']
    elif isinstance(checkpoint, (str, Path)):
        path = str(checkpoint)
    else:
        raise ValueError('immutable checkpoint or durable checkpoint path required')
    return _command(env, 'checkpoint_restore', dict(path=path))
