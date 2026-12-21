"""RL task spec (ars.rl-task.v3): what to learn, where episodes start, and how; pure spec, no engine imports.

Three blocks, one per part of a learning run:

- ``task``: the ars.task.v1/v2 ``definition`` (base.tasks.definition validates it; success is always its goal) plus
  what an env needs to pose it as an RL problem: horizon, decimation, action, observation, reward, dr_spec.
  The action document is ars.agent-policy.v1 (front.agent_terminal.backend.policy checks it): training, the simulated
  student and a real robot read the same one. Observation fields are chosen by tier tag (docs/specs/agent-tiers.md):
  the actor sees what the policy tier sees, plus training-time privileged tags a distilled student does not get; the
  critic may read any tag. Reward: ``reward.kind`` 'sgs' (the default: SGS Eq. 5, fixed weights) or 'terms' (the
  weight table over REWARD_TERMS); neither is per task. ``observation.cameras`` (optional) declares
  the cameras whose images the fields ``camera.<id>.rgb|depth|seg`` read: ars.camera-rig.v1 rows, each with an
  optional ``size`` [width, height] the image is rendered at (the camera's intrinsics scaled to it, as a resize of
  the sensor image). ``randomization.render`` (optional, base.contracts.learning.render_randomization) varies those
  images; absent = nominal and the task hash unchanged. ``statistics`` (optional): divergence and drop statistics of
  the env (app.learning.tasks.goal.statistics; the drop rule's ``object_hull`` of the Goal's first subject) and the
  expert phase names ``stages`` that label the tau groups in TensorBoard; absent = none and the task hash unchanged.
- ``init_state``: the reset set episodes start from and the sampler that picks rows of it.
  ``init_state.fixed_body_pose`` (optional) moves fixed bodies (a task board and what is mounted on it) per world at
  every reset; absent = nothing moves and the task hash is unchanged.
  ``init_state.exclude_start_success`` (optional, policy steps N >= 0): rows whose goal already holds on the row or
  within N zero-action policy steps are never drawn (a stage set's final event row, for example); absent = every row.
- ``method``: the learning method (``kind``), its run budget and its own ``config`` overrides, which the method
  validates (the contract does not know any method's defaults).

ars.rl-task.v1/v2 documents are migrated with tools/learning/migrate_rl_task.py; this module reads v3 only.
"""
import hashlib
import json
import re

from ars.base.contracts.agent.policy import CAPS, check as check_policy
from ars.base.contracts.validate import number, object_fields, vector

SCHEMA = 'ars.rl-task.v3'
TASK_SCHEMAS = ('ars.task.v1', 'ars.task.v2')
ACTION_SCHEMA = 'ars.agent-policy.v1'
# Field tags (front.agent_terminal.backend.tags.TAGS); POLICY_TAGS is what the policy tier may read.
TAGS = ('proprio', 'robot-spec', 'image-designated', 'structure', 'world')
POLICY_TAGS = frozenset(TAGS[:3])
REWARD_TERMS = ('success', 'dist_to_goal', 'reach', 'action_l2', 'action_rate', 'joint_vel', 'abnormal', 'progress', 'time')
DEFAULT_REWARD = {'success': 1., 'dist_to_goal': 0., 'reach': .1, 'action_l2': 0., 'action_rate': 0., 'joint_vel': 0.,
                  'abnormal': 100., 'progress': 1., 'time': .01}
# reward.kind 'sgs' (the default): SGS (arXiv 2610.12465) App. A.3.2 Eq. 5, not overridable:
# r = 100 [success] - 1 [failure] - 1e-5 C(|a|^2) - 1e-4 C(|a - a_prev|^2) - 1e-4 C(|qd_arm|^2), C(x) = min(x, SGS_PENALTY_CAP),
# a = the policy action as output (unclamped). No progress, time, reach or distance term.
# reward.kind 'terms': the weight table ``terms`` over REWARD_TERMS (DEFAULT_REWARD where a weight is not given).
REWARD_KINDS = ('sgs', 'terms')
SGS_REWARD = {**dict.fromkeys(REWARD_TERMS, 0.), 'success': 100., 'abnormal': 1., 'action_l2': 1e-5, 'action_rate': 1e-4,
              'joint_vel': 1e-4}
SGS_PENALTY_CAP = 1e4
# RL joint actions (base.contracts.robots.control ACTION_MODES): absolute = q_ref + scale * clamp(a), scale = range_fraction
# x the joint range unless given; delta = previous joint_target + speed x policy period x clamp(a); speed_fraction: the
# task's share of the pack joint speeds (null: the scene robot's, else RL_SPEED_FRACTION).
DEFAULT_JOINT = {'mode': 'absolute', 'scale': None, 'range_fraction': .25}
DEFAULT_EE_SCALE = (.02, .02, .02, .02, .02, .2)
# abnormal: joint speed above joint_vel_factor x the declared limit; a goal object outside the workspace box, which is
# {min, max} in world metres or null = the extent of the goal objects over the reset set, padded by workspace_margin_m
# (kind 'sgs': the failure F of Eq. 5, ends the episode; kind 'terms': a statistic only).
DEFAULT_ABNORMAL = {'joint_vel_factor': 2., 'workspace': None, 'workspace_margin_m': .25}
DEFAULT_SAMPLER = {'kind': 'sgs', 'H': 100, 't': .5, 'kappa': 1., 'eps': 1e-4, 'T': 2.}
# SGS paper (arXiv 2610.12465) Eq. 1-2 and its defaults: one ring buffer of the last H outcomes per reset row, no other
# mode (app/learning/init_state/samplers.py).
METHODS = ('ppo',)
FIELDS = {'schema', 'task', 'init_state', 'method'}
TASK_FIELDS = {'definition', 'dr_spec', 'horizon_steps', 'decimation', 'action', 'observation', 'reward', 'randomization',
               'statistics'}
_HEX64 = re.compile('[0-9a-f]{64}')


def _sha256(value, name):
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(name + ': expected a 64-character lowercase hex SHA-256')
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + ': expected a positive integer')
    return value


def _names(value, name, allowed=None):
    if not isinstance(value, list) or len(set(value)) != len(value) or any(not isinstance(v, str) or not v for v in value):
        raise ValueError(name + ': unique nonempty names')
    if allowed is not None and any(v not in allowed for v in value):
        raise ValueError(f'{name}: tags must be among {sorted(allowed)}')
    return list(value)


def _side(value, name, actor):
    object_fields(value, {'tags', 'fields', 'history'} | ({'privileged'} if actor else set()), name)
    out = {'tags': _names(value.get('tags'), name + '.tags', POLICY_TAGS if actor else TAGS),
           'fields': _names(value.get('fields'), name + '.fields'),
           'history': _positive_int(value.get('history', 1), name + '.history')}
    if actor:
        out['privileged'] = _names(value.get('privileged', []), name + '.privileged', TAGS)
    return out


def _progress_tolerances(goal):
    if 'of' in goal:
        for child in goal['of']:
            _progress_tolerances(child)
    elif goal['kind'] == 'python':  # true/false: no tolerance to check (GoalProgram itself reads no python leaf)
        return
    elif goal['kind'] == 'relative_pose':
        for key in ('position_tolerance', 'angle_tolerance'):
            number(goal[key], 'progress goal.' + key, positive=True)
    elif goal['kind'] == 'surface_clean':  # the evaluator's interval [0, threshold] on the remaining fraction
        number(goal['threshold'], 'progress goal.threshold', positive=True)
    elif goal['kind'] == 'surface_polished':  # the evaluator's interval [fraction, 1] on the gloss fraction
        if not 0 < goal['fraction'] < 1:raise ValueError('progress goal: surface_polished needs 0 < fraction < 1')
    elif goal.get('lower',-float('inf')) >= goal.get('upper',float('inf')):
        raise ValueError('progress goal: interval requires lower < upper')


def _cameras(value):
    """task.observation.cameras: ars.camera-rig.v1 camera rows, each with an optional ``size`` [width, height]."""
    from ars.base.contracts.render.camera import Camera
    if not isinstance(value, list) or not value:
        raise ValueError('task.observation.cameras: a non-empty list of camera rows')
    out, ids = [], set()
    for index, row in enumerate(value):
        name = f'task.observation.cameras[{index}]'
        if not isinstance(row, dict):
            raise ValueError(name + ': expected an object')
        camera = Camera.from_dict({k: v for k, v in row.items() if k != 'size'})
        if camera.id in ids:
            raise ValueError(name + ': duplicate camera id ' + camera.id)
        ids.add(camera.id)
        item = camera.to_dict()
        if 'size' in row:
            size = row['size']
            if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or not 1 <= v <= 2048 for v in size):
                raise ValueError(name + '.size: [width, height], integers in [1, 2048]')
            item['size'] = list(size)
        out.append(item)
    return out


def _action(action):
    if not isinstance(action, dict) or action.get('schema') != ACTION_SCHEMA:
        raise ValueError(f'task.action: an {ACTION_SCHEMA} document')
    action = {**action, 'joint': {**DEFAULT_JOINT, **action.get('joint', {})}}
    arm = action.get('arm')
    if 'arm' in action:
        object_fields(arm, {'mode', 'scale', 'clip'}, 'task.action.arm')
        if arm.get('mode') != 'ee_delta':
            raise ValueError('task.action.arm.mode: ee_delta')
        arm = dict(arm)
        clip = arm.pop('clip', True)
        if type(clip) is not bool:
            raise ValueError('task.action.arm.clip: expected a boolean')
        if not clip:
            arm['clip'] = False
        arm['scale'] = list(vector(arm.get('scale', DEFAULT_EE_SCALE), 6, 'task.action.arm.scale', positive=True))
        caps = [CAPS['eef', 'max_translation_m']] * 3 + [CAPS['eef', 'max_rotation_rad']] * 3
        if any(value > cap for value, cap in zip(arm['scale'], caps)):
            raise ValueError('task.action.arm.scale exceeds eef translation/rotation caps')
        if action['joint'].get('scale') is not None:
            raise ValueError('task.action.joint.scale is ignored by ee_delta')
        action = {k: v for k, v in action.items() if k != 'arm'}
    action = check_policy(action)  # the same checker and hard caps as the agent terminal
    if arm is not None:
        action['arm'] = arm
    return action


def _reward(reward, definition, max_episode_length):
    object_fields(reward, {'kind', 'terms', 'abnormal', 'fault'}, 'task.reward')
    kind = reward.get('kind', 'sgs')
    if kind not in REWARD_KINDS:
        raise ValueError(f'task.reward.kind must be one of {list(REWARD_KINDS)}')
    if kind == 'sgs' and 'terms' in reward:
        raise ValueError("task.reward.terms needs the explicit task.reward.kind 'terms' (kind 'sgs', the default, is the "
                         'fixed SGS Eq. 5 reward and takes no weights)')
    abnormal = {**DEFAULT_ABNORMAL, **reward.get('abnormal', {})}
    object_fields(abnormal, set(DEFAULT_ABNORMAL), 'task.reward.abnormal')
    box = abnormal['workspace']
    if box is not None:
        object_fields(box, {'min', 'max'}, 'task.reward.abnormal.workspace')
        lo, hi = vector(box.get('min'), 3, 'workspace.min'), vector(box.get('max'), 3, 'workspace.max')
        if any(a >= b for a, b in zip(lo, hi)):
            raise ValueError('task.reward.abnormal.workspace: min < max on every axis')
        box = {'min': list(lo), 'max': list(hi)}
    out = {'kind': kind,
           'abnormal': {'joint_vel_factor': number(abnormal['joint_vel_factor'], 'task.reward.abnormal.joint_vel_factor', positive=True),
                        'workspace': box,
                        'workspace_margin_m': number(abnormal['workspace_margin_m'], 'task.reward.abnormal.workspace_margin_m', nonnegative=True)}}
    fault = reward.get('fault', 'abnormal')
    if fault not in ('abnormal', 'truncate'):
        raise ValueError('task.reward.fault: abnormal or truncate')
    if fault == 'truncate':
        out['fault'] = fault
    if kind == 'terms':
        terms = {**DEFAULT_REWARD, **reward.get('terms', {})}
        if set(terms) != set(REWARD_TERMS):
            raise ValueError('task.reward.terms: weights for ' + ', '.join(REWARD_TERMS))
        out['terms'] = {k: number(terms[k], 'task.reward.terms.' + k, nonnegative=True) for k in REWARD_TERMS}
        if terms['time'] * max_episode_length >= abs(terms['abnormal']):
            raise ValueError('task.reward: time * max_episode_length must be less than abs(abnormal)')
        if terms['progress'] > 0:
            _progress_tolerances(definition['goal'])
    return out


def _statistics(value):
    """task.statistics: {object_hull: {radius_m, axis_m: [lowest, highest]}, stages: [names]}."""
    object_fields(value, {'object_hull', 'stages'}, 'task.statistics')
    hull = value.get('object_hull')
    object_fields(hull, {'radius_m', 'axis_m'}, 'task.statistics.object_hull')
    low, high = vector(hull.get('axis_m'), 2, 'task.statistics.object_hull.axis_m')
    if low >= high:
        raise ValueError('task.statistics.object_hull.axis_m: [lowest, highest] with lowest < highest')
    stages = _names(value.get('stages'), 'task.statistics.stages')
    if not stages:
        raise ValueError('task.statistics.stages: at least one name')
    return {'object_hull': {'radius_m': number(hull.get('radius_m'), 'task.statistics.object_hull.radius_m', positive=True),
                            'axis_m': [low, high]}, 'stages': stages}


def _task(value):
    object_fields(value, TASK_FIELDS, 'task')
    definition = value.get('definition')
    if not isinstance(definition, dict) or definition.get('schema') not in TASK_SCHEMAS:
        raise ValueError('task.definition: an ars.task.v1/v2 document')
    out = {'definition': definition,
           'dr_spec': None if value.get('dr_spec') is None else _sha256(value['dr_spec'], 'task.dr_spec'),
           'horizon_steps': _positive_int(value.get('horizon_steps'), 'task.horizon_steps'),
           'decimation': _positive_int(value.get('decimation', 1), 'task.decimation'), 'action': _action(value.get('action'))}
    observation = value.get('observation')
    object_fields(observation, {'actor', 'critic', 'cameras'}, 'task.observation')
    out['observation'] = {'actor': _side(observation.get('actor'), 'task.observation.actor', True),
                          'critic': _side(observation.get('critic'), 'task.observation.critic', False)}
    if observation.get('cameras') is not None:   # omitted when absent: existing task hashes stay
        out['observation']['cameras'] = _cameras(observation['cameras'])
    max_episode_length = -(-out['horizon_steps'] // out['decimation'])
    out['reward'] = _reward(value.get('reward', {}), definition, max_episode_length)
    if value.get('randomization') is not None:   # omitted when absent: existing task hashes stay
        from ars.base.contracts.learning.randomization import validate
        out['randomization'] = validate(value['randomization'])
    if value.get('statistics') is not None:   # omitted when absent: existing task hashes stay
        out['statistics'] = _statistics(value['statistics'])
    return out


def _range(value, name, default):
    value = default if value is None else value
    low, high = vector(value, 2, name)
    if low > high:
        raise ValueError(f'{name}: [low, high] with low <= high')
    return [low, high]


def _fixed_body_pose(value):
    """init_state.fixed_body_pose: [{bodies, carry, pivot_m, x_m, y_m, yaw_deg}]. Each entry moves its root bodies
    (fixed or hinged/sliding on the world, by body label or scene instance name) as one rigid group by a uniform
    planar offset and a yaw about pivot_m (default: the first body's origin) per world and episode; free bodies in
    carry (parts resting on the group) move with it in the reset rows."""
    if not isinstance(value, list) or not value:
        raise ValueError('init_state.fixed_body_pose: a non-empty list of entries')
    out = []
    for index, entry in enumerate(value):
        name = f'init_state.fixed_body_pose[{index}]'
        object_fields(entry, {'bodies', 'carry', 'pivot_m', 'x_m', 'y_m', 'yaw_deg'}, name)
        item = {'bodies': _names(entry.get('bodies'), name + '.bodies'),
                'carry': _names(entry.get('carry', []), name + '.carry') if entry.get('carry') else [],
                'pivot_m': None if entry.get('pivot_m') is None else list(vector(entry['pivot_m'], 2, name + '.pivot_m')),
                **{k: _range(entry.get(k), f'{name}.{k}', [0., 0.]) for k in ('x_m', 'y_m', 'yaw_deg')}}
        if not item['bodies']:
            raise ValueError(name + '.bodies: at least one body')
        out.append(item)
    return out


def _init_state(value):
    object_fields(value, {'reset_set', 'sampler', 'fixed_body_pose', 'exclude_start_success'}, 'init_state')
    sampler = value.get('sampler', DEFAULT_SAMPLER)
    if not isinstance(sampler, dict) or sampler.get('kind') not in ('sgs', 'uniform'):
        raise ValueError("init_state.sampler.kind must be 'sgs' or 'uniform'")
    if sampler['kind'] == 'uniform':
        object_fields(sampler, {'kind'}, 'init_state.sampler')
        out = {'kind': 'uniform'}
    else:
        sampler = {**DEFAULT_SAMPLER, **sampler}
        object_fields(sampler, set(DEFAULT_SAMPLER), 'init_state.sampler')
        t = number(sampler['t'], 'init_state.sampler.t', nonnegative=True)
        if t > 1.:
            raise ValueError('init_state.sampler.t is a success-rate target in [0, 1]')
        out = {'kind': 'sgs', 'H': _positive_int(sampler['H'], 'init_state.sampler.H'), 't': t,
               **{k: number(sampler[k], 'init_state.sampler.' + k, positive=True) for k in ('kappa', 'eps', 'T')}}
    out = {'reset_set': _sha256(value.get('reset_set'), 'init_state.reset_set'), 'sampler': out}
    if value.get('fixed_body_pose') is not None:   # omitted when absent: existing task hashes stay
        out['fixed_body_pose'] = _fixed_body_pose(value['fixed_body_pose'])
    if value.get('exclude_start_success') is not None:   # omitted when absent, as fixed_body_pose
        steps = value['exclude_start_success']
        if type(steps) is not int or steps < 0:
            raise ValueError('init_state.exclude_start_success: policy steps, a non-negative integer')
        out['exclude_start_success'] = steps
    return out


def _method(value):
    object_fields(value, {'kind', 'budget', 'config'}, 'method')
    if value.get('kind') not in METHODS:
        raise ValueError(f'method.kind must be one of {list(METHODS)}')
    budget = value.get('budget')
    object_fields(budget, {'iterations', 'gpu_hours', 'worlds'}, 'method.budget')
    # No ceiling on a run. iterations or gpu_hours null/omitted = no limit: train until stopped,
    # no wall-time stop.
    iterations, hours = budget.get('iterations'), budget.get('gpu_hours')
    config = value.get('config', {})
    if not isinstance(config, dict):
        raise ValueError('method.config: an object of overrides (the method checks it)')
    return {'kind': value['kind'],
            'budget': {'iterations': None if iterations is None else _positive_int(iterations, 'method.budget.iterations'),
                       'gpu_hours': None if hours is None else number(hours, 'method.budget.gpu_hours', positive=True),
                       'worlds': _positive_int(budget.get('worlds'), 'method.budget.worlds')},
            'config': json.loads(json.dumps(config, allow_nan=False))}


def validate_rl_task(value):
    """Normalised copy of an ars.rl-task.v3 document, or ValueError."""
    object_fields(value, FIELDS, 'rl task')
    if value.get('schema') != SCHEMA:
        raise ValueError(f'rl task schema must be {SCHEMA} (migrate older documents with tools/learning/migrate_rl_task.py)')
    return {'schema': SCHEMA, 'task': _task(value.get('task')), 'init_state': _init_state(value.get('init_state')),
            'method': _method(value.get('method'))}


def rl_task_sha256(value):
    """Content address of an RL task: the SHA-256 of its validated canonical JSON."""
    return hashlib.sha256(json.dumps(validate_rl_task(value), sort_keys=True, allow_nan=False).encode()).hexdigest()
