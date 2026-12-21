"""Rewrite ars.rl-task.v1/v2 documents (full rl-tasks such as a run's rl_task.json, or learning specs without task and
reset_set) as ars.rl-task.v3, keeping what they train:

    python tools/learning/migrate_rl_task.py FILE [FILE ...]          # rewrite in place
    python tools/learning/migrate_rl_task.py --check FILE [FILE ...]  # exit 1 if any file is not v3

The defaults the old schema filled in implicitly become explicit:
- v2: the absolute-joint observation field ``action.reference`` (v2 appended it to both sides; v3 does not).
- v1: its reward weights (progress and time off) and its PPO table (``method.config``).
- both: ``reward.kind`` 'terms' (the weight table was their only reward; v3 defaults to kind 'sgs').
- both: the control stack (base.contracts.robots.control) has no joint filter and no gripper mode (every joint, the
  gripper's included, is a linear joint_target action), so ``joint.filter_alpha`` and ``gripper.mode`` are dropped.
v3 reads none of the old schemas (base.contracts.learning.rl_task).
"""
import copy
import json
import sys
from pathlib import Path

V1, V2, V3 = 'ars.rl-task.v1', 'ars.rl-task.v2', 'ars.rl-task.v3'
V1_REWARD = {'success': 1., 'dist_to_goal': .1, 'reach': .1, 'action_l2': 1e-4, 'action_rate': 1e-3, 'joint_vel': 1e-2,
             'abnormal': 100., 'progress': 0., 'time': 0.}
# DEFAULT_PPO of v1 where it differs from the v2/v3 table (app.learning.ppo.runner.DEFAULT_PPO).
V1_PPO = {'num_steps_per_env': 24, 'policy': {'actor_hidden_dims': [256, 128, 64], 'critic_hidden_dims': [256, 128, 64]},
          'algorithm': {'learning_rate': 1e-3, 'entropy_coef': .001}}
TASK_KEYS = ('dr_spec', 'horizon_steps', 'decimation', 'action', 'observation', 'reward')


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else copy.deepcopy(value)
    return out


def migrate(doc):
    """The v3 form of a v1/v2 rl-task or learning spec (a v3 document is returned unchanged)."""
    schema = doc.get('schema', V2)  # a learning spec without schema was v2
    if schema == V3:
        return doc
    if schema not in (V1, V2):
        raise ValueError(f'not an rl-task: schema {schema!r}')
    doc = copy.deepcopy(doc)
    action, observation = doc.get('action', {}), doc.get('observation', {})
    reward = doc.get('reward', {})
    if schema == V1:
        reward = {**reward, 'terms': {**V1_REWARD, **reward.get('terms', {})}}
    else:
        mode = action.get('arm', {'mode': action.get('joint', {}).get('mode', 'absolute')})['mode']
        if action.get('action_space') == 'joint' and mode == 'absolute':
            for side in observation.values():
                if 'action.reference' not in side.get('fields', []):
                    side.setdefault('fields', []).append('action.reference')
    doc['reward'] = {'kind': 'terms', **reward}
    action.get('joint', {}).pop('filter_alpha', None)
    action.get('gripper', {}).pop('mode', None)
    task = {k: doc[k] for k in TASK_KEYS if k in doc}
    if 'task' in doc:
        task = {'definition': doc['task'], **task}
    init_state = {k: doc[k] for k in ('reset_set',) if k in doc}
    if 'sampler' in doc:
        init_state['sampler'] = doc['sampler']
    config = doc.get('ppo', {})
    if schema == V1:
        config = _merge(V1_PPO, config)
    method = {'kind': 'ppo', 'budget': doc.get('budget')}
    if config:
        method['config'] = config
    return {'schema': V3, 'task': task, 'init_state': init_state, 'method': method}


def dumps(value, indent=0, width=120):
    """JSON with one key per line at the top levels and short objects/arrays kept on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, (dict, list)) or len(flat) + indent <= width and indent > 1:
        return flat
    pad, nl = ' ' * (indent + 1), '\n'
    if isinstance(value, list):
        items = [pad + dumps(v, indent + 1, width) for v in value]
        return '[' + nl + (',' + nl).join(items) + nl + ' ' * indent + ']'
    items = [pad + json.dumps(k) + ': ' + dumps(v, indent + 1, width) for k, v in value.items()]
    return '{' + nl + (',' + nl).join(items) + nl + ' ' * indent + '}'


def main(argv):
    check = argv[:1] == ['--check']
    stale = []
    for name in argv[1:] if check else argv:
        path = Path(name)
        doc = json.loads(path.read_text(encoding='utf-8'))
        new = migrate(doc)
        if new is doc:
            continue
        stale.append(name)
        if not check:
            path.write_text(dumps(new) + '\n', encoding='utf-8')
    print(('stale: ' if check else 'migrated: ') + (', '.join(stale) or 'none'))
    return 1 if check and stale else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
