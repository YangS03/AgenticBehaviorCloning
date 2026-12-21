"""Policy session policy ars.agent-policy.v1 (docs/specs/agent-tiers.md, "Configuration of a policy tier session"): its action space and
the hard per-action caps; pure spec, no engine imports. The agent terminal (front.agent_terminal.backend.policy re-exports
this) and RL training (base.contracts.learning.rl_task, app.learning.tasks.goal.env) read the same document through ``check``.
Terminal joint absolute takes raw targets; RL absolute uses reset q_ref + scale*clamp(a, -1, 1) and RL delta the
previous joint_target + speed x policy period x clamp(a) (base.contracts.robots.control). joint.scale and
range_fraction are RL-only fields. joint.speed_fraction is the robot's share of its pack joint speeds for everyone who
drives it under this policy (a learned policy, its expert, a scripted controller; null: the scene robot's
speed_fraction, else DEFAULT_SPEED_FRACTION, in learning RL_SPEED_FRACTION); read it with ``speed_fraction(policy)``. Every joint, gripper ones
included, moves through the same control stack.

{"schema": "ars.agent-policy.v1", "robot": "<instance>", "action_space": "eef" | "joint",
 "eef": {"tcp": "default", "frame": "base" | "world" | "tcp", "mode": "delta" | "absolute",
         "max_translation_m": 0.02, "max_rotation_rad": 0.1, "workspace": {"min": [x, y, z], "max": [x, y, z]} | null},
 "joint": {"mode": "absolute" | "delta", "max_delta_rad": 0.05, "speed_fraction": 0.8 | null},
 "gripper": {"actuators": "from-robot" | [names], "range": "from-robot" | [lo, hi]},
 "controller": {"kp": null, "kd": null},
 "wait_steps": 0,
 "cameras": [],
 "lidars": []}

`arms` stands in for `robot` in an evaluated session that controls more than one arm: {"left": {"robot": "<instance>",
"tcp": "default", "effectors": [channels]}, "right": {...}}, two robots or two TCP frames of one robot. The other
fields hold for every arm; ``by_arm`` gives the one-arm policy of each.

`lidars` names the bound LiDARs (<robot>_<binding>_<stream>) a tier 3 session may scan; it is written only when
non-empty."""

SCHEMA = 'ars.agent-policy.v1'
WAIT_LIMIT = 1000
RESERVED_ARMS = {'duration_s', 'robot', 'arm', 'arms'}   # argument names of the tools beside the arms
# Hard caps no policy may exceed, whoever writes it (a file, the teacher): per-action limits.
CAPS = {('eef', 'max_translation_m'): .05, ('eef', 'max_rotation_rad'): .3, ('joint', 'max_delta_rad'): .2}
DEFAULTS = {
    'action_space': 'eef',
    'eef': {'tcp': 'default', 'frame': 'base', 'mode': 'delta', 'max_translation_m': .02, 'max_rotation_rad': .1, 'workspace': None},
    'joint': {'mode': 'absolute', 'max_delta_rad': .05},
    'gripper': {'actuators': 'from-robot', 'range': 'from-robot'},
    'controller': {'kp': None, 'kd': None},
    'wait_steps': 0,
    'cameras': [],
    'lidars': [],
    'allow_robot_model': True,
    'goal_progress': False,
}


def _number(value, name, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (positive and not value > 0):
        raise ValueError(f'policy {name} must be a {"positive " if positive else ""}number')
    return float(value)


def _capped(section, key, name):
    value, cap = _number(section[name], f'{key}.{name}'), CAPS[key, name]
    if value > cap:
        raise ValueError(f'policy {key}.{name} {value:g} exceeds the hard cap {cap:g}')
    return value


def _section(policy, key):
    value = policy.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f'policy {key} must be an object')
    extra = set(value) - set(DEFAULTS[key]) - ({'scale', 'range_fraction', 'speed_fraction'} if key == 'joint' else set())
    if extra:
        raise ValueError(f'policy {key}: unknown fields {sorted(extra)}')
    return {**DEFAULTS[key], **value}


def speed_fraction(policy):
    """joint.speed_fraction of a checked policy, or None (the scene robot's, else the default, applies)."""
    return (policy.get('joint') or {}).get('speed_fraction')


def _arms(policy):
    """The checked `arms` of a policy: {arm: {robot, tcp, effectors?}}."""
    value = policy['arms']
    if 'robot' in policy:
        raise ValueError('policy: give either robot or arms')
    if 'tcp' in (policy.get('eef') or {}) or (policy.get('gripper') or {}).get('actuators', 'from-robot') != 'from-robot':
        raise ValueError('policy with arms: name the tcp and the effectors in each arm, not in eef or gripper')
    if not isinstance(value, dict) or len(value) < 2:
        raise ValueError('policy arms must be an object of at least two arms, e.g. {"left": {...}, "right": {...}}')
    out = {}
    for name, row in value.items():
        if not isinstance(name, str) or not name.isidentifier() or name in RESERVED_ARMS:
            raise ValueError(f'policy arms: {name!r} is not a usable arm name (letters, digits and _; not {", ".join(sorted(RESERVED_ARMS))})')
        if not isinstance(row, dict) or set(row) - {'robot', 'tcp', 'effectors'} or not isinstance(row.get('robot'), str) or not row['robot']:
            raise ValueError(f'policy arms.{name} must be {{"robot": instance, "tcp": frame, "effectors": [channels]}}; only robot is required')
        row = {'robot': row['robot'], 'tcp': row.get('tcp', 'default'), **({'effectors': row['effectors']} if 'effectors' in row else {})}
        if not isinstance(row['tcp'], str) or not row['tcp']:
            raise ValueError(f'policy arms.{name}.tcp must be a TCP frame name')
        if 'effectors' in row and not (isinstance(row['effectors'], list) and all(isinstance(c, str) for c in row['effectors'])):
            raise ValueError(f'policy arms.{name}.effectors must be a list of gripper or hand channels')
        out[name] = row
    for name, row in out.items():
        frames = [other['tcp'] for other in out.values() if other['robot'] == row['robot']]
        if len(frames) > 1 and ('default' in frames or len(set(frames)) != len(frames)):
            raise ValueError(f'policy arms: the arms of robot {row["robot"]!r} must each name their own tcp frame, not default')
    return out


def by_arm(policy):
    """{arm: the one-arm policy of it}, or {None: policy} when the policy names one robot. An arm's policy says in
    `arm` which one it is, whether its robot has another arm (`shared`), and its effector channels."""
    if 'arms' not in policy:
        return {None: policy}
    used = [row['robot'] for row in policy['arms'].values()]
    rest = {k: v for k, v in policy.items() if k != 'arms'}
    return {name: {**rest, 'robot': row['robot'], 'eef': {**policy['eef'], 'tcp': row['tcp']},
                   'arm': dict(name=name, shared=used.count(row['robot']) > 1, effectors=row.get('effectors'))}
            for name, row in policy['arms'].items()}


def robots(policy):
    """The robot instances a checked policy controls, each once."""
    return list(dict.fromkeys(arm['robot'] for arm in by_arm(policy).values()))


def check(policy, arms=False):
    """The validated policy with defaults filled in; ValueError names the first problem. `arms`: whether the caller can
    drive several arms (evaluated sessions)."""
    if not isinstance(policy, dict):
        raise ValueError('policy must be a JSON object')
    extra = set(policy) - {'schema', 'robot', 'max_duration_s', *DEFAULTS} - ({'arms'} if arms else set())
    if extra:
        raise ValueError(f'policy: unknown fields {sorted(extra)}')
    if policy.get('schema') != SCHEMA:
        raise ValueError(f'policy schema must be {SCHEMA}')
    if 'arms' in policy:
        who = {'arms': _arms(policy)}
    else:
        robot = policy.get('robot')
        if not isinstance(robot, str) or not robot:
            raise ValueError('policy robot must be a robot instance name')
        who = {'robot': robot}
    out = {'schema': SCHEMA, **who, 'action_space': policy.get('action_space', DEFAULTS['action_space'])}
    if out['action_space'] not in ('eef', 'joint'):
        raise ValueError("policy action_space must be 'eef' or 'joint'")
    eef = _section(policy, 'eef')
    if not isinstance(eef['tcp'], str) or eef['frame'] not in ('base', 'world', 'tcp') or eef['mode'] not in ('delta', 'absolute'):
        raise ValueError("policy eef: tcp is a TCP name, frame 'base', 'world' or 'tcp', mode 'delta' or 'absolute'")
    eef['max_translation_m'] = _capped(eef, 'eef', 'max_translation_m')
    eef['max_rotation_rad'] = _capped(eef, 'eef', 'max_rotation_rad')
    box = eef['workspace']
    if box is not None:
        if not isinstance(box, dict) or set(box) != {'min', 'max'}:
            raise ValueError('policy eef.workspace is null or {min: [x, y, z], max: [x, y, z]}')
        lo, hi = ([_number(v, 'eef.workspace', False) for v in box[k]] if isinstance(box[k], list) and len(box[k]) == 3 else None
                  for k in ('min', 'max'))
        if lo is None or hi is None or any(a > b for a, b in zip(lo, hi)):
            raise ValueError('policy eef.workspace min/max are three numbers each, min <= max')
        eef['workspace'] = {'min': lo, 'max': hi}
    joint = _section(policy, 'joint')
    if joint['mode'] not in ('absolute', 'delta'):
        raise ValueError("policy joint.mode must be 'absolute' or 'delta'")
    joint['max_delta_rad'] = _capped(joint, 'joint', 'max_delta_rad')
    if 'scale' in joint and joint['scale'] is not None:
        if not isinstance(joint['scale'], list) or not joint['scale']:
            raise ValueError('policy joint.scale must be a nonempty per-joint list or null')
        joint['scale'] = [_number(v, 'joint.scale') for v in joint['scale']]
    if 'range_fraction' in joint:
        joint['range_fraction'] = _number(joint['range_fraction'], 'joint.range_fraction')
        if joint['range_fraction'] > 1.:
            raise ValueError('policy joint.range_fraction must be in (0, 1]')
    if joint.get('speed_fraction') is not None:  # the range of base.contracts.robots.control.speed_fraction
        joint['speed_fraction'] = _number(joint['speed_fraction'], 'joint.speed_fraction')
        if joint['speed_fraction'] > 1.:
            raise ValueError('policy joint.speed_fraction must be in (0, 1]')
    gripper = _section(policy, 'gripper')
    if gripper['actuators'] != 'from-robot' and not (isinstance(gripper['actuators'], list) and all(isinstance(a, str) for a in gripper['actuators'])):
        raise ValueError("policy gripper.actuators is 'from-robot' or a list of actuator names")
    if gripper['range'] != 'from-robot':
        span = gripper['range']
        if not (isinstance(span, list) and len(span) == 2 and _number(span[0], 'gripper.range', False) <= _number(span[1], 'gripper.range', False)):
            raise ValueError("policy gripper.range is 'from-robot' or [lo, hi]")
    controller = _section(policy, 'controller')
    if controller['kp'] is not None or controller['kd'] is not None:
        # Needs a worker command that overrides servo gains per actuator (plan T4 follow-up); not there yet.
        raise ValueError('policy controller.kp/kd overrides are not supported yet; leave them null (the model\'s own servo gains)')
    wait = policy.get('wait_steps', 0)
    if type(wait) is not int or not 0 <= wait <= WAIT_LIMIT:
        raise ValueError(f'policy wait_steps must be an integer in 0..{WAIT_LIMIT}')
    if 'max_duration_s' in policy:
        maximum = _number(policy['max_duration_s'], 'max_duration_s')
        if maximum > 60:
            raise ValueError('policy max_duration_s exceeds 60 seconds')
        out['max_duration_s'] = maximum
    if 'goal_progress' in policy:
        if type(policy['goal_progress']) is not bool:
            raise ValueError('policy goal_progress must be a boolean')
        if policy['goal_progress']:
            out['goal_progress'] = True
    allow_robot_model = policy.get('allow_robot_model', DEFAULTS['allow_robot_model'])
    if type(allow_robot_model) is not bool:
        raise ValueError('policy allow_robot_model must be a boolean')
    if not allow_robot_model:
        out['allow_robot_model'] = False
    cameras = policy.get('cameras', [])
    if not isinstance(cameras, list) or any(not isinstance(name, str) or not name for name in cameras):
        raise ValueError('policy cameras must be a list of designated camera names')
    if len(set(cameras)) != len(cameras):
        raise ValueError('policy cameras contains duplicate names')
    lidars = policy.get('lidars', [])
    if not isinstance(lidars, list) or any(not isinstance(name, str) or not name for name in lidars):
        raise ValueError('policy lidars must be a list of bound LiDAR names (<robot>_<binding>_<stream>)')
    if len(set(lidars)) != len(lidars):
        raise ValueError('policy lidars contains duplicate names')
    if lidars:
        out['lidars'] = lidars
    if 'arms' in out:
        eef.pop('tcp')
    out.update(eef=eef, joint=joint, gripper=gripper, controller=controller, wait_steps=wait, cameras=cameras)
    return out
