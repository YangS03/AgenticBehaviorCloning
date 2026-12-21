"""The controller record of a robot pack, `controller.json`: how the real device controls and protects its motors.

One file per pack, schema `ars.motor-controller.v2`. FIELDS below is the only definition of the sections, their units,
their meaning and of what the simulation does with each number; the validator, the commented template
(content/robots/controller.template.json) and the generated README section are all made from it.

A number is a row:

    {"value": 0.8272, "unit": "N*m", "source": "readback", "level": "firmware"}
    {"value": {"thumb": 0.6, "index_mcp": 0.8}, ...}          per joint or per group of joints ("*" = all others)

`source` is a key of the file's `sources` or the citation itself. LEVELS says how good the evidence is; `estimated` and
`fitted` rows carry a `range`. Optional: `range` [low, high], `version` (hardware or firmware it holds for), `note`.
A value nobody knows is not written: it goes to `not_published` with what the simulation does instead.

Units are written for hinge joints; a slide joint takes N for N*m and m for rad (`linear`). Joint keys are the joint
names of the pack's model. One file describes one built variant (hardware, supply voltage); other variants go into notes.
A composed robot holds the records of its parts under `parts`, each
with its joint name prefix.

A scene chooses a mode with the robot field `controller_mode` (chosen_mode): the gains of that mode replace the servo of
the pack model when the robot is prepared. Without the field the pack model runs as it is, which is `default_mode` with the
rows of `simulation` before it. `recommended_mode` {name, reason, other: [{mode, when}]} is our advice for new scenes: the mode
of the real robot (recommendation). `name` is a mode a scene can choose, or exactly the value of `default_mode` (also when that
is an object keyed by groups) if the pack already runs like the real robot; the table of all robots in content/robots/README.md is made from it.
"""
from dataclasses import dataclass
from pathlib import Path

from ars.base.contracts.validate import number, object_fields, read_json

SCHEMA = 'ars.motor-controller.v2'
FILE = 'controller.json'

LEVELS = {
    'datasheet': 'published by the maker (document or web page)',
    'firmware': 'read from the device, its firmware, SDK or official code',
    'measured': 'measured on the real device',
    'derived': 'computed from other rows; the source says how',
    'fitted': 'fitted to recordings of the real device',
    'estimated': 'our estimate or a value of a similar motor',
    'chosen': 'a choice of the pack model, not a fact of the device (only in `simulation`)',
}
UNCERTAIN = ('fitted', 'estimated')

# What the simulation does with a field.
MODEL = 'model'    # it is in the pack's model.xml, `ars robots controller` compares the two
STACK = 'stack'    # the control stack uses it always
MOTOR = 'motor'    # the control stack uses it when the scene switches the motor model on
NO = ''            # a record for people and agents only
USED = {MODEL: 'yes, in model.xml', STACK: 'yes', MOTOR: 'yes, with motor_model on', NO: 'no'}

KINDS = ('mit_pd', 'position_servo', 'velocity_servo', 'torque', 'joint_impedance', 'cartesian_impedance', 'register_servo',
         'gripper_force_speed', 'base_velocity')

# section -> field -> (value type, unit, used, meaning). Types: number, flag, text, list, span ([low, high], null = open).
FIELDS = {
    'timing': {
        'command_hz': ('number', 'Hz', NO, 'highest command rate the device accepts'),
        'command_min_hz': ('number', 'Hz', NO, 'lowest command rate that keeps the device running'),
        'inner_loop_hz': ('number', 'Hz', NO, 'rate of the control loop inside the drive'),
        'feedback_hz': ('number', 'Hz', NO, 'rate of the state feedback'),
        'latency_s': ('number', 's', NO, 'command to motor delay'),
        'interpolation': ('text', '', NO, 'what the device does between two commands'),
        'command_filter': ('text', '', NO, 'filter on the command: type and cutoff'),
        'command_resolution': ('text', '', NO, 'quantisation of the command'),
        'feedback_resolution': ('text', '', NO, 'quantisation of the feedback'),
        'watchdog_s': ('number', 's', NO, 'time without a command after which the device acts by itself'),
        'watchdog_action': ('text', '', NO, 'what it does then: hold, zero torque or damping'),
    },
    'limits': {
        'speed': ('number', 'rad/s', MODEL, 'largest joint speed without load (part.json max_speed)'),
        'torque': ('number', 'N*m', MODEL, 'joint torque at which the default mode cuts (actuator force range); what the '
                   'motor alone could give is motors.peak_torque'),
        'torque_continuous': ('number', 'N*m', NO, 'torque limit of the gain set the maker names for long holding. It is a '
                              'setting, not the rated continuous torque of the motor: that is motors.rated_torque'),
        'torque_rate': ('number', 'N*m/s', NO, 'largest change of the torque command'),
        'acceleration': ('number', 'rad/s^2', NO, 'acceleration limit inside the drive'),
        'jerk': ('number', 'rad/s^3', NO, 'jerk limit inside the drive'),
        'command_speed': ('number', 'rad/s', NO, 'largest speed of the target; the device or its SDK moves a faster target slower'),
    },
    'compensation': {
        'gravity': ('text', '', NO, 'who holds the weight: device, host or nobody'),
        'gravity_factor': ('number', '1', STACK, 'factor on the gravity torque the controller adds'),
        'coulomb_friction': ('number', 'N*m', NO, 'friction torque the controller compensates'),
        'viscous_friction': ('number', 'N*m*s/rad', NO, 'speed-dependent friction the controller compensates'),
        'payload': ('text', '', NO, 'payload setting'),
    },
    'motors': {
        'type': ('text', '', NO, 'motor type or part number'),
        'gear_ratio': ('number', '1', NO, 'motor turns per joint turn'),
        'torque_per_ampere': ('number', 'N*m/A', MOTOR, 'joint torque per ampere of motor current (after the gear)'),
        'max_current': ('number', 'A', MOTOR, 'largest current the firmware lets through'),
        'continuous_current': ('number', 'A', NO, 'limits.torque_continuous as a current: the setting for long holding, not '
                               'the rated current of the motor (rated_current)'),
        'rated_torque': ('number', 'N*m', NO, 'rated continuous torque of the motor data sheet, at the joint'),
        'rated_current': ('number', 'A', NO, 'rated continuous current of the motor data sheet'),
        'peak_torque': ('number', 'N*m', NO, 'peak or stall torque of the motor data sheet, at the joint'),
        'peak_current': ('number', 'A', NO, 'peak or stall current of the motor data sheet'),
        'no_load_speed': ('number', 'rad/s', NO, 'no-load speed of the motor data sheet, at the joint'),
        'resistance': ('number', 'ohm', MOTOR, 'heat per current squared: winding and driver together'),
        'supply_voltage': ('number', 'V', NO, 'supply voltage the speeds hold for'),
        'rotor_inertia': ('number', 'kg*m^2', MODEL, 'rotor inertia at the joint (armature)'),
        'joint_friction': ('number', 'N*m', MODEL, 'dry friction of the joint (frictionloss)'),
        'viscous_friction': ('number', 'N*m*s/rad', MODEL, 'friction that grows with speed (joint damping)'),
    },
    'thermal': {
        'sensor': ('text', '', NO, 'where the reported temperature is measured'),
        'idle_temperature': ('number', 'degC', MOTOR, 'steady temperature when switched on and without load; the start '
                             'temperature of a scene'),
        'ambient': ('number', 'degC', MOTOR, 'room temperature the idle temperature holds for'),
        'heat_capacity': ('number', 'J/K', MOTOR, 'heat that warms one joint by one degree'),
        'to_body': ('number', 'K/W', MOTOR, 'thermal resistance from the joint to the body it sits in'),
        'neighbour_share': ('number', '1', MOTOR, 'part of the heat of a joint that goes straight into each neighbour'),
        'body_heat_capacity': ('number', 'J/K', MOTOR, 'heat that warms the shared body by one degree'),
        'body_to_ambient': ('number', 'K/W', MOTOR, 'thermal resistance from the shared body to the room'),
        'winding_heat_capacity': ('number', 'J/K', MOTOR, 'the same for the copper alone'),
        'winding_to_joint': ('number', 'K/W', MOTOR, 'thermal resistance from the copper to the sensor'),
        'continuous_power': ('number', 'W', NO, 'input power the whole device can carry for ever'),
        'idle_power': ('number', 'W', NO, 'input power without load'),
    },
    'protection': {
        'warning': ('number', 'degC', MOTOR, 'the device warns above this'),
        'warning_clear': ('number', 'degC', MOTOR, 'and stops warning below this'),
        'derating_start': ('number', 'degC', MOTOR, 'above this the allowed current falls linearly'),
        'derating_end': ('number', 'degC', MOTOR, 'down to derated_current here'),
        'derated_current': ('number', 'A', MOTOR, 'current that is left at derating_end and above'),
        'fault': ('number', 'degC', MOTOR, 'the joint stops above this'),
        'fault_clear': ('number', 'degC', MOTOR, 'the fault clears below this'),
        'enable_after_fault': ('flag', '', MOTOR, 'true: the user must enable the joint again after a fault'),
        'overcurrent': ('text', '', NO, 'the overcurrent rule'),
        'overcurrent_limit': ('number', 'A', NO, 'motor current that trips it'),
        'supply_range': ('span', 'V', NO, 'supply voltages outside of which the device stops'),
        'collision_torque': ('number', 'N*m', NO, 'the device stops when the joint torque is this far from the expected one'),
    },
    'base': {
        'forward_speed': ('number', 'm/s', NO, 'largest forward speed of a mobile base'),
        'side_speed': ('number', 'm/s', NO, 'largest sideways speed; 0 for a base that cannot'),
        'turn_speed': ('number', 'rad/s', NO, 'largest turning speed'),
        'forward_acceleration': ('number', 'm/s^2', NO, 'limit of the forward acceleration'),
        'side_acceleration': ('number', 'm/s^2', NO, 'limit of the sideways acceleration'),
        'turn_acceleration': ('number', 'rad/s^2', NO, 'limit of the turning acceleration'),
        'wheel_radius': ('number', 'm', NO, 'wheel radius the drive computes with'),
        'wheel_distance': ('number', 'm', NO, 'distance of the left and right wheels the drive computes with'),
    },
    'signals': {
        'current': ('flag', '', MOTOR, 'the device reports the motor current'),
        'temperature': ('flag', '', MOTOR, 'the device reports a temperature per joint'),
        'current_limited': ('flag', '', MOTOR, 'the device reports that the current limit cuts the torque'),
        'enabled': ('flag', '', MOTOR, 'the device reports whether a joint is enabled'),
        'error_code': ('flag', '', MOTOR, 'the device reports error codes'),
        'rate_hz': ('number', 'Hz', MOTOR, 'rate of these signals'),
        'torque': ('flag', '', NO, 'the device reports a joint torque'),
        'torque_error': ('text', '', NO, 'how wrong the reported torque can be'),
    },
}

# One control mode: `kind`, `law`, and any of these rows.
MODE_FIELDS = {
    'kp': ('number', 'N*m/rad', MODEL, 'position gain the pack uses'),
    'kd': ('number', 'N*m*s/rad', MODEL, 'speed gain the pack uses'),
    'ki': ('number', 'N*m/(rad*s)', MODEL, 'integral gain of the position loop'),
    'integral_limit': ('number', 'N*m', MODEL, 'largest torque of the integral part'),
    'viscous_friction': ('number', 'N*m*s/rad', MODEL, 'joint damping of the model in this mode, when it differs from the default: a '
                         'pack model may hold a speed limit or a stabiliser there'),
    'torque': ('number', 'N*m', MODEL, 'largest actuator torque in this mode, when it differs from limits.torque'),
    'holds_weight': ('flag', '', STACK, 'the controller holds the weight of the links and of the tool in this mode: the model gets full '
                     'gravity compensation from the first joint of the mode on, also where the pack model has none'),
    'kp_power_on': ('number', 'N*m/rad', NO, 'position gain after power on'),
    'kd_power_on': ('number', 'N*m*s/rad', NO, 'speed gain after power on'),
    'kp_range': ('span', 'N*m/rad', NO, 'position gains the device accepts'),
    'kd_range': ('span', 'N*m*s/rad', NO, 'speed gains the device accepts'),
    'kp_start': ('span', 'N*m/rad', NO, 'position gains the maker proposes to start tuning from'),
    'kd_start': ('span', 'N*m*s/rad', NO, 'speed gains the maker proposes to start tuning from'),
    'target_speed': ('text', '', NO, 'the speed target of the law: zero or commanded'),
    'torque_feedforward': ('text', '', NO, 'the feed-forward torque of the law'),
    'integral': ('flag', '', NO, 'the loop has an integral part and pushes to the limit when blocked'),
    'bandwidth_hz': ('number', 'Hz', NO, 'bandwidth of the position loop'),
    'tracking_delay_s': ('number', 's', NO, 'time the joint lags behind the target'),
    'steady_state_error': ('number', 'rad', NO, 'position error at rest'),
    'command_low_pass_hz': ('number', 'Hz', NO, 'cutoff of the filter on the position command'),
    'lookahead_s': ('number', 's', NO, 'lookahead time of a servo command'),
    'lookahead_range': ('span', 's', NO, 'lookahead times the device accepts'),
    'gain': ('number', '1', NO, 'gain setting without a physical unit; its meaning is not published'),
    'gain_range': ('span', '1', NO, 'gain settings the device accepts'),
    'profile_speed': ('number', 'rad/s', NO, 'speed of the profile the drive makes from a target; 0 = no profile'),
    'profile_acceleration': ('number', 'rad/s^2', NO, 'acceleration of that profile'),
    'stiffness': ('list', '', NO, 'Cartesian stiffness: 3 x N/m, 3 x N*m/rad'),
    'damping': ('list', '', NO, 'Cartesian damping: 3 x N*s/m, 3 x N*m*s/rad'),
    'damping_ratio': ('number', '1', NO, 'damping ratio, when the device takes this and not kd'),
    'wrench_limit': ('list', '', NO, 'Cartesian limits: 3 x N, 3 x N*m'),
    'registers': ('list', '', NO, 'raw drive settings as [name, value]; kp, kd and ki are the same numbers in physical units, '
                  'level derived, with the conversion as source. Say in the note which registers it leaves out'),
    'torque_fraction': ('span', '1', NO, 'part of the torque limit the maker proposes for this mode'),
    'force_range': ('span', 'N', NO, 'gripper force that can be set'),
    'speed_range': ('span', 'm/s', NO, 'gripper speed that can be set'),
    'contact_force': ('number', 'N', NO, 'force at which the gripper counts something as an object'),
    'width_tolerance': ('span', 'm', NO, 'widths around the wanted one that count as a successful grasp'),
    'stroke': ('number', 'm', NO, 'gripper stroke'),
    'stops_on_contact': ('flag', '', NO, 'the gripper stops when it feels an object'),
    'holds_force_after_stop': ('flag', '', NO, 'and keeps pressing then'),
    'self_locking': ('flag', '', NO, 'it cannot be pushed open without power'),
    'coupling': ('text', '', NO, 'how its joints move together'),
}
# A named gain set of the maker, relative to the mode's kp and kd and to limits.torque.
PROFILE_FIELDS = {
    'kp_factor': ('number', '1', NO, 'times kp'),
    'kd_factor': ('number', '1', NO, 'times kd'),
    'torque_fraction': ('number', '1', NO, 'part of limits.torque set as the torque limit'),
}

SEVERITIES = ('info', 'warning', 'stop', 'fatal')
CODE_FIELDS = ('code', 'name', 'severity', 'text', 'recovery', 'simulated', 'source')
# `simulation`: numbers of the pack model that differ from the device rows on purpose, or that the maker does not publish.
# For the comparison with model.xml they win over the rows of the default mode and of the sections.
SIMULATION_FIELDS = {f: spec for table in (MODE_FIELDS, FIELDS['limits'], FIELDS['motors']) for f, spec in table.items()
                     if spec[2] == MODEL and f != 'speed'}
TOP = ('schema', 'device', 'sources', 'groups', 'neighbours', 'default_mode', 'recommended_mode', 'policy_mode', 'simulated_as', 'simulation', 'modes',
       *FIELDS, 'codes', 'not_modelled', 'not_published')
ROW = ('value', 'unit', 'source', 'level', 'range', 'version', 'note')

# The simulated motor needs these rows; without one of them the pack cannot switch the motor model on.
MOTOR_NEEDS = {
    'motors': ('torque_per_ampere', 'max_current', 'resistance'),
    'thermal': ('idle_temperature', 'ambient', 'heat_capacity', 'to_body', 'body_heat_capacity', 'body_to_ambient'),
    'protection': ('fault', 'fault_clear'),
}


def linear(unit):
    """The unit of the same field for a slide joint: N for N*m, m for rad, kg for kg*m^2."""
    return unit.replace('kg*m^2', 'kg').replace('N*m', 'N').replace('rad', 'm')


def _check_value(value, kind, where):
    if kind == 'number':
        number(value, where)
    elif kind == 'flag' and type(value) is not bool:
        raise ValueError(f'{where}: expected true or false')
    elif kind == 'text' and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f'{where}: expected text')
    elif kind == 'list' and not isinstance(value, list):
        raise ValueError(f'{where}: expected a list')
    elif kind == 'span':
        if not isinstance(value, list) or len(value) != 2 or all(v is None for v in value):
            raise ValueError(f'{where}: expected [low, high]; null = no limit published')
        low, high = value
        for v in value:
            if v is not None:
                number(v, where)
        if low is not None and high is not None and low > high:
            raise ValueError(f'{where}: low is above high')


def expand(value, joints, groups, where='value'):
    """{joint: value} of a row value: one for all, or an object keyed by joints, groups and '*' (joint before group
    before '*'). Joints nobody names are absent."""
    if not isinstance(value, dict):
        return {j: value for j in joints}
    unknown = [k for k in value if k != '*' and k not in groups and k not in joints]
    if unknown:
        raise ValueError(f'{where}: {unknown} are neither joints nor groups of this file')
    result = {j: value['*'] for j in joints} if '*' in value else {}
    named = {}
    for group, item in value.items():
        for joint in groups.get(group, ()):
            if joint in named:
                raise ValueError(f'{where}: {joint} is in the groups {named[joint]} and {group}')
            named[joint] = group
            result[joint] = item
    result.update({j: v for j, v in value.items() if j in joints})
    return {j: result[j] for j in joints if j in result}


def _check_row(row, spec, joints, groups, sources, where, problems):
    kind, unit, _, _ = spec
    try:
        object_fields(row, ROW, where)
        if 'value' not in row:
            raise ValueError(f'{where}: no value; an unknown value goes to not_published')
        if row.get('unit', '') not in (unit, linear(unit)):
            raise ValueError(f'{where}: unit {row.get("unit", "")!r}, expected {unit!r}')
        if row.get('level') not in LEVELS or (row['level'] == 'chosen' and not where.startswith('simulation.')):
            raise ValueError(f'{where}: level {row.get("level")!r} is not one of {list(LEVELS)}')
        source = row.get('source')
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'{where}: no source')
        if source not in sources and ' ' not in source and '/' not in source:
            raise ValueError(f'{where}: source {source!r} is not in sources')
        values = expand(row['value'], joints, groups, where)
        if isinstance(row['value'], dict) and len(values) < len(joints) and 'note' not in row:
            raise ValueError(f'{where}: no value for {[j for j in joints if j not in values]}; say why in note')
        for joint, value in values.items():
            _check_value(value, kind, f'{where} {joint}' if isinstance(row['value'], dict) else where)
        span = row.get('range')
        if span is None:
            if row['level'] in UNCERTAIN and kind == 'number':
                raise ValueError(f'{where}: a {row["level"]} value needs its range')
        else:
            _check_value(span, 'span', where + ' range')
            low, high = span
            if kind == 'number':
                outside = [j for j, v in values.items() if (low is not None and v < low) or (high is not None and v > high)]
                if outside:
                    raise ValueError(f'{where}: value outside its range {span} ({outside[:3]})')
    except ValueError as exc:
        problems.append(str(exc))


def problems_of(data, joints):
    """Every problem of a record of a device with these joints, as text; [] when it is right."""
    if data.get('schema') != SCHEMA:
        return [f'schema {data.get("schema")!r}, expected {SCHEMA!r}']
    if 'parts' in data:
        problems = []
        for i, (part, own) in enumerate(zip(data['parts'], _owned(data, joints))):
            if part['controller'] is not None:
                problems += [f'parts[{i}]: {p}' for p in problems_of(part['controller'], [j[len(part['prefix']):] for j in own])]
        return problems
    problems = [f'unknown field {k!r}' for k in data if k not in TOP]
    problems += [f'{k} is missing' for k in ('device', 'sources', 'default_mode', 'modes', 'simulated_as', 'not_published') if k not in data]
    if problems:
        return problems
    joints, sources, groups = list(joints), data['sources'], data.get('groups', {})
    if missing := [k for k in ('name', 'hardware', 'firmware') if not data['device'].get(k)]:
        problems.append(f'device: no {missing}')
    problems += [f'sources.{name}: expected {{url, note}}' for name, source in sources.items() if not isinstance(source, dict)]
    for name, members in groups.items():
        if name in joints or name == '*':
            problems.append(f'groups: {name!r} is also a joint name')
        strangers = [j for j in members if j not in joints]
        if strangers:
            problems.append(f'groups.{name}: no such joints {strangers}')
    for pair in data.get('neighbours', ()):
        if len(pair) != 2 or any(j not in joints for j in pair):
            problems.append(f'neighbours: {pair} is not a pair of joints')

    def rows(table, spec, where, skip=()):
        for name, row in table.items():
            if name in skip:
                continue
            if name not in spec:
                problems.append(f'{where}.{name}: unknown field, known: {sorted(spec)}')
            else:
                _check_row(row, spec[name], joints, groups, sources, f'{where}.{name}', problems)
    for section, spec in (*FIELDS.items(), ('simulation', SIMULATION_FIELDS)):
        rows(data.get(section, {}), spec, section)
    for name, mode in data['modes'].items():
        if mode.get('kind') not in KINDS:
            problems.append(f'modes.{name}: kind {mode.get("kind")!r} is not one of {list(KINDS)}')
        if not mode.get('law'):
            problems.append(f'modes.{name}: no law, the equation of the mode')
        rows(mode, MODE_FIELDS, f'modes.{name}', skip=('kind', 'law', 'profiles', 'note'))
        for title, profile in mode.get('profiles', {}).items():
            rows(profile, PROFILE_FIELDS, f'modes.{name}.profiles.{title}', skip=('use',))
    for key in ('default_mode', 'policy_mode'):
        if key in data:
            try:
                strange = set(expand(data[key], joints, groups, key).values()) - set(data['modes'])
            except ValueError as exc:
                problems.append(str(exc))
            else:
                problems += [f'{key}: {name!r} is not in modes' for name in sorted(strange)]
    if 'recommended_mode' in data and not problems:
        problems += _recommendation_problems(data, joints)
    codes = [c.get('code') for c in data.get('codes', ())]
    if len(set(codes)) != len(codes):
        problems.append('codes: a code appears twice')
    for i, code in enumerate(data.get('codes', ())):
        strange = set(code) ^ set(CODE_FIELDS)
        if strange or code['severity'] not in SEVERITIES or type(code['code']) is not int:
            problems.append(f'codes[{i}]: needs exactly {list(CODE_FIELDS)}, an integer code and a severity of {list(SEVERITIES)}')
    for i, item in enumerate(data['not_published']):
        if set(item) != {'what', 'instead'}:
            problems.append(f'not_published[{i}]: needs what and instead')
    return problems


def _recommendation_problems(data, joints):
    row, known = data['recommended_mode'], selectable_modes(data, joints)
    if not isinstance(row, dict) or set(row) - {'name', 'reason', 'other'} or not row.get('name') or not row.get('reason'):
        return ['recommended_mode: expected {name, reason, other}']
    problems = []
    if row['name'] != data['default_mode'] and row['name'] not in known:
        problems.append(f'recommended_mode: a scene cannot choose {row["name"]!r}; ' + _offer(known))
    for other in row.get('other', []):
        if not isinstance(other, dict) or set(other) != {'mode', 'when'} or other['mode'] not in known:
            problems.append(f'recommended_mode.other: expected {{mode, when}} with a mode a scene can choose, not {other!r}; ' + _offer(known))
    return problems


def recommendation(data):
    """What we recommend for new scenes: {mode: the `controller_mode` to write, None when the default mode is it; name, reason,
    other: [{mode, when}], estimated: [the rows of that mode that are our estimate or choice]}; None for a record without one, and for a
    composed robot {part prefix: recommendation} of the parts that have one."""
    if 'parts' in data:
        return {p['prefix']: row for p in data['parts'] if p['controller'] and (row := recommendation(p['controller']))} or None
    if (row := data.get('recommended_mode')) is None:
        return None
    names, default = ({*v.values()} if isinstance(v, dict) else {v} for v in (row['name'], data['default_mode']))
    default = names <= default
    used = [data['modes'][m] for m in sorted(names)] + ([data.get('simulation', {})] if default else [])
    estimated = [f for table in used for f, r in table.items() if isinstance(r, dict) and r.get('level') in ('estimated', 'chosen')
                 and {**MODE_FIELDS, **SIMULATION_FIELDS}[f][2] in (MODEL, STACK)]
    return dict(mode=None if default else row['name'], name=row['name'], reason=row['reason'], other=row.get('other', []),
                estimated=list(dict.fromkeys(estimated)))


def scene_choice(data):
    """The `controller_mode` a tool writes for a robot it newly puts into a scene: the recommended mode, part by part for a
    composed robot; None when the pack recommends none, or runs the right mode of each joint group by itself."""
    if 'parts' in data:
        return {p['prefix']: name for p in data['parts'] if p['controller'] and (name := scene_choice(p['controller']))} or None
    name = data.get('recommended_mode', {}).get('name')
    return name if isinstance(name, str) else None


def default_modes(data, joints):
    """{joint: name of its default mode}: one mode for all, or an object keyed by joints and groups (arm and gripper)."""
    return expand(data['default_mode'], list(joints), data.get('groups', {}), 'default_mode')


def modelled(data, joints):
    """{field: {joint: value}} of what the pack model must hold: the device's rows, `simulation` before them."""
    joints, groups, result = list(joints), data.get('groups', {}), {}
    modes = default_modes(data, joints)
    for field, (_, _, used, _) in MODE_FIELDS.items():
        if used == MODEL:
            for joint, name in modes.items():
                if field in data['modes'][name]:
                    values = expand(data['modes'][name][field]['value'], joints, groups, field)
                    if joint in values:
                        result.setdefault(field, {})[joint] = values[joint]
    for section, spec in FIELDS.items():
        for field, (_, _, used, _) in spec.items():
            if used == MODEL and field in data.get(section, {}):
                result[field] = expand(data[section][field]['value'], joints, groups, field)
    for field, row in data.get('simulation', {}).items():
        result.setdefault(field, {}).update(expand(row['value'], joints, groups, field))
    return result


def _mode_rows(data, name, joints):
    """{field: {joint: value}} of the rows of one mode that the model takes."""
    groups, mode = data.get('groups', {}), data['modes'][name]
    return {f: expand(mode[f]['value'], joints, groups, f) for f, spec in MODE_FIELDS.items()
            if spec[2] in (MODEL, STACK) and f in mode}


def mode_joints(data, name, joints):
    """The joints a mode can drive in the simulation: those it has a kp and a kd for. In a robot whose joints have different
    default modes, one number for all joints of such a mode means the joints it is the default of."""
    rows, default = _mode_rows(data, name, list(joints)), default_modes(data, joints)
    everywhere = name not in default.values() or isinstance(data['modes'][name].get('kp', {}).get('value'), dict)
    return [j for j in joints if j in rows.get('kp', {}) and j in rows.get('kd', {}) and (everywhere or default[j] == name)]


def selectable_modes(data, joints):
    """{mode: kind} of the modes a scene can choose for a robot with these joints: the default one, and every other one with
    gains. A composed robot offers the modes of all its parts."""
    result = {}
    for record in records(data, joints):
        if record.data is None:
            continue
        own = [j[len(record.prefix):] for j in record.joints]
        default = set(default_modes(record.data, own).values()) if own else set()
        result.update({name: mode['kind'] for name, mode in record.data['modes'].items()
                       if own and (name in default or mode_joints(record.data, name, own))})
    return result


def chosen_mode(data, joints, choice):
    """What a scene's `controller_mode` changes in the pack model: {name, joints: {joint: {kp, kd, and when the mode has them
    ki, integral_limit, viscous_friction, torque, holds_weight}}, modes: {mode: {kind, law, prefix}}}; None when the choice is the default
    mode everywhere, so the model stays as it is. choice: a mode name, which every part of the robot that has it takes, or
    {joint name prefix of a part: mode name}. Joints the mode has no gains for keep the default."""
    if data is None:
        raise ValueError(f'controller_mode {choice!r}: this robot pack has no {FILE}, so it has one mode only')
    joints = list(joints)
    parts = [r for r in records(data, joints) if r.data is not None]
    if isinstance(choice, dict):
        prefixes = sorted(r.prefix for r in parts)
        if strange := sorted(set(choice) - set(prefixes)):
            raise ValueError(f'controller_mode: no part with the prefix {strange}; this robot has {prefixes}')
    changed, modes, found = {}, {}, False
    for record in parts:
        name = choice.get(record.prefix) if isinstance(choice, dict) else choice
        if name is None:
            continue
        own = [j[len(record.prefix):] for j in record.joints]
        mode = record.data['modes'].get(name)
        if mode is None:
            if isinstance(choice, dict):
                raise ValueError(f'controller_mode {name!r} of {record.prefix!r}: ' + _offer(selectable_modes(record.data, own)))
            continue
        found = True
        if not own:  # a base the solver moves by its body: no actuator takes gains
            continue
        default = default_modes(record.data, own)
        rows, driven = _mode_rows(record.data, name, own), mode_joints(record.data, name, own)
        todo = [j for j in driven if default.get(j) != name]
        if not driven and name not in default.values():
            raise ValueError(f'controller_mode {name!r} ({mode["kind"]}) is recorded without kp and kd, so it cannot be simulated; '
                             + _offer(selectable_modes(data, joints)))
        if todo:
            changed.update({record.prefix + j: {f: values[j] for f, values in rows.items() if j in values} for j in todo})
            modes[f'{record.prefix}:{name}' if record.prefix else name] = {'kind': mode['kind'], 'law': mode['law']}
    if not found:
        raise ValueError(f'controller_mode {choice!r} is not in {FILE}; ' + _offer(selectable_modes(data, joints)))
    return {'name': choice, 'modes': modes, 'joints': changed} if changed else None


def _offer(modes):
    return 'this robot has ' + ', '.join(f'{name} ({kind})' for name, kind in modes.items())


def row_values(data, section, field, joints):
    """{joint: value} of FIELDS[section][field], or None when the file has no such row."""
    row = data.get(section, {}).get(field)
    return None if row is None else expand(row['value'], list(joints), data.get('groups', {}), f'{section}.{field}')


@dataclass(frozen=True)
class DeviceRecord:
    """One record in a prepared robot: `joints` are its names in the robot, prefix included."""
    data: dict
    prefix: str
    joints: tuple

    def values(self, section, field, default=None):
        """One value per joint, in `joints` order; default where the file says nothing."""
        own = [j[len(self.prefix):] for j in self.joints]
        found = row_values(self.data, section, field, own) or {}
        return [found.get(j, default) for j in own]

    def value(self, section, field, default=None):
        """The one value of a row that is the same for the whole device."""
        found = {v for v in self.values(section, field) if v is not None}
        if len(found) > 1:
            raise ValueError(f'{section}.{field}: one value for the device expected, found {sorted(found)}')
        return found.pop() if found else default

    def missing_for_motors(self):
        """The rows the motor model needs and does not find; [] = it can be switched on."""
        return [f'{s}.{f}' for s, names in MOTOR_NEEDS.items() for f in names if None in self.values(s, f)]


def load(folder):
    """The controller record next to a pack manifest (its folder), or None."""
    path = Path(folder) / FILE
    if not path.is_file():
        return None
    data = read_json(path)
    if data.get('schema') != SCHEMA:
        raise ValueError(f'{path}: schema {data.get("schema")!r}, expected {SCHEMA!r}')
    return data


def _owned(data, joints):
    """The joints of each part of a composed file: a joint belongs to the part with the longest matching prefix."""
    prefixes = [p['prefix'] for p in data['parts']]
    owner = {j: max((p for p in prefixes if j.startswith(p)), key=len, default=None) for j in joints}
    return [tuple(j for j in joints if owner[j] == p) for p in prefixes]


def records(data, joints):
    """The DeviceRecords of a file for a robot with these joints; [] without a file."""
    if data is None:
        return []
    if 'parts' in data:
        return [DeviceRecord(p['controller'], p['prefix'], own) for p, own in zip(data['parts'], _owned(data, joints))
                if p['controller'] is not None]
    return [DeviceRecord(data, '', tuple(joints))]


def composed(parts):
    """The file of a composed robot from [(prefix, file data)] of its parts; None when no part has one. A part without a
    file is listed with controller null when its joints would otherwise count as joints of a part with a shorter prefix (a
    gripper without a record on an arm with one)."""
    rows, bare = [], []
    for prefix, data in parts:
        if data is None:
            bare.append(prefix)
        elif 'parts' in data:
            rows += [{'prefix': prefix + p['prefix'], 'controller': p['controller']} for p in data['parts']]
        else:
            rows.append({'prefix': prefix, 'controller': data})
    held = [r['prefix'] for r in rows]
    rows += [{'prefix': p, 'controller': None} for p in bare if p not in held and any(p.startswith(h) for h in held)]
    return {'schema': SCHEMA, 'parts': rows} if held else None


def gravity_factors(data, joints=None):
    """{joint: factor} of the gravity feed-forward; {} without one."""
    if data is None:
        return {}
    result = {}
    for part in data.get('parts', [{'prefix': '', 'controller': data}]):
        if part['controller'] is None:
            continue
        row = part['controller'].get('compensation', {}).get('gravity_factor')
        if row is not None:
            if not isinstance(row['value'], dict) and joints is None:
                raise ValueError('compensation.gravity_factor: name the joints')
            own = joints or [j for j in _named_joints(part['controller'], row['value'])]
            result.update({part['prefix'] + j: float(v) for j, v in
                           expand(row['value'], own, part['controller'].get('groups', {})).items()})
    return result


def _named_joints(data, value):
    groups = data.get('groups', {})
    return [j for key in value for j in groups.get(key, (key,))]
