"""Reset sets: a task's fixed collection of per-world initial states (ars.reset-set.v4); pure spec, no engine imports.

A record is one world's snapshot in the existing state format (ars.world-state.v3 / ars.robot-state.v6: what
WorldExecution.snapshots() returns and base/records/state.py validates). The set keeps the records as columns so a device
reset takes rows directly: ``states.path`` is an npz (relative to the manifest) with one float32 array per COLUMNS
entry, shape (count, layout.width(column)); row i is record ``index[i]``. Family parameters and provenance are the
builder's (app/learning/init_state/reset_sets.py); this module only fixes the envelope and the row layout.

``index[i].state`` (STATES) says what kind of state row i is. ``rest``: written at rest (zero velocities) and held
still by its ctrl. ``dynamic``: a moving state (an expert trajectory sample): its velocities and ctrl (the command
in effect, gripper included) are restored as they are. Actuator activations are not a column: a reset sets each
filter activation from its ctrl (world.physics.core.execution). Optional npz arrays: ``control_state`` (count, channels, 6)
with ``control_channels``: a dynamic row's recorded setpoint ramp (start, goal, step, steps, q, v; NaN rows have none),
which an RL reset continues (app/learning/init_state/control_state.py).

Trajectory time is continuous: a row taken from an expert trajectory has ``provenance.tau`` in [0, 1], its time
normalised to that trajectory's success time (each trajectory its own), with ``provenance.trajectory_id``. Samplers
smooth outcomes over tau (app/learning/init_state/samplers.py); the data has no time bins (``provenance.time_bin`` is
rejected). A recovery row (app/learning/init_state/perturbations.py) has ``provenance.rung`` > 0 and its size
``provenance.eps`` (a multiple of the expert's own motion over the next half second); rung 0 is the unperturbed row.

``layout.names`` is the identity of the rows: one world's body names, joint names with their joint_q / joint_qd widths
and actuator (ctrl column) names, in column order. A set fits a simulation whose layout has the same names and widths
(RLEnv compares it with Backend.layout() and names the first difference); ``scene_sha256`` is provenance only, so a
cosmetic scene edit keeps its sets. Older sets (v1-v3) are upgraded with tools/learning/migrate_reset_set.py; this
module reads v4 only.
"""
import hashlib
import json
import re
from dataclasses import dataclass

from ars.base.contracts.validate import number, object_fields, vector

SCHEMA = 'ars.reset-set.v4'
STATES = ('rest', 'dynamic')
FAMILIES = ('replay', 'reaching', 'near_object', 'grasp', 'near_goal', 'held_over_goal', 'trajectory', 'trajectory_grasp',
            'goal_dislodge', 'grasp_anywhere', 'reach_anywhere',
            'held_carry')
STATE_SCHEMAS = ('ars.world-state.v3', 'ars.robot-state.v6')
# (column, StateLayout width field, components per element) in row order. ctrl is the imported robots' actuator input
# (MuJoCo ctrl: the joint position target of position actuators), empty for scenes without imported robots.
COLUMNS = (('body_q', 'bodies', 7), ('body_qd', 'bodies', 6), ('joint_q', 'coords', 1), ('joint_qd', 'dofs', 1),
           ('ctrl', 'actuators', 1))
FIELDS = {'schema', 'scene_sha256', 'task_sha256', 'seed', 'layout', 'families', 'validation', 'states', 'index',
          'rejections'}
_HEX64 = re.compile('[0-9a-f]{64}')


@dataclass(frozen=True)
class StateLayout:
    """Per-world widths of one compiled scene (world.physics.core.execution.worlds.WorldLayout bodies/coords/dofs; actuators
    = ctrl per world) and, for a set or a simulation, their names (NAMES; None: widths only). Names are normalised to
    tuples: bodies (name, ...), joints ((name, joint_q width, joint_qd width), ...), actuators (name, ...)."""
    bodies: int
    coords: int
    dofs: int
    actuators: int
    names: dict = None

    def __post_init__(self):
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 0 for k in WIDTHS):
            raise ValueError('state layout widths are nonnegative integers')
        if self.names is not None:
            object.__setattr__(self, 'names', _names(self.names, self))

    def width(self, column):
        field, size = next((f, s) for c, f, s in COLUMNS if c == column)
        return getattr(self, field) * size

    @property
    def row_width(self):
        return sum(self.width(c) for c, _, _ in COLUMNS)

    def to_dict(self):
        out = {k: getattr(self, k) for k in WIDTHS}
        if self.names is not None:
            out['names'] = dict(bodies=list(self.names['bodies']), joints=[list(j) for j in self.names['joints']],
                                actuators=list(self.names['actuators']))
        return out


WIDTHS = ('bodies', 'coords', 'dofs', 'actuators')
NAMES = ('bodies', 'joints', 'actuators')


def _names(value, layout):
    object_fields(value, set(NAMES), 'layout.names')
    if any(not isinstance(value.get(k), (list, tuple)) for k in NAMES):
        raise ValueError('layout.names: bodies, joints and actuators are lists')
    bodies, actuators = tuple(value['bodies']), tuple(value['actuators'])
    joints = tuple(tuple(j) for j in value['joints'])
    if any(not isinstance(n, str) for n in bodies + actuators) or any(
            len(j) != 3 or not isinstance(j[0], str) or any(type(w) is not int or w < 0 for w in j[1:]) for j in joints):
        raise ValueError('layout.names: names are strings, a joint is [name, joint_q width, joint_qd width]')
    sizes = (len(bodies), sum(j[1] for j in joints), sum(j[2] for j in joints), len(actuators))
    if sizes != tuple(getattr(layout, k) for k in WIDTHS):
        raise ValueError(f'layout.names give bodies/coords/dofs/actuators {sizes}, the widths say '
                         f'{tuple(getattr(layout, k) for k in WIDTHS)}')
    return dict(bodies=bodies, joints=joints, actuators=actuators)


def layout_difference(have, want):
    """'' when layouts ``have`` (a reset set's) and ``want`` (a simulation's) have the same names and widths, else
    where they first differ, per kind: a missing, extra, reordered or resized entry."""
    if have.names is None or want.names is None:
        return 'layout without names'
    out = []
    for kind in NAMES:
        a, b = have.names[kind], want.names[kind]
        if a == b:
            continue
        key = (lambda j: j[0]) if kind == 'joints' else (lambda n: n)
        ka, kb = [key(x) for x in a], [key(x) for x in b]
        missing, extra = [n for n in kb if n not in ka], [n for n in ka if n not in kb]
        if missing or extra:
            out.append(f'{kind}: the set lacks {missing[:3]}, has extra {extra[:3]}')
        elif ka != kb:
            i = next(i for i, (x, y) in enumerate(zip(ka, kb)) if x != y)
            out.append(f'{kind}: reordered from #{i} (set {ka[i]!r}, simulation {kb[i]!r})')
        else:
            i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            out.append(f'{kind}: {ka[i]!r} has widths {list(a[i][1:])} in the set, {list(b[i][1:])} in the simulation')
    return '; '.join(out)


def state_row(snapshot, layout):
    """One per-world snapshot -> its flat row (COLUMNS order, floats); widths must match ``layout``.

    ctrl is ``model_robots[*].inputs`` ordered by actuator index, so the row is the same whichever world the snapshot
    was taken from."""
    if not isinstance(snapshot, dict) or snapshot.get('schema') not in STATE_SCHEMAS:
        raise ValueError('reset state must be a per-world snapshot: ' + ' / '.join(STATE_SCHEMAS))
    row = []
    for column, _, size in COLUMNS:
        if column == 'ctrl':
            inputs = [(index, robot['inputs'][name]) for robot in snapshot.get('model_robots', ())
                      for name, index in robot['actuators'].items()]
            values = [value for _, value in sorted(inputs)]
        elif size > 1:
            values = [x for item in snapshot.get(column, ()) for x in vector(item, size, column)]
        else:
            values = snapshot.get(column, ())
        if len(values) != layout.width(column):
            raise ValueError(f'{column}: expected {layout.width(column)} values for this layout')
        row.extend(number(v, column) for v in values)
    return row


def _sha256(value, name):
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(name + ': expected a 64-character lowercase hex SHA-256')
    return value


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + ': expected a nonnegative integer')
    return value


def validate_reset_set(value):
    """Normalised copy of an ars.reset-set.v3 manifest, or ValueError."""
    object_fields(value, FIELDS, 'reset set')
    if value.get('schema') != SCHEMA:
        raise ValueError(f'reset set schema must be {SCHEMA} (upgrade older sets with tools/learning/migrate_reset_set.py)')
    out = {'schema': SCHEMA, 'scene_sha256': _sha256(value.get('scene_sha256'), 'scene_sha256'),
           'task_sha256': None if value.get('task_sha256') is None else _sha256(value['task_sha256'], 'task_sha256'),
           'seed': _count(value.get('seed'), 'seed')}
    object_fields(value.get('layout'), {*WIDTHS, 'names'}, 'reset set layout')
    if 'names' not in value['layout']:
        raise ValueError('reset set layout.names is required (upgrade v3 sets with tools/learning/migrate_reset_set.py)')
    out['layout'] = StateLayout(**value['layout']).to_dict()
    families = value.get('families')
    if not isinstance(families, dict) or not families or any(name not in FAMILIES for name in families):
        raise ValueError('families: nonempty object keyed by ' + ', '.join(FAMILIES))
    out['families'] = {}
    for name, spec in families.items():
        object_fields(spec, {'count', 'params'}, f'family {name}')
        params = spec.get('params', {})
        if not isinstance(params, dict):
            raise ValueError(f'family {name}: params must be an object')
        out['families'][name] = {'count': _count(spec.get('count'), f'family {name}.count'), 'params': params}
    validation = value.get('validation')
    object_fields(validation, {'max_initial_penetration_m', 'settle_steps', 'finite'}, 'validation')
    if type(validation.get('finite')) is not bool:
        raise ValueError('validation.finite must be boolean')
    out['validation'] = {'max_initial_penetration_m': number(validation.get('max_initial_penetration_m'),
                                                             'validation.max_initial_penetration_m', nonnegative=True),
                         'settle_steps': _count(validation.get('settle_steps'), 'validation.settle_steps'),
                         'finite': validation['finite']}
    states = value.get('states')
    object_fields(states, {'path', 'sha256', 'count'}, 'states')
    path = states.get('path')
    if not isinstance(path, str) or not path or path.startswith('/') or '..' in path.split('/') or '\\' in path:
        raise ValueError('states.path must be a relative POSIX path')
    total = sum(f['count'] for f in out['families'].values())
    if _count(states.get('count'), 'states.count') != total or total < 1:
        raise ValueError('states.count must equal the family counts, at least one state')
    out['states'] = {'path': path, 'sha256': _sha256(states.get('sha256'), 'states.sha256'), 'count': total}
    index = value.get('index')
    if not isinstance(index, list) or len(index) != total:
        raise ValueError('index: one record per state')
    counts = dict.fromkeys(out['families'], 0)
    out['index'] = []
    for position, record in enumerate(index):
        object_fields(record, {'id', 'family', 'state', 'provenance'}, f'index[{position}]')
        if (record.get('id') != position or record.get('family') not in counts or record.get('state') not in STATES
                or not isinstance(record.get('provenance'), dict)):
            raise ValueError(f'index[{position}]: id is the position, family is declared, state is one of {STATES}, '
                             'provenance is an object')
        provenance = record['provenance']
        if 'time_bin' in provenance:
            raise ValueError(f'index[{position}]: provenance.time_bin is v2; v3 trajectory time is provenance.tau')
        if 'tau' in provenance and (number(provenance['tau'], f'index[{position}].provenance.tau', nonnegative=True) > 1
                                    or 'trajectory_id' not in provenance):
            raise ValueError(f'index[{position}]: provenance.tau is in [0, 1] and comes with provenance.trajectory_id')
        if 'rung' in provenance:
            rung = provenance['rung']
            if type(rung) is not int or rung < 0 or 'tau' not in provenance or (rung > 0 and record['state'] != 'dynamic'):
                raise ValueError(f'index[{position}]: provenance.rung is a nonnegative integer on a trajectory row; '
                                 'rung > 0 is a dynamic row')
            if rung > 0:
                number(provenance.get('eps'), f'index[{position}].provenance.eps', positive=True)
        counts[record['family']] += 1
        out['index'].append({'id': position, 'family': record['family'], 'state': record['state'],
                             'provenance': record['provenance']})
    if any(counts[name] != f['count'] for name, f in out['families'].items()):
        raise ValueError('index: records per family differ from the declared counts')
    rejections = value.get('rejections', {})
    if not isinstance(rejections, dict) or any(name not in FAMILIES for name in rejections):
        raise ValueError('rejections: object keyed by family')
    out['rejections'] = {}
    for name, reasons in rejections.items():
        if not isinstance(reasons, dict) or any(not isinstance(k, str) or not k for k in reasons):
            raise ValueError(f'rejections.{name}: object of reason -> count')
        out['rejections'][name] = {k: _count(v, f'rejections.{name}.{k}') for k, v in reasons.items()}
    return out


def reset_set_sha256(value):
    """Content address of a reset set: the SHA-256 of its validated canonical JSON."""
    return hashlib.sha256(json.dumps(validate_reset_set(value), sort_keys=True, allow_nan=False).encode()).hexdigest()
