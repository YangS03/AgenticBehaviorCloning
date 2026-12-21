"""Seeded start-state randomisation of a task (``task.start_state``): declared ranges, pure draws, no engine imports.

A task may declare small physical variations of its start. Every episode reset draws one start from the episode seed;
the same seed always gives the same draw. The worker applies it on top of the scene's own start state and checks
it with the scene acceptance limits (app.runtime.session.start_state). ::

    "start_state": {
      "objects": [{"bodies": ["card"], "x_m": [-0.02, 0.02], "y_m": [-0.02, 0.02], "yaw_deg": [-15, 15]},
                  {"bodies": ["lipstick", "lipstick_cap"], "x_m": [-0.01, 0.01]}],
      "joints": [{"joint": "drawer/slide", "offset": [0.0, 0.03]}],
      "attempts": 16,
      "settle_steps": 50
    }

``objects``: each entry moves its free bodies (scene instance names or body labels) as one rigid group: a planar
offset ``x_m``/``y_m`` (world metres) and a yaw ``yaw_deg`` about the world vertical through ``pivot_m`` (world x, y;
default: the first body's origin). Parts that rest on each other (a capped pen) belong in the same entry. Heights and
tilts are never drawn, so an object stays on its support. Fixed or jointed roots (a desk, a mounted board) cannot be
moved here: scene checkpoints pin their frames.

``joints``: each entry adds a drawn ``offset`` (the joint's units: m or rad) to the scene's initial value of one
unactuated hinge or slide joint of an object (a lid, a drawer, a knob). The result must stay within the joint range.

A draw is applied and checked; a rejected draw (overlap or motion beyond the scene limits, see the worker module) is
replaced by the next attempt's draw, ``attempts`` in all (default 16). Attempt k draws from
``numpy.random.Generator(generator(seed, k))`` in declaration order: objects (x, y, yaw), then joints.
When every attempt is rejected the episode starts from the scene's own start and the record says so.

The drawn values are world state: only the owner (eval runner, replay, reports) reads them; a policy-tier agent sees
the start only through its sensors (TASK_FIELD_TAGS: ``start_state`` is ``world``).
"""
import hashlib
import math

from ars.base.contracts.validate import number, object_fields

SCHEMA = 'ars.start-state.v1'
ATTEMPTS = 16
SETTLE_STEPS = 50  # control steps of the rest check (app.learning.init_state.reset_sets.SETTLE_STEPS)
OBJECT_FIELDS = ('x_m', 'y_m', 'yaw_deg')


def _range(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name}: [low, high]')
    low, high = (number(v, name) for v in value)
    if low > high:
        raise ValueError(f'{name}: [low, high] with low <= high')
    return [low, high]


def _names(value, name):
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v for v in value):
        raise ValueError(f'{name}: a non-empty list of names')
    if len(set(value)) != len(value):
        raise ValueError(f'{name}: duplicate name')
    return list(value)


def _positive_int(value, name, default):
    value = default if value is None else value
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name}: a positive integer')
    return value


def validate(raw):
    """The checked ``start_state`` block (normalised: every range present, defaults filled)."""
    where = 'start_state'
    object_fields(raw, {'objects', 'joints', 'attempts', 'settle_steps'}, where)
    objects, joints = raw.get('objects', []), raw.get('joints', [])
    if not isinstance(objects, list) or not isinstance(joints, list):
        raise ValueError(f'{where}: objects and joints are lists')
    if not objects and not joints:
        raise ValueError(f'{where}: at least one object or joint entry')
    out = {'objects': [], 'joints': [], 'attempts': _positive_int(raw.get('attempts'), f'{where}.attempts', ATTEMPTS),
           'settle_steps': _positive_int(raw.get('settle_steps'), f'{where}.settle_steps', SETTLE_STEPS)}
    seen = set()
    for index, entry in enumerate(objects):
        name = f'{where}.objects[{index}]'
        object_fields(entry, {'bodies', 'pivot_m', 'x_m', 'y_m', 'yaw_deg'}, name)
        bodies = _names(entry.get('bodies'), name + '.bodies')
        if seen & set(bodies):
            raise ValueError(f'{name}.bodies: a body is in two entries')
        seen.update(bodies)
        item = {'bodies': bodies, 'pivot_m': None}
        if entry.get('pivot_m') is not None:
            pivot = entry['pivot_m']
            if not isinstance(pivot, (list, tuple)) or len(pivot) != 2:
                raise ValueError(f'{name}.pivot_m: [x, y] in world metres')
            item['pivot_m'] = [number(v, name + '.pivot_m') for v in pivot]
        for key in OBJECT_FIELDS:
            item[key] = _range(entry[key], f'{name}.{key}') if key in entry else [0., 0.]
        if not any(item[k] != [0., 0.] for k in OBJECT_FIELDS):
            raise ValueError(f'{name}: draws nothing (give x_m, y_m or yaw_deg)')
        out['objects'].append(item)
    names = set()
    for index, entry in enumerate(joints):
        name = f'{where}.joints[{index}]'
        object_fields(entry, {'joint', 'offset'}, name)
        joint = entry.get('joint')
        if not isinstance(joint, str) or not joint:
            raise ValueError(f'{name}.joint: a joint name')
        if joint in names:
            raise ValueError(f'{name}.joint: duplicate joint')
        names.add(joint)
        out['joints'].append({'joint': joint, 'offset': _range(entry.get('offset'), name + '.offset')})
    return out


def generator(seed, attempt):
    """The uniform [0, 1) stream of one attempt: draw n is the top 53 bits of SHA-256("ars.start-state.v1:<seed>:
    <attempt>:<n>") / 2**53. Pure Python, so it is the same on every host, device and library version."""
    if type(seed) is not int or seed < 0 or type(attempt) is not int or attempt < 0:
        raise ValueError('seed and attempt are non-negative integers')
    count = 0

    def random():
        nonlocal count
        digest = hashlib.sha256(f'{SCHEMA}:{seed}:{attempt}:{count}'.encode()).digest()
        count += 1
        return (int.from_bytes(digest[:8], 'big') >> 11) / float(1 << 53)
    return random


def draw(spec, seed, attempt):
    """One attempt's values: {'objects': [[dx_m, dy_m, yaw_rad], ...], 'joints': [offset, ...]} in declaration order.
    A degenerate range [v, v] still consumes its draw, so one entry's range never shifts another entry's values."""
    rng = generator(seed, attempt)

    def uniform(bounds):
        low, high = bounds
        return float(low + (high - low) * rng())
    objects = [[uniform(o['x_m']), uniform(o['y_m']), math.radians(uniform(o['yaw_deg']))] for o in spec['objects']]
    joints = [uniform(j['offset']) for j in spec['joints']]
    return {'objects': objects, 'joints': joints}


def nominal(spec):
    """The zero draw: the scene's own start."""
    return {'objects': [[0., 0., 0.] for _ in spec['objects']], 'joints': [0. for _ in spec['joints']]}
