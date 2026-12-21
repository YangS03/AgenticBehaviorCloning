"""The applied control stream of a recorded episode: ars.control-stream.v1, stored inside its samples file.

Per robot instance and control tick it holds the command the control stack actually executed (after range clipping,
speed projection and the ramp it chose), so a replay can feed exactly that stream back through the stack's waypoint
path on a fresh worker (world.physics.control.stream). The samples zip (samples.py, ars.samples.v1) carries it as
``control/<name>.npy`` entries described by the ``control`` key of its header.json; readers of the samples ignore them.

Modes per robot:
- ``joint_target``: the stack-driven actuators (ControlStack). Per tick: ``target`` (the projected waypoint, float32),
  ``ramp`` (the ramp length in substeps), ``phase`` (the ramp's substep counter at the start of the tick; <= 0 when the
  waypoint was issued for this tick, minus the action delay) and ``issued`` (1 where a waypoint was issued since the
  previous tick).
- ``actuator_input``: the robot's other actuators (inputs written directly, e.g. a base drive): ``input`` per tick.
- ``effort_limit``: actuator force-range caps (grasp effort limits), as events: tick, robot, actuator, limits
  ([nan, nan]: the cap was released).
- speed fractions of the stack's interpolation, as events: tick, robot, fraction.
- enable requests of simulated motors, as events: tick, robot, motor (every request is an event, also a repeated one).
``tick`` is the execution step count at the start of the control tick (the sample after it has ``step`` = tick + 1);
``generation`` is the worker generation it ran in.

Everything numeric is a NumPy array; JSON holds only the header. Functions here import NumPy locally (ars dev check).
"""
import io
import json

SCHEMA = 'ars.control-stream.v1'
ROW_FIELDS = (('target', 'float32', 'joint_target'), ('ramp', 'int32', 'joint_target'),
              ('phase', 'int32', 'joint_target'), ('issued', 'uint8', 'joint_target'), ('input', 'float32', 'actuator_input'))
EVENTS = {'effort': (('tick', 'int64'), ('row', 'int64'), ('robot', 'int32'), ('actuator', 'int32'), ('limits', 'float64')),
          'speed': (('tick', 'int64'), ('row', 'int64'), ('robot', 'int32'), ('fraction', 'float64'))}
# Only in streams of robots with simulated motors, and only when one was enabled: the arrays and the robots' `motor` names.
ENABLE = (('tick', 'int64'), ('row', 'int64'), ('robot', 'int32'), ('motor', 'int32'))
PREFIX = 'control/'


def events_of(arrays):
    """{kind: fields} of the event kinds these arrays hold."""
    return {**EVENTS, 'enable': ENABLE} if 'enable.tick' in arrays else EVENTS


def empty(robots):
    """A stream with no ticks for `robots` ([{instance, joint_target, actuator_input, effort_limit}])."""
    import numpy as np
    arrays = dict(tick=np.zeros(0, np.int64), generation=np.zeros(0, np.int64))
    for k, robot in enumerate(robots):
        for field, dtype, mode in ROW_FIELDS:
            arrays[f'r{k}.{field}'] = np.zeros((0, len(robot[mode])), dtype)
    for kind, fields in EVENTS.items():
        for field, dtype in fields:
            arrays[f'{kind}.{field}'] = np.zeros((0, 2) if field == 'limits' else 0, dtype)
    return dict(header=dict(schema=SCHEMA, robots=[dict(r) for r in robots]), arrays=arrays)


def _row_array(name):
    return name in ('tick', 'generation') or (name[0] == 'r' and name.split('.', 1)[0][1:].isdigit())


def concatenate(parts):
    """One stream of the parts in order (same robots; effort actuator names are merged by name; event rows shift)."""
    import numpy as np
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    robots = [dict(r, effort_limit=list(r['effort_limit'])) for r in parts[0]['header']['robots']]
    key = lambda rows: [(r['instance'], list(r['joint_target']), list(r['actuator_input'])) for r in rows]
    if any(key(p['header']['robots']) != key(robots) for p in parts):
        raise ValueError('control stream parts record different robots')
    if any('enable.tick' in p['arrays'] for p in parts):
        none = {f'enable.{field}': np.zeros(0, dtype) for field, dtype in ENABLE}
        parts = [dict(p, arrays={**none, **p['arrays']}) for p in parts]
        for robot in robots:
            robot['motor'] = []
    arrays, offset, rows = {name: [] for name in parts[0]['arrays']}, 0, []
    for p in parts:
        names = p['header']['robots']
        for name, values in p['arrays'].items():
            if name in ('effort.actuator', 'enable.motor'):
                kind, listed = ('effort', 'effort_limit') if name[1] == 'f' else ('enable', 'motor')
                mapped = []
                for robot, actuator in zip(p['arrays'][f'{kind}.robot'], values):
                    label = names[robot][listed][actuator]
                    known = robots[robot][listed]
                    if label not in known:
                        known.append(label)
                    mapped.append(known.index(label))
                values = np.asarray(mapped, np.int32)
            elif name.endswith('.row'):
                values = values + offset
            arrays[name].append(values)
        offset += len(p['arrays']['tick'])
    return dict(header=dict(parts[0]['header'], robots=robots),
                arrays={name: np.concatenate(values) for name, values in arrays.items()})


def timeline(stream, before=None, since=None):
    """The ticks an episode actually ran: a tick at or before an earlier recorded one (a checkpoint restore) drops the
    rows (and their events) it replaces. ``before``: keep only ticks < before (the last judged sample's step);
    ``since``: keep only rows run in that worker generation or a later one (after a restore that continues another
    recording)."""
    import numpy as np
    if stream is None:
        return None
    arrays = stream['arrays']
    ticks = arrays['tick']
    keep = np.ones(len(ticks), bool)
    for i in np.flatnonzero(ticks[1:] <= ticks[:-1]) + 1:
        keep[:i] &= ticks[:i] < ticks[i]
    if before is not None:
        keep &= ticks < before
    if since is not None:
        keep &= arrays['generation'] >= since
    out = {name: values[keep] for name, values in arrays.items() if _row_array(name)}
    rank = np.cumsum(keep) - 1
    for kind, fields in events_of(arrays).items():
        rows = arrays[f'{kind}.row']
        survive = keep[rows] if len(rows) else np.zeros(0, bool)
        # Events are changes: one that repeats the value its key already holds (a continued recording starts with
        # the state it found) is dropped.
        held = {}
        for e in np.flatnonzero(survive) if kind in EVENTS else ():
            key = (int(arrays[f'{kind}.robot'][e]), int(arrays['effort.actuator'][e]) if kind == 'effort' else 0)
            value = arrays['effort.limits'][e].tolist() if kind == 'effort' else float(arrays['speed.fraction'][e])
            value = [None if v != v else v for v in value] if kind == 'effort' else value
            if held.get(key, ()) == value:
                survive[e] = False
            held[key] = value
        for field, _ in fields:
            out[f'{kind}.{field}'] = arrays[f'{kind}.{field}'][survive]
        out[f'{kind}.row'] = rank[rows[survive]]
    count = int(keep.sum())
    header = dict(stream['header'], count=count,
                  first_tick=int(out['tick'][0]) if count else None, last_tick=int(out['tick'][-1]) if count else None)
    return dict(header=header, arrays=out)


def contiguous(stream):
    """None when the stream covers one run of consecutive ticks, else why not."""
    ticks = stream['arrays']['tick']
    if not len(ticks):
        return 'the control stream has no ticks'
    import numpy as np
    gaps = np.flatnonzero(np.diff(ticks) != 1)
    if len(gaps):
        return f'control ticks are not consecutive after tick {int(ticks[gaps[0]])}'
    return None


def write_entries(archive, stream):
    """Write the stream's arrays into an open zip; returns the header for the samples header.json ``control`` key."""
    import numpy as np
    names = sorted(stream['arrays'])
    for name in names:
        with archive.open(PREFIX + name + '.npy', 'w', force_zip64=True) as out:
            np.lib.format.write_array(out, np.ascontiguousarray(stream['arrays'][name]), allow_pickle=False)
    return dict(stream['header'], schema=SCHEMA, arrays=names)


def read_control(path):
    """The control stream stored in a samples file, or None when it has none (recorded before the stream existed)."""
    import zipfile
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read('header.json')).get('control')
        if header is None:
            return None
        if header.get('schema') != SCHEMA:
            raise ValueError('unsupported control stream schema')
        arrays = {name: np.lib.format.read_array(io.BytesIO(archive.read(PREFIX + name + '.npy')), allow_pickle=False)
                  for name in header['arrays']}
    header = {k: v for k, v in header.items() if k != 'arrays'}
    return dict(header=header, arrays=arrays)


def summary(stream):
    """Small JSON description of a stream (trajectory headers, trial records)."""
    if stream is None:
        return None
    header = stream['header']
    return dict(schema=SCHEMA, count=header.get('count', len(stream['arrays']['tick'])),
                first_tick=header.get('first_tick'), last_tick=header.get('last_tick'),
                robots={r['instance']: dict(joint_target=len(r['joint_target']), actuator_input=len(r['actuator_input']))
                        for r in header['robots']},
                effort_events=int(len(stream['arrays']['effort.tick'])), speed_events=int(len(stream['arrays']['speed.tick'])))
