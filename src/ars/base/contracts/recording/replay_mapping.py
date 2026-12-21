"""Replay mapping v2: recording streams bound to robot actuators, independent of simulation libraries.

A binding maps a stream's rows by ``map`` (affine) or, for base streams, by ``"transform": "relative_pose"`` onto the
virtual base actuators ``x, y, [z,] yaw[, pitch, roll]`` (``ars.world.robots.virtual_base``). The relative pose of sample k is
expressed in the heading frame H = Rz(yaw_0) of the first sample (ARS world convention: +Z up, quaternions xyzw):
d = H^T (p_k - p_0), R = H^T R_k R_0^T H, then yaw, pitch, roll = ZYX angles of R with yaw unwrapped over samples. So the
first sample is q = 0 at the instance pose, z and pitch/roll stay gravity-referenced, and the recorded odometry frame
must be +Z up. Planar velocity streams (v, w: forward m/s, yaw rad/s) are integrated with the recorded sample times
first, zero-order hold (unicycle): x' = x + v cos(yaw) dt, y' = y + v sin(yaw) dt, yaw' = yaw + w dt, dt = t_(k+1) - t_k.
With actuator ranges, a map's output anchors must be inputs execution accepts (bounds compared as stored float32
control values); a recorded sample mapped outside the range is clipped to it at replay and reported (``clip_targets``).
A binding without a transform pairs stream names with actuators by position (``map`` is affine, it never reorders);
when a v2 recording's names decide a different pairing (``name_order``), the binding is refused.
"""
import math
import re
import struct
from ars.base.contracts.recording.streams import streams

TRANSFORMS = {'relative_pose'}


def _pairs(mapping, width):
    if not isinstance(mapping, list):raise ValueError('map must be an affine pair or a list of pairs')
    shared = (len(mapping) == 2 and all(isinstance(p, list) and len(p) == 2
              and all(type(v) in (int, float) for v in p) for p in mapping))
    pairs = [mapping] * width if shared else mapping
    if len(pairs) != width:raise ValueError('map width differs from actuators')
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2
            or any(not isinstance(p, list) or len(p) != 2
                   or any(type(v) not in (int, float) or not math.isfinite(v) for v in p) for p in pair)):
            raise ValueError('map must contain finite affine pairs')
        if pair[0][0] == pair[1][0]:raise ValueError('map input endpoints must differ')
    return pairs


def affine(values, mapping):
    """Identity, shared affine pair, or one affine pair per actuator."""
    if mapping is None:return list(values)
    return [y0 + (value-x0)*(y1-y0)/(x1-x0) for value, ((x0, y0), (x1, y1)) in zip(values, _pairs(mapping, len(values)), strict=True)]


def _stored(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def _outside(value, limits):
    return limits is not None and not _stored(limits[0]) <= _stored(value) <= _stored(limits[1])


def _check_anchors(name, instance, binding, ranges):
    names, mapping = binding['actuators'], binding.get('map')
    for actuator, pair in zip(names, [] if mapping is None else _pairs(mapping, len(names))):
        limits = ranges.get(actuator)
        for _, value in pair:
            if _outside(value, limits):
                raise ValueError(f'{name} -> {instance}.{actuator}: map anchor maps to {value:.6g}, '
                                 f'outside the actuator range [{limits[0]:.6g}, {limits[1]:.6g}]')


def clip_targets(rows, binding, ranges):
    """Clip one binding's mapped rows to its actuator ranges. Returns the rows and one record per clipped actuator
    (stream, instance, actuator, range, count, fraction, max_excess, first clipped sample with commanded/applied)."""
    records, result = {}, []
    for k, row in enumerate(rows):
        result.append([])
        for actuator, value in zip(binding['actuators'], row, strict=True):
            limits = ranges.get(actuator)
            if _outside(value, limits):
                applied = min(max(value, limits[0]), limits[1])
                record = records.setdefault(actuator, dict(stream=binding['stream'], instance=binding['instance'], actuator=actuator,
                    range=list(limits), count=0, max_excess=0., first=dict(sample=k, commanded=value, applied=applied)))
                record['count'] += 1
                record['max_excess'] = max(record['max_excess'], abs(value-applied))
                value = applied
            result[-1].append(value)
    for record in records.values():record['fraction'] = record['count']/len(rows)
    return result, list(records.values())


def _matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]


def _mul(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _t(a):
    return [list(r) for r in zip(*a)]


def zyx(rotation):
    """(yaw, pitch, roll) with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r = rotation
    return math.atan2(r[1][0], r[0][0]), math.asin(max(-1., min(1., -r[2][0]))), math.atan2(r[2][1], r[2][2])


def rotation_zyx(yaw, pitch, roll):
    (cy, sy), (cp, sp), (cr, sr) = ((math.cos(a), math.sin(a)) for a in (yaw, pitch, roll))
    return [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]


def _unwrap(values):
    result = [values[0]]
    for value in values[1:]:result.append(result[-1] + (value - result[-1] + math.pi) % (2*math.pi) - math.pi)
    return result


def relative_poses(rows):
    """[x, y, z, qx, qy, qz, qw] rows -> [x, y, z, yaw, pitch, roll] relative to the first row (see module doc)."""
    p0, r0 = rows[0][:3], _matrix(rows[0][3:7])
    yaw0 = math.atan2(r0[1][0], r0[0][0])
    h = rotation_zyx(yaw0, 0., 0.)
    result = []
    for row in rows:
        delta = [float(a) - float(b) for a, b in zip(row[:3], p0)]
        d = [sum(h[k][i]*delta[k] for k in range(3)) for i in range(3)]
        result.append([*d, *zyx(_mul(_t(h), _mul(_mul(_matrix(row[3:7]), _t(r0)), h)))])
    for row, angle in zip(result, _unwrap([r[3] for r in result])):row[3] = angle
    return result


def integrate_planar(rows, times):
    """(v, w) rows sampled at times -> [x, y, yaw] poses starting at 0 (unicycle, zero-order hold)."""
    pose, result = [0., 0., 0.], []
    for k, (v, w) in enumerate(rows):
        result.append(list(pose))
        if k + 1 < len(rows):
            dt = times[k+1] - times[k]
            pose = [pose[0] + v*math.cos(pose[2])*dt, pose[1] + v*math.sin(pose[2])*dt, pose[2] + w*dt]
    return result


def _check_transform(stream, binding):
    width = len(binding['actuators'])
    if binding.get('transform') not in TRANSFORMS:raise ValueError('unknown binding transform')
    if 'map' in binding or width not in (3, 6):raise ValueError('relative_pose binds x, y, [z,] yaw[, pitch, roll] without map')
    if stream['kind'] == 'base_pose':
        if stream.get('rotation') != 'quat_xyzw' or len(stream['names']) != 7:raise ValueError('relative_pose needs [x, y, z, qx, qy, qz, qw]')
    elif stream['kind'] != 'base_velocity' or len(stream['names']) != 2:
        raise ValueError('relative_pose needs a base_pose or a planar (v, w) base_velocity stream')


def initial_targets(stream, binding):
    """Actuator targets at the first sample; relative_pose starts at q = 0."""
    if 'transform' in binding:return [0.] * len(binding['actuators'])
    return affine(stream['initial'], binding.get('map'))


def targets(stream, binding, times):
    """Actuator targets for every recorded sample of one binding."""
    if 'transform' not in binding:return [affine(row, binding.get('map')) for row in stream['values']]
    _check_transform(stream, binding)
    if stream['kind'] == 'base_velocity':
        planar = integrate_planar(stream['values'], times)
        poses = [[x, y, 0., yaw, 0., 0.] for x, y, yaw in planar]
    else:
        poses = relative_poses(stream['values'])
    return [[p[0], p[1], p[3]] for p in poses] if len(binding['actuators']) == 3 else poses


_TOKEN = re.compile(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+')


def _tokens(name):
    """Lower-case words and numbers of a joint or actuator name (camelCase, digits and separators split)."""
    return {token.lower() for token in _TOKEN.findall(name)}


def name_order(names, actuators):
    """The actuator index for each stream name that the names decide, or None when they do not decide one.

    Words shared by every stream name (or by every actuator) are dropped; each remaining stream name must share the
    most words with exactly one actuator, that actuator with no other stream name, and the result must be a bijection.
    Known limit: words match only whole and equal, so abbreviated names (`lf` for `left_finger`) decide nothing and
    keep the positional binding."""
    if len(names) != len(actuators) or len(names) < 2:return None
    rows, columns = [_tokens(n) for n in names], [_tokens(a) for a in actuators]
    rows = [r - set.intersection(*rows) for r in rows]
    columns = [c - set.intersection(*columns) for c in columns]
    scores = [[len(r & c) for c in columns] for r in rows]
    def unique_best(values):
        best = max(values)
        return values.index(best) if best > 0 and values.count(best) == 1 else None
    order = [unique_best(row) for row in scores]
    if None in order or len(set(order)) != len(order):return None
    if any(unique_best([row[j] for row in scores]) != i for i, j in enumerate(order)):return None
    return order


def _check_order(name, binding, stream):
    names, actuators = stream['names'], binding['actuators']
    order = name_order(names, actuators)
    if order is None or order == list(range(len(names))):return
    pairs = ', '.join(f'{n} -> {actuators[i]}' for i, n in enumerate(names) if order[i] != i)
    raise ValueError(f'{name}: actuators are bound by position, but the recorded names decide another order ({pairs}); '
                     f'list the actuators as {[actuators[j] for j in order]} (reorder per-actuator map pairs the same way)')


def validate_bindings(entry, recording, actuators):
    """Validate full action-stream coverage against instance -> actuator names, or instance -> {actuator: range or None}
    to also check that map anchors are in range."""
    view = streams(recording)
    bound, used = set(), set()
    for binding in entry['bindings']:
        name, instance, names = binding['stream'], binding['instance'], binding['actuators']
        if name not in view or view[name]['role'] != 'action':
            raise ValueError(f'unknown action stream: {name}')
        if instance not in actuators or not set(names) <= set(actuators[instance]):
            raise ValueError(f'unknown actuator or instance: {instance}, {names}')
        if 'transform' in binding:_check_transform(view[name], binding)
        elif len(names) != len(view[name]['names']):
            raise ValueError(f'{name}: actuator width differs from stream')
        elif recording.get('schema') == 'ars.recording.v2':  # v1 names are positional placeholders (joint_<i>)
            _check_order(name, binding, view[name])
        for actuator in names:
            key = (instance, actuator)
            if key in used:raise ValueError(f'actuator bound twice: {key}')
            used.add(key)
        if 'transform' not in binding:
            affine([0.] * len(names), binding.get('map'))
            if isinstance(actuators[instance], dict):_check_anchors(name, instance, binding, actuators[instance])
        bound.add(name)
    ignored = entry.get('ignored', {})
    actions = {n for n, s in view.items() if s['role'] == 'action'}
    if not set(ignored) <= actions or any(not isinstance(v, str) or not v.strip() for v in ignored.values()):
        raise ValueError('ignored streams need action names and reasons')
    if bound & set(ignored):raise ValueError('stream both bound and ignored')
    if actions - bound - set(ignored):
        raise ValueError('unbound stream dimensions: ' + ', '.join(sorted(actions-bound-set(ignored))))
