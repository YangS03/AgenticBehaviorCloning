"""Sensor part specification (`sensor.json`, schema `ars.sensor-spec.v1`) and its lowering to camera rig rows.

A sensor part is a 0-DoF robot pack under `content/robots/sensors/<id>/` whose body origin is the `mount` frame
(the face it is screwed by: +Z into the part, the acceptor port convention of ars.base.contracts.robots.parts). Every
stream names a model site whose axes are OpenCV optical axes (+X right, +Y down, +Z forward) and lists its modes.
A `fisheye` stream also carries `lens`, a quantity whose value is the lens row {k, fov_deg} of
ars.base.contracts.render.lens (the same for every mode); it is a colour stream. A mode carries its own intrinsics because binning, cropping and rectification change them per resolution;
each mode is a quantity (`level`, `source`, `formula`) so measured, datasheet and inferred values stay apart.
LiDAR streams (`kind: lidar`, scan pattern + measurement model, no modes) follow ars.base.contracts.robots.lidar.

`rig_rows` turns one stream of a bound sensor into `ars.camera-rig.v1` rows mounted on the bound copy of that site
(`<binding>__optical_<stream>`, the fixed composer's name prefix), so intrinsics and the optical frame come from the
pack instead of being typed into the rig.
"""
from ars.base.contracts.scene.repo import resolve_reference
import math
from ars.base.contracts.validate import object_fields, vector
from ars.base.contracts.render.lens import fisheye, radius
from ars.base.contracts.robots.parts import LEVELS, quantity

SENSOR_SCHEMA = 'ars.sensor-spec.v1'
STREAM_KINDS = ('rgb', 'depth', 'ir')
PROJECTIONS = ('pinhole', 'fisheye')
RENDERED = ('rgb', 'depth')  # IR images are not rendered (follow-up); depth streams are pinhole
MAX_SIDE = 2048  # ars.base.contracts.render.camera resolution bound


def stream_lens(stream):
    """The lens row of a fisheye stream, None for a pinhole."""
    return stream['lens']['value'] if stream['projection'] == 'fisheye' else None


def mode_intrinsics(mode, stream):
    if 'intrinsics' in mode:return mode['intrinsics']
    width, height = mode['width'], mode['height']
    lens = stream_lens(stream)
    reach = math.tan if lens is None else lambda angle: radius(angle, lens['k'])  # image half-width over focal length
    hfov, vfov = stream['fov_deg']['value'][:2]
    return dict(fx=width/(2*reach(math.radians(hfov)/2)), fy=height/(2*reach(math.radians(vfov)/2)),
                cx=(width-1)/2, cy=(height-1)/2)


def _mode(mode, where, stream):
    object_fields(mode, {'width', 'height', 'fps', 'intrinsics', 'level', 'source', 'formula', 'basis'}, where)
    for key in ('width', 'height'):
        if type(mode.get(key)) is not int or mode[key] < 1:
            raise ValueError(f'{where}.{key} must be a positive integer')
    fps = mode.get('fps', [])
    if not isinstance(fps, list) or any(not isinstance(f, (int, float)) or f <= 0 for f in fps):
        raise ValueError(f'{where}.fps must list positive rates')
    if 'intrinsics' not in mode:
        fov = stream.get('fov_deg', {}).get('value')
        lens = stream_lens(stream)
        limit = 180 if lens is None else lens['fov_deg'] + 1e-9
        if not isinstance(fov, list) or len(fov)<2 or any(not isinstance(v,(float,int)) or not 0<v<limit for v in fov[:2]):
            raise ValueError(where + ': horizontal and vertical FOV required')
    intrinsics = mode_intrinsics(mode, stream)
    object_fields(intrinsics, {'fx', 'fy', 'cx', 'cy'}, where + '.intrinsics')
    if set(intrinsics) != {'fx', 'fy', 'cx', 'cy'}:
        raise ValueError(f'{where}.intrinsics needs fx, fy, cx, cy')
    for key, item in intrinsics.items():
        if not isinstance(item, (int, float)) or not math.isfinite(item) or (key in ('fx', 'fy') and item <= 0):
            raise ValueError(f'{where}.intrinsics.{key} must be finite (focal lengths positive)')
    if mode.get('level') not in LEVELS:
        raise ValueError(f'{where}: level must be one of {LEVELS}')
    if not isinstance(mode.get('source'), str) or not mode['source'].strip():
        raise ValueError(f'{where}: a source is required')
    if mode['level'] in ('inferred', 'derived') and not mode.get('formula'):
        raise ValueError(f'{where}: an {mode["level"]} mode states its formula')


# Optional depth model terms (world.render.sensor.depth); these values switch them off. A saturation signal of None
# is no threshold (nothing saturates); it stays a JSON value wherever the model is written.
DEPTH_MODEL_DEFAULTS = dict(base_hole_p=0., grazing=dict(start_deg=90., end_deg=90., hole_p=0.),
                            saturation=dict(signal=None, hole_p=0.), outlier=dict(p=0., disparity_px=0.),
                            systematic=dict(scale_std=0., disparity_std_px=0.))


def validate_depth_model(model, streams):
    kind = model.get('kind') if isinstance(model, dict) else None
    if kind not in ('active_stereo', 'passive_stereo', 'tof'):
        raise ValueError('unknown depth model kind')
    keys = {'iid_fraction', 'noise_window_px', 'depth_unit_m', 'pixel_jitter_px', 'min_z_m',
            'max_z_m', 'min_signal', 'max_incidence_deg', 'edge'}
    stereo = kind != 'tof'
    keys.update(('subpixel_px', 'disparity_step_px', 'noise_signal') if stereo else ('sigma_m_at_1m',))
    object_fields(model, keys | set(DEPTH_MODEL_DEFAULTS) | ({'kind', 'pair'} if stereo else {'kind'}),
                  'depth model')
    for key, default in DEPTH_MODEL_DEFAULTS.items():
        if key in model:
            value = quantity(model[key], 'depth model.' + key, kind=dict if isinstance(default, dict) else (int, float))
            if isinstance(default, dict):
                object_fields(value, set(default), 'depth model.' + key)
    if stereo:
        pair = model.get('pair')
        if not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1] or any(not isinstance(s, str) or s not in streams for s in pair):
            raise ValueError('depth model pair must name left and right streams')
    for key in keys:
        quantity(model.get(key), 'depth model.' + key, kind=dict if key in ('min_z_m', 'edge') else (int, float))


def depth_model(spec, stream_name, mode):
    streams = spec['streams']
    stream = streams[stream_name]
    if stream['kind'] != 'depth' or 'model' not in stream:
        raise ValueError(f'stream {stream_name} has no depth model')
    model = stream['model']
    values = {**DEPTH_MODEL_DEFAULTS}
    values.update({k: q['value'] if k not in DEPTH_MODEL_DEFAULTS or not isinstance(DEPTH_MODEL_DEFAULTS[k], dict)
                   else {**DEPTH_MODEL_DEFAULTS[k], **q['value']} for k, q in model.items() if k not in ('kind', 'pair')})
    w, h = mode['width'], mode['height']
    minima = values['min_z_m']
    size = f'{w}x{h}'
    if size not in minima:
        size = min(minima, key=lambda k: abs(int(k.split('x')[0]) - w))
    values.update(kind=model['kind'], fx=mode_intrinsics(mode, stream)['fx'],
                  min_z_m=minima[size] * (w / int(size.split('x')[0])))
    if 'pair' in model:
        positions = [streams[s]['frame']['value']['position'] for s in model['pair']]
        side = positions.index(stream['frame']['value']['position'])
        values.update(baseline_m=math.dist(*positions), reference=('left', 'right')[side])
    return values


def validate_streams(streams, *, embedded=False):
    for name, stream in streams.items():
        where = f'stream {name}'
        if not isinstance(name, str) or not name.replace('_', '').isalnum():
            raise ValueError(f'{where}: name must be alphanumeric with underscores')
        lensed = stream.get('projection') == 'fisheye'
        extra = ({'model'} if stream.get('kind') == 'depth' else set()) | ({'lens'} if lensed else set())
        object_fields(stream, extra | {'kind', 'projection', 'site', 'frame', 'fov_deg', 'shutter', 'modes'}, where)
        if stream.get('kind') not in STREAM_KINDS:
            raise ValueError(f'{where}: kind must be one of {STREAM_KINDS}')
        if stream.get('projection') not in PROJECTIONS:
            raise ValueError(f'{where}: projection must be one of {PROJECTIONS}')
        if lensed:
            if stream['kind'] == 'depth':
                raise ValueError(f'{where}: a fisheye stream gives colour only; declare depth as a pinhole stream')
            fisheye(quantity(stream.get('lens'), where + '.lens', kind=dict))
        if not isinstance(stream.get('site'), str) or not stream['site'] or (not embedded and stream['site'] != 'optical_' + name):
            raise ValueError(f'{where}: site must be optical_{name}')
        frame = quantity(stream.get('frame'), where + '.frame', kind=dict)
        object_fields(frame, {'position', 'quaternion'}, where + '.frame')
        vector(frame.get('position'), 3, where + '.frame.position')
        q = vector(frame.get('quaternion'), 4, where + '.frame.quaternion')
        if abs(sum(x * x for x in q) - 1.) > 1e-6:
            raise ValueError(f'{where}.frame.quaternion must be unit xyzw')
        for key in ('fov_deg', 'shutter'):
            if key in stream:
                quantity(stream[key], f'{where}.{key}')
        if 'model' in stream:
            validate_depth_model(stream['model'], streams)
        modes = stream.get('modes')
        if not isinstance(modes, list) or not modes:
            raise ValueError(f'{where}: modes required')
        seen = set()
        for index, mode in enumerate(modes):
            _mode(mode, f'{where}.modes[{index}]', stream)
            if (mode['width'], mode['height']) in seen:
                raise ValueError(f'{where}: duplicate mode {mode["width"]}x{mode["height"]}')
            seen.add((mode['width'], mode['height']))


def validate_sensor_spec(spec):
    object_fields(spec, {'schema', 'id', 'pack', 'kind', 'product', 'body', 'mount', 'default_stream', 'streams',
                         'collision', 'properties'}, 'sensor spec')
    if spec.get('schema') != SENSOR_SCHEMA:
        raise ValueError('unsupported sensor spec schema')
    for key in ('id', 'pack', 'kind'):
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError(f'sensor spec: {key} required')
    if not spec['kind'].startswith('sensor.'):
        raise ValueError('sensor spec: kind must be a sensor.* taxonomy node')
    body = spec.get('body', {})
    object_fields(body, {'dimensions_mm', 'mass_kg', 'inertia'}, 'sensor body')
    quantity(body.get('mass_kg'), 'body.mass_kg', kind=(int, float))
    if body['mass_kg']['value'] is None or body['mass_kg']['value'] <= 0:
        raise ValueError('sensor body: mass_kg must be positive')
    for key in ('dimensions_mm', 'inertia'):
        if key in body:
            quantity(body[key], 'body.' + key)
    mount = spec.get('mount')
    object_fields(mount, {'site', 'frame', 'interface', 'hole_pattern_mm', 'standard'}, 'sensor mount')
    if mount.get('site') != 'mount':
        raise ValueError('sensor mount: the mount site is named "mount" (body origin)')
    for key in ('frame', 'interface', 'hole_pattern_mm'):
        if key in mount:
            quantity(mount[key], 'mount.' + key)
    streams = spec.get('streams')
    if not isinstance(streams, dict) or not streams:
        raise ValueError('sensor spec: streams required')
    from ars.base.contracts.robots.lidar import KIND as LIDAR, validate_lidar_stream
    lidars = {name: s for name, s in streams.items() if isinstance(s, dict) and s.get('kind') == LIDAR}
    for name, stream in lidars.items():
        validate_lidar_stream(name, stream)
    if len(lidars) < len(streams):
        validate_streams({name: s for name, s in streams.items() if name not in lidars})
    if spec.get('default_stream') not in streams or streams[spec['default_stream']]['kind'] not in RENDERED + (LIDAR,):
        raise ValueError('sensor spec: default_stream must name a rendered (rgb/depth) or lidar stream')
    for key, item in spec.get('properties', {}).items():
        quantity(item, 'properties.' + key)
    return spec


def mode_of(stream, size=None):
    """The stream mode with resolution `size` ([w, h]), or the first listed mode."""
    if size is None:
        return stream['modes'][0]
    for mode in stream['modes']:
        if [mode['width'], mode['height']] == list(size):
            return mode
    raise ValueError(f'no {size[0]}x{size[1]} mode; listed: ' + ', '.join(f"{m['width']}x{m['height']}" for m in stream['modes']))


def rig_rows(spec, *, robot, binding, streams=None, mode=None, render=None, principal='calibrated'):
    """`ars.camera-rig.v1` camera rows for a sensor bound as `binding` on scene robot `robot`.

    `mode` picks the stream mode ([w, h]); `render` rescales that mode to a smaller image of the same aspect ratio
    (intrinsics scale with the pixel grid, pixel centres at integer coordinates). `principal='centred'` moves the
    principal point to the image centre for renderers that only take a vertical FOV and reports the shift.
    """
    validate_sensor_spec(spec)
    if principal not in ('calibrated', 'centred'):
        raise ValueError("principal must be 'calibrated' or 'centred'")
    names = streams or [spec['default_stream']]
    rows = []
    for name in names:
        stream = spec['streams'].get(name)
        if stream is None:
            close = [s for s in sorted(spec['streams']) if str(name) in s]
            raise ValueError(f'unknown stream {name}; listed: {sorted(spec["streams"])}'
                             + (f'; did you mean {close[0]}?' if len(close) == 1 else ''))
        if stream['kind'] not in RENDERED:
            raise ValueError(f'stream {name} is {stream["kind"]}; only rgb and depth streams are rendered')
        chosen = mode_of(stream, mode)
        width, height = chosen['width'], chosen['height']
        fx, fy, cx, cy = (mode_intrinsics(chosen, stream)[k] for k in ('fx', 'fy', 'cx', 'cy'))
        level = chosen['level']
        if render is not None:
            w, h = (int(v) for v in render)
            scale = w / width
            if w < 1 or h < 1 or abs(h - height * scale) > 1:
                raise ValueError(f'render size {w}x{h} must keep the {width}x{height} aspect ratio')
            # Pixel centres at integer coordinates: u' = (u + 0.5) * s - 0.5.
            fx, fy, cx, cy = fx * scale, fy * h / height, (cx + .5) * scale - .5, (cy + .5) * h / height - .5
            width, height = w, h
        if max(width, height) > MAX_SIDE:
            raise ValueError(f'{width}x{height} exceeds the rig limit {MAX_SIDE}; pick a smaller mode or pass render')
        shift = None
        if principal == 'centred':
            shift = [round((width - 1) / 2 - cx, 6), round((height - 1) / 2 - cy, 6)]
            cx, cy = (width - 1) / 2, (height - 1) / 2
        lens = stream_lens(stream)
        row = {'id': f'{robot}_{binding}_{name}', 'model': stream['projection'], 'width': width, 'height': height,
               'intrinsics': {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}, **({'lens': lens} if lens else {}),
               'mount': {'kind': 'robot_site', 'instance': robot, 'site': f'{binding}__{stream["site"]}',
                         'position': [0., 0., 0.], 'quaternion': [0., 0., 0., 1.]},
               'sensor': {'pack': spec['pack'], 'stream': name, 'mode': [chosen['width'], chosen['height']], 'level': level}}
        if shift is not None and any(shift):
            row['sensor']['principal_shift_px'] = shift
        rows.append(row)
    return rows


BINDING_SCHEMA = 'ars.sensor-binding.v1'
BINDING_MODES = ('end_effector', 'any')
RANGE_KEYS = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')  # metres and degrees about the binding pose's own axes


def validate_binding(item):
    """A scene `robots[i].sensors[]` record: the sensor pack fixed on one body of that robot.

    `{id, pack, pack_sha256, source_root, sensor_sha256, mode, body, position, quaternion, provenance{source, level},
    range?}`; `pack` is the sensor manifest, `position`/`quaternion` (xyzw) map the target body frame to the sensor
    mount frame, `range` lists closed intervals around that pose that the checks cover (`{"z": [-0.01, 0.01]}`)."""
    from ars.base.contracts.validate import identifier
    object_fields(item, {'schema', 'id', 'pack', 'pack_sha256', 'source_root', 'sensor_sha256', 'mode', 'body', 'position',
                         'quaternion', 'provenance', 'range'}, 'sensor binding')
    if item.get('schema', BINDING_SCHEMA) != BINDING_SCHEMA:
        raise ValueError('unsupported sensor binding schema')
    identifier(item.get('id'))
    if '__' in item['id']:
        raise ValueError('sensor binding id may not contain "__" (the composer prefix separator)')
    for key in ('pack', 'source_root', 'body'):
        if not isinstance(item.get(key), str) or not item[key]:
            raise ValueError(f'sensor binding: {key} required')
    for key in ('pack_sha256', 'sensor_sha256'):
        if not isinstance(item.get(key), str) or len(item[key]) != 64 or any(c not in '0123456789abcdef' for c in item[key]):
            raise ValueError(f'sensor binding: {key} must be 64 hex digits')
    if item.get('mode') not in BINDING_MODES:
        raise ValueError(f'sensor binding: mode must be one of {BINDING_MODES}')
    vector(item.get('position'), 3, 'sensor binding position')
    q = vector(item.get('quaternion'), 4, 'sensor binding quaternion')
    if abs(sum(x * x for x in q) - 1.) > 1e-6:
        raise ValueError('sensor binding quaternion must be unit xyzw')
    provenance = item.get('provenance')
    object_fields(provenance, {'source', 'level'}, 'sensor binding provenance')
    if provenance.get('level') not in LEVELS or not isinstance(provenance.get('source'), str) or not provenance['source'].strip():
        raise ValueError('sensor binding provenance needs a source and a level')
    for key, interval in item.get('range', {}).items():
        if key not in RANGE_KEYS:
            raise ValueError(f'sensor binding range: unknown key {key}; use {RANGE_KEYS}')
        low, high = vector(interval, 2, f'sensor binding range {key}')
        if not low <= 0 <= high:
            raise ValueError(f'sensor binding range {key} must contain the binding pose (min <= 0 <= max)')
    return item


def binding_attachment(item, base):
    """The ModelAttachment fields of a binding; relative paths resolve against the scene directory `base`."""
    from pathlib import Path
    validate_binding(item)
    return {'name': item['id'], 'site': '', 'pack': str(resolve_reference(Path(base), item['pack'])), 'pack_sha256': item['pack_sha256'],
            'body': item['body'], 'position': list(item['position']), 'quaternion': list(item['quaternion']),
            'source_root': str(resolve_reference(Path(base), item['source_root'])), 'sensor_sha256': item['sensor_sha256']}
