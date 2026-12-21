"""LiDAR streams of a sensor pack (`kind: lidar` in `ars.sensor-spec.v1`): scan pattern and measurement model.

A LiDAR stream is `{kind: "lidar", projection: "scan", site: "optical_<name>", frame, scan, model}`. The optical site's
axes are the LiDAR frame: +X azimuth 0, +Y azimuth 90 degrees (counter-clockwise seen from above), +Z the rotation
axis; elevation is measured up from the XY plane. Every entry of `scan` and `model` except `scan.kind` is a quantity
`{value, source, level}` so datasheet, measured and inferred numbers stay apart.

`scan.kind`:
- `spinning`: `elevations_deg` (one per channel), `azimuth_fov_deg` [start, end], `columns` (azimuth steps per frame),
  `frame_rate_hz`, `direction` (`ccw` | `cw`), optional `azimuth_offsets_deg` and `channel_time_offsets_s` (one per
  channel). A 2D scanner is a spinning pattern with one elevation.
- `nonrepetitive`: `points_per_second`, `frame_rate_hz`, `elevation_fov_deg` [low, high]; see
  ars.world.render.sensor.lidar.scan_pattern for the trajectory.

`model`: `min_range_m`; `max_range_m` {reflectivity: metres} at two reflectivities; `detection_at_max` (probability of
a return at that range); `detection_width` (log-range width of the fall-off); `sigma_floor_m` (precision on a strong
return); `sigma_ref` {sigma_m, range_m, reflectivity} (precision on a weak return); `range_resolution_m`;
`divergence_deg` [horizontal, vertical] full width at half maximum; `beam_samples` (1, 5 or 9 sub-rays);
`return_merge_m` (returns closer than this merge into one mixed point); `return_mode` (`strongest` | `first` | `last`).
"""
import math

from ars.base.contracts.validate import object_fields, vector
from ars.base.contracts.robots.parts import quantity

KIND, PROJECTION = 'lidar', 'scan'
SCAN_KINDS = ('spinning', 'nonrepetitive')
RETURN_MODES = ('strongest', 'first', 'last')
BEAM_SAMPLES = (1, 5, 9)
SPINNING = {'elevations_deg', 'azimuth_fov_deg', 'columns', 'frame_rate_hz', 'direction'}
SPINNING_OPTIONAL = {'azimuth_offsets_deg', 'channel_time_offsets_s'}
NONREPETITIVE = {'points_per_second', 'frame_rate_hz', 'elevation_fov_deg'}
MODEL = {'min_range_m', 'max_range_m', 'detection_at_max', 'detection_width', 'sigma_floor_m', 'sigma_ref',
         'range_resolution_m', 'divergence_deg', 'beam_samples', 'return_merge_m', 'return_mode'}


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a positive number')
    return float(value)


def _numbers(value, name, length=None):
    if not isinstance(value, list) or not value or (length is not None and len(value) != length):
        raise ValueError(f'{name} must list {length or "some"} numbers')
    return [float(x) for x in vector(value, len(value), name)]


def validate_scan(scan, where='scan'):
    kind = scan.get('kind') if isinstance(scan, dict) else None
    if kind not in SCAN_KINDS:
        raise ValueError(f'{where}.kind must be one of {SCAN_KINDS}')
    keys = SPINNING if kind == 'spinning' else NONREPETITIVE
    object_fields(scan, keys | {'kind'} | (SPINNING_OPTIONAL if kind == 'spinning' else set()), where)
    values = {k: quantity(scan.get(k), f'{where}.{k}') for k in keys | (scan.keys() - {'kind'})}
    _positive(values['frame_rate_hz'], f'{where}.frame_rate_hz')
    if kind == 'spinning':
        elevations = _numbers(values['elevations_deg'], f'{where}.elevations_deg')
        if any(abs(e) >= 90 for e in elevations):
            raise ValueError(f'{where}.elevations_deg must lie inside (-90, 90)')
        start, end = _numbers(values['azimuth_fov_deg'], f'{where}.azimuth_fov_deg', 2)
        if not 0 < end - start <= 360:
            raise ValueError(f'{where}.azimuth_fov_deg must span (0, 360] degrees')
        if type(values['columns']) is not int or values['columns'] < 1:
            raise ValueError(f'{where}.columns must be a positive integer')
        if values['direction'] not in ('ccw', 'cw'):
            raise ValueError(f'{where}.direction must be ccw or cw')
        for key in SPINNING_OPTIONAL & values.keys():
            _numbers(values[key], f'{where}.{key}', len(elevations))
    else:
        _positive(values['points_per_second'], f'{where}.points_per_second')
        low, high = _numbers(values['elevation_fov_deg'], f'{where}.elevation_fov_deg', 2)
        if not -90 < low < high < 90:
            raise ValueError(f'{where}.elevation_fov_deg must be [low, high] inside (-90, 90)')
    return scan


def validate_model(model, where='model'):
    object_fields(model, MODEL, where)
    values = {k: quantity(model.get(k), f'{where}.{k}') for k in MODEL}
    for key in ('min_range_m', 'detection_width', 'sigma_floor_m', 'range_resolution_m', 'return_merge_m'):
        _positive(values[key], f'{where}.{key}')
    maxima = values['max_range_m']
    if not isinstance(maxima, dict) or len(maxima) != 2:
        raise ValueError(f'{where}.max_range_m must give the range at two reflectivities')
    pairs = sorted((float(k), _positive(v, f'{where}.max_range_m')) for k, v in maxima.items())
    if not 0 < pairs[0][0] < pairs[1][0] <= 1 or not pairs[0][1] < pairs[1][1]:
        raise ValueError(f'{where}.max_range_m: reflectivities in (0, 1], range growing with reflectivity')
    if not 0 < values['detection_at_max'] < 1:
        raise ValueError(f'{where}.detection_at_max must lie in (0, 1)')
    ref = values['sigma_ref']
    object_fields(ref, {'sigma_m', 'range_m', 'reflectivity'}, f'{where}.sigma_ref')
    for key in ('sigma_m', 'range_m', 'reflectivity'):
        _positive(ref.get(key), f'{where}.sigma_ref.{key}')
    if ref['sigma_m'] <= values['sigma_floor_m']:
        raise ValueError(f'{where}.sigma_ref.sigma_m must exceed sigma_floor_m')
    for d in _numbers(values['divergence_deg'], f'{where}.divergence_deg', 2):
        _positive(d, f'{where}.divergence_deg')
    if values['beam_samples'] not in BEAM_SAMPLES:
        raise ValueError(f'{where}.beam_samples must be one of {BEAM_SAMPLES}')
    if values['return_mode'] not in RETURN_MODES:
        raise ValueError(f'{where}.return_mode must be one of {RETURN_MODES}')
    return model


def validate_lidar_stream(name, stream, where=None):
    where = where or f'stream {name}'
    object_fields(stream, {'kind', 'projection', 'site', 'frame', 'scan', 'model'}, where)
    if stream.get('kind') != KIND or stream.get('projection') != PROJECTION:
        raise ValueError(f'{where}: a LiDAR stream has kind lidar and projection scan')
    if stream.get('site') != 'optical_' + name:
        raise ValueError(f'{where}: site must be optical_{name}')
    frame = quantity(stream.get('frame'), where + '.frame', kind=dict)
    object_fields(frame, {'position', 'quaternion'}, where + '.frame')
    vector(frame.get('position'), 3, where + '.frame.position')
    q = vector(frame.get('quaternion'), 4, where + '.frame.quaternion')
    if abs(sum(x * x for x in q) - 1.) > 1e-6:
        raise ValueError(f'{where}.frame.quaternion must be unit xyzw')
    validate_scan(stream.get('scan'), where + '.scan')
    validate_model(stream.get('model'), where + '.model')
    return stream


def values(block):
    """Plain values of a scan or model block (quantities unwrapped)."""
    return {k: (v if k == 'kind' else v['value']) for k, v in block.items()}


def lidar_model(spec, stream_name):
    """(scan, model) plain-value dicts of a LiDAR stream; the model gains the max-range exponent `q`, the reference
    reflectivity/range `rho1`/`r1` and the noise scale `sigma_c` (sigma = sqrt(floor^2 + (sigma_c / signal)^2))."""
    stream = spec['streams'][stream_name]
    if stream.get('kind') != KIND:
        raise ValueError(f'stream {stream_name} is not a LiDAR stream')
    scan, model = values(stream['scan']), values(stream['model'])
    (rho1, r1), (rho2, r2) = sorted((float(k), float(v)) for k, v in model['max_range_m'].items())
    ref = model['sigma_ref']
    model.update(rho1=rho1, r1=r1, q=math.log(r2 / r1) / math.log(rho2 / rho1),
                 sigma_c=math.sqrt(ref['sigma_m'] ** 2 - model['sigma_floor_m'] ** 2) * ref['reflectivity'] / ref['range_m'] ** 2)
    return scan, model
