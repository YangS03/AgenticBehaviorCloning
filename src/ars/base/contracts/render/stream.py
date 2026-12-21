"""Engine-free viewport render stream contract: browser views, worker frame requests and binary frames."""
import json
import math
import re
import struct

from ars.base.contracts.validate import number, object_fields

VIEW_SCHEMA = 'ars.render-view.v1'
FRAME_SCHEMA = 'ars.render-frame.v1'
FRAME_MAGIC = b'ARSF'
# One stream per worker; limits follow the camera rig contract where they overlap.
STREAM_LIMITS = dict(max_streams=1, max_side=2048, max_pixels=4_194_304, quality=(50, 95), fps_cap=(5, 60),
                     owner_share_max=0.30, frame_wait_s=0.5, view_rate=30)
VIEW_FIELDS = {'schema', 'enabled', 'seq', 'renderer', 'width', 'height', 'intrinsics',
               'world_from_optical', 'quality', 'fps_cap'}
RELEASE_FIELDS = {'schema', 'enabled', 'seq'}
OPTIONAL_VIEW_FIELDS = {'options'}  # renderer options; each renderer declares and checks its own
_MAX_OPTIONS = 16
FRAME_FIELDS = {'schema', 'session_id', 'renderer', 'frame_seq', 'view_seq', 'generation', 'step', 'time_s',
                'config_sha256', 'width', 'height', 'render_ms', 'encode_ms', 'budget_limited'}
_MAX_HEADER = 4096


def renderer_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', value):
        raise ValueError('invalid renderer id')
    return value


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name}: expected an integer in [{low},{high}]')
    return value


def _matrix(value):
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in value):
        raise ValueError('world_from_optical: expected a 4x4 row-major matrix')
    m = [[number(x, 'world_from_optical') for x in row] for row in value]
    if any(abs(a - b) > 1e-9 for a, b in zip(m[3], (0., 0., 0., 1.))):
        raise ValueError('world_from_optical: last row must be 0 0 0 1')
    r = [row[:3] for row in m[:3]]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            if abs(dot - (1. if i == j else 0.)) > 1e-6:
                raise ValueError('world_from_optical: rotation must be orthonormal')
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    if abs(det - 1.) > 1e-6:
        raise ValueError('world_from_optical: rotation must be right-handed')
    return m


def _options(value):
    """Generic shape only: identifier keys with boolean or finite number values."""
    if not isinstance(value, dict) or len(value) > _MAX_OPTIONS:
        raise ValueError(f'render view options: expected an object with at most {_MAX_OPTIONS} entries')
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,31}', key):
            raise ValueError('render view options: invalid option name')
        if type(item) is bool:
            result[key] = item
        elif type(item) in (int, float) and math.isfinite(item):
            result[key] = item
        else:
            raise ValueError(f'render view options.{key}: expected a boolean or finite number')
    return result


def validate_view(value):
    """Return a normalized copy of one browser view; ``enabled: false`` releases the stream."""
    object_fields(value, VIEW_FIELDS | OPTIONAL_VIEW_FIELDS, 'render view')
    if value.get('schema') != VIEW_SCHEMA:
        raise ValueError('unsupported render view schema')
    if type(value.get('enabled')) is not bool:
        raise ValueError('render view: enabled must be a boolean')
    seq = _integer(value.get('seq'), 'seq', 0, 2 ** 53)
    if not value['enabled']:
        if set(value) != RELEASE_FIELDS:
            raise ValueError('render view release takes only schema, enabled and seq')
        return dict(schema=VIEW_SCHEMA, enabled=False, seq=seq)
    if set(value) - OPTIONAL_VIEW_FIELDS != VIEW_FIELDS:
        raise ValueError('render view: missing fields')
    width = _integer(value['width'], 'width', 1, STREAM_LIMITS['max_side'])
    height = _integer(value['height'], 'height', 1, STREAM_LIMITS['max_side'])
    if width * height > STREAM_LIMITS['max_pixels']:
        raise ValueError('render view pixel budget exceeded')
    given = value['intrinsics']
    object_fields(given, {'fx', 'fy', 'cx', 'cy'}, 'render view intrinsics')
    if set(given) != {'fx', 'fy', 'cx', 'cy'}:
        raise ValueError('render view intrinsics: missing fields')
    intrinsics = {k: number(given[k], k, positive=k in {'fx', 'fy'}) for k in ('fx', 'fy', 'cx', 'cy')}
    return dict(schema=VIEW_SCHEMA, enabled=True, seq=seq, renderer=renderer_id(value['renderer']),
                width=width, height=height, intrinsics=intrinsics, world_from_optical=_matrix(value['world_from_optical']),
                quality=_integer(value['quality'], 'quality', *STREAM_LIMITS['quality']),
                fps_cap=_integer(value['fps_cap'], 'fps_cap', *STREAM_LIMITS['fps_cap']),
                options=_options(value.get('options', {})))


def validate_frame_request(value):
    """Worker ``frame`` payload: the newest frame sequence the caller already holds."""
    object_fields(value, {'after'}, 'frame request')
    return dict(after=_integer(value.get('after'), 'after', 0, 2 ** 53))


def encode_frame(header, jpeg):
    """``ARSF`` | header length (u32 LE) | UTF-8 JSON header | JPEG bytes."""
    if set(header) != FRAME_FIELDS or header.get('schema') != FRAME_SCHEMA:
        raise ValueError('render frame header fields')
    if not isinstance(jpeg, (bytes, bytearray)) or not jpeg.startswith(b'\xff\xd8'):
        raise ValueError('render frame requires JPEG bytes')
    raw = json.dumps(header, allow_nan=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    if len(raw) > _MAX_HEADER:
        raise ValueError('render frame header too large')
    return FRAME_MAGIC + struct.pack('<I', len(raw)) + raw + bytes(jpeg)


def decode_frame(raw):
    raw = bytes(raw)
    if len(raw) < 8 or raw[:4] != FRAME_MAGIC:
        raise ValueError('not a render frame')
    (size,) = struct.unpack('<I', raw[4:8])
    if size > _MAX_HEADER or len(raw) < 8 + size:
        raise ValueError('truncated render frame')
    header = json.loads(raw[8:8 + size].decode('utf-8'))
    if not isinstance(header, dict) or set(header) != FRAME_FIELDS or header.get('schema') != FRAME_SCHEMA:
        raise ValueError('render frame header fields')
    if any(isinstance(v, float) and not math.isfinite(v) for v in header.values()):
        raise ValueError('render frame header must be finite')
    return header, raw[8 + size:]
