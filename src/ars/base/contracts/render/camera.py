"""Versioned camera rigs (pinhole and fisheye); parsing never imports the rendering runtime."""
from dataclasses import dataclass, field, replace
from pathlib import Path
import hashlib
import json
import re
from ars.base.contracts.render.lens import fisheye
from ars.base.contracts.validate import identifier, number, object_fields, read_json, vector

MAX_PIXELS = 4_194_304
MODELS = ('pinhole', 'fisheye')


FINAL_VIDEO_BOX = (640, 480)


def recording_width(name, width, height, panel_height, free_width):
    """Width drawn by the recording viewport before H.264 padding."""
    return free_width if width is None else max(2, round(width * panel_height / height))


def fitted(width, height, box=FINAL_VIDEO_BOX):
    """(render height, frame [width, height]) of a width x height camera fitted into ``box`` with its own aspect:
    render_recording draws a camera at the given height, scaling its intrinsics (same field of view), on an even
    H.264 frame."""
    h = max(2, round(height * min(box[0] / width, box[1] / height)))
    w = recording_width(None, width, height, h, box[0])
    return h, [w + w % 2, h + h % 2]


def final_camera_size(camera, width, height, box=FINAL_VIDEO_BOX):
    """Encoded size of the recording viewport selected by this name."""
    h, _ = fitted(width, height, box)
    w = recording_width(camera, width, height, h, box[0])
    return [w + w % 2, h + h % 2]


def size_problem(camera, actual, expected):
    if actual != expected:
        return f"seal render: {camera} size {actual!r}, not {expected!r}; use the designated camera's fitted size"
    return None


def camera_size_problems(rows):
    for camera, width, height in rows:
        expected = fitted(width, height)[1]
        if why := size_problem(camera, final_camera_size(camera, width, height), expected):
            yield why



def recorded_camera_id(name):
    """The designated camera id (camera rig `id`) of a recorded camera: `cam_<name>`, each character outside
    [A-Za-z0-9_-] as `_`. Recordings name cameras by their source (a DROID serial such as 17225336); that name stays
    source metadata in cameras.json and recording.json, and this is the one mapping to a scene camera id."""
    return 'cam_' + re.sub(r'[^A-Za-z0-9_-]', '_', str(name))


def camera_names(value):
    if not isinstance(value, list) or not value:
        raise ValueError('camera names require a nonempty list')
    for name in value:identifier(name)
    if len(set(value)) != len(value):raise ValueError('duplicate camera name')
    return tuple(value)


def exact(value, keys, where):
    object_fields(value, keys, where)
    if set(value) != set(keys):
        raise ValueError(where + ': missing fields')


@dataclass(frozen=True)
class CameraMount:
    kind: str
    position: tuple
    quaternion: tuple
    instance: str = ''
    site: str = ''
    sensor: str = ''
    stream: str = ''

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError('camera mount must be an object')
        kind = value.get('kind')
        if kind == 'sensor':
            exact(value, {'kind', 'instance', 'sensor', 'stream'}, 'sensor mount')
            for key in ('instance', 'sensor', 'stream'):
                identifier(value[key])
            return cls(kind, (0., 0., 0.), (0., 0., 0., 1.), value['instance'],
                       sensor=value['sensor'], stream=value['stream'])
        if kind not in {'world', 'robot_site'}:
            raise ValueError('camera mount kind must be world, robot_site or sensor')
        keys = {'kind', 'position', 'quaternion'}
        if kind == 'robot_site':
            keys |= {'instance', 'site'}
            identifier(value.get('instance'))
            if not isinstance(value.get('site'), str) or not value['site']:
                raise ValueError('camera site must be a nonempty model site name')
        exact(value, keys, 'camera mount')
        position = vector(value['position'], 3, 'camera position')
        quaternion = vector(value['quaternion'], 4, 'camera quaternion')
        if abs(sum(x*x for x in quaternion) - 1.) > 1e-6:
            raise ValueError('camera quaternion must be unit xyzw')
        return cls(kind, position, quaternion, value.get('instance', ''), value.get('site', ''))

    def to_dict(self):
        if self.kind == 'sensor':
            return dict(kind='sensor', instance=self.instance, sensor=self.sensor, stream=self.stream)
        value = dict(kind=self.kind, position=list(self.position), quaternion=list(self.quaternion))
        if self.kind == 'robot_site':
            value.update(instance=self.instance, site=self.site)
        return value


SENSOR_FIELDS = {'pack', 'stream', 'mode', 'level', 'principal_shift_px'}


def camera_sensor(value):
    """Optional provenance of a row lowered from a sensor part (ars.base.contracts.robots.sensor.rig_rows)."""
    object_fields(value, SENSOR_FIELDS, 'camera sensor')
    for key in ('pack', 'stream', 'level'):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f'camera sensor: {key} required')
    vector(value.get('mode'), 2, 'camera sensor mode', positive=True)
    if 'principal_shift_px' in value:
        vector(value['principal_shift_px'], 2, 'camera sensor principal_shift_px')
    return json.dumps(value, sort_keys=True, separators=(',', ':'))  # canonical text keeps the frozen row hashable


def calibration(dimensions, given):
    """(fx, fy, cx, cy) of a checked image size and intrinsics row (pinhole or fisheye)."""
    for key in ('width', 'height'):
        if type(dimensions[key]) is not int or not 1 <= dimensions[key] <= 2048:
            raise ValueError('camera resolution must be integers in [1,2048]')
    exact(given, {'fx', 'fy', 'cx', 'cy'}, 'camera intrinsics')
    return tuple(number(given[k], k, positive=k in {'fx', 'fy'}) for k in ('fx', 'fy', 'cx', 'cy'))


def lens_row(value):
    return '' if value is None else json.dumps(fisheye(value), sort_keys=True, separators=(',', ':'))


@dataclass(frozen=True)
class SensorCamera:
    id: str
    mount: CameraMount
    mode: tuple = ()
    depth_model: str = ''

    def to_dict(self):
        return dict(id=self.id, mount=self.mount.to_dict(), **({'mode': list(self.mode)} if self.mode else {}),
                    **({'depth_model': self.depth_model} if self.depth_model else {}))

    def resolve(self, models):
        from ars.base.contracts.robots.sensor import mode_of, mode_intrinsics, depth_model, stream_lens, RENDERED
        mount = self.mount
        robot = next((r for r in models if r.name == mount.instance), None)
        if robot is None:raise ValueError('unknown camera robot: ' + mount.instance)
        attachment = next((a for a in robot.attachments if a.name == mount.sensor), None)
        if attachment:
            from ars.base.contracts.robots.sensor import validate_sensor_spec
            path = Path(attachment.pack).with_name('sensor.json')
            if attachment.sensor_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != attachment.sensor_sha256:
                raise ValueError('camera sensor specification hash mismatch')
            spec = validate_sensor_spec(read_json(path))
            prefix = attachment.name + '__'
        else:
            manifest = Path(robot.pack)
            pack = read_json(manifest)
            path = (manifest.parent/pack['semantics']).resolve()
            if not path.is_relative_to(manifest.parent) or hashlib.sha256(path.read_bytes()).hexdigest() != pack['semantics_sha256']:
                raise ValueError('camera robot semantics path or hash mismatch')
            semantics = read_json(path)
            spec = semantics.get('embedded_sensors', {}).get(mount.sensor)
            if spec is None:raise ValueError('unknown camera sensor: ' + mount.sensor)
            prefix = ''
        stream = spec['streams'].get(mount.stream)
        if not stream or stream['kind'] not in RENDERED:
            raise ValueError('unknown or unsupported camera stream: ' + mount.stream)
        mode = mode_of(stream, self.mode or None)
        width, height = mode['width'], mode['height']
        k = mode_intrinsics(mode, stream)
        resolved = depth_model(spec, mount.stream, mode) if self.depth_model else None
        return Camera(self.id, width, height, calibration(mode, k), replace(mount, site=prefix + stream['site']),
                      declaration=self, depth_model=self.depth_model, resolved_model=resolved, lens=lens_row(stream_lens(stream)))


@dataclass(frozen=True)
class Camera:
    id: str
    width: int
    height: int
    intrinsics: tuple
    mount: CameraMount
    sensor: str = ''  # canonical JSON; additive: absent on hand-written rows, so their bytes and rig sha256 are unchanged

    declaration: SensorCamera | None = None
    depth_model: str = ''
    resolved_model: dict | None = field(default=None, hash=False)
    lens: str = ''  # canonical JSON of a fisheye's {k, fov_deg} (base.contracts.render.lens); '' is a pinhole

    @classmethod
    def from_dict(cls, value):
        selected = value.get('depth_model', '') if isinstance(value, dict) else ''
        if isinstance(value, dict) and 'depth_model' in value and selected != 'sensor':
            raise ValueError('depth_model must be sensor')
        if isinstance(value, dict) and isinstance(value.get('mount'), dict) and value['mount'].get('kind') == 'sensor':
            exact(value, {'id', 'mount'} | ({'mode', 'depth_model'} & value.keys()), 'sensor camera')
            identifier(value['id'])
            mode = value.get('mode', ())
            if 'mode' in value and (not isinstance(mode, list) or len(mode) != 2 or any(type(v) != int or v < 1 for v in mode)):
                raise ValueError('sensor camera mode must be [width,height]')
            return SensorCamera(value['id'], CameraMount.from_dict(value['mount']), tuple(mode), selected)
        keys = {'id', 'model', 'width', 'height', 'intrinsics', 'mount'}
        if value.get('model') not in MODELS:
            raise ValueError(f'camera model must be one of {MODELS}')
        if value['model'] == 'fisheye':
            keys.add('lens')
        exact(value, keys | ({'sensor', 'depth_model'} & set(value)), 'camera')
        identifier(value['id'])
        lens = lens_row(value.get('lens'))
        intrinsics = calibration(value, value['intrinsics'])
        sensor = camera_sensor(value['sensor']) if 'sensor' in value else ''
        resolved = None
        if selected:
            from ars.base.contracts.robots.sensor import depth_model, mode_of
            if lens:
                raise ValueError('depth_model: a fisheye camera gives colour only')
            if not sensor:
                raise ValueError('depth_model requires a sensor camera')
            provenance = value['sensor']
            path = Path(__file__).resolve().parents[5] / provenance['pack'] / 'sensor.json'
            spec = read_json(path)
            name = provenance['stream']
            if name not in spec['streams']:
                raise ValueError('unknown camera stream: ' + name)
            resolved = depth_model(spec, name, mode_of(spec['streams'][name], provenance['mode']))
        return cls(value['id'], value['width'], value['height'], intrinsics, CameraMount.from_dict(value['mount']), sensor,
                   depth_model=selected, resolved_model=resolved, lens=lens)

    def calibration(self):
        return self.intrinsics

    def view(self, width=None, height=None):
        """The camera as a render view (size, intrinsics, a fisheye's lens), optionally drawn at another size of the
        same picture: pixel centres are integers, u' = (u + 0.5) s - 0.5, and the lens does not change."""
        fx, fy, cx, cy = self.intrinsics
        if width is not None:
            sx, sy = width / self.width, height / self.height
            fx, fy, cx, cy = fx * sx, fy * sy, (cx + .5) * sx - .5, (cy + .5) * sy - .5
        return dict(width=width or self.width, height=height or self.height, intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy),
                    **({'lens': json.loads(self.lens)} if self.lens else {}))

    def to_dict(self):
        if self.declaration:return self.declaration.to_dict()
        value = dict(id=self.id, model='fisheye' if self.lens else 'pinhole', width=self.width, height=self.height,
                     intrinsics=dict(zip(('fx', 'fy', 'cx', 'cy'), self.intrinsics)), mount=self.mount.to_dict())
        if self.lens:
            value['lens'] = json.loads(self.lens)
        if self.depth_model:
            value['depth_model'] = self.depth_model
        if self.sensor:
            value['sensor'] = json.loads(self.sensor)
        return value


@dataclass(frozen=True)
class CameraRig:
    cameras: tuple

    @classmethod
    def from_dict(cls, value, models=None):
        exact(value, {'schema', 'cameras'}, 'camera rig')
        if value['schema'] != 'ars.camera-rig.v1':
            raise ValueError('unsupported camera rig schema')
        rows = value['cameras']
        if not isinstance(rows, list) or not rows:
            raise ValueError('camera rig requires at least one camera')
        cameras = tuple(Camera.from_dict(row) for row in rows)
        if len({c.id for c in cameras}) != len(cameras):
            raise ValueError('duplicate camera id')
        if models is not None:
            cameras = tuple(c.resolve(models) if isinstance(c, SensorCamera) else c for c in cameras)
        if sum(c.width*c.height for c in cameras if isinstance(c, Camera)) > MAX_PIXELS:
            raise ValueError('camera rig pixel budget exceeded')
        return cls(cameras)

    def to_dict(self):
        return dict(schema='ars.camera-rig.v1', cameras=[c.to_dict() for c in self.cameras])

    @property
    def sha256(self):
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()


def load_camera_rig(path):
    return CameraRig.from_dict(read_json(path))
