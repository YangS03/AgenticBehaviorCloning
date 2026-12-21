"""Procedural camera parts: a parametric body + lens for cameras without vendor CAD (`ars.procedural-camera.v1`).

Parameters (every fact a `{value, source, level}` quantity; retail-listing values carry level `listing`):

- `shape`: `box` (housing `body_mm` = [width, height, depth]), `cylinder` (probe `body_mm` = [diameter, length], the
  front cap is the lens) or `board_lens` (`body_mm` = [width, height, board thickness], optional `holder_mm` =
  [width, height, depth] lens holder on the board);
- `lens_mm`: `{diameter, length, offset?}` barrel in front of the housing or holder, `offset` = [right, up] of its axis
  from the face centre (mm);
- `mount`: `{face: bottom | back, standard?, interface?}`; the mount frame (pack body origin, +Z into the part) sits on
  that face's centre: `bottom` keeps the camera frame axes (+X forward, +Y left, +Z up), `back` turns +Z forward;
- `mass_g`, or `density_kg_m3` when the mass is unknown (the mass is then `inferred` from the generated volume);
- `stream`: `{name?, kind?, resolution [w, h], hfov_deg, fps?}`; one pinhole mode with fx = fy = (W/2)/tan(HFOV/2) and
  the principal point at the image centre (`inferred`). HFOV above MAX_PINHOLE_HFOV_DEG is refused: it needs a lens.
- a fisheye `stream`: `{name?, lens, modes}` instead: `lens` is a quantity of the lens row {k, fov_deg}
  (ars.base.contracts.render.lens), and each mode carries its calibrated intrinsics, `level` and `source`.

Geometry: each primitive (housing, holder, barrel) is one closed convex mesh. The visual mesh is their union and every
primitive is also a collision hull, so `collision.covers_visual` holds exactly; inertia comes from the mass spread
uniformly over the primitives' volume. The optical frame sits on the lens axis at the front of the barrel (housing face
when there is no barrel). The pack records its parameters in `procedural.json` and `provenance.json`.
"""
from pathlib import Path
import hashlib
import json
import math
import re
import tempfile

import numpy as np

from ars.base.contracts.validate import object_fields
from ars.base.contracts.render.lens import fisheye
from ars.base.contracts.robots.parts import quantity

PARAMS_SCHEMA = 'ars.procedural-camera.v1'
SHAPES = ('box', 'cylinder', 'board_lens')
FACES = ('bottom', 'back')
MAX_PINHOLE_HFOV_DEG = 120.
SEGMENTS = 32
GENERATOR = 'ars.world.robots.parts.sensors.procedural'
# Camera frame C: +X forward (optical axis), +Y left, +Z up. OpenCV optical axes expressed in C (columns x, y, z).
OPTICAL_IN_CAMERA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
# Mount frame on a back face (columns x, y, z in C): +Z forward into the part, +X up, +Y right.
BACK_MOUNT = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
_ID = re.compile(r'^[a-z0-9][a-z0-9-]*$')


def _positive(values, n, name):
    if not isinstance(values, list) or len(values) != n or any(not isinstance(v, (int, float)) or not v > 0 for v in values):
        raise ValueError(f'{name} must list {n} positive numbers')
    return [float(v) for v in values]


def validate_params(params):
    object_fields(params, {'schema', 'id', 'vendor', 'product', 'label', 'kind', 'shape', 'body_mm', 'lens_mm', 'holder_mm',
                           'mount', 'mass_g', 'density_kg_m3', 'stream', 'notes'}, 'procedural camera')
    if params.get('schema') != PARAMS_SCHEMA:
        raise ValueError(f'procedural camera: schema must be {PARAMS_SCHEMA}')
    if not isinstance(params.get('id'), str) or not _ID.match(params['id']):
        raise ValueError('procedural camera: id must be lowercase letters, digits and dashes')
    for key in ('vendor', 'product'):
        if not isinstance(params.get(key), str) or not params[key]:
            raise ValueError(f'procedural camera: {key} required')
    if not params.get('kind', 'sensor.camera.rgb.pinhole').startswith('sensor.camera.'):
        raise ValueError('procedural camera: kind must be a sensor.camera.* taxonomy node')
    shape = params.get('shape')
    if shape not in SHAPES:
        raise ValueError(f'procedural camera: shape must be one of {SHAPES}')
    _positive(quantity(params.get('body_mm'), 'body_mm'), 2 if shape == 'cylinder' else 3, 'body_mm')
    if 'lens_mm' in params:
        if shape == 'cylinder':
            raise ValueError('procedural camera: a cylinder probe has its lens in the front cap; lens_mm is not used')
        lens = quantity(params['lens_mm'], 'lens_mm', kind=dict)
        object_fields(lens, {'diameter', 'length', 'offset'}, 'lens_mm')
        _positive([lens.get('diameter'), lens.get('length')], 2, 'lens_mm diameter/length')
        offset = lens.get('offset', [0, 0])
        if not isinstance(offset, list) or len(offset) != 2 or any(not isinstance(v, (int, float)) for v in offset):
            raise ValueError('lens_mm.offset must be [right, up] in mm')
    if 'holder_mm' in params:
        if shape != 'board_lens':
            raise ValueError('procedural camera: holder_mm is for board_lens cameras')
        _positive(quantity(params['holder_mm'], 'holder_mm'), 3, 'holder_mm')
    mount = params.get('mount')
    object_fields(mount, {'face', 'standard', 'interface'}, 'mount')
    if mount.get('face') not in FACES:
        raise ValueError(f'mount.face must be one of {FACES}')
    if 'interface' in mount:
        quantity(mount['interface'], 'mount.interface')
    if ('mass_g' in params) == ('density_kg_m3' in params):
        raise ValueError('procedural camera: give mass_g or (when the mass is unknown) density_kg_m3')
    for key in ('mass_g', 'density_kg_m3'):
        if key in params and not quantity(params[key], key, kind=(int, float)) > 0:
            raise ValueError(f'{key} must be positive')
    stream = params.get('stream')
    if 'lens' in stream:
        object_fields(stream, {'name', 'lens', 'modes'}, 'stream')
        fisheye(quantity(stream['lens'], 'stream.lens', kind=dict))
        return params
    object_fields(stream, {'name', 'kind', 'resolution', 'hfov_deg', 'fps'}, 'stream')
    if stream.get('kind', 'rgb') not in ('rgb', 'depth'):
        raise ValueError('stream.kind must be rgb or depth')
    resolution = quantity(stream.get('resolution'), 'stream.resolution')
    if not isinstance(resolution, list) or len(resolution) != 2 or any(type(v) is not int or v < 1 for v in resolution):
        raise ValueError('stream.resolution must be [width, height] pixels')
    hfov = quantity(stream.get('hfov_deg'), 'stream.hfov_deg', kind=(int, float))
    if not 0 < hfov <= MAX_PINHOLE_HFOV_DEG:
        raise ValueError(f'stream.hfov_deg {hfov} is outside (0, {MAX_PINHOLE_HFOV_DEG}]: a pinhole model does not fit; declare the lens (stream.lens)')
    if 'fps' in stream:
        quantity(stream['fps'], 'stream.fps', kind=list)
    return params


# --- geometry -----------------------------------------------------------------------------------------------------

def box_mesh(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def cylinder_mesh(x0, x1, centre_yz, radius, segments=SEGMENTS):
    """Closed prism along +X whose polygon circumscribes the circle (the hull covers the true barrel)."""
    r = radius / math.cos(math.pi / segments)
    a = 2 * math.pi * (np.arange(segments) + .5) / segments
    ring = np.c_[centre_yz[0] + r * np.cos(a), centre_yz[1] + r * np.sin(a)]
    v = np.r_[np.c_[np.full(segments, x0), ring], np.c_[np.full(segments, x1), ring], [[x0, *centre_yz], [x1, *centre_yz]]]
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [[i, j, segments + j], [i, segments + j, segments + i],
                  [2 * segments, j, i], [2 * segments + 1, segments + i, segments + j]]
    return v, np.array(faces)


def primitives(params):
    """[(name, vertices_m, faces)] in the camera frame (origin at the back face centre) and the optical centre."""
    mm = 1e-3
    shape = params['shape']
    body = [v * mm for v in params['body_mm']['value']]
    parts = []
    if shape == 'cylinder':
        diameter, length = body
        parts.append(('housing', *cylinder_mesh(0., length, (0., 0.), diameter / 2)))
        return parts, np.array([length, 0., 0.]), {'width': diameter, 'height': diameter, 'bottom_x': length / 2}
    width, height, depth = body
    parts.append(('housing' if shape == 'box' else 'board', *box_mesh((0., -width / 2, -height / 2), (depth, width / 2, height / 2))))
    front = depth
    lens = params.get('lens_mm', {}).get('value')
    right, up = [v * mm for v in (lens or {}).get('offset', [0., 0.])]
    axis = (-right, up)  # +Y is left
    if 'holder_mm' in params:
        hw, hh, hd = [v * mm for v in params['holder_mm']['value']]
        parts.append(('holder', *box_mesh((front, axis[0] - hw / 2, axis[1] - hh / 2), (front + hd, axis[0] + hw / 2, axis[1] + hh / 2))))
        front += hd
    if lens:
        parts.append(('lens', *cylinder_mesh(front, front + lens['length'] * mm, axis, lens['diameter'] * mm / 2)))
        front += lens['length'] * mm
    return parts, np.array([front, *axis]), {'width': width, 'height': height, 'bottom_x': depth / 2}


def mount_transform(params, extent):
    """(origin, R) of the mount frame in the camera frame; R's columns are the mount axes."""
    if params['mount']['face'] == 'bottom':
        return np.array([extent['bottom_x'], 0., -extent['height'] / 2]), np.eye(3)
    return np.zeros(3), BACK_MOUNT


def mass_properties(meshes, mass):
    """Uniform-density mass properties of non-overlapping closed meshes: (volume m^3, com, 3x3 inertia at com)."""
    import trimesh
    rows = [trimesh.Trimesh(v, f, process=False) for v, f in meshes]
    volume = sum(m.volume for m in rows)
    if not volume > 0:
        raise ValueError('generated meshes enclose no volume')
    density = mass / volume
    masses = [density * m.volume for m in rows]
    com = sum(mi * m.center_mass for mi, m in zip(masses, rows)) / mass
    inertia = np.zeros((3, 3))
    for mi, m in zip(masses, rows):
        d = m.center_mass - com
        inertia += m.moment_inertia * density + mi * (d @ d * np.eye(3) - np.outer(d, d))
    # Keep twelve significant digits at the tensor scale across platform math libraries.
    decimals = 11 - int(np.floor(np.log10(np.max(np.abs(inertia)))))
    return volume, com, np.round(inertia, decimals) + 0.


def write_obj(path, meshes):
    lines, base = [], 1
    for v, f in meshes:
        lines += ['v %.9g %.9g %.9g' % tuple(p) for p in v]
        lines += ['f %d %d %d' % tuple(t + base) for t in f]
        base += len(v)
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


# --- spec ---------------------------------------------------------------------------------------------------------

def quaternion_xyzw(matrix):
    from scipy.spatial.transform import Rotation
    return [float(round(x, 12)) for x in Rotation.from_matrix(matrix).as_quat()]


def pinhole_mode(resolution, hfov, fps=None):
    """One pinhole mode from a horizontal field of view (square pixels, centred principal point)."""
    width, height = resolution['value']
    f = (width / 2) / math.tan(math.radians(hfov['value']) / 2)
    return {'width': width, 'height': height, 'fps': list(fps['value']) if fps else [],
            'intrinsics': {'fx': f, 'fy': f, 'cx': (width - 1) / 2, 'cy': (height - 1) / 2},
            'level': 'inferred', 'source': f"{hfov['source']} (HFOV, {hfov['level']}); {resolution['source']} (resolution, {resolution['level']})",
            'formula': f"fx = fy = (W/2)/tan(HFOV/2), HFOV {hfov['value']} deg; cx = (W-1)/2, cy = (H-1)/2",
            'basis': 'ideal square-pixel pinhole from the stated horizontal field of view; lens distortion and crop change the delivered value'}


def sources(node):
    """Every cited source string in a parameter tree."""
    found = []
    if isinstance(node, dict):
        if isinstance(node.get('source'), str) and 'level' in node:
            found.append(node['source'])
        for item in node.values():
            found += sources(item)
    elif isinstance(node, list):
        for item in node:
            found += sources(item)
    return found


def canonical_sha256(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build(params, folder):
    """Write the visual/hull OBJ files into `folder`; return the write_sensor_pack arguments."""
    params = validate_params(params)
    folder = Path(folder)
    parts, optical, extent = primitives(params)
    origin, rotation = mount_transform(params, extent)
    to_mount = lambda v: (v - origin) @ rotation  # p_M = R^T (p_C - o)
    meshes = [(to_mount(v), f) for _, v, f in parts]
    visual = folder / 'visual.obj'
    write_obj(visual, meshes)
    hulls = []
    for (name, _, _), mesh in zip(parts, meshes):
        hulls.append(folder / f'hull_{len(hulls):02d}_{name}.obj')
        write_obj(hulls[-1], [mesh])
    if 'mass_g' in params:
        mass = {'value': params['mass_g']['value'] / 1e3, 'source': params['mass_g']['source'], 'level': params['mass_g']['level']}
        volume, com, inertia = mass_properties(meshes, mass['value'])
    else:
        density = params['density_kg_m3']
        volume, _, _ = mass_properties(meshes, 1.)
        mass = {'value': round(density['value'] * volume, 6), 'source': f"{GENERATOR}: density_kg_m3 x generated volume ({density['source']})",
                'level': 'inferred'}
        volume, com, inertia = mass_properties(meshes, mass['value'])
    stream = params['stream']
    name = stream.get('name', 'color')
    optical_rotation = rotation.T @ OPTICAL_IN_CAMERA
    frame = {'value': {'position': [float(round(x, 9)) for x in to_mount(optical)], 'quaternion': quaternion_xyzw(optical_rotation)},
             'source': f'{GENERATOR}: lens axis at the front of the barrel (housing face without a barrel)', 'level': 'inferred'}
    row = {'kind': stream.get('kind', 'rgb'), 'projection': 'pinhole', 'site': 'optical_' + name, 'frame': frame}
    optics = stream.get('lens') or stream.get('hfov_deg')
    if 'lens' in stream:
        row.update(projection='fisheye', lens=stream['lens'], modes=stream['modes'])
    else:
        row.update(fov_deg={'value': [optics['value'], None, None], 'source': optics['source'] + ' (horizontal, vertical, diagonal)',
                            'level': optics['level']},
                   modes=[pinhole_mode(stream['resolution'], optics, stream.get('fps'))])
    mount = params['mount']
    pack = f"content/robots/sensors/{params['id']}"
    spec = {'schema': 'ars.sensor-spec.v1', 'id': params['id'], 'pack': pack, 'kind': params.get('kind', 'sensor.camera.rgb.pinhole'),
            'product': params['product'],
            'body': {'dimensions_mm': params['body_mm'], 'mass_kg': mass,
                     'inertia': {'value': {'com_m': [float(round(x, 9)) for x in com], 'tensor_at_com_kg_m2': [[float(x) for x in r] for r in inertia]},
                                 'source': f'{GENERATOR}: mass over the generated volume ({volume * 1e6:.3f} cm^3) at uniform density', 'level': 'inferred'}},
            'mount': {'site': 'mount', 'frame': {'value': {'face': mount['face']}, 'source': f"{GENERATOR}: centre of the {mount['face']} face, +Z into the part",
                                                 'level': 'designed'},
                      'standard': mount.get('standard')},
            'default_stream': name, 'streams': {name: row},
            'collision': {'hulls': len(hulls), 'inward_violation_mm': 0., 'outward_gap_upper_mm': 0.,
                          'method': 'procedural: every visual primitive is its own convex collision hull'},
            'properties': {'geometry': {'value': 'procedural', 'source': f'{GENERATOR} ({PARAMS_SCHEMA}, procedural.json)', 'level': 'designed'}}}
    if 'interface' in mount:
        spec['mount']['interface'] = mount['interface']
    part = {'schema': 'ars.robot-part.v1', 'pack': pack, 'roles': ['camera', 'sensor'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.sensor_mount',
                       'standard': {'value': mount.get('standard'), 'source': (mount.get('interface') or {}).get('source', f'{GENERATOR}: no cited mount standard'),
                                    'level': (mount.get('interface') or {}).get('level', 'designed')},
                       'frame': {}, 'provenance': {'source': f"model root = {mount['face']} face centre ({GENERATOR})", 'level': 'designed'}}],
            'properties': {}, 'exposes': {'channels': [], 'tcp_frames': [], 'home': 'home'},
            'tags': {'ars:vendor': params['vendor'],
                     'ars:class': {'value': spec['kind'], 'source': optics['source'], 'level': optics['level']},
                     'ars:product': {'value': params['product'], 'source': params['body_mm']['source'], 'level': params['body_mm']['level']}},
            'labels': ['sensor part: bind with ars_robot_bind_sensor', 'procedural geometry: parameters in procedural.json']}
    cited = sorted(set(s for s in sources(params) if s.startswith('http')))
    provenance = {'schema': 'ars.robot-provenance.v1', 'source_url': cited[0] if cited else GENERATOR,
                  'license': 'not applicable: generated geometry; facts cited per quantity in procedural.json',
                  'record': f'procedural sensor part generated by {GENERATOR} from procedural.json',
                  'inputs': {'procedural.json': canonical_sha256(params)}, 'facts': cited,
                  'adaptations': [f"{params['shape']} body and lens primitives from cited dimensions; levels as cited (listing = retail listing)",
                                  'collision hulls are the visual primitives (exact coverage)',
                                  'optical frame on the lens axis at the barrel front (inferred, not a calibration)']}
    inertial = {'mass': mass['value'], 'pos': spec['body']['inertia']['value']['com_m'],
                'fullinertia': [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]}
    return dict(spec=spec, visual=visual, hulls=hulls, inertial=inertial, provenance=provenance, part=part)


def generate(params, out, *, cache_root):
    """Write the pack for `params` into the empty directory `out` and return the pack checks."""
    from ars.base.records.artifacts import atomic_json
    from ars.world.robots.manager import RobotManager
    from ars.world.robots.parts.facets import derive
    from ars.world.robots.parts.sensors.checks import pack_checks
    from ars.world.robots.parts.sensors.pack import write_sensor_pack
    out = Path(out)
    with tempfile.TemporaryDirectory() as folder:
        arguments = (build_lidar if params.get('schema') == LIDAR_SCHEMA else build)(params, folder)
        write_sensor_pack(out, **arguments)
    atomic_json(out / 'procedural.json', params, newline='\n')
    prepared = RobotManager(out, cache_root).prepare(out / 'manifest.json')
    atomic_json(out / 'part.json', derive(arguments['part'], prepared.ir), newline='\n')
    return {'tags': ['structure'], 'pack': str(out), 'checks': pack_checks(out)}


# --- LiDAR --------------------------------------------------------------------------------------------------------
# `ars.procedural-lidar.v1`: a `cylinder` (`body_mm` = [diameter, height], a spinning puck) or `box` (`body_mm` =
# [width, depth, height]) standing on its mount face (bottom centre, mount axes = LiDAR axes: +X forward, +Y left,
# +Z up), `optical_height_mm` of the LiDAR origin above that face, `mass_g` or `density_kg_m3`, and one LiDAR
# `stream` {name?, scan, model} (ars.base.contracts.robots.lidar). The body is one convex primitive (visual = hull).
LIDAR_SCHEMA = 'ars.procedural-lidar.v1'
LIDAR_SHAPES = ('cylinder', 'box')


def validate_lidar_params(params):
    from ars.base.contracts.robots.lidar import validate_model, validate_scan
    object_fields(params, {'schema', 'id', 'vendor', 'product', 'label', 'kind', 'shape', 'body_mm', 'optical_height_mm',
                           'mount', 'mass_g', 'density_kg_m3', 'stream', 'notes'}, 'procedural lidar')
    if params.get('schema') != LIDAR_SCHEMA:
        raise ValueError(f'procedural lidar: schema must be {LIDAR_SCHEMA}')
    if not isinstance(params.get('id'), str) or not _ID.match(params['id']):
        raise ValueError('procedural lidar: id must be lowercase letters, digits and dashes')
    for key in ('vendor', 'product'):
        if not isinstance(params.get(key), str) or not params[key]:
            raise ValueError(f'procedural lidar: {key} required')
    if not str(params.get('kind', '')).startswith('sensor.lidar'):
        raise ValueError('procedural lidar: kind must be a sensor.lidar.* taxonomy node')
    if params.get('shape') not in LIDAR_SHAPES:
        raise ValueError(f'procedural lidar: shape must be one of {LIDAR_SHAPES}')
    body = _positive(quantity(params.get('body_mm'), 'body_mm'), 2 if params['shape'] == 'cylinder' else 3, 'body_mm')
    height = quantity(params.get('optical_height_mm'), 'optical_height_mm', kind=(int, float))
    if not 0 < height < body[-1]:
        raise ValueError('optical_height_mm must lie inside the body height')
    mount = params.get('mount')
    object_fields(mount, {'standard', 'interface'}, 'mount')
    if 'interface' in mount:
        quantity(mount['interface'], 'mount.interface')
    if ('mass_g' in params) == ('density_kg_m3' in params):
        raise ValueError('procedural lidar: give mass_g or (when the mass is unknown) density_kg_m3')
    for key in ('mass_g', 'density_kg_m3'):
        if key in params and not quantity(params[key], key, kind=(int, float)) > 0:
            raise ValueError(f'{key} must be positive')
    stream = params.get('stream')
    object_fields(stream, {'name', 'scan', 'model'}, 'stream')
    validate_scan(stream.get('scan'), 'stream.scan')
    validate_model(stream.get('model'), 'stream.model')
    return params


def build_lidar(params, folder):
    """Write the visual/hull OBJ files of a LiDAR into `folder`; return the write_sensor_pack arguments."""
    params = validate_lidar_params(params)
    folder = Path(folder)
    mm = 1e-3
    body = [v * mm for v in params['body_mm']['value']]
    if params['shape'] == 'cylinder':
        diameter, height = body
        v, f = cylinder_mesh(0., height, (0., 0.), diameter / 2)
        v = v[:, [1, 2, 0]]  # axis +X -> +Z (cyclic permutation keeps the winding)
    else:
        width, depth, height = body
        v, f = box_mesh((-width / 2, -depth / 2, 0.), (width / 2, depth / 2, height))
    meshes = [(v, f)]
    visual, hull = folder / 'visual.obj', folder / 'hull_00_housing.obj'
    write_obj(visual, meshes)
    write_obj(hull, meshes)
    if 'mass_g' in params:
        mass = {'value': params['mass_g']['value'] / 1e3, 'source': params['mass_g']['source'], 'level': params['mass_g']['level']}
    else:
        density = params['density_kg_m3']
        volume, _, _ = mass_properties(meshes, 1.)
        mass = {'value': round(density['value'] * volume, 6), 'source': f"{GENERATOR}: density_kg_m3 x generated volume ({density['source']})",
                'level': 'inferred'}
    volume, com, inertia = mass_properties(meshes, mass['value'])
    stream = params['stream']
    name = stream.get('name', 'lidar')
    optical = params['optical_height_mm']
    frame = {'value': {'position': [0., 0., float(round(optical['value'] * mm, 9))], 'quaternion': [0., 0., 0., 1.]},
             'source': f"{optical['source']} (LiDAR origin {optical['value']} mm above the mount face on the body axis)", 'level': optical['level']}
    mount = params['mount']
    pack = f"content/robots/sensors/{params['id']}"
    spec = {'schema': 'ars.sensor-spec.v1', 'id': params['id'], 'pack': pack, 'kind': params['kind'], 'product': params['product'],
            'body': {'dimensions_mm': params['body_mm'], 'mass_kg': mass,
                     'inertia': {'value': {'com_m': [float(round(x, 9)) for x in com], 'tensor_at_com_kg_m2': [[float(x) for x in r] for r in inertia]},
                                 'source': f'{GENERATOR}: mass over the generated volume ({volume * 1e6:.3f} cm^3) at uniform density', 'level': 'inferred'}},
            'mount': {'site': 'mount', 'frame': {'value': {'face': 'bottom'}, 'source': f'{GENERATOR}: centre of the bottom face, +Z into the part',
                                                 'level': 'designed'},
                      'standard': mount.get('standard')},
            'default_stream': name,
            'streams': {name: {'kind': 'lidar', 'projection': 'scan', 'site': 'optical_' + name, 'frame': frame,
                               'scan': stream['scan'], 'model': stream['model']}},
            'collision': {'hulls': 1, 'inward_violation_mm': 0., 'outward_gap_upper_mm': 0.,
                          'method': 'procedural: the housing primitive is its own convex collision hull'},
            'properties': {'geometry': {'value': 'procedural', 'source': f'{GENERATOR} ({LIDAR_SCHEMA}, procedural.json)', 'level': 'designed'}}}
    if 'interface' in mount:
        spec['mount']['interface'] = mount['interface']
    part = {'schema': 'ars.robot-part.v1', 'pack': pack, 'roles': ['sensor'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.sensor_mount',
                       'standard': {'value': mount.get('standard'), 'source': (mount.get('interface') or {}).get('source', f'{GENERATOR}: no cited mount standard'),
                                    'level': (mount.get('interface') or {}).get('level', 'designed')},
                       'frame': {}, 'provenance': {'source': f'model root = bottom face centre ({GENERATOR})', 'level': 'designed'}}],
            'properties': {}, 'exposes': {'channels': [], 'tcp_frames': [], 'home': 'home'},
            'tags': {'ars:vendor': params['vendor'],
                     'ars:class': {'value': params['kind'], 'source': params['body_mm']['source'], 'level': params['body_mm']['level']},
                     'ars:product': {'value': params['product'], 'source': params['body_mm']['source'], 'level': params['body_mm']['level']}},
            'labels': ['sensor part: bind with ars_robot_bind_sensor', 'procedural geometry: parameters in procedural.json']}
    cited = sorted(set(s for s in sources(params) if s.startswith('http')))
    provenance = {'schema': 'ars.robot-provenance.v1', 'source_url': cited[0] if cited else GENERATOR,
                  'license': 'not applicable: generated geometry; facts cited per quantity in procedural.json',
                  'record': f'procedural sensor part generated by {GENERATOR} from procedural.json',
                  'inputs': {'procedural.json': canonical_sha256(params)}, 'facts': cited,
                  'adaptations': [f"{params['shape']} housing from cited dimensions; levels as cited",
                                  'collision hull is the housing primitive (exact coverage)',
                                  'LiDAR origin on the body axis at the cited optical height (not a calibration)']}
    inertial = {'mass': mass['value'], 'pos': spec['body']['inertia']['value']['com_m'],
                'fullinertia': [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]}
    return dict(spec=spec, visual=visual, hulls=[hull], inertial=inertial, provenance=provenance, part=part)
