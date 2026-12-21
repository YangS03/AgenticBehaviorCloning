"""Turn a vendor camera mesh (STL/OBJ) into a sensor part pack (`content/robots/sensors/<id>/`).

Config (JSON, recorded in the pack as `mesh_import.json`):
`{"id", "vendor", "product", "kind", "mesh": {"file", "sha256", "url", "license", "units_m", "rpy_to_camera", "source"},
  "cluster_mm", "split": {"axis": "x|y|z", "at_m"}?, "mass_g": quantity, "body_mm": quantity,
  "mount": {"position_m": [x, y, z], "face": "back|bottom", "source", "level", "standard"?, "interface"?},
  "streams": {name: {"kind", "position_m", "source", "level", "resolution": quantity, "hfov_deg": quantity, "fps"?}},
  "default_stream"}`.
Positions are in the vendor camera frame (+X forward, +Y left, +Z up); `rpy_to_camera` is the URDF fixed-axis rotation
of the mesh in that frame. Optical frames use the OpenCV axes of that frame.

The visual is the vendor mesh simplified by vertex clustering (`cluster_mm` grid, vertices replaced by their cell mean),
then wound outward (`ars.world.assets.geometry.winding.orient_outward`: clustering folds thin parts, which leaves inward faces).
Collision: the visual is cut by the optional `split` plane (its triangle-edge crossings added to both sides) and each
side's convex hull is one collision hull; each hull contains the visual surface on its side, so coverage is exact. Inertia: the cited mass over the hull
volume at uniform density (inferred).

    python -I tools/robots/import_sensor_mesh.py CONFIG.json --mesh-root DIR --out content/robots/sensors --cache-root CACHE
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def rpy_matrix(rpy):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler('xyz', rpy).as_matrix()  # URDF fixed-axis roll, pitch, yaw


def cluster(vertices, faces, cell):
    """Vertex clustering: one vertex (the mean) per occupied grid cell; degenerate and repeated faces dropped."""
    keys = np.floor(vertices / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sums = np.zeros((inverse.max() + 1, 3))
    np.add.at(sums, inverse, vertices)
    merged = sums / np.bincount(inverse)[:, None]
    f = inverse[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[np.sort(first)]
    used = np.unique(f)
    remap = np.full(len(merged), -1)
    remap[used] = np.arange(len(used))
    return merged[used], remap[f]


def split(points_faces, plane):
    """Point sets on each side of `plane` ((axis, at)) including the edge crossings."""
    vertices, faces = points_faces
    axis, at = plane
    s = vertices[:, axis] - at
    edges = np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]
    crossing = s[a] * s[b] < 0
    t = (s[a[crossing]] / (s[a[crossing]] - s[b[crossing]]))[:, None]
    cuts = vertices[a[crossing]] + t * (vertices[b[crossing]] - vertices[a[crossing]])
    return [np.r_[vertices[s >= 0], cuts], np.r_[vertices[s <= 0], cuts]]


def build(config, mesh_root, folder):
    import trimesh
    from ars.world.assets.geometry.winding import orient_outward
    from ars.world.robots.parts.sensors.procedural import BACK_MOUNT, OPTICAL_IN_CAMERA, mass_properties, pinhole_mode, quaternion_xyzw, write_obj
    folder = Path(folder)
    mesh = config['mesh']
    path = Path(mesh_root) / mesh['file']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != mesh['sha256']:
        raise ValueError(f'{path}: sha256 {digest} != {mesh["sha256"]}')
    loaded = trimesh.load(path, force='mesh', process=True)
    vertices = np.asarray(loaded.vertices, float) * mesh['units_m'] @ rpy_matrix(mesh['rpy_to_camera']).T
    vertices, faces = cluster(vertices, np.asarray(loaded.faces), config['cluster_mm'] * 1e-3)
    faces, _ = orient_outward(vertices, faces)
    mount = config['mount']
    origin = np.asarray(mount['position_m'], float)
    rotation = BACK_MOUNT if mount['face'] == 'back' else np.eye(3)
    to_mount = lambda v: (np.asarray(v) - origin) @ rotation
    visual_vertices = to_mount(vertices)
    visual = folder / 'visual.obj'
    write_obj(visual, [(visual_vertices, faces)])
    plane = config.get('split')
    sides = split((vertices, faces), ('xyz'.index(plane['axis']), plane['at_m'])) if plane else [vertices]
    hulls, meshes = [], []
    for index, points in enumerate(sides):
        hull = trimesh.convex.convex_hull(to_mount(points))
        meshes.append((np.asarray(hull.vertices), np.asarray(hull.faces)))
        hulls.append(folder / f'hull_{index:02d}.obj')
        write_obj(hulls[-1], [meshes[-1]])
    mass_q = config['mass_g']
    mass = {'value': mass_q['value'] / 1e3, 'source': mass_q['source'], 'level': mass_q['level']}
    volume, com, inertia = mass_properties(meshes, mass['value'])
    streams = {}
    for name, stream in config['streams'].items():
        frame = {'value': {'position': [float(round(x, 9)) for x in to_mount(stream['position_m'])],
                           'quaternion': quaternion_xyzw(rotation.T @ OPTICAL_IN_CAMERA)},
                 'source': stream['source'], 'level': stream['level']}
        streams[name] = {'kind': stream['kind'], 'projection': 'pinhole', 'site': 'optical_' + name, 'frame': frame,
                         'fov_deg': stream['fov_deg'], 'modes': [pinhole_mode(stream['resolution'], stream['hfov_deg'], stream.get('fps'))]}
    pack = f"content/robots/sensors/{config['id']}"
    spec = {'schema': 'ars.sensor-spec.v1', 'id': config['id'], 'pack': pack, 'kind': config['kind'], 'product': config['product'],
            'body': {'dimensions_mm': config['body_mm'], 'mass_kg': mass,
                     'inertia': {'value': {'com_m': [float(round(x, 9)) for x in com], 'tensor_at_com_kg_m2': [[float(x) for x in r] for r in inertia]},
                                 'source': f'cited mass over the collision-hull volume ({volume * 1e6:.3f} cm^3) at uniform density', 'level': 'inferred'}},
            'mount': {'site': 'mount', 'frame': {'value': {'face': mount['face'], 'position_m': mount['position_m']}, 'source': mount['source'], 'level': mount['level']},
                      'standard': mount.get('standard')},
            'default_stream': config['default_stream'], 'streams': streams,
            'collision': {'hulls': len(hulls), 'inward_violation_mm': 0., 'outward_gap_upper_mm': None,
                          'method': f"convex hulls of the clustered visual cut at {config.get('split')} (visual surface inside by construction)"},
            'properties': {'geometry': {'value': 'vendor mesh', 'source': mesh['url'], 'level': 'model'}}}
    if 'interface' in mount:
        spec['mount']['interface'] = mount['interface']
    part = {'schema': 'ars.robot-part.v1', 'pack': pack, 'roles': ['camera', 'sensor'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.sensor_mount',
                       'standard': {'value': mount.get('standard'), 'source': mount['source'], 'level': mount['level']},
                       'frame': {}, 'provenance': {'source': f"model root = {mount['face']} face mount point ({mount['source']})", 'level': mount['level']}}],
            'properties': {}, 'exposes': {'channels': [], 'tcp_frames': [], 'home': 'home'},
            'tags': {'ars:vendor': config['vendor'],
                     'ars:class': {'value': config['kind'], 'source': config['body_mm']['source'], 'level': config['body_mm']['level']},
                     'ars:product': {'value': config['product'], 'source': config['body_mm']['source'], 'level': config['body_mm']['level']}},
            'labels': ['sensor part: bind with ars_robot_bind_sensor']}
    facts = sorted({mesh['source'], mass_q['source'].split(' ')[0], *(s['source'].split(' ')[0] for s in config['streams'].values())})
    provenance = {'schema': 'ars.robot-provenance.v1', 'source_url': mesh['url'], 'license': mesh['license'],
                  'record': 'sensor part converted by tools/robots/import_sensor_mesh.py from mesh_import.json',
                  'inputs': {mesh['file']: digest}, 'facts': [f for f in facts if f.startswith('http')],
                  'adaptations': [f"vendor mesh rotated by rpy {mesh['rpy_to_camera']} into the vendor camera frame (+X forward, +Y left, +Z up), metres",
                                  f"visual simplified by {config['cluster_mm']} mm vertex clustering, faces wound outward; collision = convex hulls of the visual parts",
                                  'optical sites from the vendor ROS description (nominal, not per-unit calibration)']}
    inertial = {'mass': mass['value'], 'pos': spec['body']['inertia']['value']['com_m'],
                'fullinertia': [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]}
    return dict(spec=spec, visual=visual, hulls=hulls, inertial=inertial, provenance=provenance, part=part)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('config', nargs='+', type=Path)
    parser.add_argument('--mesh-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    args = parser.parse_args(argv)
    from ars.base.records.artifacts import atomic_json
    from ars.world.robots.manager import RobotManager
    from ars.world.robots.parts.facets import derive
    from ars.world.robots.parts.sensors.checks import pack_checks
    from ars.world.robots.parts.sensors.pack import write_sensor_pack
    results = {}
    for path in args.config:
        config = json.loads(path.read_text(encoding='utf-8'))
        out = args.out / config['id']
        with tempfile.TemporaryDirectory() as folder:
            arguments = build(config, args.mesh_root, folder)
            write_sensor_pack(out, **arguments)
        atomic_json(out / 'mesh_import.json', config)
        prepared = RobotManager(out, args.cache_root).prepare(out / 'manifest.json')
        atomic_json(out / 'part.json', derive(arguments['part'], prepared.ir))
        checks = pack_checks(out)
        results[config['id']] = {'contract': checks['contract'], 'rows': {r['check']: r['value'] for r in checks['rows']}}
    json.dump(results, sys.stdout, indent=2)


if __name__ == '__main__':
    main()
