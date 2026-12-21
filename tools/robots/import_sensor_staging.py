"""Turn staged sensor research records into sensor part packs (`content/robots/sensors/<id>/`).

Input per sensor: a staging directory with `params.json` (cited quantities, vendor optical frames, inertia),
`coverage.json` (collision-coverage evidence), `SOURCE.md` (licence line), `visual.obj` and `collision_<n>.obj`
convex hulls (metres, vendor mount frame). Mesh bytes are copied unchanged so coverage.json hashes keep applying.

Intrinsics per mode, best evidence first:
1. `--measured FILE`: `{"<id>": {"<stream>": [{"width", "height", "fx", "fy", "cx", "cy", "source", "basis"}]}}`
   (level measured; one calibrated unit);
2. Stereolabs ZED modes from a measured HD720 mode of the same optics: HD2K/HD1080 are native-pitch crops (x2),
   HD720 is 2x2 binned, VGA 4x4 binned (x0.5); principal point at the centre (level inferred);
3. otherwise the datasheet field of view: fx = fy = (W/2)/tan(HFOV/2) for modes with the field-of-view aspect,
   fy = fx = (H/2)/tan(VFOV/2) for narrower crops; principal point (W-1)/2, (H-1)/2 (level inferred).

    python tools/robots/import_sensor_staging.py STAGING_DIR... --out content/robots/sensors [--measured FILE]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

KIND = {'passive_stereo': 'sensor.camera.stereo.passive', 'active_ir_stereo': 'sensor.camera.rgbd.active_ir_stereo',
        'indirect_tof': 'sensor.camera.rgbd.tof', 'monocular': 'sensor.camera.rgb.pinhole'}
PRODUCT = {'intel-realsense-d405': 'intel.realsense.d405', 'intel-realsense-d415': 'intel.realsense.d415',
           'intel-realsense-d435': 'intel.realsense.d435', 'intel-realsense-d435i': 'intel.realsense.d435.d435i',
           'intel-realsense-d455': 'intel.realsense.d455', 'stereolabs-zed-mini': 'stereolabs.zed.mini',
           'stereolabs-zed-2': 'stereolabs.zed.2', 'stereolabs-zed-2i': 'stereolabs.zed.2.2i',
           'orbbec-gemini-335': 'orbbec.gemini.335', 'orbbec-gemini-336': 'orbbec.gemini.335.336',
           'orbbec-femto-bolt': 'orbbec.femto.bolt'}
VENDOR = {'intel': 'intel', 'stereolabs': 'stereolabs', 'orbbec': 'orbbec'}
# Same optics as another product's measured mode (identical datasheet sensor, lens and FOV).
SAME_OPTICS = {'stereolabs-zed-2i': 'stereolabs-zed-2'}
ZED_SCALE = {(2208, 1242): 2., (1920, 1080): 2., (1280, 720): 1., (672, 376): .5}
ZED_BASIS = ('ZED modes: HD2K and HD1080 are native-pitch crops of the sensor, HD720 is 2x2 binned, VGA 4x4 binned '
             '(https://www.stereolabs.com/docs/video/camera-controls); focal length in pixels scales with the binning')
# Pinhole is not a usable projection for these wide (about 120 degree) ToF crops; they wait for the fisheye follow-up.
DROP = {'orbbec-femto-bolt': {'depth_wfov_unbinned', 'depth_wfov_binned', 'ir'}}


def cite(q, basis=None):
    """A {value, source, level} quantity; a staging `basis` note is folded into the source text."""
    note = q.get('basis') or basis
    source = q['source'] + (f' (basis: {note})' if note else '')
    return {'value': q['value'], 'source': source, 'level': q['level']}


def stream_kind(name):
    return 'rgb' if name.startswith('color') else 'depth' if name.startswith('depth') else 'ir'


def quaternion_xyzw(matrix):
    from scipy.spatial.transform import Rotation
    return [float(x) for x in Rotation.from_matrix([row[:3] for row in matrix[:3]]).as_quat()]


def optical_frame(params, stream):
    """The vendor optical frame whose translation is the stream's optical centre (all vendor optical frames share
    the OpenCV axis convention, so the translation identifies the frame)."""
    centre = stream['optical_center_from_mount_m']['value']
    frames = params['optical_frames']['value']
    for name, matrix in frames.items():
        if 'accel' in name or 'gyro' in name or 'imu' in name:
            continue
        if all(abs(matrix[i][3] - centre[i]) < 1e-6 for i in range(3)):
            return name, matrix
    raise ValueError(f"no vendor optical frame at {centre}")


def fov_mode(width, height, fps, fov, primary):
    h, v = fov['value'][0], fov['value'][1]
    wide = abs(width / height - primary[0] / primary[1]) <= .02 * primary[0] / primary[1]
    if wide or v is None:
        f = (width / 2) / math.tan(math.radians(h) / 2)
        formula = f'fx = fy = (W/2)/tan(HFOV/2), HFOV {h} deg; cx = (W-1)/2, cy = (H-1)/2'
    else:
        f = (height / 2) / math.tan(math.radians(v) / 2)
        formula = f'fy = fx = (H/2)/tan(VFOV/2), VFOV {v} deg (narrower crop of the {primary[0]}x{primary[1]} mode); cx = (W-1)/2, cy = (H-1)/2'
    return {'width': width, 'height': height, 'fps': fps,
            'intrinsics': {'fx': f, 'fy': f, 'cx': (width - 1) / 2, 'cy': (height - 1) / 2},
            'level': 'inferred', 'source': fov['source'], 'formula': formula,
            'basis': 'ideal square-pixel pinhole from the datasheet field of view; rectification and crop change the delivered value'}


def modes(sensor_id, name, stream, measured):
    options = stream['resolution_fps_options']['value']
    own = measured.get(sensor_id, {}).get(name, [])
    donor_id = SAME_OPTICS.get(sensor_id, sensor_id)
    donor = measured.get(donor_id, {})
    hd = next((m for rows in ([donor.get(name, [])] + [donor.get('color_left', [])]) for m in rows
               if (m['width'], m['height']) == (1280, 720)), None)
    out = []
    for width, height, fps in options:
        match = next((m for m in own if (m['width'], m['height']) == (width, height)), None)
        if match is not None:
            out.append({'width': width, 'height': height, 'fps': fps,
                        'intrinsics': {k: match[k] for k in ('fx', 'fy', 'cx', 'cy')},
                        'level': 'measured', 'source': match['source'], 'basis': match['basis']})
        elif sensor_id.startswith('stereolabs-') and hd is not None and (width, height) in ZED_SCALE:
            f = hd['fx'] * ZED_SCALE[(width, height)]
            via = '' if donor_id == sensor_id else f' of {donor_id} (same optics)'
            out.append({'width': width, 'height': height, 'fps': fps,
                        'intrinsics': {'fx': f, 'fy': f, 'cx': (width - 1) / 2, 'cy': (height - 1) / 2},
                        'level': 'inferred', 'source': hd['source'],
                        'formula': f"fx = fy = {ZED_SCALE[(width, height)]} x measured HD720 fx {hd['fx']}{via}; cx = (W-1)/2, cy = (H-1)/2",
                        'basis': ZED_BASIS})
        else:
            out.append(fov_mode(width, height, fps, stream['fov_deg_h_v_d'], options[0][:2]))
    return out


def licence(source_md):
    line = next((l for l in source_md.splitlines() if 'Licence:' in l), '')
    found = re.search(r'Licence:\s*([^;(]+?)\s*\(', line) or re.search(r'Licence:\s*(.+?)\.?$', line)
    return found.group(1).strip() if found else 'not stated'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(staging, out, measured, relations, cache_root):
    from ars.world.robots.manager import RobotManager
    from ars.world.robots.parts.facets import derive
    from ars.base.records.artifacts import atomic_json
    from ars.world.robots.parts.sensors.pack import write_sensor_pack
    staging = Path(staging)
    params = json.loads((staging / 'params.json').read_text(encoding='utf-8'))
    coverage = json.loads((staging / 'coverage.json').read_text(encoding='utf-8'))
    source_md = (staging / 'SOURCE.md').read_text(encoding='utf-8')
    sensor_id = params['id']
    if params['asset_status']['value'] != 'vendor_mesh_collision_pass' or not coverage['coverage']['pass']:
        raise ValueError(f'{sensor_id}: staged geometry is not accepted ({params["asset_status"]["value"]})')
    pack = f'content/robots/sensors/{sensor_id}'
    technology = params['taxonomy'][3]
    streams = {}
    for name, stream in params['streams'].items():
        if name in DROP.get(sensor_id, ()):
            continue
        frame_name, matrix = optical_frame(params, stream)
        frame = {'value': {'position': [float(matrix[i][3]) for i in range(3)], 'quaternion': quaternion_xyzw(matrix)},
                 'source': params['optical_frames']['source'] + f' ({frame_name}; nominal, not per-unit calibration)',
                 'level': params['optical_frames']['level']}
        row = {'kind': stream_kind(name), 'projection': 'pinhole', 'site': 'optical_' + name, 'frame': frame,
               'modes': modes(sensor_id, name, stream, measured)}
        if stream.get('fov_deg_h_v_d', {}).get('value'):
            row['fov_deg'] = cite(stream['fov_deg_h_v_d'], 'horizontal, vertical, diagonal')
        if 'shutter' in stream:
            row['shutter'] = cite(stream['shutter'])
        streams[name] = row
    default = 'color' if 'color' in streams else 'color_left'
    mount = params['mount']
    interface = mount['interface']['value']
    standard = 'unc-1/4-20' if '1/4-20' in interface else None
    inertia = params['inertia']['value']
    tensor = inertia['tensor_at_com_kg_m2']
    spec = {'schema': 'ars.sensor-spec.v1', 'id': sensor_id, 'pack': pack, 'kind': KIND[technology], 'product': PRODUCT[sensor_id],
            'body': {'dimensions_mm': cite(params['body_dimensions_mm'], params['dimension_order']['value']),
                     'mass_kg': cite(params['mass_kg']),
                     'inertia': {'value': {'com_m': inertia['com_m'], 'tensor_at_com_kg_m2': tensor},
                                 'source': 'datasheet mass over the collision-partition volume at uniform density',
                                 'level': 'inferred'}},
            'mount': {'site': 'mount', 'frame': cite(mount['frame']), 'interface': cite(mount['interface']),
                      'hole_pattern_mm': cite(mount['hole_pattern_mm']), 'standard': standard},
            'default_stream': default, 'streams': streams,
            'collision': {'hulls': coverage['hulls'], 'inward_violation_mm': coverage['coverage']['inward_violation_mm'],
                          'outward_gap_upper_mm': coverage['coverage'].get('certified_upper_bound_mm',
                                                                           coverage['coverage'].get('outward_gap_upper_bound_mm')),
                          'method': coverage['coverage'].get('method', ''), 'evidence_sha256': sha(staging / 'coverage.json')},
            'properties': {}}
    for key in ('interface', 'imu', 'power'):
        if key in params and params[key].get('value') is not None:
            spec['properties'][key] = cite(params[key])
    for key, item in params.get('depth', {}).items():
        if isinstance(item, dict) and item.get('value') is not None:
            spec['properties']['depth.' + key] = cite(item)
    hulls = sorted(staging.glob('collision_*.obj'), key=lambda p: int(p.stem.split('_')[1]))
    vendor = params['taxonomy'][4]
    part = {'schema': 'ars.robot-part.v1', 'pack': pack, 'roles': ['camera', 'sensor'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.sensor_mount',
                       'standard': {'value': standard, 'source': mount['interface']['source'] + f' ({interface})', 'level': mount['interface']['level']},
                       'frame': {}, 'provenance': {'source': f"model root = vendor mount frame {mount['frame']['value']['name']} ({mount['frame']['source']})",
                                                   'level': 'inferred'}}],
            'properties': {}, 'exposes': {'channels': [], 'tcp_frames': [], 'home': 'home'},
            'tags': {'ars:vendor': VENDOR[vendor],
                     'ars:class': {'value': KIND[technology], 'source': params['taxonomy_provenance']['source'], 'level': 'datasheet'},
                     'ars:product': {'value': PRODUCT[sensor_id], 'source': params['mass_kg']['source'], 'level': 'datasheet'}},
            'labels': ['sensor part: bind with ars_robot_bind_sensor']}
    datasets = sorted({r['target'].removeprefix('dataset:').lower() for r in params.get('relations', []) if r['target'].startswith('dataset:')})
    if datasets:
        part['tags']['ars:data.datasets'] = datasets
    for r in params.get('relations', []):
        if r['type'] == 'used_by' and r['target'].startswith('dataset:'):
            relations.append({'type': 'used_by', 'from': PRODUCT[sensor_id], 'to': 'dataset:' + r['target'].split(':', 1)[1].lower(),
                              'source': r['source'] + (f" ({r['note']})" if r.get('note') else ''), 'level': 'datasheet'})
    provenance = {'schema': 'ars.robot-provenance.v1', 'source_url': params['geometry_provenance']['source'],
                  'license': licence(source_md), 'record': 'sensor part converted by tools/robots/import_sensor_staging.py',
                  'inputs': {name: sha(staging / name) for name in ('params.json', 'coverage.json', 'SOURCE.md', 'visual.obj')},
                  'facts': sorted(set(re.findall(r'^- (https?://\S+)', source_md, re.M))),
                  'adaptations': ['vendor meshes in the vendor mount frame (+X forward, +Y left, +Z up), metres',
                                  'visual decimated and collision split into convex hulls under the staged coverage rule (collision block of sensor.json)',
                                  'optical sites from the vendor ROS description (nominal, not per-unit calibration)']}
    out_dir = Path(out) / sensor_id
    record = write_sensor_pack(out_dir, spec, visual=staging / 'visual.obj', hulls=hulls, provenance=provenance, part=part,
                               inertial={'mass': params['mass_kg']['value'], 'pos': inertia['com_m'],
                                         'fullinertia': [tensor[0][0], tensor[1][1], tensor[2][2], tensor[0][1], tensor[0][2], tensor[1][2]]})
    prepared = RobotManager(out_dir, cache_root).prepare(out_dir / 'manifest.json')
    atomic_json(out_dir / 'part.json', derive(part, prepared.ir))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('staging', nargs='+')
    parser.add_argument('--out', required=True)
    parser.add_argument('--measured')
    parser.add_argument('--cache-root', required=True, help='robot cache for preparing the new packs')
    parser.add_argument('--relations-out', help='write the used_by relation edges to this JSON file')
    args = parser.parse_args(argv)
    measured = json.loads(Path(args.measured).read_text(encoding='utf-8')) if args.measured else {}
    relations, records = [], []
    for staging in args.staging:
        records.append(build(staging, args.out, measured, relations, Path(args.cache_root)))
    if args.relations_out:
        Path(args.relations_out).write_text(json.dumps(relations, indent=2), encoding='utf-8')
    json.dump({'packs': [r['source_root'] for r in records], 'relations': len(relations)}, sys.stdout, indent=2)


if __name__ == '__main__':
    main()
