"""Sensor part packs: sensor.json contract, pack checks, lowering to camera rig rows, additive Camera field."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from ars.base.contracts.render.camera import Camera, CameraRig
from ars.base.contracts.robots.sensor import rig_rows, validate_sensor_spec
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.registry import validate_all
from ars.world.robots.parts.sensors.checks import pack_checks
from ars.world.robots.parts.sensors.pack import read_sensor_spec, write_sensor_pack

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ROOT / 'content/robots/sensors'
ZED_MINI = SENSORS / 'stereolabs-zed-mini'
Q = lambda value, level='datasheet': {'value': value, 'source': 'synthetic fixture: values in this test', 'level': level}
OPTICAL = [0.5, -0.5, 0.5, -0.5]  # xyzw: optical +Z along mount +X, +X along mount -Y, +Y along mount -Z


def box_obj(path, half):
    hx, hy, hz = half
    corners = [(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (0., 2 * hz)]
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    lines = [f'v {x} {y} {z}' for x, y, z in corners] + [f'f {a} {b} {c}\nf {a} {c} {d}' for a, b, c, d in faces]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def synthetic(folder, *, hull_half=(.01, .03, .0125), mass=.05, optical=(.01, .0, .0125)):
    """A box camera 20x60x25 mm: visual box, one collision box, one color stream."""
    folder = Path(folder)
    visual, hull = folder / 'visual.obj', folder / 'hull.obj'
    box_obj(visual, (.01, .03, .0125))
    box_obj(hull, hull_half)
    spec = {'schema': 'ars.sensor-spec.v1', 'id': 'box-cam', 'pack': 'content/robots/sensors/box-cam', 'kind': 'sensor.camera.rgb.pinhole',
            'product': 'test.box', 'body': {'mass_kg': Q(.05)}, 'mount': {'site': 'mount', 'standard': None},
            'default_stream': 'color',
            'streams': {'color': {'kind': 'rgb', 'projection': 'pinhole', 'site': 'optical_color',
                                  'frame': Q({'position': list(optical), 'quaternion': OPTICAL}),
                                  'modes': [{'width': 640, 'height': 480, 'fps': [30],
                                             'intrinsics': {'fx': 600., 'fy': 600., 'cx': 319.5, 'cy': 239.5},
                                             'level': 'datasheet', 'source': 'synthetic fixture'}]}},
            'properties': {}}
    part = {'schema': 'ars.robot-part.v1', 'pack': spec['pack'], 'roles': ['camera', 'sensor'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.sensor_mount', 'standard': Q(None), 'frame': {}}],
            'properties': {}, 'exposes': {'home': 'home'}, 'tags': {}}
    out = folder / 'pack'
    write_sensor_pack(out, spec, visual=visual, hulls=[hull], provenance={'schema': 'ars.robot-provenance.v1'}, part=part,
                      inertial={'mass': mass, 'pos': [0, 0, .0125], 'fullinertia': [1e-5, 1e-5, 1e-5, 0, 0, 0]})
    return out


def failed(rows):
    return {r['check'] for r in rows['rows'] if not r['passed']}


class SensorPackTest(unittest.TestCase):
    def test_committed_zed_mini_prepares_and_passes(self):
        with tempfile.TemporaryDirectory() as cache:
            prepared = RobotManager(ZED_MINI, cache).prepare(ZED_MINI / 'manifest.json')
        self.assertEqual(len(prepared.ir.joints), 0)
        self.assertEqual(failed(pack_checks(ZED_MINI)), set())

    def test_parts_registry_lists_sensor_packs(self):
        result = validate_all(ROOT)
        self.assertEqual(result['contract'], 'PASS', result['problems'])
        packs = {row['pack']: row for row in result['parts']}
        for name in ('stereolabs-zed-mini', 'stereolabs-zed-2', 'intel-realsense-d405', 'intel-realsense-d435', 'intel-realsense-d435i'):
            self.assertIn('accepts:mech.sensor_mount:', ' '.join(packs['content/robots/sensors/' + name]['ports']))

    def test_synthetic_pack_passes_and_each_defect_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(failed(pack_checks(synthetic(Path(tmp)))), set())
        cases = {'collision.covers_visual': dict(hull_half=(.008, .03, .0125)),  # hull 2 mm short of the visual front/back
                 'mass.consistency': dict(mass=.06),
                 'optical.frame_consistency.color': dict(optical=(.012, 0., .0125))}
        for check, kwargs in cases.items():
            with self.subTest(check), tempfile.TemporaryDirectory() as tmp:
                pack = synthetic(Path(tmp), **kwargs)
                if check.startswith('optical'):  # the model site moved, sensor.json kept: write the spec back
                    spec = read_sensor_spec(pack)
                    spec['streams']['color']['frame']['value']['position'] = [.01, 0., .0125]
                    (pack / 'sensor.json').write_text(json.dumps(spec), encoding='utf-8')
                self.assertIn(check, failed(pack_checks(pack)))

    def test_disabled_collision_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = synthetic(Path(tmp))
            model = pack / 'box-cam/model.xml'
            model.write_text(model.read_text(encoding='utf-8').replace('group="3"', 'group="3" contype="0" conaffinity="0"'), encoding='utf-8')
            self.assertIn('collision.enabled', failed(pack_checks(pack)))

    def test_spec_rejects_uncited_or_unrendered_defaults(self):
        spec = read_sensor_spec(ZED_MINI)
        bad = copy.deepcopy(spec)
        bad['streams']['color_left']['modes'][0].pop('source')
        with self.assertRaises(ValueError):
            validate_sensor_spec(bad)
        bad = copy.deepcopy(spec)
        bad['streams']['color_left']['modes'][0].pop('formula')
        with self.assertRaises(ValueError):  # an inferred mode states its formula
            validate_sensor_spec(bad)


class RigLoweringTest(unittest.TestCase):
    def test_zed_mini_hd720_row_is_the_droid_calibration(self):
        spec = read_sensor_spec(ZED_MINI)
        (row,) = rig_rows(spec, robot='panda', binding='wrist_cam', mode=[1280, 720])
        # DROID wrist ZED Mini (dataset real2sim-droid-panda10, serial 17225336) factory calibration at HD720.
        self.assertEqual(row['intrinsics'], {'fx': 694.837, 'fy': 694.837, 'cx': 646.617, 'cy': 349.322})
        self.assertEqual(row['mount'], {'kind': 'robot_site', 'instance': 'panda', 'site': 'wrist_cam__optical_color_left',
                                        'position': [0., 0., 0.], 'quaternion': [0., 0., 0., 1.]})
        self.assertEqual(row['sensor']['level'], 'measured')
        self.assertEqual(Camera.from_dict(row).to_dict(), row)

    def test_every_rendered_row_matches_its_pack_mode(self):
        for pack in sorted(SENSORS.glob('*/sensor.json')):
            spec = read_sensor_spec(pack.parent)
            for name, stream in spec['streams'].items():
                if stream['kind'] in ('ir', 'lidar'):
                    continue
                for mode in stream['modes']:
                    if max(mode['width'], mode['height']) > 2048:
                        continue
                    with self.subTest(pack=spec['id'], stream=name, mode=(mode['width'], mode['height'])):
                        (row,) = rig_rows(spec, robot='r', binding='b', streams=[name], mode=[mode['width'], mode['height']])
                        self.assertEqual(row['intrinsics'], mode['intrinsics'])
                        self.assertEqual(row['mount']['site'], 'b__optical_' + name)
                        if 'lens' not in row:
                            self.assertAlmostEqual(mode['intrinsics']['fx'], mode['intrinsics']['fy'], delta=1e-6 * mode['intrinsics']['fx'])

    def test_render_scale_centring_and_limits(self):
        spec = read_sensor_spec(ZED_MINI)
        (half,) = rig_rows(spec, robot='p', binding='w', mode=[1280, 720], render=[640, 360])
        self.assertAlmostEqual(half['intrinsics']['fx'], 694.837 / 2)
        self.assertAlmostEqual(half['intrinsics']['cx'], (646.617 + .5) / 2 - .5)
        (centred,) = rig_rows(spec, robot='p', binding='w', mode=[1280, 720], principal='centred')
        self.assertEqual((centred['intrinsics']['cx'], centred['intrinsics']['cy']), (639.5, 359.5))
        self.assertEqual(centred['sensor']['principal_shift_px'], [round(639.5 - 646.617, 6), round(359.5 - 349.322, 6)])
        with self.assertRaises(ValueError):  # 2208 px exceeds the rig limit
            rig_rows(spec, robot='p', binding='w', mode=[2208, 1242])
        with self.assertRaises(ValueError):
            rig_rows(spec, robot='p', binding='w', mode=[1280, 720], render=[640, 400])
        d435 = read_sensor_spec(SENSORS / 'intel-realsense-d435')
        with self.assertRaises(ValueError):  # IR images are not rendered
            rig_rows(d435, robot='p', binding='w', streams=['ir_left'])

    def test_existing_rig_bytes_and_sha_unchanged(self):
        raw = json.loads((ROOT / 'tests/fixtures/camera-rig.json').read_text(encoding='utf-8'))
        rig = CameraRig.from_dict(raw)
        self.assertEqual(rig.to_dict(), raw)
        self.assertNotIn('sensor', json.dumps(rig.to_dict()))
        self.assertEqual(rig.sha256, '7dcc9e9dbd3eb61c77ebd70eaf28521b81fb185f7ceec8c09c82b91753dd0c6b')
        row = dict(raw['cameras'][0], sensor={'pack': 'x', 'stream': 'color'})
        with self.assertRaises(ValueError):  # a sensor block names pack, stream, mode and level
            Camera.from_dict(row)


if __name__ == '__main__':
    unittest.main()
