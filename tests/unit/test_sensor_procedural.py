"""Procedural camera parts: every shape generates a pack that passes its hard checks; committed procedural packs
regenerate byte for byte; a tiny camera binds at a wrist pose where an oversized body at the same pose is refused."""
import json
from pathlib import Path
import tempfile
import unittest

from scipy.spatial.transform import Rotation

from ars.world.assets.sources import digest
from ars.world.robots.parts.sensors.binding import check_request
from ars.world.robots.parts.sensors.checks import pack_checks
from ars.world.robots.parts.sensors.procedural import generate, validate_params

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ROOT / 'content/robots/sensors'
PANDA = ROOT / 'content/robots/arms/franka-panda/manifest.json'
MENAGERIE = ROOT / 'third_party/mujoco_menagerie'
# DROID's ZED Mini optical pose on the Panda hand (hand-relative, OpenCV optical frame).
DROID = dict(position=[-0.08236, 0.03287, 0.01595], frame='optical',
             quaternion=[float(x) for x in Rotation.from_euler('xyz', [-0.3414, 0.02645, -1.49522]).as_quat()])


def Q(value, level='datasheet', source='https://example.invalid/test-datasheet'):
    return {'value': value, 'source': source, 'level': level}


def params(shape='box', **changes):
    base = {'schema': 'ars.procedural-camera.v1', 'id': f'test-{shape.replace("_", "-")}', 'vendor': 'test', 'product': 'test.camera',
            'shape': shape, 'mount': {'face': 'bottom' if shape != 'board_lens' else 'back', 'standard': None},
            'mass_g': Q(40), 'stream': {'resolution': Q([1280, 720]), 'hfov_deg': Q(70)}}
    if shape == 'box':
        base.update(body_mm=Q([29, 29, 30]), lens_mm=Q({'diameter': 20, 'length': 15, 'offset': [0, 2]}))
    elif shape == 'cylinder':
        base.update(body_mm=Q([5.5, 30], 'listing', 'https://example.invalid/listing'))
    else:
        base.update(body_mm=Q([25, 24, 1.6]), holder_mm=Q([15, 15, 5]), lens_mm=Q({'diameter': 14, 'length': 12, 'offset': [0, 3.6]}))
    base.update(changes)
    return base


class ProceduralCameraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make(self, p):
        return generate(p, self.root / p['id'], cache_root=self.root / 'cache')

    def test_each_shape_passes_pack_checks(self):
        for shape in ('box', 'cylinder', 'board_lens'):
            with self.subTest(shape):
                result = self.make(params(shape))
                self.assertEqual(result['checks']['contract'], 'PASS', result['checks']['rows'])
                rows = {r['check']: r['value'] for r in result['checks']['rows']}
                self.assertLessEqual(rows["collision.covers_visual"], 1e-3)  # mm; float round-off only
                pack = Path(result['pack'])
                spec = json.loads((pack / 'sensor.json').read_text(encoding='utf-8'))
                mode = spec['streams']['color']['modes'][0]
                self.assertAlmostEqual(mode['intrinsics']['fx'], 640 / 0.7002075382097097, places=6)  # (W/2)/tan(35 deg)
                self.assertEqual(json.loads((pack / 'procedural.json').read_text(encoding='utf-8'))['shape'], shape)
                self.assertEqual(spec['properties']['geometry']['value'], 'procedural')
        listing = json.loads((self.root / 'test-cylinder/sensor.json').read_text(encoding='utf-8'))['body']['dimensions_mm']
        self.assertEqual(listing['level'], 'listing')

    def test_density_gives_an_inferred_mass(self):
        p = params('board_lens')
        del p['mass_g']
        p['density_kg_m3'] = Q(1500, 'designed', 'test density')
        spec = json.loads((Path(self.make(p)['pack']) / 'sensor.json').read_text(encoding='utf-8'))
        self.assertEqual(spec['body']['mass_kg']['level'], 'inferred')
        self.assertGreater(spec['body']['mass_kg']['value'], 0)

    def test_parameter_refusals(self):
        cases = {'fisheye': dict(stream={'resolution': Q([1280, 720]), 'hfov_deg': Q(151.9)}),
                 'both masses': dict(density_kg_m3=Q(1500)),
                 'bad level': dict(mass_g={'value': 40, 'source': 'x', 'level': 'guess'}),
                 'lens on probe': None}
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_params(params('cylinder', lens_mm=Q({'diameter': 5, 'length': 5})) if change is None else params(**change))

    def test_committed_procedural_packs_regenerate_identically(self):
        packs = sorted(p.parent for p in SENSORS.glob('*/procedural.json'))
        self.assertGreaterEqual(len(packs), 7)
        for pack in packs:
            with self.subTest(pack.name):
                p = json.loads((pack / 'procedural.json').read_text(encoding='utf-8'))
                out = self.root / pack.name
                self.assertEqual(self.make(p)['checks']['contract'], 'PASS')
                committed = {f.relative_to(pack).as_posix(): f.read_bytes() for f in pack.rglob('*') if f.is_file()}
                regenerated = {f.relative_to(out).as_posix(): f.read_bytes() for f in out.rglob('*') if f.is_file()}
                self.assertEqual(sorted(committed), sorted(regenerated))
                for name in sorted(set(committed) - {'README.md'}):  # the page is edited by hand
                    self.assertEqual(committed[name], regenerated[name], name)

    def test_tiny_camera_binds_where_an_oversized_body_is_refused(self):
        robot = dict(pack=str(PANDA), pack_sha256=digest(PANDA), source_root=str(MENAGERIE))
        tiny = params('box', id='tiny-cam', body_mm=Q([12, 12, 10]), lens_mm=Q({'diameter': 8, 'length': 5}), mass_g=Q(8))
        large = params('box', id='large-cam', body_mm=Q([120, 60, 60]), lens_mm=Q({'diameter': 40, 'length': 30}), mass_g=Q(400))
        results = {}
        for p in (tiny, large):
            pack = Path(self.make(p)['pack'])
            sensor = dict(pack=str(pack / 'manifest.json'), pack_sha256=digest(pack / 'manifest.json'), source_root=str(pack))
            results[p['id']] = check_request(dict(robot=robot, sensor=sensor, id='wrist_cam', mode='end_effector', pose=DROID),
                                             self.root / 'cache')
        self.assertTrue(results['tiny-cam']['passed'], results['tiny-cam']['rows'])
        self.assertEqual(results['tiny-cam']['body'], results['large-cam']['body'])
        self.assertFalse(results['large-cam']['passed'])
        failed = {r['check'] for r in results['large-cam']['rows'] if r['passed'] is False}
        self.assertTrue(failed & {'sensor.home_clearance', 'sensor.end_effector_sweep', 'sensor.wrist_sweep'}, failed)


if __name__ == '__main__':
    unittest.main()
