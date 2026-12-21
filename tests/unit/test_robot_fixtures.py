"""Generated fixture parts: parameter families and packs that prepare."""
import json
from pathlib import Path
import tempfile
import unittest
import mujoco
from ars.base.contracts.robots.parts import validate_part
from ars.world.physics.core.render_export import SHOWN_GEOM_GROUPS
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts import fixtures

TORSO_A = {'profile': 'HFS8-4040', 'pillars': 2, 'height_m': 0.65, 'crossbar_m': 0.35, 'shoulder_spacing_m': 0.305, 'shoulder_height_m': 0.697,
           'top_standard': 'ur:base-4xM8'}


class FixtureFamilyTests(unittest.TestCase):
    def test_families_expose_ranges_and_refuse_out_of_family_values(self):
        schema = fixtures.families()
        self.assertEqual(set(schema), {'pedestal', 'column', 'lifting_column', 'torso_frame'})
        self.assertEqual(schema['lifting_column']['stroke_m'], {'type': 'number', 'min': 0.1, 'max': 0.7, 'unit': 'm'})
        with self.assertRaisesRegex(ValueError, 'outside'): fixtures.check_parameters('torso_frame', {**TORSO_A, 'height_m': 3.0})
        with self.assertRaisesRegex(ValueError, 'unknown parameters'): fixtures.check_parameters('torso_frame', {**TORSO_A, 'colour': 'red'})
        with self.assertRaisesRegex(ValueError, 'required'): fixtures.check_parameters('pedestal', {})
        with self.assertRaisesRegex(ValueError, 'source'): fixtures.check_parameters('torso_frame', {**TORSO_A, 'height_m': {'value': 0.5, 'source': '', 'level': 'designed'}})

    def test_fixture_collision_geoms_are_visible(self):
        column = dict(profile='HFS8-8080', height_m=0.5, pillars=1)
        cases = dict(pedestal=dict(width_m=0.1, height_m=0.5), column=column, torso_frame=TORSO_A,
                     lifting_column=dict(column, stroke_m=0.3, rated_force_N=1500))
        with tempfile.TemporaryDirectory() as folder:
            for kind, params in cases.items():
                with self.subTest(kind=kind):
                    pack = Path(folder) / kind
                    fixtures.design(kind, params, pack, name=kind)
                    model = mujoco.MjModel.from_xml_path(str(pack / kind / 'model.xml'))
                    collision = (model.geom_contype | model.geom_conaffinity) != 0
                    self.assertTrue(collision.any())
                    self.assertLessEqual(set(model.geom_group[collision]), set(SHOWN_GEOM_GROUPS))
                    self.assertTrue((model.geom_rgba[collision, 3] > 0).all())

    def test_designed_torso_frame_and_lifting_column_prepare(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            torso = fixtures.design('torso_frame', TORSO_A, folder / 'torso', name='torso-a')
            part = validate_part(json.loads(Path(torso['part']).read_text()))
            self.assertEqual([p['id'] for p in part['ports']], ['foot', 'shoulder_left', 'shoulder_right'])
            self.assertEqual(part['properties']['width_m']['value'], 0.04); self.assertEqual(part['properties']['width_m']['level'], 'datasheet')
            self.assertEqual(part['properties']['height_m']['level'], 'designed')
            prepared = RobotManager(folder / 'torso', folder / 'cache').prepare(torso['manifest'])
            self.assertEqual(len(prepared.ir.joints), 0)
            self.assertAlmostEqual(sum(b['mass'] for b in prepared.ir.bodies), 2 * 1.73 * 0.64 + 1.73 * 0.35 + 2700 * 0.3 * 0.3 * 0.01, places=3)
            lift = fixtures.design('lifting_column', {'profile': 'HFS8-8080', 'height_m': 0.5, 'stroke_m': 0.3, 'rated_force_N': 1500,
                                                      'top_standard': 'ur:base-4xM8'}, folder / 'lift', name='lift')
            prepared = RobotManager(folder / 'lift', folder / 'cache').prepare(lift['manifest'])
            self.assertEqual([j['name'] for j in prepared.ir.joints], ['lift'])
            self.assertEqual(prepared.ir.semantics['channels']['lift']['kind'], 'torso')
            part = json.loads(Path(lift['part']).read_text())
            self.assertEqual(part['roles'], ['lifting_column']); self.assertEqual(part['properties']['stroke_m']['value'], 0.3)
            self.assertEqual(next(p for p in part['ports'] if p['id'] == 'top')['frame'], {'site': 'top'})


    def test_fixture_root_default_has_no_direct_children(self):
        import xml.etree.ElementTree as ET
        column = dict(profile='HFS8-8080', height_m=0.5, pillars=1)
        cases = dict(pedestal=dict(width_m=0.1, height_m=0.5), column=column, torso_frame=TORSO_A,
                     lifting_column=dict(column, stroke_m=0.3, rated_force_N=1500))
        with tempfile.TemporaryDirectory() as folder:
            for kind, params in cases.items():
                with self.subTest(kind=kind):
                    pack = Path(folder) / kind
                    fixtures.design(kind, params, pack, name=kind)
                    root = ET.parse(pack / kind / 'model.xml').getroot()
                    top_default = root.find('default')
                    self.assertIsNotNone(top_default)
                    self.assertEqual([c.tag for c in top_default if c.tag != 'default'], [])
                    model = mujoco.MjModel.from_xml_path(str(pack / kind / 'model.xml'))
                    self.assertAlmostEqual(float(model.geom_rgba[0, 0]), 0.75, places=4)


if __name__ == '__main__': unittest.main()
