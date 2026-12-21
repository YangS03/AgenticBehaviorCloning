"""part.json contract, port mating math and port-based assembly on synthetic parts."""
import json
import runpy
import shutil
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from ars.world.assets.sources import digest, inventory
from ars.base.contracts.robots.parts import assembly_id, compatible, validate_composition, validate_facets, validate_part, validate_standards, validate_tags
from ars.world.robots.library.authoring import import_urdf
from ars.world.robots.manager import RobotManager
from ars.world.robots.adapters.verified import demanding_option
from ars.world.robots.parts.compose import _assemble, assemble_parts
from ars.world.robots.parts.checks import tree_loads
from ars.world.robots.parts.faces import derive_base, derive_flange, resolve
from ars.world.robots.parts.facets import derive
from ars.world.robots.parts.ports import mate, read_standards
from ars.world.robots.parts.registry import validate_all

ROOT = Path(__file__).resolve().parents[2]
URDF = '''<robot name="tiny">
<link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
<link name="tip"><inertial><mass value="1.5"/><inertia ixx="0.01" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.02 0.02 0.1"/></geometry></visual><collision><geometry><box size="0.02 0.02 0.1"/></geometry></collision></link>
<joint name="axis" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="2" velocity="1"/></joint>
</robot>'''
Q = lambda value, level='datasheet': {'value': value, 'source': 'synthetic fixture: dimensions in this test', 'level': level}


def arm_part(standard, *, pin=None, payload=None):
    flange = {'id': 'flange', 'direction': 'provides', 'kind': 'mech.flange', 'standard': Q(standard),
              'frame': {'body': 'tip', 'position': [0, 0, 0.1]}, 'provenance': {'source': 'synthetic', 'level': 'datasheet'}}
    if pin is not None: flange['pin'] = {'angle_deg': Q(pin)}
    if payload is not None: flange['load'] = {'payload_kg': Q(payload)}
    return {'schema': 'ars.robot-part.v1', 'pack': 'arm', 'roles': ['arm'], 'ports': [flange], 'properties': {},
            'exposes': {'channels': [], 'tcp_frames': []}, 'tags': {'ars:vendor': 'test'}, 'labels': []}


def gripper_part(standard, *, pin=0):
    return {'schema': 'ars.robot-part.v1', 'pack': 'gripper', 'roles': ['gripper'],
            'ports': [{'id': 'mount', 'direction': 'accepts', 'kind': 'mech.flange', 'standard': Q(standard), 'frame': {'body': 'base', 'position': [0, 0, -0.05]},
                       'pin': {'angle_deg': Q(pin)}, 'provenance': {'source': 'synthetic', 'level': 'datasheet'}}],
            'properties': {'stroke_m': Q(0.05), 'open_ctrl': Q(0.), 'closed_ctrl': Q(1.)},
            'exposes': {'channels': [], 'tcp_frames': [{'id': 'tool', 'body': 'tip', 'position': [0.02, 0, 0.05], 'source': 'synthetic', 'level': 'datasheet'}]},
            'tags': {'ars:vendor': 'test'}, 'labels': []}


RISER_BUILD = """from pathlib import Path
from ars.world.robots.parts.mounts import param, plate, write
PARAMS = dict(riser_m=param(0.012, 0.008, 0.03, 'm', 'test riser thickness'))
def design(riser_m):
    return dict(parts=[plate('riser', (0, 0), (0.06, 0.06), riser_m, top=riser_m)],
                mount=dict(offset_m=[0, 0, riser_m], yaw_deg=30., source='test'))
if __name__ == '__main__':
    write(Path(__file__).parent, id='arm-gripper', parent=dict(pack='arm', port='flange'), child=dict(pack='gripper', port='mount'),
          params=PARAMS, design=design, references=[dict(url='https://example.org/riser', copied='test')], licence='test')
"""


class ContractTests(unittest.TestCase):
    def test_validation(self):
        validate_part(arm_part('iso9409-1-50-4-M6'))
        given = lambda v: dict(value=v, source='test', level='datasheet')
        jaw = dict(arm_part('iso9409-1-50-4-M6'), actuator_limits=dict(jaw=dict(  # stroke on a joint row (hinged jaw)
            joint='jaw', speed_unit='mm/s', effort_unit='N', max_speed=given(136), max_effort=given(45), stroke=given(95))))
        validate_part(jaw)
        bad = arm_part('iso9409-1-50-4-M6'); bad['ports'][0]['standard']['level'] = 'guess'
        with self.assertRaisesRegex(ValueError, 'level'): validate_part(bad)
        bad = arm_part('iso9409-1-50-4-M6'); bad['tags']['vendor'] = 'x'
        with self.assertRaisesRegex(ValueError, 'ars:<name>'): validate_part(bad)
        bad = arm_part('iso9409-1-50-4-M6'); bad['ports'][0]['frame'] = {'site': 'a', 'position': [0, 0, 0]}
        with self.assertRaisesRegex(ValueError, 'site frame'): validate_part(bad)
        bad = arm_part('iso9409-1-50-4-M6'); bad['ports'][0]['load'] = {'payload_kg': {'value': 1, 'source': '', 'level': 'datasheet'}}
        with self.assertRaisesRegex(ValueError, 'source is required'): validate_part(bad)

    def test_standards_and_compatibility(self):
        standards = validate_standards(json.loads((ROOT / 'content/robots/standards.json').read_text(encoding='utf-8')))
        self.assertTrue(compatible('iso9409-1-50-4-M6', 'iso9409-1-50-4-M6', standards))
        self.assertTrue(compatible('ufactory:xarm-6xM6', 'iso9409-1-50-4-M6', standards))
        self.assertFalse(compatible('ur:base-4xM8', 'iso9409-1-50-4-M6', standards))
        self.assertFalse(compatible(None, 'iso9409-1-50-4-M6', standards))

    def test_every_checked_in_part_is_valid(self):
        result = validate_all(ROOT)
        self.assertEqual(result['problems'], [])
        self.assertGreaterEqual(len(result['parts']), 30)
        self.assertTrue(any('provides:mech.flange:iso9409-1-50-4-M6' in row['ports'] for row in result['parts']))

    def test_composition_spec_and_identity(self):
        spec = {'schema': 'ars.robot-composition.v1', 'name': 'two-arms', 'root': {'part': {'pack': 'fixtures/torso'}, 'instance': 'torso'},
                'edges': [{'parent': 'torso', 'port': 'left', 'child': {'part': {'pack': 'content/robots/arms/ur5e'}, 'instance': 'left'}, 'child_port': 'base'},
                          {'parent': 'left', 'child': {'part': {'pack': 'content/robots/grippers/robotiq-2f85'}, 'instance': 'left/gripper'}}],
                'composer': 'ars-compose-tree-1'}
        validate_composition(spec)
        self.assertEqual(assembly_id(spec), assembly_id(json.loads(json.dumps(spec))))
        self.assertNotEqual(assembly_id(spec), assembly_id({**spec, 'name': 'other'}))
        bad = json.loads(json.dumps(spec)); bad['edges'][1]['parent'] = 'right'
        with self.assertRaisesRegex(ValueError, 'not a declared instance'): validate_composition(bad)
        bad = json.loads(json.dumps(spec)); bad['edges'][1]['child']['instance'] = 'left'
        with self.assertRaisesRegex(ValueError, 'unique path-like'): validate_composition(bad)
        bad = json.loads(json.dumps(spec)); bad['edges'][0]['yaw_offset_deg'] = 90
        with self.assertRaisesRegex(ValueError, 'yaw_offset_deg'): validate_composition(bad)

    def test_facet_registry_and_tags(self):
        facets = validate_facets(json.loads((ROOT / 'content/robots/facets.json').read_text(encoding='utf-8')))
        validate_tags({'ars:vendor': 'x', 'ars:gripper.type': 'parallel.two_finger', 'ars:gripper.type': 'parallel.four_finger',
                       'ars:reach_m': {'value': 0.8, 'source': 's', 'level': 'datasheet'}, 'x-lab:owned': True}, facets)
        with self.assertRaisesRegex(ValueError, 'not a registered facet'): validate_tags({'ars:colour': 'red'}, facets)
        with self.assertRaisesRegex(ValueError, 'does not fit'): validate_tags({'ars:arm_count': 'two'}, facets)
        with self.assertRaisesRegex(ValueError, 'derived'): validate_tags({'ars:dof': 6}, facets)
        with self.assertRaisesRegex(ValueError, 'does not fit'): validate_tags({'ars:base.type': 'hover'}, facets)


class PortAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        source = self.root / 'input'; source.mkdir(); (source / 'tiny.urdf').write_text(URDF)
        self.arm = import_urdf(source, self.root / 'arm', name='arm')
        self.gripper = import_urdf(source, self.root / 'gripper', name='gripper')
        # The imported URDF names its channel after the joint (kind arm); a gripper part declares a gripper channel.
        semantics = self.root / 'gripper/semantics.json'
        semantics.write_text(json.dumps({'home': 'home', 'joint_groups': {'arm': ['axis']},
                                         'channels': {'fingers': {'actuators': ['axis_motor'], 'meaning': 'closure effort', 'kind': 'gripper'}}}))
        manifest = Path(self.gripper['manifest'])
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'semantics_sha256': digest(semantics)}))
        self.standards = read_standards(ROOT)

    def write_parts(self, arm, gripper):
        (self.root / 'arm/part.json').write_text(json.dumps(arm)); (self.root / 'gripper/part.json').write_text(json.dumps(gripper))

    def prepared(self):
        return tuple(RobotManager(self.root / name, self.root / 'cache').prepare(self.root / name / 'manifest.json') for name in ('arm', 'gripper'))

    def test_direct_mating_with_pins_reproduces_the_mount_json_geometry(self):
        parent, child = self.prepared()
        mount, facts = mate(parent.ir, arm_part('iso9409-1-50-4-M6', pin=180), child.ir, gripper_part('iso9409-1-50-4-M6'), self.standards)
        self.assertTrue(facts['direct']); self.assertEqual(facts['yaw_level'], 'datasheet'); self.assertEqual(facts['yaw_deg'], 180)
        np.testing.assert_allclose(mount['position']['value'], [0, 0, 0.15], atol=1e-12)
        np.testing.assert_allclose(np.abs(mount['quaternion']['value']), [0, 0, 1, 0], atol=1e-12)
        self.assertNotIn('geometry', mount); self.assertEqual(mount['tcp_body']['value'], 'tip')

    def test_geometry_past_the_flange_face_refuses(self):
        parent, child = self.prepared()
        arm = arm_part('iso9409-1-50-4-M6'); arm['ports'][0]['frame']['position'] = [0, 0, 0]  # face inside the 0.1 m tip box
        with self.assertRaisesRegex(ValueError, 'reaches 50.0 mm past the flange face.*flange frame is likely wrong'):
            mate(parent.ir, arm, child.ir, gripper_part('iso9409-1-50-4-M6'), self.standards,
                 parent_model=mujoco.MjModel.from_xml_path(str(parent.xml)))

    def test_unknown_standard_generates_an_inferred_adapter(self):
        parent, child = self.prepared()
        arm = arm_part(None); arm['ports'][0]['pitch_circle_mm'] = Q(50.)
        mount, facts = mate(parent.ir, arm, child.ir, gripper_part('iso9409-1-50-4-M6'), self.standards)
        self.assertFalse(facts['direct']); self.assertEqual(facts['adapter'], 'generated'); self.assertEqual(facts['yaw_level'], 'inferred')
        self.assertEqual(mount['geometry']['level'], 'designed'); self.assertEqual(mount['quaternion']['level'], 'inferred')
        np.testing.assert_allclose(mount['position']['value'], [0, 0, 0.16], atol=1e-12)

    def test_bolt_circle_plate(self):
        parent, child = self.prepared()
        standards = {'standards': {n: {'pitch_circle_mm': d, 'source': 'synthetic'} for n, d in [('a', 50), ('b', 99)]}}
        mount, facts = mate(parent.ir, arm_part('a'), child.ir, gripper_part('b'), standards)
        self.assertAlmostEqual(facts['adapter_diameter_m'], 0.119)
        self.assertEqual(facts['adapter_rule'], 'bolt circles')
        self.assertAlmostEqual(facts['adapter_mass_kg'], 2700 * np.pi * 0.0595 ** 2 * 0.010)

    def test_fixture_top_does_not_size_child_adapter(self):
        parent, child = self.prepared()
        top, base = arm_part(None), gripper_part(None)
        top['roles'] = ['torso_frame']
        top['ports'][0].update(kind='mech.shoulder_socket', frame={'body': 'base', 'position': [0, 0, 0.01]})
        base['ports'][0]['frame'] = {'body': 'base', 'position': [0, 0, -0.05]}
        model = mujoco.MjModel.from_xml_path(str(parent.xml))
        child_model = mujoco.MjModel.from_xml_path(str(child.xml))
        for half_width in (0.5, 0.2):  # broad torso shoulder and column top
            model.geom_size[0] = [half_width, half_width, 0.01]
            top['ports'][0]['standard'] = Q(None)
            _, facts = mate(parent.ir, top, child.ir, base, self.standards,
                            parent_port='flange', parent_model=model, child_model=child_model)
            self.assertAlmostEqual(facts['adapter_diameter_m'], np.sqrt(2) * 0.1)
            self.assertEqual(facts['adapter_rule'], 'contact face')
            top['ports'][0]['standard'] = Q('*')
            mount, facts = mate(parent.ir, top, child.ir, base, self.standards,
                                parent_port='flange', parent_model=model, child_model=child_model)
            self.assertTrue(facts['direct'])
            self.assertEqual(facts['adapter_mass_kg'], 0)
            self.assertNotIn('geometry', mount)

    def test_contact_face_above_cap_refuses_without_reviewed_adapter(self):
        from ars.world.robots.parts.mounts import key, read
        parent, child = self.prepared()
        gripper = gripper_part(None)
        gripper['ports'][0]['frame'] = {'body': 'base', 'position': [0, 0, -0.05]}
        arm = arm_part('iso9409-1-50-4-M6')
        child_model = mujoco.MjModel.from_xml_path(str(child.xml))
        with self.assertRaisesRegex(ValueError, 'exceeds the cap 1.5 x.*no reviewed adapter'):
            mate(parent.ir, arm, child.ir, gripper, self.standards, child_model=child_model)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'build.py').write_text(RISER_BUILD, encoding='utf-8')
            runpy.run_path(str(Path(folder) / 'build.py'), run_name='__main__')
            record = read(Path(folder) / 'adapter.json')
            self.assertEqual(record['params']['riser_m']['min'], 0.008)
            self.assertAlmostEqual(record['mass_kg'], 2700 * 0.06 * 0.06 * 0.012)
            self.assertEqual(record['review']['verdict'], 'pending')
            adapters = {key('arm', 'flange', 'gripper', 'mount'): record}
            mount, facts = mate(parent.ir, arm, child.ir, gripper, self.standards, child_model=child_model, adapters=adapters)
            self.assertEqual((facts['adapter'], facts['adapter_id']), ('reviewed', 'arm-gripper'))
            self.assertAlmostEqual(facts['adapter_mass_kg'], record['mass_kg'])
            self.assertNotIn('adapter_warning', facts)
            self.assertEqual(facts['adapter_offset_m'], [0, 0, 0.012])
            self.assertIn('reviewed adapter arm-gripper', mount['geometry']['source'])
            # The installation is a parameter: geometry, mount and mass follow the chosen value, inside the checked range only.
            mount, facts = mate(parent.ir, arm, child.ir, gripper, self.standards, child_model=child_model, adapters=adapters,
                                adapter_values={'riser_m': 0.02})
            self.assertEqual((facts['adapter_offset_m'], facts['adapter_values']), ([0, 0, 0.02], {'riser_m': 0.02}))
            self.assertAlmostEqual(facts['adapter_mass_kg'], 2700 * 0.06 * 0.06 * 0.02)
            with self.assertRaisesRegex(ValueError, 'outside its checked range'):
                mate(parent.ir, arm, child.ir, gripper, self.standards, child_model=child_model, adapters=adapters,
                     adapter_values={'riser_m': 0.05})
        with self.assertRaisesRegex(ValueError, 'no reviewed adapter serves'):
            mate(parent.ir, arm, child.ir, gripper, self.standards, child_model=child_model, adapter_values={'riser_m': 0.02})
        spec = {'schema': 'ars.robot-composition.v1', 'name': 'x', 'root': {'instance': 'arm', 'part': {'pack': 'arm'}},
                'edges': [{'parent': 'arm', 'child': {'instance': 'g', 'part': {'pack': 'gripper'}},
                           'adapter': {'params': {'riser_m': {'value': 0.02, 'source': 'test', 'level': 'designed'}}}}]}
        validate_composition(spec)
        spec['edges'][0]['adapter']['params']['riser_m'] = 0.02
        with self.assertRaisesRegex(ValueError, 'adapter.params.riser_m'):
            validate_composition(spec)

    def test_standard_adapter_serves_every_flange_of_its_standard_within_payload(self):
        # One reviewed hand adapter per arm flange standard: any ISO 50 flange whose rated payload carries hand + adapter.
        from ars.world.robots.parts.mounts import ISO9409_1_50_4_M6, flange_adapter, read, standard_key
        build = RISER_BUILD.replace("parent=dict(pack='arm', port='flange')", "parent=dict(standard='iso9409-1-50-4-M6'), "
                                    "check_parents=[dict(pack='arm', port='flange')]")
        parent, child = self.prepared()
        gripper = gripper_part(None)
        child_model = mujoco.MjModel.from_xml_path(str(child.xml))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'build.py').write_text(build, encoding='utf-8')
            runpy.run_path(str(Path(folder) / 'build.py'), run_name='__main__')
            record = read(Path(folder) / 'adapter.json')
            adapters = {standard_key('iso9409-1-50-4-M6', 'gripper', 'mount'): record}
            mount, facts = mate(parent.ir, arm_part('iso9409-1-50-4-M6', payload=5.), child.ir, gripper, self.standards,
                                child_model=child_model, adapters=adapters)
            self.assertEqual((facts['adapter'], facts['adapter_id']), ('reviewed', 'arm-gripper'))
            # A flange that mates the standard (xArm 6 x M6 -> ISO 50) is served too.
            _, facts = mate(parent.ir, arm_part('ufactory:xarm-6xM6', payload=5.), child.ir, gripper, self.standards,
                            child_model=child_model, adapters=adapters)
            self.assertEqual(facts['adapter_id'], 'arm-gripper')
            with self.assertRaisesRegex(ValueError, 'serves iso9409-1-50-4-M6 flanges, but arm port flange is rated 0.10 kg'):
                mate(parent.ir, arm_part('iso9409-1-50-4-M6', payload=0.1), child.ir, gripper, self.standards,
                     child_model=child_model, adapters=adapters)
        from ars.world.robots.parts.mounts import param, write
        with self.assertRaisesRegex(ValueError, 'check_parents'):
            write(Path('.'), id='x', parent=dict(standard='iso9409-1-50-4-M6'), child=dict(pack='g', port='mount'),
                  params=dict(a=param(0, 0, 0, 'm', 'test')), design=None, references=[dict(url='u', copied='c')], licence='t')
        design = flange_adapter(flange=ISO9409_1_50_4_M6, hand_size=(0.05, 0.06), hand_thickness=0.008,
                                hand_holes=[(0.016, 0.021, 0.0045)], hub_height=0.01, x_m=0., y_m=0., yaw_deg=90.)
        flange_plate, hub, hand_plate = (record for _, record in design['parts'])
        np.testing.assert_allclose([np.hypot(x, y) for x, y, _ in flange_plate['holes']], 0.025)
        np.testing.assert_allclose(hand_plate['holes'][0][:2], [-0.021, 0.016], atol=1e-12)
        self.assertEqual(design['mount']['offset_m'], [0., 0., 0.028])

    def test_mount_helpers(self):
        from ars.world.robots.parts.mounts import bolt_circle, member, placed, to_parent, tower
        from scipy.spatial.transform import Rotation
        geom, record = member('post', (0, 0, 0.01), (0, 0, 0.31), role='post')
        self.assertAlmostEqual(geom['mass'], 1.73 * 0.30)
        self.assertEqual((record['role'], geom['size'][:2]), ('post', [0.02, 0.02]))
        holes = to_parent(bolt_circle(0.132, 4, 0.0085, start_deg=45), [0.1, 0, 0.3], 90.)
        np.testing.assert_allclose([np.hypot(x - 0.1, y) for x, y, _ in holes], 0.066)
        parts = tower((0, 0), 0.30, post_offset=0.08)
        self.assertEqual(sum(r['role'] == 'post' for _, r in parts if r['kind'] == 'member'), 4)
        moved = placed({'geometry': [dict(geom, quat=[1, 0, 0, 0])]}, (np.array([0, 0, 0.31]), Rotation.identity()))
        self.assertAlmostEqual(moved[0]['pos'][2], -0.15)

    def test_radius_ignores_off_axis_boss(self):
        # The 2 mm centring rim on the face is narrower than a locating pin: not a face a tool sits on.
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="tip"><joint axis="0 0 1"/>
            <geom type="cylinder" size="0.02 0.01" pos="0 0 0.01"/><geom type="box" size="0.001 0.015 0.0015" pos="0.012 0 0.0215"/>
            <geom type="box" size="0.01 0.01 0.01" pos="0.1 0 0.1"/></body></worldbody></mujoco>''')
        self.assertAlmostEqual(derive_flange(model, 'tip')['position'][2], 0.11)
        self.assertAlmostEqual(derive_flange(model, 'tip', radius=0.03)['position'][2], 0.02)

    def test_flange_face_is_away_from_the_parent(self):
        # The last link hangs on the joint at its outer face and extends back toward its parent (DH-style frame).
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="wrist"><joint axis="1 0 0"/>
            <geom type="box" size="0.02 0.02 0.05" pos="0 0 -0.1"/><body name="tip" pos="0 0 0"><joint axis="0 0 1"/>
            <geom type="cylinder" size="0.03 0.02" pos="0 0 -0.02"/></body></body></worldbody></mujoco>''')
        face = derive_flange(model, 'tip')
        self.assertAlmostEqual(face['position'][2], 0.)
        np.testing.assert_allclose(np.abs(face['quaternion']), [0, 0, 0, 1], atol=1e-12)

    def test_frame_only_bodies_take_the_geometry_fixed_to_them(self):
        # A URDF tool0 (flange frame) and a mount link above the first joint carry no geometry of their own.
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="mount"><body name="link1" pos="0 0 0.05">
            <joint axis="0 0 1"/><geom type="cylinder" size="0.02 0.01" pos="0 0 0.01"/><body name="tool0" pos="0 0 0.02"/>
            </body></body></worldbody></mujoco>''')
        np.testing.assert_allclose(derive_flange(model, 'tool0')['position'], 0, atol=1e-12)
        np.testing.assert_allclose(derive_base(model)['position'], [0, 0, 0.05], atol=1e-12)

    def test_newton_body_path_tells_attach_prefixed_bodies_apart(self):
        from types import SimpleNamespace
        from ars.world.robots.adapters.newton import _body_path
        ir = SimpleNamespace(bodies=[{'id': 0, 'name': 'world', 'parentid': 0}, {'id': 1, 'name': 'base_link', 'parentid': 0},
                                     {'id': 2, 'name': 'arm__wx250s/base_link', 'parentid': 1}])
        labels = ['r/m/worldbody/base_link', 'r/m/worldbody/base_link/arm__wx250s/base_link']
        self.assertEqual([l for l in labels if l.endswith(_body_path(ir, ir.bodies[1]))], labels[:1])

    def test_tcp_port_site_is_skipped(self):
        from types import SimpleNamespace
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="tip"><joint axis="0 0 1"/>
            <geom type="cylinder" size="0.02 0.01" pos="0 0 0.01"/><site name="tcp" pos="0 0 0.2"/>
            </body></worldbody></mujoco>''')
        ir = SimpleNamespace(semantics={'tcp': {'site': 'tcp'}}, sites=[{'name': 'tcp', 'bodyid': 1}],
                             bodies=[{'name': 'world'}, {'name': 'tip', 'parentid': 0}])
        port = arm_part(None)['ports'][0]; port['frame'] = {'site': 'tcp'}
        effective, basis = resolve(model, ir, port)
        self.assertEqual(basis['rule'], 'derived flange face')
        self.assertAlmostEqual(effective['frame']['position'][2], 0.02)

    def test_assemble_parts_tcp_channels_checks_and_playtest(self):
        self.write_parts(arm_part('iso9409-1-50-4-M6', pin=180, payload=5.), gripper_part('iso9409-1-50-4-M6'))
        result = assemble_parts(self.arm['manifest'], self.gripper['manifest'], self.root / 'assembled', name='combined', repo=ROOT,
                                source_root=self.root, cache_root=self.root / 'cache', instance='hand')
        prepared = RobotManager(self.root / 'assembled', self.root / 'cache').prepare(result['manifest'])
        model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.site('assembly_tcp').xpos, [-0.02, 0, 0.70], atol=1e-12)
        semantics = prepared.ir.semantics
        self.assertEqual(semantics['channels']['hand'], {'actuators': ['hand__axis_motor'], 'meaning': 'closure effort', 'kind': 'gripper'})
        self.assertEqual(semantics['channels']['axis'], {'actuators': ['axis_motor'], 'meaning': 'joint effort'})
        self.assertEqual(semantics['joint_groups']['hand'], ['hand__axis'])
        self.assertEqual(result['checks'][0]['check'], 'payload'); self.assertTrue(result['checks'][0]['passed'])
        provenance = json.loads(Path(result['provenance']).read_text())
        self.assertEqual(provenance['ports']['yaw_deg'], 180); self.assertEqual(provenance['mount']['quaternion']['level'], 'datasheet')
        self.assertTrue((self.root / 'assembled/mount.json').exists())
        self.assertIsNone(result.get('playtest'))  # the arm part has no derived chain length yet
        derived = derive(json.loads((self.root / 'arm/part.json').read_text()), self.prepared()[0].ir)
        self.assertEqual(derived['properties']['dof']['value'], 1); self.assertEqual(derived['properties']['actuation']['value'], ['effort'])
        self.assertAlmostEqual(derived['properties']['chain_length_m']['value'], 0.35); self.assertAlmostEqual(derived['properties']['mass_kg']['value'], 1.5)

    def test_declared_controller_gravity_compensation_becomes_overrides(self):
        arm = arm_part('iso9409-1-50-4-M6', payload=5.)
        arm['properties']['controller.gravity_compensation'] = Q(True)
        self.write_parts(arm, gripper_part('iso9409-1-50-4-M6'))
        result = assemble_parts(self.arm['manifest'], self.gripper['manifest'], self.root / 'gc', name='gc', repo=ROOT,
                                source_root=self.root, cache_root=self.root / 'cache')
        manifest = json.loads(Path(result['manifest']).read_text())
        self.assertEqual([(o['name'], o['field'], o['value']) for o in manifest['overrides']], [('tip', 'gravcomp', 1.0)])
        prepared = RobotManager(self.root / 'gc', self.root / 'cache').prepare(result['manifest'])
        self.assertEqual(next(b['gravcomp'] for b in prepared.ir.bodies if b['name'] == 'tip'), 1.0)
        self.assertEqual(next(b['gravcomp'] for b in prepared.ir.bodies if b['name'] == 'gripper__tip'), 0.0)

    def test_recomposition_preserves_part_metadata_and_registry_validity(self):
        arm = arm_part('iso9409-1-50-4-M6')
        arm['actuator_limits'] = {'axis_motor': {'joint': 'axis', 'speed_unit': 'rad/s', 'effort_unit': 'N*m',
                                                'max_speed': Q(1.), 'max_effort': Q(2.)}}
        self.write_parts(arm, gripper_part('iso9409-1-50-4-M6'))
        library = self.root / 'content/robots'; library.mkdir(parents=True)
        for name in ('standards.json', 'facets.json', 'taxonomy.json', 'relations.json'):
            shutil.copyfile(ROOT / 'content/robots' / name, library / name)
        out = library / 'combined'; out.mkdir()
        mount = self.root / 'mount.json'
        mount.write_text(json.dumps({'flange': Q({'body': 'tip'}), 'position': Q([0, 0, .1]),
                                     'quaternion': Q([0, 0, 0, 1]), 'tcp_body': Q('tip'), 'tcp_position': Q([0, 0, .1])}))
        def recompose(name):
            _assemble(self.arm['manifest'], self.gripper['manifest'], mount, out, name=name,
                      source_root=self.root, cache_root=self.root / 'cache', reference_assets=False, instance='hand')
        recompose('combined')
        part = json.loads((out / 'part.json').read_text())
        self.assertEqual(part['pack'], 'content/robots/combined')
        part.update(exposes=arm['exposes'], properties={**arm['properties'], 'verified_timestep_s': Q(.0025, 'measured')},
                    tags=arm['tags'], labels=['fixture'])
        (out / 'part.json').write_text(json.dumps(part))
        (out / 'timestep_checks.json').write_text(json.dumps({'schema': 'ars.robot-timestep-checks.v1', 'verified_timestep_s': .0025}))
        recompose('combined')
        self.assertEqual(json.loads((out / 'part.json').read_text()), part)
        self.assertEqual(validate_all(self.root)['contract'], 'PASS')

    def test_standard_flange_face_bounds_the_overreach_check(self):
        # A generated plate wider than the flange's standard face (the Kinova Gen3 case) does not turn arm geometry
        # beside that face into a wrong-flange refusal; geometry within the standard face still refuses.
        import xml.etree.ElementTree as ET
        parent, child = self.prepared()
        gripper = gripper_part(None)
        child_model = mujoco.MjModel.from_xml_path(str(child.xml))
        for x, refuses in ((0.045, False), (0.02, True)):
            root = ET.parse(parent.xml).getroot()
            tip = next(b for b in root.iter('body') if b.get('name') == 'tip')
            ET.SubElement(tip, 'geom', name='boss', type='box', size='0.01 0.01 0.003', pos=f'{x} 0 0.103', contype='0', conaffinity='0')
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
            call = lambda: mate(parent.ir, arm_part('iso9409-1-50-4-M6'), child.ir, gripper, self.standards,
                                parent_model=model, child_model=child_model)
            if refuses:
                with self.assertRaisesRegex(ValueError, 'past the flange face within the mating radius 32 mm'):
                    call()
            else:
                with self.assertRaisesRegex(ValueError, 'exceeds the cap 1.5 x'):
                    call()

    def test_demanding_option(self):
        self.assertEqual(demanding_option('integrator', 'Euler', 'implicitfast'), 'implicitfast')
        self.assertEqual(demanding_option('cone', 'elliptic', 'pyramidal'), 'elliptic')
        self.assertEqual(demanding_option('timestep', '0.002', '0.001'), '0.001')
        self.assertEqual(demanding_option('impratio', '1', '10'), '10')
        self.assertEqual(demanding_option('noslip_iterations', 5, 2), 5)
        for key, a, b in (('integrator', 'Euler', 'RK5'), ('gravity', '0 0 -9.81', '0 0 0')):
            with self.assertRaisesRegex(ValueError, 'incompatible physics option'):
                demanding_option(key, a, b)

    def test_hand_child_options_tendons_plugins_and_finger_groups_merge(self):
        # A hand-like child as Menagerie ships them: physics options that differ from the arm's, a tendon wrapping a
        # geom on its side site (Aero Hand), a PID actuator plugin instance (DEX-EE) and a per-finger joint group.
        arm_xml = self.root / 'arm/arm/model.xml'
        arm_xml.write_text(arm_xml.read_text().replace('<asset />', '<option impratio="1" integrator="Euler" /><asset />'))
        hand_xml = self.root / 'gripper/gripper/model.xml'
        text = hand_xml.read_text()
        text = text.replace('<asset />', '<option impratio="10" integrator="implicitfast" /><extension><plugin plugin="mujoco.pid">'
                            '<instance name="pid"><config key="kp" value="1" /></instance></plugin></extension><asset />')
        text = text.replace('<body name="tip"', '<site name="from" pos="0 0.02 0.1" /><body name="tip"')
        text = text.replace('<geom name="tip_collision_0"',
                            '<site name="to" pos="0 0.02 0.04" /><site name="side" pos="0 0.03 0" /><geom name="wrap" type="cylinder" '
                            'size="0.01 0.01" zaxis="1 0 0" contype="0" conaffinity="0" mass="0.01" /><body name="nail" pos="0 0 0.05">'
                            '<joint name="nail_axis" axis="0 1 0" range="-1 1" /><geom type="box" size="0.01 0.01 0.01" mass="0.1" /></body>'
                            '<geom name="tip_collision_0"')
        text = text.replace('<equality />', '<equality /><tendon><spatial name="wrapped"><site site="from" /><geom geom="wrap" sidesite="side" />'
                            '<site site="to" /></spatial></tendon>')
        text = text.replace('</actuator>', '<plugin name="nail_pid" plugin="mujoco.pid" instance="pid" joint="nail_axis" ctrlrange="-1 1" /></actuator>')
        hand_xml.write_text(text)
        semantics = self.root / 'gripper/semantics.json'
        semantics.write_text(json.dumps({'home': 'home', 'joint_groups': {'hand': ['axis', 'nail_axis'], 'nail': ['nail_axis']},
                                         'channels': {'fingers': {'actuators': ['axis_motor', 'nail_pid'], 'meaning': 'closure effort', 'kind': 'gripper'}}}))
        manifest = self.root / 'gripper/manifest.json'
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'semantics_sha256': digest(semantics)}))
        for name in ('arm', 'gripper'):  # the edited sources are the packs' recorded files
            provenance = self.root / name / 'provenance.json'
            provenance.write_text(json.dumps({**json.loads(provenance.read_text()), 'files': inventory(self.root / name, name)}))
        self.write_parts(arm_part('iso9409-1-50-4-M6', payload=5.), gripper_part('iso9409-1-50-4-M6'))
        result = assemble_parts(self.arm['manifest'], self.gripper['manifest'], self.root / 'hand', name='hand', repo=ROOT,
                                source_root=self.root, cache_root=self.root / 'cache', instance='hand')
        self.assertEqual(sorted((r['option'], r['selected']) for r in result['options_resolved']),
                         [('impratio', '10'), ('integrator', 'implicitfast')])
        prepared = RobotManager(self.root / 'hand', self.root / 'cache').prepare(result['manifest'])
        model = mujoco.MjModel.from_xml_path(str(prepared.xml))
        self.assertEqual(model.opt.integrator, mujoco.mjtIntegrator.mjINT_IMPLICITFAST); self.assertEqual(model.opt.impratio, 10)
        self.assertEqual(model.tendon_num[model.tendon('hand__wrapped').id], 3); self.assertEqual(model.nplugin, 1)
        self.assertEqual(model.actuator_plugin[model.actuator('hand__nail_pid').id], 0)
        groups = prepared.ir.semantics['joint_groups']
        self.assertEqual(groups['hand/nail'], ['hand__nail_axis']); self.assertNotIn('hand/hand', groups)
        self.assertEqual(sorted(groups['hand']), ['hand__axis', 'hand__nail_axis'])

    def test_hand_fingertip_frames_join_next_to_the_arm_frame(self):
        hand_xml = self.root / 'gripper/gripper/model.xml'
        hand_xml.write_text(hand_xml.read_text().replace(
            '<geom name="tip_collision_0"', '<body name="nail" pos="0 0 0.05"><joint name="nail_axis" axis="0 1 0" range="-1 1" />'
            '<geom type="box" size="0.01 0.01 0.01" mass="0.1" /><site name="nail_tip" pos="0 0 0.01" /></body><geom name="tip_collision_0"'))
        arm_xml = self.root / 'arm/arm/model.xml'  # an arm with its own TCP site and arm channel
        arm_xml.write_text(arm_xml.read_text().replace('<geom name="tip_collision_0"', '<site name="flange" pos="0 0 0.1" /><geom name="tip_collision_0"'))
        (self.root / 'arm/semantics.json').write_text(json.dumps({'home': 'home', 'joint_groups': {'arm': ['axis']}, 'tcp': {'site': 'flange'},
                                                                 'channels': {'arm': {'actuators': ['axis_motor'], 'meaning': 'joint effort'}}}))
        semantics = self.root / 'gripper/semantics.json'
        tip = {'site': 'nail_tip', 'joints': ['axis', 'nail_axis'], 'actuators': ['axis_motor']}
        semantics.write_text(json.dumps({'home': 'home', 'joint_groups': {'hand': ['axis', 'nail_axis']}, 'tcp_frames': {'nail_tip': tip},
                                         'channels': {'fingers': {'actuators': ['axis_motor'], 'meaning': 'closure effort', 'kind': 'hand'}}}))
        for name in ('arm', 'gripper'):  # the edited sources are the packs' recorded files
            manifest = self.root / name / 'manifest.json'
            manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'semantics_sha256': digest(self.root / name / 'semantics.json')}))
            provenance = self.root / name / 'provenance.json'
            provenance.write_text(json.dumps({**json.loads(provenance.read_text()), 'files': inventory(self.root / name, name)}))
        self.write_parts(arm_part('iso9409-1-50-4-M6', payload=5.), gripper_part('iso9409-1-50-4-M6'))
        result = assemble_parts(self.arm['manifest'], self.gripper['manifest'], self.root / 'tips', name='tips', repo=ROOT,
                                source_root=self.root, cache_root=self.root / 'cache', instance='hand')
        semantics = RobotManager(self.root / 'tips', self.root / 'cache').prepare(result['manifest']).ir.semantics  # validated on load
        frames = semantics['tcp_frames']
        self.assertEqual(sorted(frames), ['default', 'hand/nail_tip']); self.assertNotIn('tcp', semantics)
        self.assertEqual(frames['default'], {'site': 'assembly_tcp', 'joints': ['axis'], 'actuators': ['axis_motor'], 'gripper': ['hand__axis_motor']})
        self.assertEqual(frames['hand/nail_tip'], {'site': 'hand__nail_tip', 'joints': ['hand__axis', 'hand__nail_axis'], 'actuators': ['hand__axis_motor']})
        # hand2arm-r1: reach tested each fingertip frame on its own (moved by the finger joints alone) and refused every
        # hand; a hand is reached at its palm TCP, the arm frame the fingertips ride on.
        from ars.world.robots.parts.checks import ENVELOPES, arm_frames, reach_checks
        self.assertEqual(sorted(arm_frames(frames)), ['default'])
        self.assertEqual([row['check'] for row in reach_checks(result['manifest'], ENVELOPES['tabletop'])], ['reach.default'])

    def test_payload_overrun_is_a_warning(self):
        self.write_parts(arm_part('iso9409-1-50-4-M6', payload=1.), gripper_part('iso9409-1-50-4-M6'))
        result = assemble_parts(self.arm['manifest'], self.gripper['manifest'], self.root / 'overloaded', name='overloaded', repo=ROOT,
                                source_root=self.root, cache_root=self.root / 'cache')
        (row,) = result['checks']
        self.assertEqual((row['check'], row['passed']), ('payload', False))
        self.assertAlmostEqual(row['margin'], 1. - row['value']); self.assertLess(row['margin'], 0)
        self.assertEqual(len(result['warnings']), 1); self.assertTrue(result['warnings'][0].startswith('payload: '))
        self.assertIn('margin -', result['warnings'][0])
        self.assertTrue((self.root / 'overloaded/manifest.json').exists())

    def test_adapter_geometry_requires_valid_keys_and_visual_geom(self):
        # Unknown mount keys (e.g. 'adapter' instead of 'geometry') must fail rather than silently dropping visuals.
        bad_key = self.root / 'bad_key.json'
        bad_key.write_text(json.dumps({
            'flange': Q({'body': 'tip'}), 'position': Q([0, 0, .12]), 'quaternion': Q([0, 0, 0, 1]),
            'adapter': Q({'shape': 'box', 'size': [0.04, 0.04, 0.01]}),
        }))
        out_bad = self.root / 'out_bad_key'; out_bad.mkdir()
        with self.assertRaisesRegex(ValueError, 'unknown mount key.*adapter'):
            _assemble(self.arm['manifest'], self.gripper['manifest'], bad_key, out_bad,
                      name='out_bad_key', source_root=self.root, cache_root=self.root / 'cache',
                      reference_assets=False, instance='hand')

        # Collision-only (group 3) or transparent (alpha=0) adapter geometry must be refused.
        for tag, gspec in (
            ('col_only', [{'name': 'plate', 'type': 'box', 'size': [0.03, 0.03, 0.01], 'pos': [0, 0, -0.01], 'group': 3}]),
            ('zero_alpha', [{'name': 'plate', 'type': 'box', 'size': [0.03, 0.03, 0.01], 'pos': [0, 0, -0.01], 'rgba': [0.5, 0.5, 0.5, 0.0]}]),
        ):
            bad_vis = self.root / f'{tag}.json'
            bad_vis.write_text(json.dumps({
                'flange': Q({'body': 'tip'}), 'position': Q([0, 0, .12]), 'quaternion': Q([0, 0, 0, 1]),
                'geometry': Q(gspec),
            }))
            out_vis = self.root / f'out_{tag}'; out_vis.mkdir()
            with self.assertRaisesRegex(ValueError, 'at least one visible geom'):
                _assemble(self.arm['manifest'], self.gripper['manifest'], bad_vis, out_vis,
                          name=f'out_{tag}', source_root=self.root, cache_root=self.root / 'cache',
                          reference_assets=False, instance='hand')

        # Visual mesh + collision primitive adapter compiles and exposes a visible visual geom on assembly_adapter.
        mesh_obj = self.root / 'bracket.obj'
        mesh_obj.write_text(
            'v -0.03 -0.03 -0.02\nv 0.03 -0.03 -0.02\nv 0.03 0.03 -0.02\nv -0.03 0.03 -0.02\n'
            'v -0.03 -0.03 0.0\nv 0.03 -0.03 0.0\nv 0.03 0.03 0.0\nv -0.03 0.03 0.0\n'
            'f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n'
            'f 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n',
            encoding='utf-8',
        )
        mesh_mount = self.root / 'mesh_mount.json'
        mesh_mount.write_text(json.dumps({
            'flange': Q({'body': 'tip'}), 'position': Q([0, 0, .17]), 'quaternion': Q([0, 0, 0, 1]),
            'geometry': Q([
                {'name': 'bracket_vis', 'type': 'mesh', 'file': 'bracket.obj', 'pos': [0, 0, 0],
                 'group': 2, 'contype': 0, 'conaffinity': 0, 'density': 0, 'rgba': [0.3, 0.32, 0.35, 1.0]},
                {'name': 'bracket_col', 'type': 'box', 'size': [0.03, 0.03, 0.01], 'pos': [0, 0, -0.01],
                 'group': 3, 'mass': 0.15},
            ]),
        }))
        out_mesh = self.root / 'out_mesh'
        out_mesh.mkdir()
        res = _assemble(self.arm['manifest'], self.gripper['manifest'], mesh_mount, out_mesh,
                        name='out_mesh', source_root=self.root, cache_root=self.root / 'cache',
                        reference_assets=True, instance='hand')
        prepared = RobotManager(out_mesh, self.root / 'cache').prepare(res['manifest'])
        model = mujoco.MjModel.from_xml_path(str(prepared.xml))
        adap_id = model.body('assembly_adapter').id
        adap_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == adap_id]
        shown = [g for g in adap_geoms if model.geom_group[g] in (0, 1, 2) and model.geom_rgba[g, 3] > 0]
        self.assertTrue(shown, 'composed adapter must have at least one visible geom')
        self.assertTrue(any(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in shown))

        # Every accepted reviewed adapter in content/robots/adapters must define at least one visible geom.
        from ars.world.robots.parts.mounts import accepted
        for record in accepted(ROOT).values():
            vis = [g for g in record['geometry']
                   if int(g.get('group', 0)) in (0, 1, 2)
                   and (float(g['rgba'][3]) if isinstance(g.get('rgba'), list) and len(g['rgba']) >= 4 else 1.0) > 0]
            self.assertTrue(vis, f"adapter {record['id']} has no visible geom")


class TreeLoad(unittest.TestCase):
    def test_arm_on_arm_on_arm_counts_each_rating_once(self):
        # R (flange 20 kg) -> A1 (5 kg with its plate, rating 6) -> A2 (3 kg, rating 2) -> A3 (1 kg, rating 1.5).
        arm = lambda prefix, rating: {'prefix': prefix, 'roles': ['arm'], 'flange': 'flange',
                                      'ports': {'flange': {'value': rating, 'source': 'synthetic', 'level': 'designed'}}}
        instances = {'r': arm('', 20.), 'a1': arm('a1__', 6.), 'a2': arm('a2__', 2.), 'a3': arm('a3__', 1.5)}
        edges = [('r', 'flange', 'a1'), ('a1', 'flange', 'a2'), ('a2', 'flange', 'a3')]
        carried = {'a1': 9., 'a2': 4., 'a3': 1.}.__getitem__
        rows = {r['check']: r for r in tree_loads(instances, edges, carried)}
        # spare(a3) = 1.5, spare(a2) = max(2 - 1 - 1.5, 0) = 0, spare(a1) = max(6 - 4 - 0 - 1.5, 0) = 0.5
        self.assertAlmostEqual(rows['payload.r/flange']['value'], 9. + 0.5 + 0. + 1.5)  # = 5 + max(6, 3 + max(2, 1 + 1.5))
        self.assertEqual(rows['payload.r/flange']['info']['spare_kg'], {'a1': 0.5, 'a2': 0., 'a3': 1.5})
        self.assertAlmostEqual(rows['payload.a1/flange']['value'], 4. + 0. + 1.5)
        self.assertFalse(rows['payload.a2/flange']['passed'])  # 1 + 1.5 > 2




class MobileBaseAndEndEffectorPreservationTests(unittest.TestCase):
    """Composed mobile bases keep their declared drive in semantics.json (passing ROB-01), chassis top-mount ports
    face upright +Z, and composition fails loudly rather than silently dropping end effectors."""

    def test_chassis_fixture_top_ports_point_upward(self):
        from scipy.spatial.transform import Rotation
        for slug in ('franka-tmr-v02', 'bambot-base'):
            part = json.loads(next((ROOT / 'content/robots').rglob(f'{slug}/part.json')).read_text(encoding='utf-8'))
            for port in part['ports']:
                if port['kind'] == 'mech.fixture_top':
                    q = port['frame'].get('quaternion', [0.0, 0.0, 0.0, 1.0])
                    z = Rotation.from_quat(q).as_matrix()[:, 2]
                    with self.subTest(pack=slug, port=port['id']):
                        self.assertGreater(z[2], 0.99, f'{slug}/{port["id"]} points along {z}')

    def test_composed_dynamic_planar_base_keeps_drive_and_passes_rob01_check(self):
        import subprocess, sys
        from unittest import mock
        from ars.agent_workflows_verified.checks.task import PROBE
        from ars.world.assets.sources import digest
        from ars.world.robots.manager import RobotManager
        from ars.world.robots.parts.compose import compose_tree
        spec = {
            'schema': 'ars.robot-composition.v1',
            'name': 'tmr-panda-test',
            'root': {'part': {'pack': 'content/robots/mobile_bases/franka-tmr-v02'}, 'instance': 'cart'},
            'edges': [{'parent': 'cart', 'port': 'top_plate',
                       'child': {'part': {'pack': 'content/robots/arms/franka-panda'}, 'instance': 'arm'},
                       'child_port': 'base'}],
        }
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'pack'
            cache = Path(folder) / 'cache'
            fake_verify = {'options': {'timestep': 0.0025}, 'checks': [], 'passed': True, 'warnings': [], 'records': []}
            with mock.patch('ars.world.robots.parts.verification.verify', return_value=fake_verify):
                compose_tree(spec, out, repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=cache)
            sem = json.loads((out / 'semantics.json').read_text(encoding='utf-8'))
            self.assertEqual(sem['base']['kind'], 'dynamic_planar')
            prepared = RobotManager(out, cache).prepare(out / 'manifest.json')
            self.assertEqual(prepared.ir.semantics['base']['kind'], 'dynamic_planar')
            self.assertEqual(prepared.ir.semantics['joint_groups']['base'], ['ars_base_x', 'ars_base_y', 'ars_base_yaw'])
            # ROB-01 probe must accept the prepared dynamic_planar robot whose semantics.json matches root_base.
            req = {'operation': 'robot', 'pack': str(out / 'manifest.json'), 'sha256': digest(out / 'manifest.json'),
                   'ir': str(prepared.directory / 'ir.json')}
            proc = subprocess.run([sys.executable, '-B', '-c', PROBE], input=json.dumps(req), text=True,
                                  capture_output=True, check=True)
            self.assertTrue(json.loads(proc.stdout)['matches'])
            # Explicit undeclared base mode fails loudly with declared modes listed.
            with self.assertRaisesRegex(ValueError, r"base mode 'bogus' is not declared .*declared modes"):
                RobotManager(out, cache).prepare(out / 'manifest.json', base_mode='bogus')

    def test_attach_refuses_orphan_end_effector_and_preserves_existing_gripper(self):
        from ars.world.robots.parts.compose import attach
        from ars.world.robots.manager import RobotManager
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / 'cache'
            panda = RobotManager(ROOT / 'third_party/mujoco_menagerie', cache).prepare(
                ROOT / 'content/robots/arms/franka-panda/manifest.json')
            gripper = RobotManager(ROOT / 'content/robots/grippers/robotiq-2f85', cache).prepare(
                ROOT / 'content/robots/grippers/robotiq-2f85/manifest.json')
            # Attaching a gripper to link0 (not on the arm TCP chain) must fail loudly rather than silently dropping it.
            bad_mount = {
                'flange': {'value': {'body': 'link0'}, 'source': 'test'},
                'position': {'value': [0, 0, 0], 'source': 'test'},
                'quaternion': {'value': [0, 0, 0, 1], 'source': 'test'},
            }
            with self.assertRaisesRegex(ValueError, 'could not be attached to any parent TCP chain'):
                attach(panda, gripper, bad_mount, instance='jaw', folder=root / 'f1', reference_assets=True)
            # Attaching a passive part (no channels) on a body on the chain must not wipe out an existing gripper.
            piper = RobotManager(ROOT / 'third_party/mujoco_menagerie', cache).prepare(
                ROOT / 'content/robots/arms/agilex-piper/manifest.json')
            tmr = RobotManager(ROOT / 'content/robots/mobile_bases/franka-tmr-v02', cache).prepare(
                ROOT / 'content/robots/mobile_bases/franka-tmr-v02/manifest.json', base_mode='fixed')
            ok_mount = {
                'flange': {'value': {'site': 'ars_tcp'}, 'source': 'test'},
                'position': {'value': [0, 0, 0], 'source': 'test'},
                'quaternion': {'value': [0, 0, 0, 1], 'source': 'test'},
            }
            _, merged = attach(piper, tmr, ok_mount, instance='bracket', folder=root / 'f2', reference_assets=True)
            self.assertTrue(merged['tcp_frames']['default']['gripper'])


if __name__ == '__main__': unittest.main()
