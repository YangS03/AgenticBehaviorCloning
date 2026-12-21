import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import mujoco
from ars.world.robots.library.authoring import import_urdf
from ars.world.robots.parts.compose import assemble
from ars.world.robots.library.search import search
from ars.world.robots.manager import RobotManager


URDF = '''<robot name="tiny">
<link name="base"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
<link name="tip"><inertial><mass value="1.123456789012345"/><inertia ixx="0.01" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial><visual><geometry><box size="0.02 0.02 0.1"/></geometry></visual><collision><geometry><box size="0.02 0.02 0.1"/></geometry></collision></link>
<joint name="axis" type="revolute"><parent link="base"/><child link="tip"/><origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="2" velocity="1"/></joint>
</robot>'''


class RobotAuthoringTests(unittest.TestCase):
    def test_search_menagerie_thumbnail(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as folder:
            result = search('flexiv_rizon4', repo/'third_party/mujoco_menagerie', repo/'content/robots', folder)
            row = next(r for r in result['candidates'] if r['name'] == 'flexiv_rizon4')
            from PIL import Image
            image = np.asarray(Image.open(row['thumbnail']))
            self.assertEqual(image.shape, (384,384,3))
            self.assertGreater(image.std(), 1)
            stamp = Path(row['thumbnail']).stat().st_mtime_ns
            search('flexiv_rizon4', repo/'third_party/mujoco_menagerie', repo/'content/robots', folder)
            self.assertEqual(Path(row['thumbnail']).stat().st_mtime_ns, stamp)

    def test_import_two_links_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'input'; source.mkdir()
            (source/'tiny.urdf').write_text(URDF)
            result = import_urdf(source, root/'pack', name='tiny', source_url='https://example.org/tiny.urdf')
            prepared = RobotManager(root/'pack', root/'cache').prepare(result['manifest'])
            self.assertEqual(len(prepared.ir.bodies), 3)
            self.assertEqual(len(prepared.ir.actuators), 1)
            self.assertEqual(prepared.ir.bodies[2]['mass'], 1.123456789012345)
            self.assertEqual(prepared.ir.joints[0]['range'], [-1,1])

    def test_assemble_tcp(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'input'; source.mkdir()
            (source/'tiny.urdf').write_text(URDF)
            arm = import_urdf(source, root/'arm', name='arm')
            gripper = import_urdf(source, root/'gripper', name='gripper')
            cited = lambda value: {'value':value, 'source':'synthetic fixture: dimensions in this test'}
            spec = {k:cited(v) for k,v in {'flange':{'body':'tip'}, 'position':[0,0,0.1],
                    'quaternion':[0,0,1,0], 'tcp_body':'tip','tcp_position':[0.02,0,0.05]}.items()}
            mount = root/'mount.json'; mount.write_text(json.dumps(spec))
            result = assemble(arm['manifest'], gripper['manifest'], mount, root/'assembled', name='combined',
                              source_root=root, cache_root=root/'cache')
            prepared = RobotManager(root/'assembled', root/'cache').prepare(result['manifest'])
            model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(data.site('assembly_tcp').xpos, [-0.02,0.41,0.25], atol=1e-12)
            self.assertEqual(len(prepared.ir.semantics['channels']['gripper']['actuators']), 1)

    def test_anonymous_geom_override(self):
        from ars.world.robots.importers.mjcf import parse
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.xml'
            path.write_text('<mujoco><default><default class="collision"><geom friction=".5 .01 .001"/></default></default>'
                '<asset><material name="surface"/></asset><worldbody><body name="finger"><geom name="named" size=".1"/>'
                '<frame><geom class="collision" size=".02"/></frame><geom size=".03" material="surface"/></body></worldbody></mujoco>')
            original = path.read_bytes()
            plain = parse(path, {}, {})
            self.assertEqual([g['name'] for g in plain.geometries], ['named', '@geom:1', '@geom:2'])
            self.assertEqual(plain.geometries[2]['render_name'], 'ars_material_geom_2')
            patches = [dict(kind='geom', name='ars_geom_finger_1', field=field, value=value, reason='test contact')
                       for field,value in [('friction',[1.2,.02,.003]), ('condim',6)]]
            changed = parse(path, {}, {}, patches)
            self.assertEqual([g['name'] for g in changed.geometries], ['named', 'ars_geom_finger_1', '@geom:2'])
            self.assertEqual(changed.geometries[2], plain.geometries[2])
            self.assertEqual(changed.geometries[0], plain.geometries[0])
            model = mujoco.MjModel.from_xml_string(changed.native['xml'])
            self.assertEqual(changed.geometries[1]['condim'], 6)
            np.testing.assert_allclose(model.geom('ars_geom_finger_1').friction, [1.2,.02,.003])
            self.assertEqual(model.geom('ars_geom_finger_1').condim, 6)
            self.assertEqual(path.read_bytes(), original)

    def test_anonymous_equality_override(self):
        from ars.world.robots.importers.mjcf import parse
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.xml'
            path.write_text('<mujoco><worldbody><body name="a"><joint name="left" type="slide"/><geom size=".01"/></body>'
                '<body name="b"><joint name="right" type="slide"/><geom size=".01"/></body></worldbody>'
                '<equality><joint name="kept" joint1="left" joint2="right"/><joint joint1="right" joint2="left" polycoef="0 -1 0 0 0"/></equality></mujoco>')
            original = path.read_bytes()
            patches = [dict(kind='equality', name='ars_equality_1', field='solref', value=[.005, 1], reason='rigid linkage'),
                       dict(kind='equality', name='ars_equality_1', field='solimp', value=[.95, .99, .001, .5, 2], reason='rigid linkage')]
            model = mujoco.MjModel.from_xml_string(parse(path, {}, {}, patches).native['xml'])
            np.testing.assert_allclose(model.equality('ars_equality_1').solref, [.005, 1])
            np.testing.assert_allclose(model.equality('ars_equality_1').solimp, [.95, .99, .001, .5, 2])
            np.testing.assert_allclose(model.equality('kept').solref, mujoco.MjModel.from_xml_path(str(path)).eq_solref[0])
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, 'override object missing'):
                parse(path, {}, {}, [dict(kind='equality', name='ars_equality_2', field='solref', value=[.005, 1], reason='absent')])


    def test_body_pos_override(self):
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.manager import RobotManager
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.xml'
            path.write_text('<mujoco><worldbody><body name="base" pos="0 0 0.12">'
                            '<geom type="box" size=".05 .05 .05" mass="1"/></body></worldbody></mujoco>')
            patches = [dict(kind='body', name='base', field='pos', value=[0.0, 0.0, 0.0], reason='align base to z=0')]
            model = mujoco.MjModel.from_xml_string(parse(path, {}, {}, patches).native['xml'])
            np.testing.assert_allclose(model.body('base').pos, [0.0, 0.0, 0.0])
            repo = Path(__file__).resolve().parents[2]
            pack = repo/'content/robots/arms/ufactory-xarm7/manifest.json'
            source = repo/'third_party/mujoco_menagerie'
            if pack.is_file() and (source/'ufactory_xarm7/xarm7.xml').is_file():
                prepared = RobotManager(source, Path(folder)/'cache').prepare(pack)
                xm = mujoco.MjModel.from_xml_path(str(prepared.xml))
                np.testing.assert_allclose(xm.body('link_base').pos, [0.0, 0.0, 0.0])


if __name__ == '__main__': unittest.main()
