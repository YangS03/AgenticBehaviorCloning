"""Robot packs with a `look` (hand.json or provenance.json, see tools/robots/pack_look.py) show their vendor appearance:
the committed model is exactly what the look makes of it, composed library entries carry their parts' looks, and a
hand.json look leaves no shown mesh geom with a debug rgba."""
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
SHOWN_GROUPS = ('0', '1', '2')  # MuJoCo's default viewer groups (world.physics.core.render_export.SHOWN_GEOM_GROUPS)


def local_packs():
    for base in ('content/robots',):
        for manifest in sorted((REPO / base).rglob('manifest.json')):
            if json.loads(manifest.read_text(encoding='utf-8'))['source'] == 'local_robot':
                yield manifest.parent


def shown_mesh_geoms(root):
    """Mesh geoms MuJoCo shows, with their class defaults resolved for group and material."""
    classes = {}
    def walk(node, inherited):
        for child in node.findall('default'):
            geom = child.find('geom')
            values = {**inherited, **(geom.attrib if geom is not None else {})}
            classes[child.get('class', 'main')] = values
            walk(child, values)
    for default in root.findall('default'):
        walk(default, {})
    def visit(body, childclass):
        childclass = body.get('childclass', childclass)
        for geom in body.findall('geom'):
            values = {**classes.get(geom.get('class', childclass), {}), **geom.attrib}
            if values.get('type') == 'mesh' and values.get('group', '0') in SHOWN_GROUPS:
                yield values
        for child in body.findall('body'):
            yield from visit(child, childclass)
    yield from visit(root.find('worldbody'), 'main')


class RobotPackLookTest(unittest.TestCase):
    def test_restyled_packs(self):
        sys.path.insert(0, str(REPO / 'tools/robots'))
        import pack_look
        restyled = {}
        for pack in local_packs():
            looks = pack_look.looks_of(pack)
            if not looks:
                continue
            restyled[pack.name] = looks
            with self.subTest(pack=pack.name):
                path, text, out = pack_look.restyled(pack)
                self.assertEqual(out, text, 'run tools/robots/pack_look.py on this pack')
                root = ET.fromstring(text)
                materials = {m.get('name'): m for m in root.find('asset').findall('material')}
                for look, prefix, _ in looks:
                    self.assertTrue(look['source'])
                    for material, row in look['materials'].items():
                        node = materials[prefix + material]
                        self.assertEqual([float(v) for v in node.get('rgba').split()], row['rgba'])
                        self.assertEqual(float(node.get('roughness')), row['roughness'])
                        self.assertEqual(float(node.get('metallic')), row['metallic'])
                        self.assertIn(prefix + material, {g.get('material') for g in root.iter('geom')}, 'unused')
                if (pack / 'hand.json').exists() and pack_look.read_look(pack) is not None:
                    for geom in shown_mesh_geoms(root):
                        self.assertIn(geom.get('material'), looks[0][0]['materials'], geom['mesh'])
                        self.assertNotIn('rgba', geom, geom['mesh'])
        self.assertGreaterEqual(set(restyled), {
            'wuji-hand-left', 'sharpa-wave-left', 'tetheria-aero-hand-open-right', 'dobot-cr5a', 'ur5', 'dh-ag95',
            'dobot-cr5a-dh-ag95', 'universal-robots-ur10e-robotiq-2f140'})


# Upstream MuJoCo Menagerie packs whose authored MJCF ships bare STLs with no materials or rgba.
UNCOLOURED_MENAGERIE_PACKS = frozenset({'unitree-z1', 'unitree-z1-gripper'})


def _resolved_visible_looks(xml_path):
    """Resolve every visible geom's effective MJCF RGBA and texture flag from XML defaults (no mesh loading)."""
    from ars.base.contracts.render.mjcf_texture import DEFAULT_RGBA, rgba as mjcf_rgba
    root = ET.parse(xml_path).getroot()
    classes = {}
    def walk_default(node, inherited):
        geom = node.find('geom')
        values = {**inherited, **(geom.attrib if geom is not None else {})}
        classes[node.get('class', 'main')] = values
        for child in node.findall('default'):
            walk_default(child, values)
    top_default = root.find('default')
    if top_default is not None:
        walk_default(top_default, {})
    materials = {}
    asset = root.find('asset')
    if asset is not None:
        for mat in asset.findall('material'):
            name = mat.get('name')
            if name:
                rgba = [float(x) for x in mat.get('rgba', '1 1 1 1').split()]
                materials[name] = (rgba, bool(mat.get('texture')))
    meshes_with_mtl = set()
    if asset is not None:
        compiler = root.find('compiler')
        meshdir = compiler.get('meshdir', '') if compiler is not None else ''
        for mesh in asset.findall('mesh'):
            mfile = mesh.get('file')
            if mfile and mfile.lower().endswith('.obj'):
                obj = xml_path.parent / meshdir / mfile
                if obj.is_file():
                    head = obj.read_bytes()[:4096]
                    if b'mtllib ' in head:
                        meshes_with_mtl.add(mesh.get('name') or Path(mfile).stem)
    shown = []
    def visit(body, childclass):
        childclass = body.get('childclass', childclass)
        for geom in body.findall('geom'):
            vals = {**classes.get(geom.get('class', childclass), {}), **geom.attrib}
            if vals.get('group', '0') not in SHOWN_GROUPS:
                continue
            grgba = [float(x) for x in vals.get('rgba', '0.5 0.5 0.5 1').split()]
            if grgba[3] <= 0:
                continue
            mat_name = vals.get('material')
            if mat_name and mat_name in materials:
                mrgba, has_tex = materials[mat_name]
                eff = tuple(round(float(c), 4) for c in mjcf_rgba(grgba, mrgba))
            else:
                eff = tuple(round(float(c), 4) for c in grgba)
                has_tex = False
            has_mtl = vals.get('mesh') in meshes_with_mtl
            shown.append((eff, has_tex or has_mtl))
        for child in body.findall('body'):
            visit(child, childclass)
        for frame in body.findall('frame'):
            visit(frame, childclass)
    world = root.find('worldbody')
    if world is not None:
        visit(world, 'main')
    return shown


class CompositionLooksTest(unittest.TestCase):
    def test_world_frame_childclass_preserves_contact_defaults(self):
        import mujoco
        import numpy as np
        from ars.world.robots.composition import isolate_default

        xml = """<mujoco><default>
          <geom friction="2 .1 .02" margin=".01" contype="2"/>
          <default class="rubber"><geom friction="4 .2 .03" margin=".04" contype="4"/></default>
        </default><worldbody>
          <frame childclass="rubber"><frame><body><geom name="pad" size=".1"/>
            <body childclass="main"><geom name="foot" size=".1"/></body>
            <geom name="explicit" class="main" size=".1"/>
          </body></frame></frame>
          <replicate count="2" childclass="rubber"><geom name="copy" size=".1"/></replicate>
          <frame><geom name="root" size=".1"/></frame>
        </worldbody></mujoco>"""
        before = mujoco.MjModel.from_xml_string(xml)
        root = ET.fromstring(xml)
        isolate_default(root)
        after = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        np.testing.assert_array_equal(after.geom('pad').friction, [4, .2, .03])
        for field in ('geom_friction', 'geom_margin', 'geom_contype', 'geom_solref', 'geom_solimp'):
            np.testing.assert_array_equal(getattr(after, field), getattr(before, field), err_msg=field)

    def test_catalog_packs_carry_non_default_looks(self):
        from ars.base.contracts.render.mjcf_texture import DEFAULT_RGBA
        menagerie = REPO / 'third_party/mujoco_menagerie'
        default = tuple(round(float(c), 4) for c in DEFAULT_RGBA)
        checked = 0
        for base in ('content/robots',):
            for manifest in sorted((REPO / base).rglob('manifest.json')):
                pack = manifest.parent.name
                if pack in UNCOLOURED_MENAGERIE_PACKS:
                    continue
                data = json.loads(manifest.read_text(encoding='utf-8'))
                source, entry = data['source'], data['entry']
                if source == 'mujoco_menagerie':
                    xml = menagerie / entry
                    if not xml.is_file():
                        continue
                elif source == 'local_robot':
                    xml = manifest.parent / entry
                else:
                    continue
                if not xml.is_file():
                    continue
                # Skip wrapper XMLs that only <include> another file without direct worldbody geoms.
                root = ET.parse(xml).getroot()
                if root.findall('.//include') and not root.findall('.//geom'):
                    continue
                checked += 1
                with self.subTest(pack=f'{base}/{pack}'):
                    shown = _resolved_visible_looks(xml)
                    self.assertTrue(shown, 'pack has no visible geoms')
                    self.assertFalse(
                        all(c == default and not has_tex for c, has_tex in shown),
                        f'{base}/{pack}: all {len(shown)} visible geoms collapse to single default material {default}',
                    )
        self.assertGreater(checked, 100)

    def test_isolate_default_and_fixed_composition_preserve_child_materials(self):
        import tempfile
        import mujoco
        import numpy as np
        from ars.world.assets.sources import digest
        from ars.world.robots.composition import check_composed_looks, compose, isolate_default
        from ars.world.robots.manager import RobotManager

        def make_pack(folder, name, xml_text):
            model_dir = folder / name
            model_dir.mkdir(parents=True, exist_ok=True)
            xml_file = model_dir / 'model.xml'
            xml_file.write_text(xml_text, encoding='utf-8')
            (folder / 'provenance.json').write_text(json.dumps({'schema': 'ars.robot-provenance.v1', 'files': {f'{name}/model.xml': digest(xml_file)}}), encoding='utf-8')
            sem = folder / 'semantics.json'
            sem.write_text(json.dumps({'home': 'home'}), encoding='utf-8')
            mf = folder / 'manifest.json'
            mf.write_text(json.dumps({
                'schema_version': 2, 'id': name, 'source': 'local_robot', 'entry': f'{name}/model.xml',
                'semantics': 'semantics.json', 'semantics_sha256': digest(sem), 'overrides': [],
            }), encoding='utf-8')
            return mf

        parent_xml = """<mujoco model="parent">
          <default>
            <geom group="2" rgba="0.75 0.75 0.78 1"/>
          </default>
          <worldbody>
            <body name="base">
              <geom name="stand" type="box" size="0.1 0.1 0.1"/>
              <site name="mount" pos="0 0 0.1"/>
            </body>
          </worldbody>
          <keyframe><key name="home" qpos=""/></keyframe>
        </mujoco>"""
        invisible_parent_xml = parent_xml.replace('rgba="0.75 0.75 0.78 1"', 'rgba="0.5 0.6 0.7 0.0"')
        child_xml = """<mujoco model="child">
          <default>
            <default class="visual"><geom group="2" contype="0" conaffinity="0"/></default>
          </default>
          <asset>
            <material name="black_mat" rgba="0.1 0.1 0.1 1"/>
          </asset>
          <worldbody>
            <body name="link0">
              <geom name="body_vis" type="box" size="0.05 0.05 0.05" material="black_mat" class="visual"/>
              <geom name="stripe" type="box" size="0.02 0.01 0.01" rgba="1 0 0 1" class="visual"/>
            </body>
          </worldbody>
          <keyframe><key name="home" qpos=""/></keyframe>
        </mujoco>"""

        parsed = ET.fromstring(parent_xml)
        scope = isolate_default(parsed)
        self.assertIsNotNone(scope)
        self.assertEqual([c.tag for c in parsed.find('default')], ['default'])

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'compose_cache').mkdir()
            child_mf = make_pack(tmp / 'child', 'child', child_xml)
            child_prep = RobotManager(tmp / 'child', tmp / 'cache').prepare(child_mf)
            for tag, pxml, expected_parent in (
                ('grey_root', parent_xml, [0.75, 0.75, 0.78, 1.0]),
                ('invisible_root', invisible_parent_xml, [0.5, 0.6, 0.7, 0.0]),
            ):
                with self.subTest(case=tag):
                    parent_mf = make_pack(tmp / tag, tag, pxml)
                    parent_prep = RobotManager(tmp / tag, tmp / 'cache').prepare(parent_mf)
                    merged = compose(tmp / 'compose_cache', parent_prep, child_prep, site='mount', name='arm')
                    model = mujoco.MjModel.from_xml_path(str(merged.xml))
                    check_composed_looks(parent_prep.ir, child_prep.ir, model, prefix='arm__')
                    stand_id = model.geom('stand').id
                    vis_id = model.geom('arm__body_vis').id
                    stripe_id = model.geom('arm__stripe').id
                    np.testing.assert_allclose(model.geom_rgba[stand_id], expected_parent, atol=1e-5)
                    np.testing.assert_allclose(model.geom_rgba[vis_id], [0.5, 0.5, 0.5, 1.0], atol=1e-5)
                    np.testing.assert_allclose(model.mat_rgba[model.geom_matid[vis_id]], [0.1, 0.1, 0.1, 1.0], atol=1e-5)
                    np.testing.assert_allclose(model.geom_rgba[stripe_id], [1.0, 0.0, 0.0, 1.0], atol=1e-5)
                    bad = mujoco.MjModel.from_xml_path(str(merged.xml))
                    bad.geom_rgba[vis_id] = [0.75, 0.75, 0.78, 1.0]
                    with self.assertRaisesRegex(ValueError, 'composition altered geom look'):
                        check_composed_looks(parent_prep.ir, child_prep.ir, bad, prefix='arm__')


if __name__ == '__main__':
    unittest.main()
