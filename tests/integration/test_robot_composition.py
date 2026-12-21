"""Composition trees: a rigid torso part carrying two arms with grippers, lowered to one pack and provisioned."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from ars.world.assets.sources import digest
from ars.base.contracts.robots.parts import assembly_id
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.robots.parts.checks import torque_checks
from ars.world.robots.parts.compose import compose_tree
from ars.world.robots.library.provision import resolve
from ars.world.robots.parts.provision import provision
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
TORSO_XML = '''<mujoco model="torso"><compiler angle="radian"/>
<worldbody><body name="frame"><geom name="post" type="box" size="0.04 0.04 0.4" pos="0 0 0.4" density="2700"/>
<geom name="bar" type="box" size="0.04 0.6 0.04" pos="0 0 0.84" density="2700"/>
<site name="shoulder_left" pos="0 0.5 0.88"/><site name="shoulder_right" pos="0 -0.5 0.88"/>
</body></worldbody><keyframe><key name="home"/></keyframe></mujoco>'''
STANDARD = 'ur:base-4xM8'


def torso_pack(folder):
    pack = Path(folder) / 'torso'
    (pack / 'torso').mkdir(parents=True)
    xml = pack / 'torso/model.xml'; xml.write_text(TORSO_XML)
    semantics = pack / 'semantics.json'; semantics.write_text(json.dumps({'home': 'home'}))
    (pack / 'provenance.json').write_text(json.dumps({'schema': 'ars.robot-provenance.v1', 'files': {'torso/model.xml': digest(xml)}}))
    (pack / 'manifest.json').write_text(json.dumps({'schema_version': 2, 'id': 'torso', 'source': 'local_robot', 'entry': 'torso/model.xml',
                                                   'semantics': 'semantics.json', 'semantics_sha256': digest(semantics), 'overrides': []}))
    cite = lambda v: {'value': v, 'source': 'synthetic torso frame in this test', 'level': 'designed'}
    (pack / 'part.json').write_text(json.dumps({
        'schema': 'ars.robot-part.v1', 'pack': str(pack), 'roles': ['torso_frame'],
        'ports': [{'id': side, 'direction': 'provides', 'kind': 'mech.shoulder_socket', 'standard': cite(STANDARD),
                   'frame': {'site': 'shoulder_' + side}, 'pin': {'angle_deg': cite(0)},
                   'load': {'payload_kg': cite(60.)}, 'provenance': {'source': 'synthetic', 'level': 'designed'}} for side in ('left', 'right')],
        'properties': {}, 'exposes': {'channels': [], 'tcp_frames': []}, 'tags': {'ars:vendor': 'test'}, 'labels': []}))
    return pack


def dual_arm_spec(torso):
    gripper = {'pack': 'content/robots/grippers/robotiq-2f85'}
    arm = {'pack': 'content/robots/arms/ur5e'}
    return {'schema': 'ars.robot-composition.v1', 'name': 'dual-ur5e-2f85', 'root': {'part': {'pack': str(torso)}, 'instance': 'torso'},
            'edges': [{'parent': 'torso', 'port': 'left', 'child': {'part': arm, 'instance': 'left'}, 'child_port': 'base'},
                      {'parent': 'torso', 'port': 'right', 'child': {'part': arm, 'instance': 'right'}, 'child_port': 'base',
                       'yaw_offset_deg': {'value': 180, 'source': 'mirrored shoulder in this test', 'level': 'designed'}},
                      {'parent': 'left', 'child': {'part': gripper, 'instance': 'left/gripper'}},
                      {'parent': 'right', 'child': {'part': gripper, 'instance': 'right/gripper'}}],
            'composer': 'ars-compose-tree-1'}


class CompositionTreeTests(unittest.TestCase):
    def test_ur5_export_preserves_cap_and_ring_colours(self):
        import shutil
        from collections import Counter
        from ars.base.contracts.render.scene import linear_color, srgb_to_linear
        from ars.world.render.ovrtx import looks
        from ars.world.render.registry import appearance
        from ars.world.render.scene import mesh_material, render_scene
        from ars.world.robots.parts import fixtures
        from ars.world.robots.parts.compose import assemble_parts

        arm = ROOT / 'content/robots/arms/ur5'
        gripper = ROOT / 'content/robots/grippers/robotiq-2f140'
        ready = ROOT / 'content/robots/assemblies/universal-robots-ur5-robotiq-2f85'
        colours = {'urblue': [.49, .678, .8], 'black': [.033] * 3}
        expected = {'urblue': 5, 'black': 5}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cache = folder / 'cache'
            args = dict(repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=cache)
            torso = torso_pack(folder)
            fixed = folder / 'fixed'
            shutil.copytree(arm, fixed)
            shutil.copytree(torso / 'torso', fixed / 'torso')
            attachment = dict(name='tool', site='attachment_site', pack=str(torso / 'manifest.json'),
                              pack_sha256=digest(torso / 'manifest.json'))
            spec = dict(schema='ars.robot-composition.v1', name='load_ur5', composer='ars-compose-tree-2',
                        root=dict(instance='arm', part=dict(pack=str(arm))),
                        edges=[dict(parent='arm', port='flange', child=dict(instance='grip', part=dict(pack=str(gripper))),
                                    child_port='mount')])
            tree = folder / 'tree'
            compose_tree(spec, tree, **args)
            port = folder / 'port'
            assemble_parts(arm, gripper, port, name='port', **args)
            lift = folder / 'lift'
            fixtures.design('lifting_column', dict(profile='HFS8-8080', height_m=.5, stroke_m=.3, rated_force_N=1500),
                            lift, name='lift')
            mounted = folder / 'mounted'
            compose_tree(dict(schema='ars.robot-composition.v1', name='mounted',
                              root=dict(instance='lift', part=dict(pack=str(lift))),
                              edges=[dict(parent='lift', port='top', child_port='base',
                                          child=dict(instance='arm', part=dict(pack=str(arm))))]), mounted, **args)
            for pack, attachments in ((arm, []), (fixed, [attachment]), (port, []), (tree, []), (mounted, []), (ready, [])):
                with self.subTest(pack=pack.name):
                    manifest = pack / 'manifest.json'
                    robot = dict(name='loader', pack=str(manifest), pack_sha256=digest(manifest),
                                 source_root=str(pack), attachments=attachments, position=[0, 0, 0])
                    scene = folder / 'scene.json'
                    scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[], robots=[robot])))
                    execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, warmup=False, cache=cache)
                    try:
                        description = render_scene(execution)
                        profile = appearance(execution)
                        seen = Counter()
                        for shape in description.visual_shapes():
                            geom = shape.label.rsplit('/', 1)[-1]
                            for name, rgb in colours.items():
                                if geom.endswith('_visual_0_' + name):
                                    mat = looks.effective(profile, shape.label, linear_color(shape),
                                                          mesh_material(description.meshes, shape))
                                    np.testing.assert_allclose(mat['base_color'], srgb_to_linear(rgb), atol=1e-6)
                                    seen[name] += 1
                        self.assertEqual(seen, expected)
                    finally:
                        execution.close()

    def test_torso_two_arms_two_grippers_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            spec = dual_arm_spec(torso_pack(folder))
            result = compose_tree(spec, folder / 'robot', repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=folder / 'cache')
            self.assertEqual(result['assembly_id'], assembly_id(spec))
            self.assertEqual([e['ports']['direct'] for e in result['edges']], [True, True, True, True])
            self.assertEqual([e['ports']['yaw_deg'] for e in result['edges']], [0., 180., 0., 0.])
            prepared = RobotManager(folder / 'robot', folder / 'cache').prepare(result['manifest'])
            semantics = prepared.ir.semantics
            self.assertEqual(set(semantics['channels']), {'left', 'right', 'left/gripper', 'right/gripper'})
            self.assertEqual(semantics['channels']['left']['actuators'][0], 'left__shoulder_pan')
            self.assertEqual(semantics['channels']['right/gripper']['actuators'], ['right__gripper__fingers_actuator'])
            self.assertEqual(set(semantics['tcp_frames']), {'left', 'right'})
            self.assertEqual(semantics['tcp_frames']['left']['gripper'], ['left__gripper__fingers_actuator'])
            self.assertEqual(semantics['tcp_frames']['right']['site'], 'right__gripper__assembly_tcp')
            self.assertNotIn('tcp', semantics)
            self.assertEqual(semantics['joint_groups']['right/gripper'][0], 'right__gripper__right_driver_joint')
            provenance = json.loads(Path(result['provenance']).read_text())
            self.assertEqual(provenance['assembly_id'], result['assembly_id']); self.assertEqual(len(provenance['edges']), 4)
            model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
            # Both arm bases sit on the shoulder sites; the right one is turned by the declared 180 degrees about +Z.
            from scipy.spatial.transform import Rotation
            for side in ('left', 'right'):
                np.testing.assert_allclose(data.body(f'{side}__base').xpos, data.site(f'shoulder_{side}').xpos, atol=1e-9)
            wxyz = lambda q: Rotation.from_quat([q[1], q[2], q[3], q[0]])
            relative = wxyz(data.body('left__base').xquat).inv() * wxyz(data.body('right__base').xquat)
            np.testing.assert_allclose(np.abs(relative.as_rotvec()), [0, 0, np.pi], atol=1e-9)
            scene = folder / 'scene.json'
            manifest = Path(result['manifest'])
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', bodies=[], ground_height=-10,
                robots=[dict(name='robot', pack=str(manifest), source_root=str(manifest.parent), position=[0, 0, 0])])))
            execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=folder / 'cache')
            self.addCleanup(execution.close)
            with execution.read_state() as state:
                before = state.body_q.numpy()[:, :3].copy()
            execution.step(100)
            self.assertIsNone(execution.fault)
            with execution.read_state() as state:
                after = state.body_q.numpy()[:, :3]
            self.assertTrue(np.all(np.isfinite(after)))
            # Two uncompensated P-servo arms sag a little at home; nothing flies apart.
            self.assertLess(float(np.linalg.norm(after - before, axis=1).max()), 0.05)

    def test_composition_index_row_provisions(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            library = folder / 'library'; library.mkdir()
            (library / 'dual.json').write_text(json.dumps(dual_arm_spec(torso_pack(folder))))
            row = dict(entry='dual-ur5e-2f85', names=['Dual UR5e'], composition='dual.json', end_effectors=['Robotiq 2F-85'])
            (library / 'README.md').write_text('```json robot-index\n' + json.dumps([row]) + '\n```', encoding='utf-8')
            self.assertEqual(resolve('Robots: Dual UR5e with Robotiq 2F-85', library)['entry'], row)
            run = folder / 'run'
            from ars.world.assets.sources import contained
            # provision reads the repo library; this test's index and spec live in a temp library.
            with patch('ars.world.robots.parts.provision.resolve', side_effect=lambda text, _: resolve(text, library)),                  patch('ars.world.robots.parts.provision.contained', side_effect=lambda root, rel: contained(library if rel == 'dual.json' else root, rel)):
                result = provision('Robots: 1 Dual UR5e with Robotiq 2F-85', ROOT, run)
            self.assertEqual(result['status'], 'resolved')
            robot = result['robots'][0]
            self.assertEqual({name: c['kind'] for name, c in robot['channels'].items()},
                             {'left': 'arm', 'right': 'arm', 'left/gripper': 'gripper', 'right/gripper': 'gripper'})
            self.assertEqual(set(robot['tcp_frames']), {'left', 'right'})
            self.assertNotIn('gripper', robot)  # no legacy single-arm shape for a bimanual composite
            self.assertTrue((run / 'robots/robot_1/manifest.json').exists())


def pair(root, port, child, child_port='mount'):
    return {'schema': 'ars.robot-composition.v1', 'name': 'pair', 'root': {'instance': 'root', 'part': {'pack': root}},
            'edges': [{'parent': 'root', 'port': port, 'child_port': child_port, 'child': {'instance': 'child', 'part': {'pack': child}}}]}


class SweepRegressionTests(unittest.TestCase):
    def compose(self, spec, folder):
        compose_tree(spec, folder / 'robot', repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie', cache_root=folder / 'cache')
        return folder / 'robot/manifest.json'

    def test_gravity_torque_rule(self):
        cases = {('content/robots/arms/kinova-gen3', 'content/robots/grippers/robotiq-2f85'): True,
                 ('content/robots/arms/franka-fr3', 'content/robots/grippers/robotiq-2f85'): True,
                 ('content/robots/arms/ur5e', 'content/robots/grippers/robotiq-2f85'): True,
                 ('content/robots/arms/ur5e', 'content/robots/hands/shadow-hand-e-right'): True,  # reviewed hand adapter
                 ('content/robots/arms/unitree-z1', 'content/robots/hands/shadow-hand-e-right'): False}  # 4 kg hand on a 2 kg arm
        for (arm, effector), holds in cases.items():
            with self.subTest(arm=arm, effector=effector), tempfile.TemporaryDirectory() as folder:
                rows = torque_checks(self.compose(pair(arm, 'flange', effector), Path(folder)))
                self.assertIn('kg at ', rows[0]['formula'])  # the object load reaches a TCP site
                self.assertEqual(all(r['passed'] is not False for r in rows), holds)

    def test_frame_only_ports_body_tcp_and_contact_free_faces_compose(self):
        for spec in (pair('content/robots/arms/elite-cs66', 'flange', 'content/robots/grippers/agilex-pika'),  # flange on frame-only tool0
                     pair('content/robots/arms/flexiv-rizon4', 'flange', 'content/robots/grippers/agilex-pika'),  # body TCP parent
                     pair('content/robots/mobile_bases/adept-pioneer-3dx', 'top_plate', 'content/robots/arms/agilex-nero', 'base')):  # plate 0.1 um off the face
            with self.subTest(spec['root']['part']['pack']), tempfile.TemporaryDirectory() as folder:
                self.assertTrue(self.compose(spec, Path(folder)).is_file())


    def test_fixture_composition_preserves_arm_materials_in_render_scene(self):
        from ars.base.contracts.render.appearance import effective_material
        from ars.base.contracts.render.scene import linear_color
        from ars.world.render.scene import mesh_material, render_scene
        from ars.world.robots.parts import fixtures
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            fixture = folder / 'torso'
            fixtures.design('torso_frame', {
                'profile': 'HFS8-8080', 'pillars': 1, 'height_m': 0.94, 'crossbar_m': 0.46,
                'shoulder_spacing_m': 0.32, 'shoulder_height_m': 0.94, 'footprint_m': 0.2,
                'plate_m': 0.014, 'forward_offset_m': 0.015, 'top_standard': '*',
            }, fixture, name='dual')
            # Also test a legacy fixture pack whose root <default> still carries a direct <geom rgba=...>
            # (proving compose_tree isolates parent defaults even for third-party/legacy root packs).
            legacy_fixture = folder / 'legacy_torso'
            import shutil, xml.etree.ElementTree as ET
            shutil.copytree(fixture, legacy_fixture)
            legacy_xml = legacy_fixture / 'dual/model.xml'
            lroot = ET.parse(legacy_xml).getroot()
            lroot.find('default').clear()
            ET.SubElement(lroot.find('default'), 'geom', group='2', contype='1', conaffinity='1', rgba='0.75 0.75 0.78 1')
            lroot.find('worldbody').find('body').attrib.pop('childclass', None)
            legacy_xml.write_text(ET.tostring(lroot, encoding='unicode'), encoding='utf-8')
            lprov = json.loads((legacy_fixture / 'provenance.json').read_text(encoding='utf-8'))
            lprov['files']['dual/model.xml'] = digest(legacy_xml)
            (legacy_fixture / 'provenance.json').write_text(json.dumps(lprov), encoding='utf-8')

            for label, root_pack in (('designed_fixture', fixture), ('legacy_root_default_fixture', legacy_fixture)):
                with self.subTest(case=label):
                    out = folder / f'robot_{label}'
                    spec = {
                        'schema': 'ars.robot-composition.v1', 'name': f'arx_{label}',
                        'root': {'part': {'pack': str(root_pack)}, 'instance': 'mast'},
                        'edges': [{'parent': 'mast', 'port': 'shoulder_left', 'child_port': 'base',
                                   'child': {'part': {'pack': 'content/robots/arms/arx-l5'}, 'instance': 'left'}}],
                    }
                    result = compose_tree(spec, out, repo=ROOT, source_root=ROOT / 'third_party/mujoco_menagerie',
                                          cache_root=folder / 'cache')
                    manifest = Path(result['manifest'])
                    scene = folder / f'scene_{label}.json'
                    scene.write_text(json.dumps(dict(
                        schema_version=1, solver='mujoco', bodies=[], ground_height=-10,
                        robots=[dict(name='bot', pack=str(manifest),
                                     source_root=str(manifest.parent), position=[0, 0, 0])],
                    )))
                    execution = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False,
                                              cache=folder / 'cache')
                    self.addCleanup(execution.close)
                    rs = render_scene(execution)
                    arm_shapes = [s for s in rs.shapes if s.visual and 'left__' in s.label]
                    self.assertGreaterEqual(len(arm_shapes), 10)
                    black_links = [s for s in arm_shapes if 'ars_material_geom_' in s.label]
                    self.assertEqual(len(black_links), 10)
                    for s in black_links:
                        em = effective_material(None, linear_color(s), mesh_material(rs.meshes, s))
                        np.testing.assert_allclose(s.color[:3], [0.1, 0.1, 0.1], atol=1e-3)
                        np.testing.assert_allclose(em['base_color'], [0.01002, 0.01002, 0.01002], atol=1e-3)
                    red_strips = [s for s in arm_shapes if 'ars_material_geom_' not in s.label]
                    self.assertEqual(len(red_strips), 2)
                    for s in red_strips:
                        np.testing.assert_allclose(s.color[:3], [1.0, 0.0, 0.0], atol=1e-3)


if __name__ == '__main__': unittest.main()
