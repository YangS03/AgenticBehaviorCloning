"""Build-mode asset contract (ars assets check) and pack wrapper (ars assets pack)."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from unittest.mock import patch

from ars.app.evaluation.assets import contract
from ars.world.assets.sources import digest
from ars.world.assets.build.pack import PackError, build, importer_available, scene_files

POT = {'kind': 'primitives', 'density': 800, 'geoms': [
    {'type': 'cylinder', 'size': [0.06, 0.005], 'pos': [0, 0, 0.005], 'rgba': [0.6, 0.3, 0.2, 1]},
    *({'type': 'box', 'size': [0.005, 0.03, 0.04], 'pos': [0.06 * c, 0.06 * s, 0.045], 'quat': q, 'rgba': [0.6, 0.3, 0.2, 1]}
      for c, s, q in ((1, 0, [0, 0, 0, 1]), (-1, 0, [0, 0, 0, 1]), (0, 1, [0, 0, 0.7071068, 0.7071068]), (0, -1, [0, 0, 0.7071068, 0.7071068])))]}
CUBE_OBJ = ''.join(f'v {x} {y} {z}\n' for x in (-.05, .05) for y in (-.05, .05) for z in (0, .1)) + \
    'f 1 3 4 2\nf 5 6 8 7\nf 1 2 6 5\nf 3 7 8 4\nf 1 5 7 3\nf 2 4 8 6\n'


def temp_dir():
    base = os.environ.get('ARS_TEST_TMP')
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='asset-contract-', dir=base))


def codes(report, kind='errors'):
    return {item['code'] for item in report[kind]}


class PackAndCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = temp_dir()

    def tearDown(self):
        contract.remove_tree(self.temp)

    def test_primitive_pot_is_a_complete_pack(self):
        out = self.temp / 'out'
        report = build(out, 'pot', POT)
        self.assertEqual(report['entry'], 'pot/pot.xml')
        manifest = json.loads((out / 'packs' / 'pot' / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual((manifest['id'], manifest['source'], manifest['entry']), ('pot', 'agent', 'pot/pot.xml'))
        side = json.loads((out / 'evidence' / 'pot.json').read_text(encoding='utf-8'))
        self.assertEqual(side['object'], 'pot')
        self.assertTrue(side['params'] and all(v['level'] == 'assumed' for v in side['params'].values()))
        self.assertIn('pot.pack-report.json', {p.name for p in out.iterdir()})
        self.assertNotIn('pot.pack-report.json', scene_files(report))
        result = contract.check(out, report['entry'], pack=report['pack'], load=False)
        self.assertTrue(result['ok'], result['errors'])
        self.assertEqual(result['stats']['collision_geoms'], 5)
        self.assertEqual(result['stats']['visual_geoms'], 0)
        self.assertAlmostEqual(result['stats']['bbox_m']['min'][2], 0, places=4)
        self.assertGreater(result['stats']['mass_kg'], 0)
        text = (out / 'pot' / 'pot.xml').read_text(encoding='utf-8')
        self.assertIn('<freejoint name="pot_free"', text)
        self.assertIn('quat="0.707107 0 0 0.707107"', text)  # xyzw in, MuJoCo wxyz out

    def test_check_loads_by_default(self):
        out = self.temp / 'out'
        report = build(out, 'pot', POT)
        with patch.object(contract, 'check_load') as load:
            self.assertTrue(contract.check(out, report['entry'], pack=report['pack'])['load'])
            contract.check(out, report['entry'], pack=report['pack'], load=False)
        self.assertEqual(load.call_count, 1)

    def test_handwritten_mjcf_keeps_blender_provenance(self):
        export = self.temp / 'agent' / 'export'
        export.mkdir(parents=True)
        (export / 'model.py').write_text('import bpy\n', encoding='utf-8')
        (export / 'asset.glb').write_bytes(b'glb')
        (export / 'blender.json').write_text(json.dumps(dict(sha256=digest(export / 'model.py'), blender_version='4.5.16',
                                                             glb_sha256=digest(export / 'asset.glb'))), encoding='utf-8')
        folder = self.temp / 'agent' / 'hinged'
        (folder / 'meshes').mkdir(parents=True)
        (folder / 'meshes' / 'cube.obj').write_text(CUBE_OBJ, encoding='utf-8')
        (folder / 'lid.xml').write_text('<mujoco model="lid"><compiler angle="radian" meshdir="meshes"/><asset>'
                                        '<mesh name="cube" file="cube.obj"/></asset><worldbody><body name="lid">'
                                        '<geom name="lid_g" type="mesh" mesh="cube" rgba="1 1 1 1"/></body></worldbody></mujoco>',
                                        encoding='utf-8')
        spec = {'kind': 'mjcf', 'dir': str(folder), 'entry': 'lid.xml'}
        warned = build(self.temp / 'bare', 'lid', spec)
        (warning,) = warned['warnings']
        self.assertEqual(warning['code'], 'PACK-01')
        self.assertIn('export next to it', warning['message'])
        self.assertNotIn('asset_source', json.loads((self.temp / 'bare/evidence/lid.json').read_text(encoding='utf-8')))
        report = build(self.temp / 'kept', 'lid', {**spec, 'blender': str(export)})
        self.assertNotIn('warnings', report)
        source = json.loads((self.temp / 'kept/evidence/lid.json').read_text(encoding='utf-8'))['asset_source']
        self.assertEqual(source, dict(script='evidence/blender/lid.py', sha256=digest(export / 'model.py'), blender_version='4.5.16'))
        self.assertIn(source['script'], scene_files(report))
        (export / 'model.py').write_text('changed\n', encoding='utf-8')
        with self.assertRaisesRegex(PackError, 'SHA256'):
            build(self.temp / 'stale', 'lid', {**spec, 'blender': str(export)})

    def test_spec_validation(self):
        for spec, text in (({'kind': 'cone'}, 'kind'), ({'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [1, 1]}]}, 'size'),
                           ({'kind': 'primitives', 'geoms': [{'type': 'box', 'size': [1, 1, 1]}] * 65}, 'geoms'),
                           ({'kind': 'primitives', 'geoms': [], 'colour': 1}, 'optional'),
                           ({'kind': 'mesh', 'dir': 'staged', 'mcts_nodes': 0}, 'mcts_nodes')):
            with self.subTest(spec=str(spec)[:40]), self.assertRaisesRegex(PackError, text):
                build(self.temp / 'x', 'pot', spec)
        with self.assertRaisesRegex(PackError, 'identifier'):
            build(self.temp / 'y', 'my-pot', POT)
        (self.temp / 'full').mkdir()
        (self.temp / 'full' / 'f').write_text('x', encoding='utf-8')
        with self.assertRaisesRegex(PackError, 'empty'):
            build(self.temp / 'full', 'pot', POT)

    def write_model(self, name, body, assets='', files=()):
        folder = self.temp / 'root' / name
        folder.mkdir(parents=True)
        for relative, text in files:
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / relative).write_text(text, encoding='utf-8')
        (folder / f'{name}.xml').write_text(f'<mujoco><compiler angle="radian"/><asset>{assets}</asset><worldbody>{body}</worldbody></mujoco>',
                                            encoding='utf-8')
        return self.temp / 'root', f'{name}/{name}.xml'

    def test_newton_visibility_rule(self):
        # Body b has a collider but no visual twin while body a has a visual-only geom: Newton would hide b's collider.
        root, entry = self.write_model('m', '<body name="a"><freejoint name="fa"/><geom name="av" type="box" size=".1 .1 .1" contype="0" '
                                             'conaffinity="0" density="0" rgba="1 0 0 1"/><geom name="ac" type="box" size=".1 .1 .1"/></body>'
                                             '<body name="b" pos="1 0 0"><freejoint name="fb"/><geom name="bc" type="box" size=".1 .1 .1"/></body>')
        result = contract.check(root, entry, load=False)
        self.assertIn('AC-06', codes(result))
        self.assertIn("['b']", next(e['message'] for e in result['errors'] if e['code'] == 'AC-06'))

    def test_paths_formats_names_and_limits(self):
        root, entry = self.write_model('m', '<body name="a"><geom name="g" type="mesh" mesh="x"/></body>',
                                       '<mesh name="x" file="../outside.obj"/>')
        self.assertIn('AC-02', codes(contract.check(root, entry, load=False)))
        shutil.rmtree(root)
        root, entry = self.write_model('m', '<body name="a"><geom name="g" type="mesh" mesh="x"/></body>',
                                       '<mesh name="x" file="x.ply"/>', [('x.ply', 'ply\n')])
        result = contract.check(root, entry, load=False)
        self.assertIn('AC-03', codes(result))
        self.assertIn('AC-01', codes(result))  # .ply is not an allowed file type either
        shutil.rmtree(root)
        geoms = ''.join(f'<geom name="g{k}" type="sphere" size=".01" pos="{k * .03} 0 0"/>' for k in range(65))
        root, entry = self.write_model('m', f'<body name="a"><freejoint name="f"/>{geoms}</body>')
        self.assertIn('AC-08', codes(contract.check(root, entry, load=False)))
        shutil.rmtree(root)
        root, entry = self.write_model('m', '<body name="a"><joint name="j" type="ball"/><geom name="g" type="sphere" size=".1"/>'
                                            '<geom type="sphere" size=".1"/></body>')
        self.assertTrue({'AC-04', 'AC-05'} <= codes(contract.check(root, entry, load=False)))

    def test_textured_obj_never_gets_rgba(self):
        root, entry = self.write_model('m', '<body name="a"><freejoint name="f"/><geom name="v" type="mesh" mesh="x" contype="0" conaffinity="0" '
                                            'density="0" rgba="1 1 1 1"/><geom name="c" type="box" size=".05 .05 .05"/></body>',
                                       '<mesh name="x" file="x.obj"/>',
                                       [('x.obj', 'mtllib x.mtl\n' + CUBE_OBJ), ('x.mtl', 'newmtl a\nKd 1 0 0\nmap_Kd t.png\n'), ('t.png', 'png')])
        self.assertIn('AC-07', codes(contract.check(root, entry, load=False)))

    def test_mesh_folder_gets_visual_twins_and_convex_colliders(self):
        staged = self.temp / 'staged'
        staged.mkdir()
        (staged / 'cube.obj').write_text('mtllib cube.mtl\n' + CUBE_OBJ, encoding='utf-8')
        (staged / 'cube.mtl').write_text('newmtl a\nKd 0.2 0.4 0.6\n', encoding='utf-8')
        out = self.temp / 'out'
        report = build(out, 'block', {'kind': 'mesh', 'dir': str(staged), 'collision': 'hull', 'density': 600})
        result = contract.check(out, report['entry'], pack=report['pack'], load=False)
        self.assertTrue(result['ok'], result['errors'])
        self.assertEqual((result['stats']['visual_geoms'], result['stats']['collision_geoms']), (1, 1))
        text = (out / 'block' / 'block.xml').read_text(encoding='utf-8')
        self.assertIn('contype="0" conaffinity="0" density="0" group="1"', text)
        self.assertNotIn('rgba', text)  # MTL Kd colours it
        self.assertIn('group="3" density="600"', text)
        self.assertAlmostEqual(result['stats']['mass_kg'], 600 * 0.001, places=4)
        self.assertTrue({'block/meshes/cube.obj', 'block/meshes/cube.mtl', 'block/meshes/block_col_0.obj'} <= set(report['files']))
        heavy = build(self.temp / 'heavy', 'block', {'kind': 'mesh', 'dir': str(staged), 'collision': 'hull', 'mass': 0.25})
        stats = contract.check(self.temp / 'heavy', heavy['entry'], pack=heavy['pack'], load=False)['stats']
        self.assertAlmostEqual(stats['mass_kg'], 0.25, places=4)
        with self.assertRaisesRegex(PackError, 'mass or density'):
            build(self.temp / 'both', 'block', {'kind': 'mesh', 'dir': str(staged), 'mass': 0.25, 'density': 600})

    def test_piece_budget_is_shared_by_parts(self):
        import trimesh
        from unittest.mock import patch
        from ars.world.assets.collision import convex
        from ars.world.assets.build.pack import COACD, WATERTIGHT, _collision

        def staged(count):
            parts = [trimesh.creation.box() for _ in range(count)]
            for index, part in enumerate(parts):
                part.apply_translation([index * 2, 0, 0])
            path = self.temp / f"parts{count}.obj"
            path.write_text(convex.obj_text(trimesh.util.concatenate(parts)), encoding="ascii")
            return path

        def fill(part, max_hulls, **_):  # a part that uses its whole budget
            return [(part, [part.convex_hull] * max_hulls, "coacd")]

        options = {key: value for key, value in COACD.items() if key != "max_pieces"}
        # Only the requested CoACD run: this test is about how its piece budget is split.
        with (patch.dict(os.environ, {"ARS_CACHE_ROOT": str(self.temp / "cache"), "ARS_ASSET_CACHE_ROOT": str(self.temp / "cache")}),
              patch("ars.world.assets.collision.fidelity.STRATEGIES", ("coacd",)),
              patch("ars.world.assets.collision.convex.decompose_parts", side_effect=fill) as decompose):
            pieces, info = _collision([staged(3)], 1, "coacd", dict(COACD, max_pieces=4), seed=7)
            self.assertEqual([call.kwargs for call in decompose.call_args_list],
                             [dict(options, seed=7, split=False, max_hulls=n, watertight=WATERTIGHT) for n in (2, 1, 1)])
            self.assertEqual((len(pieces), info["mode"], info["strategy"]), (4, "fitted", "coacd"))
            decompose.reset_mock()
            pieces, info = _collision([staged(5)], 1, "coacd", dict(COACD, max_pieces=4), seed=7)
        self.assertEqual(decompose.call_count, 1)
        self.assertEqual(len(decompose.call_args.args[0].vertices), 40)
        self.assertEqual((len(pieces), info["mode"], info["strategy"]), (4, "fitted", "coacd"))

    def test_second_pack_hits_collision_cache(self):
        import trimesh
        from unittest.mock import patch
        from ars.world.assets.collision import convex
        staged = self.temp / "staged"
        staged.mkdir()
        (staged / "cube.obj").write_text(convex.obj_text(trimesh.creation.box()), encoding="ascii")
        spec = {"kind": "mesh", "dir": str(staged)}
        # Only the CoACD run (a box would stop at its hull, before any decomposition).
        with (patch.dict(os.environ, {"ARS_CACHE_ROOT": str(self.temp / "cache"), "ARS_ASSET_CACHE_ROOT": str(self.temp / "cache")}),
              patch("ars.world.assets.collision.fidelity.STRATEGIES", ("coacd",)),
              patch("ars.world.assets.collision.convex.decompose_parts", wraps=convex.decompose_parts) as decompose):
            first = build(self.temp / "first", "block", spec)
            calls = decompose.call_count
            second = build(self.temp / "second", "block", {**spec, "density": 800})
            self.assertEqual(decompose.call_count, calls)
            third = build(self.temp / "third", "block", {**spec, "mcts_iterations": 61})
        self.assertGreater(calls, 0)
        self.assertGreater(decompose.call_count, calls)
        self.assertEqual([r["collision"]["cache_hit"] for r in (first, second, third)], [False, True, False])
        for relative in first["files"]:
            if "_col_" in relative:
                self.assertEqual((self.temp / "first" / relative).read_bytes(), (self.temp / "second" / relative).read_bytes())

    def test_mesh_folder_refuses_escaping_references(self):
        staged = self.temp / 'staged'
        staged.mkdir()
        (staged / 'cube.obj').write_text('mtllib ../evil.mtl\n' + CUBE_OBJ, encoding='utf-8')
        with self.assertRaisesRegex(PackError, 'leaves'):
            build(self.temp / 'out', 'block', {'kind': 'mesh', 'dir': str(staged), 'collision': 'hull'})

    def test_load_check_runs_ars_prepare_and_newton_import(self):
        out = self.temp / 'out'
        report = build(out, 'pot', POT)
        result = contract.check(out, report['entry'], pack=report['pack'], load=True)
        self.assertTrue(result['ok'], result['errors'])
        self.assertTrue(result['load'])

    @unittest.skipUnless(importer_available(), 'ars.world.assets.build.gltf_import is not in this checkout')
    def test_import_kind_appends_colliders_and_freejoint(self):
        staged = self.temp / 'staged.obj'
        staged.write_text(CUBE_OBJ, encoding='utf-8')
        out = self.temp / 'out'
        report = build(out, 'block', {'kind': 'import', 'file': str(staged), 'collision': 'hull'})
        result = contract.check(out, report['entry'], pack=report['pack'], load=False)
        self.assertTrue(result['ok'], result['errors'])
        self.assertIn('evidence/look/block.json', report['files'])
        self.assertIn('block_free', (out / 'block' / 'block.xml').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
