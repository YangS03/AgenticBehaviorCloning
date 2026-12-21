"""Asset library packs keep one copy of a texture shared by several materials (CPU only)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from ars.base.contracts.render.look import normalize_look

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/asset_library'))
import process
from dedup_pngs import check, migrate
from textures import dedup_pack_textures


def look(paths):
    return {'schema': 'scene-recon.look.v2', 'object': 'asset',
            'assign': [{'geoms': f'{name}_geom', 'material': name} for name in paths],
            'materials': {name: {'source': 'test', 'base_color': [1., 1., 1.], 'base_color_texture': {'path': path, 'projection': 'mesh', 'texcoord': 0}}
                          for name, path in paths.items()}}


class PackTextures(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_shared_oversized_file_is_shrunk_once(self):
        pack = self.tmp / 'pack'
        (pack / 'part0/textures').mkdir(parents=True)
        Image.fromarray(np.random.default_rng(0).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)).save(pack / 'part0/textures/A_base_color.png')
        calls, real = [], process.fit_pack_png
        fit = lambda path, role: calls.append(path) or real(path, role)
        with patch.object(process, 'fit_pack_png', fit):
            stats = process.fit_look_pngs(pack, look({'A': 'part0/textures/A_base_color.png', 'B': 'part0/textures/A_base_color.png'}))
        self.assertEqual(calls, [pack / 'part0/textures/A_base_color.png'])
        self.assertEqual(len(stats), 1)
        self.assertLessEqual((pack / 'part0/textures/A_base_color.png').stat().st_size, 2_000_000)

    def test_migration_keeps_one_copy_and_never_writes_the_source(self):
        src = self.tmp / 'record'
        textures, meshes = src / 'asset/part0/textures', src / 'asset/part0/meshes'
        textures.mkdir(parents=True)
        meshes.mkdir()
        for name, colour in (('A', (1, 2, 3)), ('B', (1, 2, 3)), ('C', (9, 9, 9))):
            Image.new('RGBA', (2, 2), colour + (255,)).save(textures / f'{name}_base_color.png')
            (meshes / f'part0_{name}.mtl').write_text(f'newmtl {name}\nKd 1 1 1\nmap_Kd ../textures/{name}_base_color.png\n')
        (src / 'evidence/look').mkdir(parents=True)
        (src / 'evidence/look/asset.json').write_text(json.dumps(look({k: f'asset/part0/textures/{k}_base_color.png' for k in 'ABC'})))
        before = {p: p.read_bytes() for p in src.rglob('*') if p.is_file()}
        stats = migrate(src, self.tmp / 'new')
        self.assertEqual({p: p.read_bytes() for p in src.rglob('*') if p.is_file()}, before)
        new = self.tmp / 'new'
        self.assertEqual(sorted(p.name for p in (new / 'asset/part0/textures').iterdir()), ['A_base_color.png', 'C_base_color.png'])
        self.assertEqual(json.loads((new / 'evidence/look/asset.json').read_text())['materials']['B']['base_color_texture']['path'],
                         'asset/part0/textures/A_base_color.png')
        self.assertIn('map_Kd ../textures/A_base_color.png', (new / 'asset/part0/meshes/part0_B.mtl').read_text())
        self.assertEqual((stats['dropped'], stats['look_slots'], stats['mtl_lines']), (1, 1, 1))
        self.assertEqual(check(new), [])
        # in place: the record ends up like the new tree, the replaced and dropped files move to the backup
        migrate(src, None, backup=self.tmp / 'backup')
        self.assertEqual({p.relative_to(src): p.read_bytes() for p in src.rglob('*') if p.is_file()},
                         {p.relative_to(new): p.read_bytes() for p in new.rglob('*') if p.is_file()})
        self.assertEqual(sorted(p.relative_to(self.tmp / 'backup').as_posix() for p in (self.tmp / 'backup').rglob('*') if p.is_file()),
                         ['asset/part0/meshes/part0_B.mtl', 'asset/part0/textures/B_base_color.png', 'evidence/look/asset.json'])


    def two_parts(self, root):
        """A 2-part pack as assemble() leaves it before sharing: the same image in each part's textures folder."""
        for part in ('part0', 'part1'):
            (root / f'asset/{part}/textures').mkdir(parents=True)
            (root / f'asset/{part}/meshes').mkdir(parents=True)
            Image.new('RGBA', (2, 2), (200, 100, 50, 255)).save(root / f'asset/{part}/textures/Wood_base_color.png')
            (root / f'asset/{part}/meshes/{part}_0_Wood.mtl').write_text('newmtl Wood\nKd 1 1 1\nmap_Kd ../textures/Wood_base_color.png\n')
            (root / f'asset/{part}/meshes/{part}_0_Wood.obj').write_text(
                f'mtllib {part}_0_Wood.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl Wood\nf 1/1 2/2 3/3\n')
        Image.new('RGB', (2, 2), (9, 9, 9)).save(root / 'asset/part1/textures/Wood_orm.png')  # one part only: stays
        return look({f'{part}_Wood': f'asset/{part}/textures/Wood_base_color.png' for part in ('part0', 'part1')})

    def assert_shared(self, root, raw):
        self.assertEqual(sorted(p.relative_to(root).as_posix() for p in root.rglob('*.png')),
                         ['asset/part1/textures/Wood_orm.png', 'asset/textures/Wood_base_color.png'])
        for part in ('part0', 'part1'):
            self.assertEqual(raw['materials'][f'{part}_Wood']['base_color_texture']['path'], 'asset/textures/Wood_base_color.png')
            self.assertIn('map_Kd ../../textures/Wood_base_color.png', (root / f'asset/{part}/meshes/{part}_0_Wood.mtl').read_text())
        normalize_look(raw, 'asset', scene_root=root)
        # the MTL readers resolve the shared file: ARS source materials (package = the pack), trimesh as Newton calls it
        from ars.base.contracts.render.source_material import _material_rows
        from newton._src.geometry.utils import _load_trimesh
        shared = str((root / 'asset/textures/Wood_base_color.png').resolve())
        for part in ('part0', 'part1'):
            obj = root / f'asset/{part}/meshes/{part}_0_Wood.obj'
            self.assertEqual(_material_rows(obj, (root / 'asset').resolve())['map_Kd'], shared)
            mesh = _load_trimesh(str(obj), force='mesh')
            self.assertEqual(np.asarray(mesh.visual.material.image.convert('RGBA'))[0, 0].tolist(), [200, 100, 50, 255])

    def test_assemble_shares_a_texture_between_parts(self):
        raw = self.two_parts(self.tmp)
        self.assert_shared(self.tmp, dedup_pack_textures(self.tmp / 'asset', raw))

    def test_migration_shares_a_texture_between_parts(self):
        src = self.tmp / 'record'
        (src / 'evidence/look').mkdir(parents=True)
        (src / 'evidence/look/asset.json').write_text(json.dumps(self.two_parts(src)))
        stats = migrate(src, self.tmp / 'new')
        new = self.tmp / 'new'
        self.assert_shared(new, json.loads((new / 'evidence/look/asset.json').read_text()))
        self.assertEqual((stats['dropped'], stats['shared'], stats['look_slots'], stats['mtl_lines']), (1, 1, 2, 2))
        self.assertEqual(check(new), [])
        migrate(src, None, backup=self.tmp / 'backup')
        self.assert_shared(src, json.loads((src / 'evidence/look/asset.json').read_text()))


if __name__ == '__main__':
    unittest.main()
