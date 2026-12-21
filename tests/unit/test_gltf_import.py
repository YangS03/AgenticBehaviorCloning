"""ars.world.assets.build.gltf_import on synthetic glTF/GLB and trimesh-readable meshes (CPU only)."""
import contextlib
import importlib.util
import io
import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ars.world.assets.build.gltf_import import AssetImportError, import_asset, main
from ars.base.contracts.render.look import appearance_rules, normalize_look

# A unit quad in the glTF XY plane (+Z normal) plus one vertex above it: 4 vertices, 2 triangles.
QUAD_POSITIONS = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]
QUAD_UVS = [(0., 1.), (1., 1.), (1., 0.), (0., 0.)]  # glTF v points down
QUAD_INDICES = [0, 1, 2, 0, 2, 3]


def png(color, size=(4, 4), mode='RGB'):
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format='PNG')
    return out.getvalue()


class Gltf:
    """Minimal GLB writer: buffers, accessors, materials, nodes."""

    def __init__(self):
        self.doc = {'asset': {'version': '2.0'}, 'scenes': [{'nodes': []}], 'scene': 0, 'nodes': [], 'meshes': [],
                    'accessors': [], 'bufferViews': [], 'buffers': [{'byteLength': 0}]}
        self.bin = bytearray()

    def _view(self, data):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': len(data)})
        self.bin += data
        return len(self.doc['bufferViews']) - 1

    def accessor(self, values, kind, component=5126):
        fmt = {5126: 'f', 5125: 'I', 5123: 'H'}[component]
        flat = [v for row in values for v in (row if isinstance(row, (list, tuple)) else (row,))]
        spec = {'bufferView': self._view(struct.pack(f'<{len(flat)}{fmt}', *flat)), 'componentType': component,
                'count': len(values), 'type': kind}
        if kind == 'VEC3' and component == 5126:
            spec['min'] = [min(r[i] for r in values) for i in range(3)]
            spec['max'] = [max(r[i] for r in values) for i in range(3)]
        self.doc['accessors'].append(spec)
        return len(self.doc['accessors']) - 1

    def image(self, data):
        self.doc.setdefault('images', []).append({'bufferView': self._view(data), 'mimeType': 'image/png'})
        self.doc.setdefault('textures', []).append({'source': len(self.doc['images']) - 1})
        return len(self.doc['textures']) - 1

    def material(self, **spec):
        self.doc.setdefault('materials', []).append(spec)
        return len(self.doc['materials']) - 1

    def mesh(self, material=None, positions=QUAD_POSITIONS, uvs=QUAD_UVS, indices=QUAD_INDICES, normals=True):
        attrs = {'POSITION': self.accessor(positions, 'VEC3')}
        if normals:
            attrs['NORMAL'] = self.accessor([(0., 0., 1.)] * len(positions), 'VEC3')
        if uvs is not None:
            attrs['TEXCOORD_0'] = self.accessor(uvs, 'VEC2')
        prim = {'attributes': attrs, 'indices': self.accessor(indices, 'SCALAR', 5125)}
        if material is not None:
            prim['material'] = material
        self.doc['meshes'].append({'primitives': [prim]})
        return len(self.doc['meshes']) - 1

    def node(self, root=True, **spec):
        self.doc['nodes'].append(spec)
        index = len(self.doc['nodes']) - 1
        if root:
            self.doc['scenes'][0]['nodes'].append(index)
        return index

    def write(self, path):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.doc['buffers'][0]['byteLength'] = len(self.bin)
        text = json.dumps(self.doc).encode()
        text += b' ' * (-len(text) % 4)
        body = struct.pack('<II', len(text), 0x4E4F534A) + text + struct.pack('<II', len(self.bin), 0x004E4942) + bytes(self.bin)
        Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body)
        return Path(path)


def opened(path):
    with Image.open(path) as image:
        image.load()
        return image.copy()


def read_obj(path):
    v, vt, f = [], [], []
    for line in Path(path).read_text(encoding='ascii').splitlines():
        head, *rest = line.split()
        if head == 'v':
            v.append([float(x) for x in rest])
        elif head == 'vt':
            vt.append([float(x) for x in rest])
        elif head == 'f':
            f.append([int(x.split('/')[0]) - 1 for x in rest])
    return np.array(v), np.array(vt), np.array(f)


class Import(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_import(self, gltf, name='thing', **options):
        src = gltf.write(self.tmp / f'{name}.glb') if isinstance(gltf, Gltf) else gltf
        out = self.tmp / f'out_{name}'
        report = import_asset(src, out, name=name, **options)
        look = json.loads((out / 'evidence/look' / f'{name}.json').read_text(encoding='ascii'))
        return out, report, look

    def test_factor_only_metal(self):
        g = Gltf()
        g.node(mesh=g.mesh(g.material(name='Steel', pbrMetallicRoughness={'baseColorFactor': [.6, .6, .62, 1], 'metallicFactor': 1,
                                                                           'roughnessFactor': .25}), uvs=None))
        out, report, look = self.run_import(g)
        steel = look['materials']['Steel']
        self.assertEqual({k: steel[k] for k in ('base_color', 'metallic', 'roughness', 'alpha', 'alpha_mode', 'double_sided')},
                         {'base_color': [.6, .6, .62], 'metallic': 1., 'roughness': .25, 'alpha': 1., 'alpha_mode': 'opaque',
                          'double_sided': False})
        self.assertEqual(steel['source'], "glTF material 0 'Steel'")
        self.assertEqual(look['assign'], [{'geoms': 'thing_0_Steel', 'material': 'Steel'}])
        mjcf = (out / 'thing/thing.xml').read_text(encoding='ascii')
        self.assertNotIn('rgba', mjcf)
        self.assertNotIn('joint', mjcf)
        self.assertIn('<geom name="thing_0_Steel" type="mesh" mesh="thing_0_Steel" contype="0" conaffinity="0" density="0" group="1"/>', mjcf)
        mtl = (out / 'thing/meshes/thing_0_Steel.mtl').read_text(encoding='ascii')
        self.assertIn('Kd 0.600000 0.600000 0.620000', mtl)
        self.assertNotIn('map_Kd', mtl)
        self.assertNotIn('Ns', mtl)
        v, vt, f = read_obj(out / 'thing/meshes/thing_0_Steel.obj')
        self.assertEqual((len(v), len(vt), len(f)), (4, 0, 2))
        # glTF +Y up becomes +Z up: (0, 1, 0) -> (0, 0, 1)
        np.testing.assert_allclose(v[3], [0., 0., 1.], atol=1e-6)
        self.assertEqual(report['counts'], {'nodes': 1, 'primitives': 1, 'materials': 1, 'triangles': 2, 'vertices': 4})
        self.assertEqual(report['bbox_m'], {'min': [0., 0., 0.], 'max': [1., 0., 1.]})
        self.assertEqual(report['warnings'], [])

    def test_textures_orm_normal_emission(self):
        g = Gltf()
        base = g.image(png((255, 128, 0)))
        orm = g.image(png((40, 100, 200)))
        normal = g.image(png((128, 128, 255)))
        emissive = g.image(png((255, 255, 255)))
        mat = g.material(name='Painted', pbrMetallicRoughness={'baseColorTexture': {'index': base}, 'metallicRoughnessTexture': {'index': orm},
                                                               'baseColorFactor': [1, 1, 1, 1], 'roughnessFactor': .5},
                         normalTexture={'index': normal, 'scale': .8}, emissiveTexture={'index': emissive}, emissiveFactor=[1, .5, .25],
                         extensions={'KHR_materials_emissive_strength': {'emissiveStrength': 3.}})
        g.node(mesh=g.mesh(mat))
        out, report, look = self.run_import(g)
        m = look['materials']['Painted']
        for slot, file in (('base_color_texture', 'base_color'), ('orm_texture', 'orm'), ('normal_texture', 'normal'),
                           ('emission_texture', 'emission')):
            self.assertEqual(m[slot], {'path': f'thing/textures/Painted_{file}.png', 'projection': 'mesh', 'texcoord': 0})
        self.assertNotIn('occlusion_texture', m)
        self.assertEqual((m['normal_scale'], m['emission_color'], m['emission_strength'], m['metallic'], m['roughness']),
                         (.8, [1., .5, .25], 3., 1., .5))
        # ORM without an occlusion texture: R (unspecified in glTF) is written as AO = 1, G/B kept
        self.assertEqual(opened(out / 'thing/textures/Painted_orm.png').getpixel((0, 0)), (255, 100, 200))
        self.assertEqual(report['materials'][0]['textures']['orm_texture']['packing'], 'R=1 (no AO), G roughness, B metal')
        self.assertEqual(report['materials'][0]['textures']['orm_texture']['colour_space'], 'linear')
        self.assertEqual(report['materials'][0]['textures']['base_color_texture']['colour_space'], 'srgb')
        # Kd is the factor times the mean linear texture colour (display colour without the texture)
        mtl = (out / 'thing/meshes/thing_0_Painted.mtl').read_text(encoding='ascii').splitlines()
        kd = [float(x) for x in mtl[2].split()[1:]]
        np.testing.assert_allclose(kd, [1., ((128 / 255 + .055) / 1.055) ** 2.4, 0.], atol=1e-6)
        self.assertEqual(mtl[3], 'map_Kd ../textures/Painted_base_color.png')
        self.assertTrue(any('emissive materials keep glTF/Blender strength semantics' in w for w in report['warnings']))
        # glTF v (down) becomes OBJ v (up)
        _, vt, _ = read_obj(out / 'thing/meshes/thing_0_Painted.obj')
        np.testing.assert_allclose(vt, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)], atol=1e-6)
        normalize_look(look, 'thing', scene_root=out)

    def test_occlusion_packed_or_separate(self):
        g = Gltf()
        shared, occ = g.image(png((40, 100, 200))), g.image(png((90, 90, 90)))
        a = g.material(name='Packed', pbrMetallicRoughness={'metallicRoughnessTexture': {'index': shared}},
                       occlusionTexture={'index': shared, 'strength': .7})
        b = g.material(name='Split', pbrMetallicRoughness={'metallicRoughnessTexture': {'index': shared}},
                       occlusionTexture={'index': occ})
        g.node(mesh=g.mesh(a))
        g.node(mesh=g.mesh(b), translation=[2, 0, 0])
        out, report, look = self.run_import(g)
        packed, split = look['materials']['Packed'], look['materials']['Split']
        self.assertNotIn('occlusion_texture', packed)
        self.assertEqual(packed['occlusion_strength'], .7)
        self.assertEqual(opened(out / 'thing/textures/Packed_orm.png').getpixel((0, 0)), (40, 100, 200))
        self.assertEqual(split['occlusion_texture']['path'], 'thing/textures/Split_occlusion.png')
        self.assertEqual(opened(out / 'thing/textures/Split_orm.png').getpixel((0, 0)), (255, 100, 200))

    def test_same_material_names_are_deduplicated(self):
        g = Gltf()
        red = g.material(name='Material', pbrMetallicRoughness={'baseColorFactor': [1, 0, 0, 1]})
        blue = g.material(name='material', pbrMetallicRoughness={'baseColorFactor': [0, 0, 1, 1]})
        g.node(mesh=g.mesh(red, uvs=None))
        g.node(mesh=g.mesh(blue, uvs=None), translation=[2, 0, 0])
        g.node(mesh=g.mesh(None, uvs=None), translation=[4, 0, 0])
        out, report, look = self.run_import(g)
        self.assertEqual(list(look['materials']), ['Material', 'material_2', 'default'])
        self.assertEqual(look['materials']['material_2']['base_color'], [0., 0., 1.])
        self.assertEqual(look['materials']['default']['base_color'], [1., 1., 1.])  # the glTF default material
        self.assertEqual([a['geoms'] for a in look['assign']], ['thing_0_Material', 'thing_1_material_2', 'thing_2_default'])
        self.assertEqual(sorted(p.name for p in (out / 'thing/meshes').iterdir()),
                         sorted(f'{g}.{s}' for g in ('thing_0_Material', 'thing_1_material_2', 'thing_2_default') for s in ('obj', 'mtl')))

    def test_shared_image_is_written_once_per_form(self):
        g = Gltf()
        tex = g.image(png((200, 100, 50)))
        for name, spec in (('A', {'baseColorTexture': {'index': tex}}), ('B', {'baseColorTexture': {'index': tex}}),
                           ('C', {'metallicRoughnessTexture': {'index': tex}})):
            g.node(mesh=g.mesh(g.material(name=name, pbrMetallicRoughness=spec)))
        out, _, look = self.run_import(g)
        self.assertEqual(sorted(p.name for p in (out / 'thing/textures').iterdir()), ['A_base_color.png', 'C_orm.png'])
        for name in ('A', 'B'):
            self.assertEqual(look['materials'][name]['base_color_texture']['path'], 'thing/textures/A_base_color.png')
            mtl = (out / f'thing/meshes/thing_{"AB".index(name)}_{name}.mtl').read_text(encoding='ascii').splitlines()
            self.assertEqual(mtl[3], 'map_Kd ../textures/A_base_color.png')
        self.assertEqual(look['materials']['C']['orm_texture']['path'], 'thing/textures/C_orm.png')
        # same source image, different conversion (RGBA base colour vs ORM with R = 1): separate files
        self.assertNotEqual((out / 'thing/textures/A_base_color.png').read_bytes(), (out / 'thing/textures/C_orm.png').read_bytes())
        normalize_look(look, 'thing', scene_root=out)

    def test_hierarchy_negative_scale_and_scale_option(self):
        g = Gltf()
        mat = g.material(name='M')
        child = g.node(root=False, mesh=g.mesh(mat, uvs=None), scale=[-1, 1, 1])
        g.node(children=[child], translation=[0, 0, 2], rotation=[0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
        out, report, _ = self.run_import(g, scale=.5)
        v, _, f = read_obj(out / 'thing/meshes/thing_0_M.obj')
        # glTF: x -> -x (child), then 90 deg about glTF +Z, then +2 along glTF Z (ARS -Y), all scaled by 0.5
        np.testing.assert_allclose(v[1], [0., -1., -.5], atol=1e-6)
        np.testing.assert_allclose(v[3], [-.5, -1., 0.], atol=1e-6)
        # mirrored: winding flipped so the face normal still matches the transformed normal
        n = np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][2]] - v[f[0][0]])
        normals = [list(map(float, l.split()[1:])) for l in (out / 'thing/meshes/thing_0_M.obj').read_text().splitlines() if l.startswith('vn ')]
        self.assertGreater(float(np.dot(n, normals[0])), 0.)
        self.assertEqual(report['counts']['nodes'], 2)

    def test_mask_blend_and_texture_transform(self):
        g = Gltf()
        tex = g.image(png((10, 20, 30, 128), mode='RGBA'))
        mask = g.material(name='Leaf', alphaMode='MASK', alphaCutoff=.3, doubleSided=True,
                          pbrMetallicRoughness={'baseColorTexture': {'index': tex, 'extensions': {
                              'KHR_texture_transform': {'offset': [.5, 0], 'scale': [2, 2]}}}})
        blend = g.material(name='Glass', alphaMode='BLEND', pbrMetallicRoughness={'baseColorFactor': [1, 1, 1, .2]})
        g.node(mesh=g.mesh(mask))
        g.node(mesh=g.mesh(blend, uvs=None), translation=[2, 0, 0])
        out, report, look = self.run_import(g)
        leaf, glass = look['materials']['Leaf'], look['materials']['Glass']
        self.assertEqual((leaf['alpha_mode'], leaf['alpha_cutoff'], leaf['double_sided']), ('mask', .3, True))
        self.assertEqual(opened(out / 'thing/textures/Leaf_base_color.png').mode, 'RGBA')
        self.assertNotIn('transform', leaf['base_color_texture'])  # baked into the OBJ UVs
        self.assertEqual(report['materials'][0]['textures']['transform_baked'], {'offset': [.5, 0.], 'scale': [2., 2.], 'rotation_deg': 0.})
        _, vt, _ = read_obj(out / 'thing/meshes/thing_0_Leaf.obj')
        # glTF uv (0, 1) -> (0.5, 2) in glTF space -> OBJ v = 1 - 2 = -1
        np.testing.assert_allclose(vt[0], [.5, -1.], atol=1e-6)
        np.testing.assert_allclose(vt[2], [2.5, 1.], atol=1e-6)
        self.assertEqual((glass['alpha_mode'], glass['alpha']), ('blend', .2))

    def test_extensions_are_recorded(self):
        g = Gltf()
        ext = {'KHR_materials_transmission': {'transmissionFactor': 1.}, 'KHR_materials_ior': {'ior': 1.45},
               'KHR_materials_volume': {'thicknessFactor': .01, 'attenuationColor': [.9, 1, .9], 'attenuationDistance': .5},
               'KHR_materials_clearcoat': {'clearcoatFactor': .5, 'clearcoatRoughnessFactor': .1},
               'KHR_materials_sheen': {'sheenColorFactor': [1, 0, 0], 'sheenRoughnessFactor': .4},
               'KHR_materials_specular': {'specularFactor': .5, 'specularColorFactor': [1, 1, .5]},
               'KHR_materials_anisotropy': {'anisotropyStrength': .6, 'anisotropyRotation': .5},
               'VENDOR_custom': {'x': 1}}
        g.node(mesh=g.mesh(g.material(name='Lab', extensions=ext, extras={'author': 'test'}), uvs=None))
        _, report, look = self.run_import(g)
        m = look['materials']['Lab']
        self.assertEqual({k: m[k] for k in ('transmission', 'ior', 'thickness', 'attenuation_color', 'attenuation_distance', 'clearcoat',
                                            'clearcoat_roughness', 'sheen_color', 'sheen_roughness', 'specular', 'specular_color',
                                            'anisotropy', 'anisotropy_rotation_deg')},
                         {'transmission': 1., 'ior': 1.45, 'thickness': .01, 'attenuation_color': [.9, 1., .9], 'attenuation_distance': .5,
                          'clearcoat': .5, 'clearcoat_roughness': .1, 'sheen_color': [1., 0., 0.], 'sheen_roughness': .4, 'specular': .5,
                          'specular_color': [1., 1., .5], 'anisotropy': .6, 'anisotropy_rotation_deg': round(math.degrees(.5), 6)})
        self.assertEqual(m['extensions'], {'extensions': json.loads(json.dumps(ext)), 'extras': {'author': 'test'}})
        self.assertIn("materials[0] 'Lab': extension VENDOR_custom is recorded only", report['warnings'])

    def test_rejections(self):
        g = Gltf()
        g.node(mesh=g.mesh(None, uvs=None))
        g.doc['extensionsRequired'] = ['KHR_draco_mesh_compression']
        with self.assertRaisesRegex(AssetImportError, 'Draco'):
            self.run_import(g)
        g.doc['extensionsRequired'] = []
        src = g.write(self.tmp / 'ok.glb')
        (self.tmp / 'full').mkdir()
        (self.tmp / 'full/x').write_text('x')
        for kwargs, pattern in (({'name': '1bad'}, 'name'), ({'name': 'ok', 'scale': 0}, 'scale'), ({'name': 'ok', 'up': '+Z'}, 'glTF is always')):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(AssetImportError, pattern):
                import_asset(src, self.tmp / 'new', **kwargs)
        with self.assertRaisesRegex(AssetImportError, 'empty'):
            import_asset(src, self.tmp / 'full', name='ok')
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([str(src), '--out', str(self.tmp / 'full'), '--name', 'ok']), 2)
        self.assertIn('import failed: output directory must be empty', err.getvalue())
        broken = self.tmp / 'broken.glb'
        broken.write_bytes(src.read_bytes()[:40])
        with self.assertRaises(AssetImportError):
            import_asset(broken, self.tmp / 'b', name='ok')

    def test_output_is_byte_stable(self):
        g = Gltf()
        tex = g.image(png((200, 100, 50)))
        g.node(mesh=g.mesh(g.material(name='W', pbrMetallicRoughness={'baseColorTexture': {'index': tex}})))
        src = g.write(self.tmp / 'same.glb')
        files = []
        for out in ('a', 'b'):
            import_asset(src, self.tmp / out, name='same', max_texture=2)
            files.append({p.relative_to(self.tmp / out).as_posix(): p.read_bytes() for p in sorted((self.tmp / out).rglob('*')) if p.is_file()})
        self.assertEqual(files[0], files[1])
        self.assertEqual(opened(self.tmp / 'a/same/textures/W_base_color.png').size, (2, 2))
        self.assertNotIn(str(self.tmp).encode(), b''.join(files[0].values()))

    def test_appearance_rules_from_an_import(self):
        g = Gltf()
        g.node(mesh=g.mesh(g.material(name='Wood', pbrMetallicRoughness={'baseColorTexture': {'index': g.image(png((1, 2, 3)))}})))
        out, _, look = self.run_import(g, name='chair')
        rules = appearance_rules(normalize_look(look, 'chair', scene_root=out), 'scene/chair/worldbody/chair/', out)
        self.assertEqual(rules[0]['shapes'], 'scene/chair/worldbody/chair/chair_0_Wood')
        self.assertEqual(rules[0]['base_color_texture']['path'], str((out / 'chair/textures/Wood_base_color.png').resolve()))

    def test_mesh_files_through_trimesh(self):
        import trimesh
        box = trimesh.creation.box(extents=(1., 2., 3.))
        for suffix in ('stl', 'ply', 'off'):
            with self.subTest(suffix=suffix):
                src = self.tmp / f'box.{suffix}'
                box.export(src)
                out, report, look = self.run_import(src, name=f'box_{suffix}', up='+Y')
                self.assertEqual(report['counts']['triangles'], 12)
                self.assertEqual(report['bbox_m'], {'min': [-.5, -1.5, -1.], 'max': [.5, 1.5, 1.]})  # Y up -> Z up
                self.assertEqual(look['materials']['default']['base_color'], [.8, .8, .8])
        # OBJ with a textured material: UVs are kept as written (OBJ v already points up)
        (self.tmp / 'tex.png').write_bytes(png((255, 0, 0)))
        (self.tmp / 'quad.mtl').write_text('newmtl red\nKd 1 1 1\nmap_Kd tex.png\n')
        (self.tmp / 'quad.obj').write_text('mtllib quad.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n'
                                           'usemtl red\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n')
        out, report, look = self.run_import(self.tmp / 'quad.obj', name='quad')
        red = look['materials']['red']
        self.assertEqual(red['base_color_texture']['path'], 'quad/textures/red_base_color.png')
        self.assertEqual(red['base_color'], [1., 1., 1.])
        _, vt, _ = read_obj(out / 'quad/meshes/quad_0_red.obj')
        self.assertEqual(sorted(map(tuple, vt.round(6))), [(0., 0.), (0., 1.), (1., 0.), (1., 1.)])


@unittest.skipIf(importlib.util.find_spec('newton') is None, 'Newton not installed')
class LoadsInArs(unittest.TestCase):
    """The importer's MJCF loads through MuJoCo and Newton with textures, UVs and display colours intact."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        g = Gltf()
        tex = g.image(png((255, 128, 0)))
        textured = g.material(name='Wood', pbrMetallicRoughness={'baseColorTexture': {'index': tex}, 'baseColorFactor': [1, 1, 1, 1]})
        plain = g.material(name='Steel', pbrMetallicRoughness={'baseColorFactor': [.2, .4, .6, 1], 'metallicFactor': 1})
        g.node(mesh=g.mesh(textured))
        g.node(mesh=g.mesh(plain, uvs=None), translation=[0, 1, 0])
        cls.out = cls.tmp / 'scene'
        cls.report = import_asset(g.write(cls.tmp / 'two.glb'), cls.out, name='two')
        cls.mjcf = cls.out / 'two/two.xml'

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_mujoco_compiles(self):
        if importlib.util.find_spec('mujoco') is None:
            self.skipTest('mujoco not installed')
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(self.mjcf))
        self.assertEqual((model.ngeom, model.nmesh, model.njnt), (2, 2, 0))
        self.assertEqual(list(model.geom_contype), [0, 0])

    def test_newton_keeps_texture_uvs_and_display_colour(self):
        import warnings
        import newton
        from types import SimpleNamespace
        from ars.world.render.scene import mesh_material
        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            builder.add_mjcf(str(self.mjcf))
            model = builder.finalize(device='cpu')
        self.assertEqual([str(w.message) for w in caught], [])
        labels = list(model.shape_label)
        colors = model.shape_color.numpy()
        by = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels)}
        wood, steel = by['two_0_Wood'], by['two_1_Steel']
        material = mesh_material(model.shape_source, SimpleNamespace(type='MESH', index=wood, material=None))
        self.assertEqual(material['base_color_texture']['projection'], 'mesh')
        self.assertEqual(len(model.shape_source[wood].uvs), len(model.shape_source[wood].vertices))
        # newton_warp's tiled camera packs mesh textures as 4 channels (an RGB array fails there)
        self.assertEqual(np.asarray(model.shape_source[wood].texture).shape[-1], 4)
        self.assertEqual(mesh_material(model.shape_source, SimpleNamespace(type='MESH', index=steel, material=None)), {})
        kd = {}
        for geom in ('two_0_Wood', 'two_1_Steel'):
            line = next(l for l in (self.out / f'two/meshes/{geom}.mtl').read_text().splitlines() if l.startswith('Kd '))
            kd[geom] = [float(x) for x in line.split()[1:]]
        np.testing.assert_allclose(colors[steel][:3], kd['two_1_Steel'], atol=1 / 255)  # no injected rgba: Kd shows
        np.testing.assert_allclose(colors[wood][:3], kd['two_0_Wood'], atol=1 / 255)


if __name__ == '__main__':
    unittest.main()
