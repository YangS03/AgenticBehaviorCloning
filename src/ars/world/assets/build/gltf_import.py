"""Import a glTF 2.0 (.glb/.gltf) or OBJ/PLY/STL/OFF asset as an ARS-readable visual model plus a look file.

Output contract (the one place it is documented): src/ars/world/assets/INTERFACES.md, section "glTF/mesh import".
In short, ``import_asset(src, out_dir, name=...)`` writes under the empty ``out_dir``:

  <name>/<name>.xml                     minimal MJCF: body <name>, one visual mesh geom per material, no joint
  <name>/meshes/<name>_<k>_<mat>.obj    one OBJ (+ .mtl) per material, world transforms baked, metres, Z up
  <name>/textures/<mat>_<slot>.png      textures as PNG (sRGB colour/emission, linear ORM/occlusion/normal)
  evidence/look/<name>.json             scene-recon.look.v2 with every material field (base/contracts/render/look.py)
  <name>.import-report.json             provenance, counts, bounding box and warnings (outside the model)

Physics identity is the MJCF plus the OBJ files it references; .mtl files, textures and the look file are
appearance only, so they can change without reloading the object's joints. Output bytes are a function of the
source bytes, the options and the main environment (no timestamps, no absolute paths, fixed PNG settings).

Pure and offline: numpy and Pillow parse glTF (trimesh only for OBJ/PLY/STL/OFF); nothing outside ``out_dir`` is
written. CLI: ``python -m ars.world.assets.build.gltf_import <src> --out <dir> --name <name> [--scale S] [--up +Z]
[--max-texture 2048]``.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from ars.base.contracts.render.look import LOOK_DIR, LOOK_SCHEMA, appearance_rules, normalize_look  # noqa: F401 (re-exported)
from ars.world.assets.geometry.normals import CREASE_DEG, crease_normals
from ars.base.contracts.render.appearance import TEXTURE_SLOTS, uv_transform

IMPORTER = 'ars.gltf-import.v1'
REPORT_SCHEMA = 'ars.asset-import-report.v1'
GLTF_SUFFIXES = ('.glb', '.gltf')
MESH_SUFFIXES = ('.obj', '.ply', '.stl', '.off')
UP_AXES = ('+Z', '-Z', '+Y', '-Y', '+X', '-X')
# Rotation taking each source up axis to +Z (proper rotations; glTF is always +Y up).
_UP = {'+Z': ((1, 0, 0), (0, 1, 0), (0, 0, 1)), '-Z': ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
       '+Y': ((1, 0, 0), (0, 0, -1), (0, 1, 0)), '-Y': ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
       '+X': ((0, 0, -1), (0, 1, 0), (1, 0, 0)), '-X': ((0, 0, 1), (0, 1, 0), (-1, 0, 0))}
NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,39}')
SLOT_FILES = {'base_color_texture': 'base_color', 'orm_texture': 'orm', 'normal_texture': 'normal',
              'emission_texture': 'emission', 'occlusion_texture': 'occlusion'}
VRAM_BUDGET = 1.5e9  # bytes of decoded textures above which a Nyx scene budget warning is given
_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NORMALIZE = {5120: 127., 5121: 255., 5122: 32767., 5123: 65535.}
_COUNT = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
_UNSUPPORTED = {'KHR_draco_mesh_compression': 'Draco-compressed meshes', 'EXT_meshopt_compression': 'meshopt-compressed buffers',
                'KHR_texture_basisu': 'KTX2/Basis textures'}
_SUPPORTED = {'KHR_mesh_quantization', 'KHR_texture_transform', 'KHR_materials_emissive_strength', 'KHR_materials_transmission',
              'KHR_materials_ior', 'KHR_materials_volume', 'KHR_materials_clearcoat', 'KHR_materials_sheen',
              'KHR_materials_specular', 'KHR_materials_anisotropy', 'EXT_texture_webp'}


class AssetImportError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- glTF reading
class _Gltf:
    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.bin = None
        if data[:4] == b'glTF':
            self.doc, self.bin = _parse_glb(data)
        else:
            try:
                self.doc = json.loads(data.decode('utf-8-sig'))
            except (UnicodeDecodeError, ValueError) as exc:
                raise AssetImportError(f'{self.path.name}: not glTF JSON ({exc})') from None
        version = str(self.doc.get('asset', {}).get('version', ''))
        if not version.startswith('2.'):
            raise AssetImportError(f'{self.path.name}: glTF version {version!r} is not 2.x')
        for ext in self.doc.get('extensionsRequired', []):
            if ext in _UNSUPPORTED:
                raise AssetImportError(f'{self.path.name}: {_UNSUPPORTED[ext]} ({ext}) are not supported; '
                                       'export without compression')
            if ext not in _SUPPORTED:
                raise AssetImportError(f'{self.path.name}: required extension {ext} is not supported')
        self.buffers = {}

    def get(self, key, index):
        items = self.doc.get(key, [])
        if not isinstance(index, int) or not 0 <= index < len(items):
            raise AssetImportError(f'{self.path.name}: {key}[{index}] does not exist')
        return items[index]

    def _uri(self, uri):
        if uri.startswith('data:'):
            head, _, payload = uri.partition(',')
            return base64.b64decode(payload) if head.endswith(';base64') else unquote(payload).encode('latin-1')
        if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:', uri) and not re.match(r'^[A-Za-z]:[\\/]', uri):
            raise AssetImportError(f'{self.path.name}: only local files and data URIs are read, not {uri.split(":")[0]}:')
        file = self.path.parent / unquote(uri)
        if not file.is_file():
            raise AssetImportError(f'{self.path.name}: referenced file not found: {unquote(uri)}')
        return file.read_bytes()

    def buffer(self, index):
        if index not in self.buffers:
            spec = self.get('buffers', index)
            if 'uri' in spec:
                data = self._uri(spec['uri'])
            elif index == 0 and self.bin is not None:
                data = self.bin
            else:
                raise AssetImportError(f'{self.path.name}: buffers[{index}] has no data')
            if len(data) < spec.get('byteLength', 0):
                raise AssetImportError(f'{self.path.name}: buffers[{index}] is shorter than its byteLength')
            self.buffers[index] = data
        return self.buffers[index]

    def view_bytes(self, index):
        view = self.get('bufferViews', index)
        if 'extensions' in view and 'EXT_meshopt_compression' in view['extensions']:
            raise AssetImportError(f'{self.path.name}: meshopt-compressed buffers are not supported')
        data = self.buffer(view['buffer'])
        start = view.get('byteOffset', 0)
        return data, start, start + view['byteLength'], view.get('byteStride')

    def _strided(self, view_index, offset, dtype, width, count):
        data, start, end, stride = self.view_bytes(view_index)
        item = dtype.itemsize * width
        stride = stride or item
        begin = start + offset
        if count and begin + stride * (count - 1) + item > end:
            raise AssetImportError(f'{self.path.name}: bufferViews[{view_index}] is too short for its accessor')
        if count == 0:
            return np.zeros((0, width), dtype)
        return np.ndarray((count, width), dtype=dtype, buffer=data, offset=begin, strides=(stride, dtype.itemsize)).copy()

    def accessor(self, index, *, integer=False):
        spec = self.get('accessors', index)
        kind, count = spec['componentType'], spec['count']
        if kind not in _COMPONENT or spec['type'] not in _COUNT:
            raise AssetImportError(f'{self.path.name}: accessors[{index}] has an unknown component type')
        dtype, width = np.dtype(_COMPONENT[kind]).newbyteorder('<'), _COUNT[spec['type']]
        if spec['type'] in ('MAT2', 'MAT3') and dtype.itemsize < 4:
            raise AssetImportError(f'{self.path.name}: accessors[{index}]: padded byte matrices are not supported')
        if 'bufferView' in spec:
            values = self._strided(spec['bufferView'], spec.get('byteOffset', 0), dtype, width, count)
        else:
            values = np.zeros((count, width), dtype)
        if 'sparse' in spec:
            sparse = spec['sparse']
            ind, val = sparse['indices'], sparse['values']
            where = self._strided(ind['bufferView'], ind.get('byteOffset', 0), np.dtype(_COMPONENT[ind['componentType']]).newbyteorder('<'),
                                  1, sparse['count']).reshape(-1).astype(np.int64)
            if len(where) and (where.min() < 0 or where.max() >= count):
                raise AssetImportError(f'{self.path.name}: accessors[{index}]: sparse index out of range')
            values[where] = self._strided(val['bufferView'], val.get('byteOffset', 0), dtype, width, sparse['count'])
        if integer:
            return values.astype(np.int64)
        out = values.astype(np.float64)
        if spec.get('normalized') and kind in _NORMALIZE:
            out = out / _NORMALIZE[kind]
            if kind in (5120, 5122):
                out = np.maximum(out, -1.)
        return out

    def image_bytes(self, index):
        image = self.get('images', index)
        if 'bufferView' in image:
            data, start, end, _ = self.view_bytes(image['bufferView'])
            return bytes(data[start:end])
        if 'uri' in image:
            return self._uri(image['uri'])
        raise AssetImportError(f'{self.path.name}: images[{index}] has no data')


def _parse_glb(data):
    if len(data) < 12:
        raise AssetImportError('GLB: truncated header')
    _, version, length = struct.unpack_from('<4sII', data, 0)
    if version != 2:
        raise AssetImportError(f'GLB: container version {version} is not 2')
    doc, binary, at = None, None, 12
    while at + 8 <= min(length, len(data)):
        size, kind = struct.unpack_from('<II', data, at)
        if at + 8 + size > len(data):
            raise AssetImportError('GLB: truncated chunk')
        chunk = data[at + 8:at + 8 + size]
        if kind == 0x4E4F534A and doc is None:
            try:
                doc = json.loads(chunk.decode('utf-8'))
            except (UnicodeDecodeError, ValueError) as exc:
                raise AssetImportError(f'GLB: JSON chunk is not valid ({exc})') from None
        elif kind == 0x004E4942 and binary is None:
            binary = chunk
        at += 8 + size  # chunk lengths include their padding
    if doc is None:
        raise AssetImportError('GLB: no JSON chunk')
    return doc, binary


def _node_matrix(node):
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get('translation', (0., 0., 0.)), dtype=np.float64)
    x, y, z, w = node.get('rotation', (0., 0., 0., 1.))
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(node.get('scale', (1., 1., 1.)), dtype=np.float64)
    m[:3, 3] = t
    return m


def _triangles(mode, indices, name):
    if mode == 4:
        if len(indices) % 3:
            raise AssetImportError(f'{name}: triangle index count is not a multiple of 3')
        return indices.reshape(-1, 3)
    if mode == 5:  # strip, alternating winding
        tris = [(indices[i], indices[i + 1], indices[i + 2]) if i % 2 == 0 else (indices[i + 1], indices[i], indices[i + 2])
                for i in range(len(indices) - 2)]
    else:  # 6: fan
        tris = [(indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)]
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]


def _texture_info(gltf, info, slot, warnings, where):
    """(image index, texcoord, transform or None, sampler warning) of a glTF textureInfo."""
    texture = gltf.get('textures', info['index'])
    source = texture.get('source')
    for ext in ('EXT_texture_webp', 'KHR_texture_basisu'):
        if source is None and ext in texture.get('extensions', {}):
            if ext == 'KHR_texture_basisu':
                raise AssetImportError(f'{where}: KTX2/Basis textures are not supported')
            source = texture['extensions'][ext]['source']
    if source is None:
        raise AssetImportError(f'{where}: {slot} texture has no image')
    if 'sampler' in texture:
        sampler = gltf.get('samplers', texture['sampler'])
        if sampler.get('wrapS', 10497) != 10497 or sampler.get('wrapT', 10497) != 10497:
            warnings.append(f'{where}: {slot} texture uses clamp/mirror wrapping; renderers repeat it')
    texcoord = info.get('texCoord', 0)
    transform = info.get('extensions', {}).get('KHR_texture_transform')
    if transform is not None:
        texcoord = transform.get('texCoord', texcoord)
        transform = dict(offset=list(transform.get('offset', (0., 0.))), scale=list(transform.get('scale', (1., 1.))),
                         rotation_deg=math.degrees(transform.get('rotation', 0.)))
    return source, texcoord, transform


def _gltf_material(gltf, index, warnings):
    """(fields, textures, mapping, extensions) for glTF material ``index`` (None: the glTF default material).

    ``textures`` maps a slot to (image index, kind) with kind 'rgb', 'base' (opaque base colour: alpha 255),
    'rgba' (base colour keeping its alpha), 'orm' (metal-rough only: R set to AO 1) or 'orm-packed' (occlusion
    and metal-rough in one image); ``mapping`` is (texcoord, transform)."""
    m = {} if index is None else gltf.get('materials', index)
    where = 'default material' if index is None else f'materials[{index}] {m.get("name", "")!r}'
    pbr = m.get('pbrMetallicRoughness', {})
    ext = m.get('extensions', {})
    factor = [float(c) for c in pbr.get('baseColorFactor', (1., 1., 1., 1.))]
    alpha_mode = {'OPAQUE': 'opaque', 'MASK': 'mask', 'BLEND': 'blend'}.get(m.get('alphaMode', 'OPAQUE'), 'opaque')
    fields = dict(base_color=factor[:3], alpha=factor[3], metallic=float(pbr.get('metallicFactor', 1.)),
                  roughness=float(pbr.get('roughnessFactor', 1.)), alpha_mode=alpha_mode,
                  double_sided=bool(m.get('doubleSided', False)))
    if alpha_mode == 'mask':
        fields['alpha_cutoff'] = float(m.get('alphaCutoff', .5))
    infos = {}
    if 'baseColorTexture' in pbr:
        infos['base_color_texture'] = pbr['baseColorTexture']
    emissive = [float(c) for c in m.get('emissiveFactor', (0., 0., 0.))]
    if max(emissive) > 0:
        fields['emission_color'] = emissive
        fields['emission_strength'] = float(ext.get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.))
        if 'emissiveTexture' in m:
            infos['emission_texture'] = m['emissiveTexture']
    if 'normalTexture' in m:
        infos['normal_texture'] = m['normalTexture']
        fields['normal_scale'] = float(m['normalTexture'].get('scale', 1.))
    mr, occ = pbr.get('metallicRoughnessTexture'), m.get('occlusionTexture')
    if occ is not None:
        fields['occlusion_strength'] = float(occ.get('strength', 1.))
    textures = {}
    if mr is not None:
        infos['orm_texture'] = mr
    if occ is not None and (mr is None or _texture_source(gltf, occ) != _texture_source(gltf, mr)):
        infos['occlusion_texture'] = occ
    resolved = {}
    for slot, info in infos.items():
        source, texcoord, transform = _texture_info(gltf, info, slot, warnings, where)
        resolved[slot] = (source, texcoord, transform)
        kind = ('base' if alpha_mode == 'opaque' else 'rgba') if slot == 'base_color_texture' else 'rgb'
        if slot == 'orm_texture':
            kind = 'orm-packed' if occ is not None and 'occlusion_texture' not in infos else 'orm'
        textures[slot] = (source, kind)
    mapping = None
    if resolved:
        first = next(iter(resolved.values()))
        mapping = (first[1], first[2])
        if any((r[1], r[2]) != mapping for r in resolved.values()):
            warnings.append(f'{where}: texture slots use different UV sets or transforms; all use the '
                            f'{next(iter(resolved))} mapping')
    tr = ext.get('KHR_materials_transmission')
    if tr is not None:
        fields['transmission'] = float(tr.get('transmissionFactor', 0.))
    if 'KHR_materials_ior' in ext:
        fields['ior'] = float(ext['KHR_materials_ior'].get('ior', 1.5))
    vol = ext.get('KHR_materials_volume')
    if vol is not None:
        fields['thickness'] = float(vol.get('thicknessFactor', 0.))
        fields['attenuation_color'] = [float(c) for c in vol.get('attenuationColor', (1., 1., 1.))]
        if vol.get('attenuationDistance') is not None:
            fields['attenuation_distance'] = float(vol['attenuationDistance'])
    cc = ext.get('KHR_materials_clearcoat')
    if cc is not None:
        fields['clearcoat'] = float(cc.get('clearcoatFactor', 0.))
        fields['clearcoat_roughness'] = float(cc.get('clearcoatRoughnessFactor', 0.))
    sh = ext.get('KHR_materials_sheen')
    if sh is not None:
        fields['sheen_color'] = [float(c) for c in sh.get('sheenColorFactor', (0., 0., 0.))]
        fields['sheen_roughness'] = float(sh.get('sheenRoughnessFactor', 0.))
    sp = ext.get('KHR_materials_specular')
    if sp is not None:
        fields['specular'] = float(sp.get('specularFactor', 1.))
        fields['specular_color'] = [float(c) for c in sp.get('specularColorFactor', (1., 1., 1.))]
    an = ext.get('KHR_materials_anisotropy')
    if an is not None:
        fields['anisotropy'] = float(an.get('anisotropyStrength', 0.))
        fields['anisotropy_rotation_deg'] = math.degrees(float(an.get('anisotropyRotation', 0.)))
    for name in sorted(set(ext) - _SUPPORTED):
        warnings.append(f'{where}: extension {name} is recorded only')
    extensions = {k: v for k, v in (('extensions', ext), ('extras', m.get('extras'))) if v}
    return fields, textures, mapping, extensions


def _texture_source(gltf, info):
    texture = gltf.get('textures', info['index'])
    return texture.get('source', texture.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))


def _read_gltf(path, warnings):
    """Materials and per-material triangle soups (glTF space, node transforms applied) of the default scene."""
    gltf = _Gltf(path)
    doc = gltf.doc
    if doc.get('skins'):
        warnings.append('skins are ignored: meshes are taken in their bind pose with node transforms')
    if doc.get('animations'):
        warnings.append('animations are ignored')
    scenes = doc.get('scenes', [])
    if scenes:
        roots = gltf.get('scenes', doc.get('scene', 0)).get('nodes', [])
    else:
        children = {c for n in doc.get('nodes', []) for c in n.get('children', [])}
        roots = [i for i in range(len(doc.get('nodes', []))) if i not in children]
    batches, counts = {}, dict(nodes=0, primitives=0)
    stack = [(i, np.eye(4)) for i in reversed(roots)]
    seen = set()
    while stack:
        index, parent = stack.pop()
        if index in seen:
            raise AssetImportError(f'{Path(path).name}: node {index} appears twice in the scene graph')
        seen.add(index)
        node = gltf.get('nodes', index)
        world = parent @ _node_matrix(node)
        counts['nodes'] += 1
        if 'mesh' in node:
            mesh = gltf.get('meshes', node['mesh'])
            if mesh.get('weights') or node.get('weights'):
                warnings.append(f'nodes[{index}]: morph targets are ignored (base shape used)')
            for p, prim in enumerate(mesh.get('primitives', [])):
                where = f'meshes[{node["mesh"]}].primitives[{p}]'
                mode = prim.get('mode', 4)
                if mode not in (4, 5, 6):
                    warnings.append(f'{where}: points/lines (mode {mode}) are skipped')
                    continue
                if 'KHR_draco_mesh_compression' in prim.get('extensions', {}):
                    raise AssetImportError(f'{where}: Draco-compressed meshes are not supported; export without compression')
                attrs = prim['attributes']
                if 'POSITION' not in attrs:
                    warnings.append(f'{where}: no POSITION; skipped')
                    continue
                positions = gltf.accessor(attrs['POSITION'])[:, :3]
                indices = (gltf.accessor(prim['indices'], integer=True).reshape(-1) if 'indices' in prim
                           else np.arange(len(positions), dtype=np.int64))
                if len(indices) and (indices.min() < 0 or indices.max() >= len(positions)):
                    raise AssetImportError(f'{where}: index out of range')
                faces = _triangles(mode, indices, where)
                if 'COLOR_0' in attrs:
                    warnings.append(f'{where}: vertex colours are ignored')
                uvsets = {int(k.split('_')[1]): gltf.accessor(v)[:, :2] for k, v in attrs.items() if k.startswith('TEXCOORD_')}
                normals = gltf.accessor(attrs['NORMAL'])[:, :3] if 'NORMAL' in attrs else None
                batches.setdefault(prim.get('material'), []).append(
                    dict(world=world, positions=positions, normals=normals, uvsets=uvsets, faces=faces, where=where))
                counts['primitives'] += 1
        for child in reversed(node.get('children', [])):
            stack.append((child, world))
    materials = []
    for index in sorted(batches, key=lambda i: (i is None, i if i is not None else 0)):
        fields, textures, mapping, extensions = _gltf_material(gltf, index, warnings)
        m = {} if index is None else doc['materials'][index]
        label = 'default material' if index is None else f'glTF material {index} {m.get("name", "")!r}'
        materials.append(dict(name=m.get('name') or ('default' if index is None else f'material_{index}'), source=label,
                              fields=fields, textures=textures, mapping=mapping, extensions=extensions,
                              batches=batches[index]))
    return gltf, materials, counts


# ----------------------------------------------------------------------------------------------- mesh reading
def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _read_mesh_file(path, warnings):
    """OBJ/PLY/STL/OFF through trimesh: one material per trimesh material name (untextured: one 'default')."""
    import trimesh
    loaded = trimesh.load(str(path), process=False, maintain_order=True)
    if isinstance(loaded, trimesh.Scene):
        items = []
        for node in loaded.graph.nodes_geometry:
            transform, geometry = loaded.graph[node]
            items.append((np.asarray(transform, dtype=np.float64), loaded.geometry[geometry]))
    else:
        items = [(np.eye(4), loaded)]
    groups = {}
    for transform, mesh in items:
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        visual = mesh.visual
        name, color, image, uvs = 'default', [.8, .8, .8], None, None
        if getattr(visual, 'kind', None) == 'texture':
            material = visual.material
            name = getattr(material, 'name', None) or 'material'
            image = getattr(material, 'image', None) or getattr(material, 'baseColorTexture', None)
            diffuse = getattr(material, 'diffuse', None)
            if diffuse is None:
                diffuse = getattr(material, 'baseColorFactor', None)
            if diffuse is not None:
                color = list(_srgb_to_linear(np.asarray(diffuse, dtype=np.float64)[:3] / 255.))
            if visual.uv is not None and len(visual.uv) == len(mesh.vertices):
                uvs = np.asarray(visual.uv, dtype=np.float64)
            elif image is not None:
                warnings.append(f'{name}: texture without per-vertex UVs is ignored')
                image = None
        elif getattr(visual, 'kind', None) in ('face', 'vertex'):
            colors = np.asarray(visual.face_colors if visual.kind == 'face' else visual.vertex_colors, dtype=np.float64)[:, :3]
            color = list(_srgb_to_linear(colors.mean(axis=0) / 255.))
            if np.ptp(colors, axis=0).max() > 0:
                warnings.append(f'{Path(path).name}: per-{visual.kind} colours are not supported; their mean is used')
        # Only normals the file carries (trimesh's cache holds them); computed ones would smooth hard edges.
        normals = getattr(getattr(mesh, '_cache', None), 'cache', {}).get('vertex_normals')
        group = groups.setdefault(name, dict(name=name, source=f'{Path(path).suffix[1:].upper()} material {name!r}',
                                             fields=dict(base_color=color, metallic=0., roughness=.6), textures={},
                                             mapping=None, extensions={}, batches=[], image=image))
        if image is not None and group['image'] is None:
            group['image'] = image
        group['batches'].append(dict(world=transform, positions=np.asarray(mesh.vertices, dtype=np.float64),
                                     normals=None if normals is None else np.asarray(normals, dtype=np.float64),
                                     uvsets={} if uvs is None else {0: uvs}, faces=np.asarray(mesh.faces, dtype=np.int64),
                                     where=name, obj_uv=True))
    materials = list(groups.values())
    for m in materials:
        if m['image'] is not None:
            m['textures'] = {'base_color_texture': (m['image'], 'base')}
            m['mapping'] = (0, None)
            m['fields']['base_color'] = [1., 1., 1.]
    if not materials:
        raise AssetImportError(f'{Path(path).name}: no triangles')
    return materials, dict(nodes=len(items), primitives=sum(len(m['batches']) for m in materials))


# ----------------------------------------------------------------------------------------------- writing
def _safe_names(names):
    """File-safe unique names (case-insensitive, for Windows), in order."""
    out, taken = [], set()
    for name in names:
        base = re.sub(r'[^A-Za-z0-9_]+', '_', name).strip('_')[:40] or 'material'
        candidate, n = base, 2
        while candidate.lower() in taken:
            candidate, n = f'{base}_{n}', n + 1
        taken.add(candidate.lower())
        out.append(candidate)
    return out


def _image(source, gltf):
    from PIL import Image
    if gltf is None:  # trimesh already decoded it (PIL image)
        return source.copy()
    image = Image.open(io.BytesIO(gltf.image_bytes(source)))
    image.load()
    return image


def _write_png(image, kind, path, max_texture):
    """Write ``image`` as PNG (fixed settings, no metadata); returns (width, height, mean linear RGB, has alpha)."""
    from PIL import Image
    if image.mode in ('I;16', 'I;16B', 'I', 'F'):
        image = image.point(lambda v: v / 256.).convert('L') if image.mode != 'F' else image.convert('L')
    alpha = kind == 'rgba' and ('A' in image.getbands() or 'transparency' in image.info)
    image = image.convert('RGBA' if alpha else 'RGB')
    if kind in ('base', 'rgba'):
        # Base colour is always RGBA: Newton keeps the decoded map_Kd pixels and its tiled camera (newton_warp)
        # only accepts 4-channel textures. Opaque materials ignore alpha (glTF), so theirs is written as 255.
        image = image.convert('RGBA')
    if kind == 'orm':  # metal-rough only: R is unspecified in glTF, write AO = 1
        r, g, b = image.split()
        image = Image.merge('RGB', (Image.new('L', image.size, 255), g, b))
    if max_texture and max(image.size) > max_texture:
        k = max_texture / max(image.size)
        image = image.resize((max(1, round(image.width * k)), max(1, round(image.height * k))), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format='PNG', compress_level=6)
    rgb = np.asarray(image, dtype=np.float64)[..., :3] / 255.
    return image.width, image.height, _srgb_to_linear(rgb).reshape(-1, 3).mean(axis=0), alpha


def _fmt(values):
    return ' '.join('%.6f' % v if abs(v) >= 5e-7 else '0.000000' for v in values)


def _merge(material, up, scale, warnings):
    """World-space (Z-up metres) vertices, faces, normals and OBJ UVs of one material's batches, and where the
    normals came from ('source' or 'crease'). A batch without normals gets crease-angle normals (vertices split at
    edges sharper than CREASE_DEG), never a plain average across sharp corners."""
    texcoord, transform = material['mapping'] or (0, None)
    textured = bool(material['textures'])
    vs, fs, ns, uvs, base, kinds = [], [], [], [], 0, set()
    for b in material['batches']:
        m3 = b['world'][:3, :3]
        p = (b['positions'] @ m3.T + b['world'][:3, 3]) * scale
        p = p @ up.T
        faces = b['faces'][:, ::-1] if np.linalg.det(m3) < 0 else b['faces']
        keep = slice(None)
        if b['normals'] is not None:
            n = b['normals'] @ np.linalg.inv(m3) @ up.T  # inverse transpose, then the up rotation
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
            kinds.add('source')
        else:
            keep, faces, n = crease_normals(p, faces, CREASE_DEG)
            p = p[keep]
            kinds.add('crease')
        ns.append(n)
        if textured:
            uv = b['uvsets'].get(texcoord)
            if uv is None:
                warnings.append(f'{b["where"]}: no TEXCOORD_{texcoord} for its textured material; UVs set to 0')
                uv = np.zeros((len(b['positions']), 2))
            else:
                uv = np.array(uv, dtype=np.float64)
                if not b.get('obj_uv'):  # glTF v points down; OBJ v points up
                    uv[:, 1] = 1. - uv[:, 1]
                if transform is not None:
                    mat = np.asarray(uv_transform(transform), dtype=np.float64)
                    uv = uv @ mat[:, :2].T + mat[:, 2]
            uvs.append(uv[keep])
        vs.append(p)
        fs.append(faces + base)
        base += len(p)
    return (np.concatenate(vs), np.concatenate(fs), np.concatenate(ns), np.concatenate(uvs) if textured else None,
            '+'.join(sorted(kinds)))


def _write_obj(path, mtl_name, mat_name, vertices, faces, normals, uvs):
    lines = [f'# {IMPORTER}', f'mtllib {mtl_name}', f'o {path.stem}']
    lines += ['v ' + _fmt(v) for v in vertices]
    if uvs is not None:
        lines += ['vt ' + _fmt(t) for t in uvs]
    if normals is not None:
        lines += ['vn ' + _fmt(n) for n in normals]
    lines.append(f'usemtl {mat_name}')
    f = faces + 1
    if uvs is not None and normals is not None:
        lines += [f'f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}' for a, b, c in f]
    elif uvs is not None:
        lines += [f'f {a}/{a} {b}/{b} {c}/{c}' for a, b, c in f]
    elif normals is not None:
        lines += [f'f {a}//{a} {b}//{b} {c}//{c}' for a, b, c in f]
    else:
        lines += [f'f {a} {b} {c}' for a, b, c in f]
    path.write_text('\n'.join(lines) + '\n', encoding='ascii', newline='\n')


def _signed_uv_area(uvs, faces):
    a, b, c = uvs[faces[:, 0]], uvs[faces[:, 1]], uvs[faces[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _json(value):
    return json.dumps(value, indent=1, ensure_ascii=True) + '\n'


def _round(value):
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    return round(value, 6) if isinstance(value, float) else value


def import_asset(src, out_dir, *, name, scale=1.0, up=None, max_texture=2048):
    """Import ``src`` into the empty (or missing) ``out_dir``; returns the import report (also written as
    ``<out_dir>/<name>.import-report.json``). ``up`` is the source up axis for OBJ/PLY/STL/OFF (default '+Z');
    glTF is always metres with +Y up. Raises AssetImportError on unsupported or broken input."""
    src, out_dir = Path(src), Path(out_dir)
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise AssetImportError(f'name {name!r}: use a letter then up to 39 letters, digits, "_" or "-"')
    if not src.is_file():
        raise AssetImportError(f'source not found: {src}')
    suffix = src.suffix.lower()
    if suffix not in GLTF_SUFFIXES + MESH_SUFFIXES:
        raise AssetImportError(f'{src.name}: supported inputs are {", ".join(GLTF_SUFFIXES + MESH_SUFFIXES)}')
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise AssetImportError(f'output directory must be empty: {out_dir}')
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise AssetImportError('scale must be a positive number')
    if suffix in GLTF_SUFFIXES:
        if up not in (None, '+Y'):
            raise AssetImportError('glTF is always +Y up; --up applies to OBJ/PLY/STL/OFF only')
        up = '+Y'
    up = up or '+Z'
    if up not in UP_AXES:
        raise AssetImportError(f'up must be one of {UP_AXES}')
    if max_texture is not None and (type(max_texture) is not int or max_texture < 0):
        raise AssetImportError('max_texture must be a nonnegative integer (0: keep the size)')
    warnings = []
    if suffix in GLTF_SUFFIXES:
        try:
            gltf, materials, counts = _read_gltf(src, warnings)
        except (KeyError, TypeError, IndexError, struct.error) as exc:  # malformed JSON structure
            raise AssetImportError(f'{src.name}: malformed glTF ({type(exc).__name__}: {exc})') from None
    else:
        gltf = None
        materials, counts = _read_mesh_file(src, warnings)
    if not materials:
        raise AssetImportError(f'{src.name}: the default scene has no triangle meshes')
    rotation = np.asarray(_UP[up], dtype=np.float64)
    model = out_dir / name
    meshes, textures_dir = model / 'meshes', model / 'textures'
    meshes.mkdir(parents=True, exist_ok=True)
    look_materials, assign, geoms, report_materials = {}, [], [], []
    lo, hi, triangles, vertices_total, texture_bytes = np.full(3, np.inf), np.full(3, -np.inf), 0, 0, 0
    written = {}
    for k, (material, mat) in enumerate(zip(materials, _safe_names([m['name'] for m in materials]))):
        geom = f'{name}_{k}_{mat}'
        vertices, faces, normals, uvs, normal_source = _merge(material, rotation, float(scale), warnings)
        if len(vertices) < 4:
            warnings.append(f'{geom}: fewer than 4 vertices; MuJoCo rejects such meshes')
        lo, hi = np.minimum(lo, vertices.min(axis=0)), np.maximum(hi, vertices.max(axis=0))
        triangles += len(faces)
        vertices_total += len(vertices)
        fields = {key: value for key, value in material['fields'].items()}
        slots, mean = {}, None
        for slot, (source, kind) in material['textures'].items():
            # Each written form (image, conversion, resampling role: normal maps are resized as vectors downstream) is
            # one file, named after the first material that uses it; later slots point at that file.
            key = (source if gltf is not None else id(source), kind, 'normal' if slot == 'normal_texture' else TEXTURE_SLOTS[slot])
            if key in written:
                file, (w, h, linear_mean, _) = written[key]
            else:
                file = textures_dir / f'{mat}_{SLOT_FILES[slot]}.png'
                w, h, linear_mean, has_alpha = _write_png(_image(source, gltf), kind, file, max_texture)
                written[key] = (file, (w, h, linear_mean, has_alpha))
            texture_bytes += w * h * 4 * 4 // 3
            entry = {'path': f'{name}/textures/{file.name}', 'projection': 'mesh', 'texcoord': 0}
            fields[slot] = entry
            slots[slot] = {'file': entry['path'], 'colour_space': TEXTURE_SLOTS[slot], 'size': [w, h],
                           'source': f'images[{source}]' if gltf is not None else 'material image',
                           'packing': {'orm': 'R=1 (no AO), G roughness, B metal', 'orm-packed': 'R AO, G roughness, B metal'}.get(kind)}
            if slot == 'base_color_texture':
                mean = linear_mean
        if 'normal_texture' in fields and uvs is not None:
            area = _signed_uv_area(uvs, faces)
            if (area < 0).any() and (area > 0).any():
                warnings.append(f'{geom}: normal map on mirrored UV islands; Nyx inverts their green channel')
        if material['mapping'] and material['mapping'][1] is not None:
            slots['transform_baked'] = material['mapping'][1]
        if material['extensions']:
            text = json.dumps(material['extensions'], sort_keys=True)
            if len(text.encode()) <= 64 * 1024:
                fields['extensions'] = json.loads(text)
            else:
                warnings.append(f'{geom}: material extension data over 64 KiB is not recorded in the look')
        kd = [c * (mean[i] if mean is not None else 1.) for i, c in enumerate(fields['base_color'])]
        mtl = [f'# {IMPORTER}', f'newmtl {mat}', 'Kd ' + _fmt(kd)]
        if 'base_color_texture' in fields:
            mtl.append(f'map_Kd ../textures/{Path(fields["base_color_texture"]["path"]).name}')
        (meshes / f'{geom}.mtl').write_text('\n'.join(mtl) + '\n', encoding='ascii', newline='\n')
        _write_obj(meshes / f'{geom}.obj', f'{geom}.mtl', mat, vertices, faces, normals, uvs)
        look_materials[mat] = {'source': material['source'], **_round(fields)}
        assign.append({'geoms': geom, 'material': mat})
        geoms.append(geom)
        report_materials.append({'name': mat, 'source': material['source'], 'geom': geom, 'triangles': int(len(faces)),
                                 'normals': normal_source, 'textures': slots})
    if texture_bytes > VRAM_BUDGET:
        warnings.append(f'textures need about {texture_bytes / 1e9:.2f} GB of GPU memory; lower --max-texture')
    if any('emission_strength' in m for m in look_materials.values()):
        warnings.append('emissive materials keep glTF/Blender strength semantics (strength 1 = 683 nit in Nyx), '
                        'which saturates at the ARS default exposure')
    mjcf = ['<mujoco model="%s">' % name, '  <compiler angle="radian" meshdir="meshes"/>', '  <asset>']
    mjcf += [f'    <mesh name="{g}" file="{g}.obj" inertia="shell"/>' for g in geoms]
    mjcf += ['  </asset>', '  <worldbody>', f'    <body name="{name}">']
    mjcf += [f'      <geom name="{g}" type="mesh" mesh="{g}" contype="0" conaffinity="0" density="0" group="1"/>' for g in geoms]
    mjcf += ['    </body>', '  </worldbody>', '</mujoco>']
    (model / f'{name}.xml').write_text('\n'.join(mjcf) + '\n', encoding='ascii', newline='\n')
    look = {'schema': LOOK_SCHEMA, 'object': name, 'materials': look_materials, 'assign': assign}
    look_path = out_dir / LOOK_DIR / f'{name}.json'
    look_path.parent.mkdir(parents=True, exist_ok=True)
    look_path.write_text(_json(look), encoding='ascii', newline='\n')
    normalize_look(json.loads(look_path.read_text(encoding='ascii')), name, scene_root=out_dir)  # self-check
    report = {'schema': REPORT_SCHEMA, 'importer': IMPORTER,
              'source': {'file': src.name, 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'format': suffix[1:]},
              'options': {'name': name, 'scale': float(scale), 'up': up, 'max_texture': max_texture},
              'outputs': {'mjcf': f'{name}/{name}.xml', 'look': (LOOK_DIR / f'{name}.json').as_posix(),
                          'meshes': [f'{name}/meshes/{g}.obj' for g in geoms]},
              'counts': {**counts, 'materials': len(geoms), 'triangles': int(triangles), 'vertices': int(vertices_total)},
              'bbox_m': {'min': _round(lo.tolist()), 'max': _round(hi.tolist())},
              'materials': _round(report_materials), 'warnings': warnings}
    (out_dir / f'{name}.import-report.json').write_text(_json(report), encoding='ascii', newline='\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m ars.world.assets.build.gltf_import', description=__doc__.split('\n')[0])
    parser.add_argument('src')
    parser.add_argument('--out', required=True, help='empty output directory (scene-root shaped)')
    parser.add_argument('--name', required=True, help='object/model name')
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--up', choices=UP_AXES, default=None, help='source up axis for OBJ/PLY/STL/OFF (default +Z)')
    parser.add_argument('--max-texture', type=int, default=2048, help='longest texture side in pixels (0: keep)')
    args = parser.parse_args(argv)
    try:
        report = import_asset(args.src, args.out, name=args.name, scale=args.scale, up=args.up, max_texture=args.max_texture)
    except AssetImportError as exc:
        print(f'import failed: {exc}', file=sys.stderr)
        return 2
    print(json.dumps({'outputs': report['outputs'], 'counts': report['counts'], 'warnings': report['warnings']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
