"""Authored MJCF and Wavefront material fields in ars.render-appearance.v2."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.scene import srgb_to_linear

# https://mujoco.readthedocs.io/en/stable/XMLreference.html#material-layer (mjtTextureRole order).
ROLES = ('user', 'rgb', 'occlusion', 'roughness', 'metallic', 'normal', 'opacity', 'emissive', 'rgba', 'orm')
MTL_MAPS = {'map_Kd': 'rgb', 'norm': 'normal', 'map_Pr': 'roughness', 'map_Pm': 'metallic',
            'map_Ke': 'emissive', 'map_Ns': 'exponent', 'map_d': 'opacity'}


def _material_rows(obj, package):
    """One render shape has one material. Select the material assigned to the OBJ faces."""
    libraries, used = [], set()
    current = None
    with obj.open(encoding='utf-8-sig', errors='replace') as stream:
        for line in stream:
            line = line.lstrip()
            if line.startswith(('f ', 'f\t')):
                used.add(current)
                continue
            if not line.startswith(('mtllib', 'usemtl')):
                continue
            words = line.partition('#')[0].split(None, 1)
            if len(words) != 2:
                continue
            key, value = words[0], words[1].strip()
            if key == 'mtllib':
                libraries.append(obj.parent / value)
            elif key == 'usemtl':
                current = value
    if len(used) != 1:
        return {}
    materials = {}
    for lib in libraries:
        if not lib.resolve().is_relative_to(package) or not lib.is_file():
            continue
        rows = None
        for line in lib.read_text(encoding='utf-8-sig', errors='replace').splitlines():
            words = line.partition('#')[0].split(None, 1)
            if len(words) != 2:
                continue
            key, value = words[0], words[1].strip()
            if key == 'newmtl':
                rows = materials.setdefault(value, {})
            elif rows is not None:
                if key in MTL_MAPS:
                    path = lib.parent / value
                    if path.resolve().is_relative_to(package) and path.is_file():
                        rows[key] = str(path.resolve())
                else:
                    rows[key] = value
    name = used.pop()
    if name is None and len(materials) == 1:
        return next(iter(materials.values()))
    return materials.get(name, {})


def _roughness(exponent):
    # Trimesh SimpleMaterial.to_pbr: perceptual roughness = (2 / (Ns + 2)) ** (1/4).
    # https://github.com/mikedh/trimesh/blob/main/trimesh/visual/material.py
    return (2 / (2 + max(0., exponent))) ** .25


def _orm(layers, exponent, cache):
    from PIL import Image
    channels = []
    for role in ('occlusion', 'roughness', 'metallic'):
        if role in layers:
            with Image.open(layers[role]) as image:
                channels.append(image.getchannel(0))
        elif role == 'roughness' and exponent is not None and 'exponent' in layers:
            # Wavefront map_Ns multiplies Ns before the exponent-to-roughness conversion.
            with Image.open(layers['exponent']) as image:
                channels.append(image.convert('L').point([round(255 * _roughness(exponent * i / 255)) for i in range(256)]))
        else:
            channels.append(None)
    size = tuple(max(c.size[i] for c in channels if c is not None) for i in range(2))
    image = Image.merge('RGB', [c.resize(size, Image.Resampling.BILINEAR) if c is not None else Image.new('L', size, 255)
                                for c in channels])
    return _cached_image(image, cache)


def _cached_image(image, cache):
    digest = hashlib.sha256(repr((image.mode, image.size)).encode() + image.tobytes()).hexdigest()
    path = Path(cache) / (digest + '.png')
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            image.save(temp, format='PNG')
        os.replace(temp.name, path)
    return str(path)


def render_record(material, textures, obj, geom_rgba, size, package, cache):
    """What ARS keeps for one MJCF geom (adapters.newton._render_materials; agent_workflows_verified.scene_tools reads the same):
    ``{fields, size, texrepeat, texuniform}`` plus the colour texture's ``{path, type}``
    (base.contracts.render.mjcf_texture), or None when the geom has neither. ``material``: the geom's
    ``world.assets.mjcf.surface.material_records`` row ({} without one); ``textures``: name -> {path (absolute or None), type}."""
    fields = source_material(material, textures, obj, geom_rgba, package, cache)
    color = material['textures'][1] if material else ''
    if not fields and not color:
        return None
    record = dict(fields=fields, size=list(size), texrepeat=material.get('texrepeat', [1., 1.]),
                  texuniform=bool(material.get('texuniform', False)))
    if color:
        record.update(textures[color])
    return record


def source_material(material, textures, obj, geom_rgba, package, cache):
    """Map effective MJCF attributes, 2d file textures and the OBJ's selected MTL to appearance fields (other MJCF
    textures are left out here; the colour one is handled by base.contracts.render.mjcf_texture).

    MJCF rgba is a display colour (sRGB, which MuJoCo shows unconverted) in robot packs and scene objects alike, so
    the base colour is its linear value; a mesh's MTL ``Kd`` is linear already."""
    fields, layers = {}, {}
    exponent = None
    if obj and Path(obj).suffix.lower() == '.obj':
        rows = _material_rows(Path(obj), package)
        layers.update({role: rows[key] for key, role in MTL_MAPS.items() if key in rows})
        for key, field in (('Pm', 'metallic'), ('Pr', 'roughness'), ('d', 'alpha')):
            if key in rows:
                fields[field] = float(rows[key].split()[-1])
        if 'Kd' in rows and 'rgb' not in layers and not rows['Kd'].startswith(('xyz', 'spectral')):
            rgb = tuple(map(float, rows['Kd'].split()))
            fields['base_color'] = (rgb * 3)[:3]
        if 'Ke' in rows and not rows['Ke'].startswith(('xyz', 'spectral')):
            rgb = tuple(map(float, rows['Ke'].split()))
            fields.update(emission_color=(rgb * 3)[:3], emission_strength=1.)
        if 'Ns' in rows:
            exponent = float(rows['Ns'])
    if material or [float(c) for c in geom_rgba] != list(mjcf_texture.DEFAULT_RGBA):
        rgba = mjcf_texture.rgba(geom_rgba, material['rgba']) if material else geom_rgba
        fields.update(base_color=srgb_to_linear(rgba[:3]),
                      alpha=float(rgba[3]))
    if material:
        for role, name in zip(ROLES, material['textures']):
            if name and textures[name]['type'] == 0 and textures[name]['path']:
                layers[role] = textures[name]['path']
        for field in ('metallic', 'roughness'):
            if material[field] >= 0:
                fields[field] = float(material[field])
        if material['specular'] != .5:
            fields['specular'] = float(material['specular'])
        if material['emission'] > 0:
            fields.update(emission_color=fields['base_color'], emission_strength=float(material['emission']))
        # Phong exponent 128 x shininess (MuJoCo classic renderer); 0.5 is MuJoCo's default and is left unmapped.
        # https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-material-shininess
        if material['shininess'] != .5:
            exponent = 128 * material['shininess']
    if 'roughness' in fields or 'roughness' in layers:
        layers.pop('exponent', None)
    if 'orm' in layers:
        fields.setdefault('roughness', 1.)
        fields.setdefault('metallic', 1.)
    elif 'roughness' in layers or 'metallic' in layers or ('exponent' in layers and exponent is not None):
        layers['orm'] = _orm(layers, exponent, cache)
        if 'roughness' in layers or 'exponent' in layers:
            fields.setdefault('roughness', 1.)
        if 'metallic' in layers:
            fields.setdefault('metallic', 1.)
    if exponent is not None:
        fields.setdefault('roughness', _roughness(exponent))
    if 'opacity' in layers:
        from PIL import Image
        with Image.open(layers['opacity']) as image:
            alpha = image.getchannel(0)
        color = layers.get('rgba') or layers.get('rgb')
        if color:
            with Image.open(color) as image:
                rgba = image.convert('RGBA')
        else:
            rgba = Image.new('RGBA', alpha.size, 'white')
        rgba.putalpha(alpha.resize(rgba.size, Image.Resampling.BILINEAR))
        layers['rgba'] = _cached_image(rgba, cache)
        fields.setdefault('alpha_mode', 'blend')
    if 'emissive' in layers:
        fields.setdefault('emission_color', (1., 1., 1.))
        fields.setdefault('emission_strength', 1.)
    for role, slot in (('rgb', 'base_color'), ('rgba', 'base_color'), ('normal', 'normal'), ('orm', 'orm'),
                       ('emissive', 'emission'), ('occlusion', 'occlusion')):
        if role in layers and not (role == 'occlusion' and 'orm' in layers):
            fields[slot + '_texture'] = {'path': layers[role]}
    return fields

