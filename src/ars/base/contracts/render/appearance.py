"""Renderer appearance profile (``ars.render-appearance.v2``): looks only, never physics.

A worker renders a scene with ``compose_appearance``: the default stage, the scene's ``lighting`` and look files,
and a profile selected by the ``ARS_RENDER_APPEARANCE`` environment variable (a JSON file path), if any.
Renderers that model materials and lights (Nyx, OVRTX) apply it; others ignore it. Shape
rules match Newton shape labels (``<instance>/<model>/worldbody/<bodies>/<geom>``, ``ground``)
with shell globs; the first matching rule wins. Relative file paths resolve against the
profile's directory. Lengths are metres in world Z-up; angles are degrees. The environment map's orientation and
``rotation_deg`` follow ``base.contracts.world_frame`` (Blender's world convention).

The material model is renderer-neutral and named after glTF 2.0 (with its KHR extensions); the
table in base/contracts/README.md maps each field to Blender's Principled BSDF. Colour factors are
linear RGB. A texture slot fixes its colour space: base colour and emission textures are sRGB,
ORM / occlusion / normal textures are linear; normal maps follow glTF (OpenGL, +Y).

Photometric units, the same for every renderer: directional lights in lux, spot/point lights in candela, area
lights in lumen (a one-sided Lambertian panel: luminance = intensity_lm / (pi * area)), emission luminance in nit = emission_color * emission_strength * LM_PER_W (emission_strength is W-based as
Blender's Emission Strength and KHR_materials_emissive_strength). ``view.exposure_ev`` is an exposure offset
(+1 = twice as bright) from the ARS reference exposure EV100 = log2(1.2) (f/4, 1/24 s, ISO 32000):
linear pixel = L[nit] / (1.2 * 2**(EV100 - exposure_ev)), so display white (linear 1) is 1.44 nit at offset 0.
"""
import math
from pathlib import Path

from ars.base.contracts.validate import number, object_fields, read_json, vector

APPEARANCE_SCHEMA = 'ars.render-appearance.v2'
APPEARANCE_ENV = 'ARS_RENDER_APPEARANCE'
TONE_MAPPERS = ('Reinhard', 'ACES_1_3', 'Neutral', 'Off')
UV_PROJECTIONS = ('planar_xy', 'planar_xz', 'planar_yz')
TEXTURE_PROJECTIONS = ('mesh',) + UV_PROJECTIONS
ALPHA_MODES = ('opaque', 'mask', 'blend')
AREA_SHAPES = ('rectangle', 'ellipse')
LM_PER_W = 683.  # luminous efficacy used to turn emission strength (W-based, as Blender) into photometric units
# Texture slots and their fixed colour spaces (not user-selectable on purpose).
TEXTURE_SLOTS = {'base_color_texture': 'srgb', 'emission_texture': 'srgb', 'orm_texture': 'linear',
                 'occlusion_texture': 'linear', 'normal_texture': 'linear'}
_UNIT = ('alpha', 'metallic', 'roughness', 'alpha_cutoff', 'occlusion_strength', 'transmission', 'clearcoat',
         'clearcoat_roughness', 'sheen_roughness', 'specular', 'anisotropy', 'ir_albedo')
_NONNEGATIVE = ('emission_strength', 'thickness', 'normal_scale')
_COLOURS = ('emission_color', 'attenuation_color', 'sheen_color', 'specular_color')
MATERIAL_FIELDS = ('base_color', 'alpha', 'metallic', 'roughness', 'emission_color', 'emission_strength', 'alpha_mode',
                   'alpha_cutoff', 'double_sided', 'normal_scale', 'occlusion_strength', 'transmission', 'ior', 'thickness',
                   'attenuation_color', 'attenuation_distance', 'clearcoat', 'clearcoat_roughness', 'sheen_color',
                   'sheen_roughness', 'specular', 'specular_color', 'anisotropy', 'anisotropy_rotation_deg',
                   'extensions', 'ir_albedo') + tuple(TEXTURE_SLOTS)
_MAX_EXTENSION_BYTES = 64 * 1024


def _exact(value, required, optional, where):
    object_fields(value, required | optional, where)
    missing = required - set(value)
    if missing:
        raise ValueError(f'{where}: missing fields {sorted(missing)}')


def _unit_interval(value, name):
    value = number(value, name)
    if not 0. <= value <= 1.:
        raise ValueError(f'{name}: expected a value in [0,1]')
    return value


def _colour(value, name):
    rgb = vector(value, 3, name)
    if any(c < 0. for c in rgb):
        raise ValueError(f'{name}: components must be nonnegative')
    return rgb


def _file(value, base, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name}: expected a file path')
    path = Path(value)
    path = (path if path.is_absolute() else Path(base) / path).resolve()
    if not path.is_file():
        raise ValueError(f'{name}: file not found: {path}')
    return str(path)


def _direction(value, name):
    d = vector(value, 3, name)
    n = math.sqrt(sum(c * c for c in d))
    if n < 1e-9:
        raise ValueError(f'{name}: direction must be nonzero')
    # A unit direction is kept as given: dividing it by its rounded norm again can move it by an ulp, and the worker
    # loads the written definition again, so the scene identity needs this to be a fixed point.
    return d if abs(n - 1.) < 1e-12 else tuple(c / n for c in d)


def _light(value, where):
    kind = value.get('type') if isinstance(value, dict) else None
    if kind == 'spot':
        _exact(value, {'type', 'position', 'direction', 'inner_deg', 'outer_deg', 'range', 'color', 'intensity_cd'}, set(), where)
        inner, outer = number(value['inner_deg'], 'inner_deg', positive=True), number(value['outer_deg'], 'outer_deg', positive=True)
        if not inner <= outer < 180.:
            raise ValueError(f'{where}: need inner_deg <= outer_deg < 180')
        return dict(type='spot', position=vector(value['position'], 3, 'position'), direction=_direction(value['direction'], 'direction'),
                    inner_deg=inner, outer_deg=outer, range=number(value['range'], 'range', positive=True),
                    color=_colour(value['color'], 'color'), intensity_cd=number(value['intensity_cd'], 'intensity_cd', nonnegative=True))
    if kind == 'directional':
        _exact(value, {'type', 'direction', 'color', 'intensity_lux'}, {'angular_diameter_deg'}, where)
        angle = number(value.get('angular_diameter_deg', 0.), 'angular_diameter_deg', nonnegative=True)
        if angle >= 180.:
            raise ValueError(f'{where}: angular_diameter_deg must be in [0, 180)')
        return dict(type='directional', direction=_direction(value['direction'], 'direction'), color=_colour(value['color'], 'color'),
                    intensity_lux=number(value['intensity_lux'], 'intensity_lux', nonnegative=True),
                    angular_diameter_deg=angle)
    if kind == 'point':
        _exact(value, {'type', 'position', 'range', 'color', 'intensity_cd'}, set(), where)
        return dict(type='point', position=vector(value['position'], 3, 'position'), range=number(value['range'], 'range', positive=True),
                    color=_colour(value['color'], 'color'), intensity_cd=number(value['intensity_cd'], 'intensity_cd', nonnegative=True))
    if kind == 'area':
        _exact(value, {'type', 'position', 'size', 'color', 'intensity_lm'},
               {'size_y', 'shape', 'quaternion', 'camera_visible'}, where)
        shape = value.get('shape', 'rectangle')
        if shape not in AREA_SHAPES:
            raise ValueError(f'{where}: shape must be one of {AREA_SHAPES}')
        camera_visible = value.get('camera_visible', True)
        if type(camera_visible) is not bool:
            raise ValueError(f'{where}: camera_visible must be a boolean')
        size = number(value['size'], 'size', positive=True)
        return dict(type='area', position=vector(value['position'], 3, 'position'), shape=shape, size=size,
                    size_y=number(value.get('size_y', size), 'size_y', positive=True),
                    quaternion=_quaternion(value.get('quaternion', (0., 0., 0., 1.)), 'quaternion'),
                    color=_colour(value['color'], 'color'),
                    intensity_lm=number(value['intensity_lm'], 'intensity_lm', nonnegative=True),
                    camera_visible=camera_visible)
    raise ValueError(f'{where}: light type must be spot, point, directional or area')


def _quaternion(value, name):
    q = vector(value, 4, name)
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-9:
        raise ValueError(f'{name}: quaternion must be nonzero')
    return q if abs(n - 1.) < 1e-12 else tuple(c / n for c in q)


def quaternion_matrix(q):
    """Rotation matrix (rows, column-vector convention) of a unit quaternion (x, y, z, w)."""
    x, y, z, w = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))


def area_light_mesh(light, segments=32):
    """World-space emitter of an ``area`` light: (vertices, triangles, area m^2, luminance nit).

    The panel lies in its local XY plane (``size`` along local X, ``size_y`` along local Y), centred on ``position``
    and turned by ``quaternion`` (x, y, z, w). It emits from its front only, along local -Z (Blender's area light
    convention), so the identity quaternion faces straight down. A rectangle is 4 triangles around its centre, an
    ellipse a fan of ``segments``. A one-sided Lambertian emitter of flux intensity_lm has luminance
    intensity_lm / (pi * area)."""
    sx, sy = light['size'], light['size_y']
    if light['shape'] == 'rectangle':
        outline, area = [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)], sx * sy
    else:
        outline = [(sx / 2 * math.cos(a), sy / 2 * math.sin(a)) for a in (2 * math.pi * i / segments for i in range(segments))]
        area = math.pi * sx * sy / 4
    rot = quaternion_matrix(light['quaternion'])
    vertices = [tuple(p + r[0] * u + r[1] * v for p, r in zip(light['position'], rot)) for u, v in [(0., 0.), *outline]]
    n = len(outline)
    # Winding (0, i+1, i) is clockwise seen from local +Z: the front face (and the emission) points along local -Z.
    triangles = [(0, 1 + (i + 1) % n, 1 + i) for i in range(n)]
    return vertices, triangles, area, light['intensity_lm'] / (math.pi * area)


def _planar_texture(value, resolve, where):
    """Planar projection with a metric size."""
    _exact(value, {'path', 'projection', 'size'}, {'offset'}, where)
    if value['projection'] not in UV_PROJECTIONS:
        raise ValueError(f'{where}: projection must be one of {UV_PROJECTIONS}')
    return dict(path=resolve(value['path'], where + '.path'), projection=value['projection'],
                size=vector(value['size'], 2, where + '.size', positive=True),
                offset=vector(value.get('offset', [.5, .5]), 2, where + '.offset'))


def _texture(value, resolve, where):
    """``projection: mesh`` uses the mesh's own UVs (optional glTF KHR_texture_transform), or a planar
    projection with metric ``size``."""
    if not isinstance(value, dict):
        raise ValueError(f'{where}: expected an object')
    projection = value.get('projection', 'mesh')
    if projection != 'mesh':
        return _planar_texture(value, resolve, where)
    _exact(value, {'path'}, {'projection', 'texcoord', 'transform'}, where)
    result = dict(path=resolve(value['path'], where + '.path'), projection='mesh')
    texcoord = value.get('texcoord', 0)
    if type(texcoord) is not int or texcoord < 0:
        raise ValueError(f'{where}.texcoord: expected a nonnegative integer UV set index')
    result['texcoord'] = texcoord
    if 'transform' in value:
        t = value['transform']
        _exact(t, set(), {'offset', 'scale', 'rotation_deg'}, where + '.transform')
        result['transform'] = dict(offset=vector(t.get('offset', [0., 0.]), 2, where + '.transform.offset'),
                                   scale=vector(t.get('scale', [1., 1.]), 2, where + '.transform.scale'),
                                   rotation_deg=number(t.get('rotation_deg', 0.), where + '.transform.rotation_deg'))
    return result


def _extensions(value, where):
    """Verbatim JSON of material data no field models (e.g. glTF extensions); kept, never interpreted."""
    import json
    if not isinstance(value, dict):
        raise ValueError(f'{where}: expected an object')
    try:
        text = json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{where}: not plain JSON ({exc})') from None
    if len(text.encode()) > _MAX_EXTENSION_BYTES:
        raise ValueError(f'{where}: larger than {_MAX_EXTENSION_BYTES} bytes')
    return json.loads(text)


def material_fields(value, resolve, where, *, required=frozenset(), extra=frozenset()):
    """Validated material fields of ``value`` (shared by appearance rules and scene-recon look v2 materials).

    ``resolve(path, name)`` turns a texture path into the stored path (it checks existence and containment). Keys in
    ``extra`` are allowed and copied unchanged; ``required`` keys must be present."""
    _exact(value, set(required), set(MATERIAL_FIELDS) | set(extra), where)
    out = {k: value[k] for k in extra if k in value}
    if 'base_color' in value:
        out['base_color'] = tuple(_unit_interval(c, f'{where}.base_color') for c in vector(value['base_color'], 3, f'{where}.base_color'))
    for key in _UNIT:
        if key in value:
            out[key] = _unit_interval(value[key], f'{where}.{key}')
    for key in _NONNEGATIVE:
        if key in value:
            out[key] = number(value[key], f'{where}.{key}', nonnegative=True)
    for key in _COLOURS:
        if key in value:
            out[key] = _colour(value[key], f'{where}.{key}')
    if 'ior' in value:
        out['ior'] = number(value['ior'], f'{where}.ior')
        if out['ior'] < 1.:
            raise ValueError(f'{where}.ior: expected a value >= 1')
    if 'attenuation_distance' in value:
        out['attenuation_distance'] = number(value['attenuation_distance'], f'{where}.attenuation_distance', positive=True)
    if 'anisotropy_rotation_deg' in value:
        out['anisotropy_rotation_deg'] = number(value['anisotropy_rotation_deg'], f'{where}.anisotropy_rotation_deg')
    if 'alpha_mode' in value:
        if value['alpha_mode'] not in ALPHA_MODES:
            raise ValueError(f'{where}.alpha_mode: expected one of {ALPHA_MODES}')
        out['alpha_mode'] = value['alpha_mode']
    if 'double_sided' in value:
        if type(value['double_sided']) is not bool:
            raise ValueError(f'{where}: double_sided must be a boolean')
        out['double_sided'] = value['double_sided']
    for slot in TEXTURE_SLOTS:
        if slot in value:
            out[slot] = _texture(value[slot], resolve, f'{where}.{slot}')
    mappings = {repr(sorted((k, v) for k, v in out[s].items() if k != 'path')) for s in TEXTURE_SLOTS if s in out}
    if len(mappings) > 1:
        # One material is drawn with one set of texture coordinates.
        raise ValueError(f'{where}: all textures of a material need the same projection, size/offset, texcoord and transform')
    if 'extensions' in value:
        out['extensions'] = _extensions(value['extensions'], f'{where}.extensions')
    return out


def _shapes(value, where):
    if not isinstance(value, dict) or not isinstance(value.get('shapes'), str) or not value['shapes']:
        raise ValueError(f'{where}: shapes must be a nonempty glob')
    return value['shapes']


def validate_appearance(value, base='.'):
    """Normalized profile with absolute file paths; raises ValueError on any unknown or invalid field."""
    if not isinstance(value, dict) or value.get('schema') != APPEARANCE_SCHEMA:
        found = value.get('schema') if isinstance(value, dict) else None
        if found == 'ars.render-appearance.v1':
            raise ValueError('render appearance v1 is no longer read: write ars.render-appearance.v2 (materials use '
                             'base_color / base_color_texture / emission_color + emission_strength; tone_mapper moves '
                             'from environment to view; base/contracts/render/README.md)')
        raise ValueError(f'unsupported render appearance schema {found!r}; expected {APPEARANCE_SCHEMA}')
    _exact(value, {'schema'}, {'environment', 'key_light', 'lights', 'materials', 'view'}, 'render appearance')
    resolve = lambda path, name: _file(path, base, name)
    result = dict(schema=APPEARANCE_SCHEMA, environment=None, key_light=True, lights=[], materials=[], view=None)
    if 'environment' in value:
        env = value['environment']
        _exact(env, {'hdr'}, {'multiplier', 'rotation_deg'}, 'environment')
        result['environment'] = dict(hdr=_file(env['hdr'], base, 'environment.hdr'),
                                     multiplier=number(env.get('multiplier', 1.), 'multiplier', nonnegative=True),
                                     rotation_deg=number(env.get('rotation_deg', 0.), 'rotation_deg'))
    tone, exposure = None, 0.
    if 'view' in value:
        view = value['view']
        _exact(view, set(), {'tone_mapper', 'exposure_ev'}, 'view')
        tone = view.get('tone_mapper')
        exposure = number(view.get('exposure_ev', 0.), 'view.exposure_ev')
    if tone is not None and tone not in TONE_MAPPERS:
        raise ValueError(f'tone_mapper must be one of {TONE_MAPPERS}')
    # Default tone mapper: Neutral (keeps material colours; ACES_1_3 adds saturation and bleaches highlights).
    result['view'] = dict(tone_mapper=tone or 'Neutral', exposure_ev=exposure)
    if 'key_light' in value:
        if type(value['key_light']) is not bool:
            raise ValueError('key_light must be a boolean')
        result['key_light'] = value['key_light']
    parse_material = lambda v, i: dict(shapes=_shapes(v, f'materials[{i}]'),
                                       **material_fields(v, resolve, f'materials[{i}]', required={'shapes'}))
    lights = value.get('lights', [])
    if not isinstance(lights, list):
        raise ValueError('lights: expected a list')
    result['lights'] = [_light(row, f'lights[{i}]') for i, row in enumerate(lights)]
    materials = value.get('materials', [])
    if not isinstance(materials, list):  # no count cap: renderers give each shape its first matching rule (T32: 452)
        raise ValueError('materials: expected a list')
    result['materials'] = [parse_material(row, i) for i, row in enumerate(materials)]
    return result


# Defaults a renderer applies to fields neither the rule nor the mesh gives (base/contracts/README.md).
DEFAULTS = dict(alpha=1., metallic=0., roughness=.6, emission_color=(0., 0., 0.), emission_strength=0.,
                alpha_mode='opaque', alpha_cutoff=.5, double_sided=False, normal_scale=1., occlusion_strength=1.,
                transmission=0., ior=1.5)


def effective_material(rule, shape_color, mesh=None):
    """The material a renderer draws for one shape: ``DEFAULTS``, then the shape colour, then the mesh's own
    material, then the rule (field by field).

    All slots share one mapping. A rule with textures replaces the source slots together.
    An OBJ mesh texture with no explicit base colour factor is multiplied by white."""
    rule, mesh = rule or {}, mesh or {}
    out = dict(DEFAULTS)
    out['base_color'] = tuple(float(c) for c in shape_color[:3])
    out.update({k: v for k, v in mesh.items() if k not in TEXTURE_SLOTS})
    if not rule.keys() & TEXTURE_SLOTS.keys():
        out.update({slot: mesh[slot] for slot in TEXTURE_SLOTS if slot in mesh})
        if 'base_color_texture' in mesh:
            out['base_color'] = mesh.get('base_color', (1., 1., 1.))
    out.update({k: v for k, v in rule.items() if k != 'shapes'})
    return out


def uv_transform(transform):
    """2x3 matrix applying a glTF KHR_texture_transform (offset, scale, rotation) to OBJ-convention UVs (v up).

    glTF defines the transform with v down: v_gltf = 1 - v_obj, uv' = offset + R(rotation) (scale * uv)."""
    (ox, oy), (sx, sy) = transform.get('offset', (0., 0.)), transform.get('scale', (1., 1.))
    r = math.radians(transform.get('rotation_deg', 0.))
    c, s = math.cos(r), math.sin(r)
    # glTF space: u'_g = a u_g + b v_g + e, v'_g = d u_g + f v_g + g with v_g = 1 - v; back with v' = 1 - v'_g.
    a, b, e, d, f, g = c * sx, s * sy, ox, -s * sx, c * sy, oy
    return ((a, -b, b + e), (-d, f, 1. - f - g))


def load_appearance(path):
    path = Path(path).resolve()
    return validate_appearance(read_json(path), path.parent)


def material_for(profile, label):
    """First material rule whose glob matches the shape label, or None."""
    from fnmatch import fnmatchcase
    import warnings
    for rule in (profile or {}).get('materials', ()):
        pattern = rule['shapes']
        if fnmatchcase(label, pattern):
            owner, slash, _ = label.partition('/')
            scope = pattern.partition('/')[0]
            if slash and pattern != '*' and any(c in scope for c in '*?['):
                warnings.warn(f"appearance glob {pattern!r} reaches into instance {owner!r}; "
                              f"use {owner + '/*'!r} to select it explicitly", stacklevel=2)
            return rule
    return None


# The lighting part of a profile. A scene sets these in scene.json `lighting` (render-only, never physics); every
# renderer of the scene draws with them (compose_appearance), so the editor viewport, Nyx designated cameras and
# recording renders agree.
LIGHTING_FIELDS = ('environment', 'key_light', 'lights', 'view')


def validate_lighting(value, base='.'):
    """A scene's ``lighting``: the profile fields LIGHTING_FIELDS with the same meaning and limits, each optional.
    Returns only the given fields, normalized (environment.hdr absolute; an omitted view.tone_mapper stays None)."""
    object_fields(value, LIGHTING_FIELDS, 'lighting')
    profile = validate_appearance({'schema': APPEARANCE_SCHEMA, **value}, base)
    out = {key: profile[key] for key in LIGHTING_FIELDS if key in value}
    if 'view' in value:
        out['view'] = dict(tone_mapper=value['view'].get('tone_mapper'), exposure_ev=profile['view']['exposure_ev'])
    return out


def compose_appearance(stage, *, lighting=None, looks=(), profile=None, profile_lighting=()):
    """The effective profile a scene renders with (world.render.registry.appearance builds the inputs).

    Lighting: the default ``stage``'s, replaced field by field by the scene's ``lighting`` (validate_lighting; a view
    without tone_mapper keeps the stage's), then by the fields a selected ``profile`` sets itself
    (``profile_lighting``: an experiment override). Materials, first match wins: the selected profile's, the
    scene's look rules (``looks``, base.contracts.render.look.scene_rules), then the stage's (its floor)."""
    out = {key: stage[key] for key in LIGHTING_FIELDS}
    for key, value in (lighting or {}).items():
        out[key] = dict(out['view'], **{k: v for k, v in value.items() if v is not None}) if key == 'view' else value
    for key in profile_lighting:
        out[key] = profile[key]
    return dict(schema=APPEARANCE_SCHEMA, **out, materials=[*(profile or {}).get('materials', ()), *looks,
                                                            *stage['materials']])
