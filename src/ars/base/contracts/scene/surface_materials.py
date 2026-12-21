"""Surface materials (scene.json ``surface_materials``): one declaration gives shapes their look and their contact.

A row names shapes (``shapes``: a glob over shape labels, or ``<instance>/<geom>``) and a material ``class``. The class
fixes the look (roughness, metallic, a relief pattern drawn as a normal map) and a sliding friction coefficient μ;
``roughness`` and ``relief`` adjust the look, and the world builder derives the shape's friction from the class μ and
them (a rougher or deeper-relief surface grips more). ``friction`` (a number, μ) overrides the derived value.

``regions`` cut one shape into slabs along a shape-local axis (``axis`` x/y/z, ``range`` [lo, hi] in metres), each with
its own material: a rubber band on a smooth handle. The world builder (world.physics.core.builders.surface_materials) splits
the collision geometry into one sub-shape per slab on the same body (label ``<shape>@<region>``, the uncovered slabs
``<shape>@rest<k>``); mass and inertia stay those of the original shape. How a solver turns μ into its own contact
model (torsional and rolling terms, mixing between two shapes) belongs to that solver's builder.

Class μ values are typical dry-contact handbook figures against steel or a robot finger pad, marked ``assumed``.
"""
from fnmatch import fnmatchcase
from pathlib import Path

from ars.base.contracts.validate import identifier, number, object_fields, vector

# The relief normal maps (tileable, tangent space) and the metric tile each is drawn at (planar projection).
RELIEF_ROOT = Path(__file__).resolve().parents[5] / 'content' / 'materials' / 'relief'
RELIEF_TILE = {'knurl': .004, 'weave': .003, 'stipple': .006}

# class -> sliding friction μ at the class roughness and relief, and look.
CLASSES = {
    'rubber': dict(friction=1., roughness=.85, metallic=0., relief=.3, pattern='stipple'),
    'fabric': dict(friction=.6, roughness=.95, metallic=0., relief=.5, pattern='weave'),
    'felt': dict(friction=.5, roughness=1., metallic=0., relief=.2, pattern='weave'),
    'metal': dict(friction=.4, roughness=.35, metallic=1., relief=0., pattern=None),
    'knurled_metal': dict(friction=.7, roughness=.45, metallic=1., relief=.8, pattern='knurl'),
    'polished_metal': dict(friction=.25, roughness=.08, metallic=1., relief=0., pattern=None),
    'wood': dict(friction=.45, roughness=.7, metallic=0., relief=0., pattern=None),
    'plastic': dict(friction=.35, roughness=.4, metallic=0., relief=0., pattern=None),
    'glass': dict(friction=.25, roughness=.05, metallic=0., relief=0., pattern=None),
    'ceramic': dict(friction=.35, roughness=.25, metallic=0., relief=0., pattern=None),
    'concrete': dict(friction=.7, roughness=.95, metallic=0., relief=.3, pattern='stipple'),
    'sandpaper': dict(friction=1.1, roughness=1., metallic=0., relief=.6, pattern='stipple'),
    'ice': dict(friction=.05, roughness=.05, metallic=0., relief=0., pattern=None),
}
AXES = {'x': 0, 'y': 1, 'z': 2}
LOOK_FIELDS = ('class', 'relief', 'roughness', 'metallic', 'base_color', 'friction')


def _unit(value, where):
    value = number(value, where)
    if not 0 <= value <= 1:
        raise ValueError(f'{where}: expected a value in [0, 1]')
    return float(value)


def _material(row, where, parent=None):
    """Resolved look and declared friction μ (None: derived by the builder) of one row (a region inherits its
    parent's fields unless it names a class)."""
    base = {} if parent is None or 'class' in row else {k: parent[k] for k in LOOK_FIELDS if k in parent and k != 'friction'}
    if parent is not None and 'class' not in row and 'friction' in parent and parent.get('friction_source') == 'declared':
        base['friction'] = parent['friction']
    kind = row.get('class', base.get('class'))
    if kind not in CLASSES:
        raise ValueError(f'{where}: class must be one of {sorted(CLASSES)}')
    spec = CLASSES[kind]
    out = {'class': kind}
    out['relief'] = _unit(row.get('relief', base.get('relief', spec['relief'])), where + '.relief')
    out['roughness'] = _unit(row.get('roughness', base.get('roughness', spec['roughness'])), where + '.roughness')
    out['metallic'] = _unit(row.get('metallic', base.get('metallic', spec['metallic'])), where + '.metallic')
    color = row.get('base_color', base.get('base_color'))
    if color is not None:
        out['base_color'] = tuple(_unit(c, where + '.base_color') for c in vector(color, 3, where + '.base_color'))
    out['pattern'] = spec['pattern']
    friction = row.get('friction', base.get('friction'))
    if friction is None:  # the world builder derives it from the class, roughness and relief
        out['friction'], out['friction_source'] = None, 'derived'
    else:
        out['friction'] = float(number(friction, where + '.friction', nonnegative=True))
        out['friction_source'] = 'declared'
    return out


def resolve_surface_materials(rows):
    """Validated ``surface_materials`` rows with each row's (and region's) look and friction resolved."""
    if not isinstance(rows, (list, tuple)):
        raise ValueError('surface_materials: expected a list')
    out = []
    for i, row in enumerate(rows):
        where = f'surface_materials[{i}]'
        object_fields(row, {'shapes', 'regions', *LOOK_FIELDS}, where)
        if not isinstance(row.get('shapes'), str) or not row['shapes']:
            raise ValueError(f'{where}.shapes: expected a nonempty shape label glob')
        if 'class' not in row:
            raise ValueError(f'{where}: class is required')
        resolved = {'shapes': row['shapes'], **_material(row, where)}
        regions = row.get('regions', ())
        if not isinstance(regions, (list, tuple)):
            raise ValueError(f'{where}.regions: expected a list')
        parsed = []
        for j, region in enumerate(regions):
            at = f'{where}.regions[{j}]'
            object_fields(region, {'name', 'axis', 'range', *LOOK_FIELDS}, at)
            identifier(region.get('name'), at + '.name')
            if region['name'].startswith('rest'):
                raise ValueError(f'{at}.name: names starting with "rest" are kept for the uncovered slabs')
            if region.get('axis') not in AXES:
                raise ValueError(f'{at}.axis: expected one of x, y, z')
            lo, hi = vector(region.get('range'), 2, at + '.range')
            if not lo < hi:
                raise ValueError(f'{at}.range: expected lo < hi')
            parsed.append({'name': region['name'], 'axis': region['axis'], 'range': (float(lo), float(hi)),
                           **_material(region, at, resolved)})
        if parsed:
            if len({r['axis'] for r in parsed}) != 1:
                raise ValueError(f'{where}.regions: all regions of a row cut along one axis')
            if len({r['name'] for r in parsed}) != len(parsed):
                raise ValueError(f'{where}.regions: duplicate region name')
            spans = sorted(r['range'] for r in parsed)
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError(f'{where}.regions: ranges overlap')
            resolved['regions'] = tuple(parsed)
        out.append(resolved)
    return tuple(out)


def shape_matches(label, pattern):
    """Whether shape ``label`` matches ``pattern``: a glob over the full label, or over ``<instance>/<leaf>`` (the
    first and last label components) as goal and surface references name object shapes."""
    if fnmatchcase(label, pattern):
        return True
    head, _, tail = label.partition('/')
    return bool(tail) and fnmatchcase(f'{head}/{tail.rsplit("/", 1)[-1]}', pattern)


def material_of(rows, label):
    """The resolved material a shape label gets: the first row whose glob matches it; for a region sub-shape
    (``<shape>@<region>``) that region's material, for an uncovered slab (``@rest<k>``) its row's. None otherwise."""
    base, _, region = label.partition('@')
    for row in rows:
        if shape_matches(base, row['shapes']):
            if region:
                return next((r for r in row.get('regions', ()) if r['name'] == region), row)
            return row
    return None


def look_fields(material, projection='planar_xz'):
    """Render material fields (base.contracts.render.appearance names) of a resolved material: roughness, metallic,
    the declared base colour, and the class relief as a normal map in planar ``projection`` scaled by ``relief``."""
    out = {'roughness': material['roughness'], 'metallic': material['metallic']}
    if 'base_color' in material:
        out['base_color'] = material['base_color']
    pattern = material.get('pattern')
    if pattern and material['relief'] > 0:
        tile = RELIEF_TILE[pattern]
        out['normal_texture'] = {'path': str(RELIEF_ROOT / f'{pattern}.png'), 'projection': projection,
                                 'size': (tile, tile), 'offset': (.5, .5)}
        out['normal_scale'] = material['relief']
    return out
