"""Stain shapes of a contaminated surface: `mask: {shapes: [...], plane?, projection?, side?, anchor?, background?}` (capability 3.1).

Flat sprays onto facing texels visible from side + (xy: +z, xz: +y, yz: +x) or -; slanted faces foreshorten.
Surface casts an anchor ray from that side and measures geodesic radius in metres in projected tangent directions.
Decals wrap over edges and cylinders, stopping at unreachable texels and normals over 120 degrees away.
On a flat face the modes agree. Background covers every live texel; shapes combine by maximum level.
Coverage is the sum of texel area times level. Shape kinds:
disc {center, radius}, ellipse {center, radii [a, b], angle?}, rect {center, size [w, h], angle?},
ring {center, radius, width}, streak {points [[u, v], ...] (two or more), width}, polygon {points (three or more)},
blob {center, radius, roughness? 0..1, lobes? 3..12, seed?}: an irregular patch,
scatter {bounds [[u0, v0], [u1, v1]], count, radius, seed?}: `count` dots placed at random inside the bounds.
ars.world.physics.effects.common.wiping.stain_shapes rasterises a mask (texels resolve the narrowest feature, 2 mm to 1 cm) and draws random
variants from ranges (task generation)."""
from numbers import Real
import math
import random


BLOB_POINTS = 64

PLANES = ('xy', 'xz', 'yz')
KINDS = {
    'disc': ('center', 'radius'),
    'ellipse': ('center', 'radii'),
    'rect': ('center', 'size'),
    'ring': ('center', 'radius', 'width'),
    'streak': ('points', 'width'),
    'polygon': ('points',),
    'blob': ('center', 'radius'),
    'scatter': ('bounds', 'count', 'radius'),
}
OPTIONAL = {'ellipse': ('angle',), 'rect': ('angle',), 'blob': ('roughness', 'lobes', 'seed'), 'scatter': ('seed',)}
COMMON = ('kind', 'level', 'edge')
MAX_SHAPES = 256
MAX_SCATTER = 400


def _num(value, name, lo=None, hi=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or value != value or value in (float('inf'), float('-inf')):
        raise ValueError(f'stain shape: {name} must be a finite number')
    if positive and value <= 0 or lo is not None and value < lo or hi is not None and value > hi:
        raise ValueError(f'stain shape: {name} out of range')
    return float(value)


def _pair(value, name, positive=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'stain shape: {name} must be [u, v]')
    return [_num(v, name, positive=positive) for v in value]


def _points(value, name, least):
    if not isinstance(value, (list, tuple)) or len(value) < least:
        raise ValueError(f'stain shape: {name} needs at least {least} [u, v] points')
    return [_pair(p, name) for p in value]


def validate_shape(shape):
    """One shape, checked and with defaults filled in (level 1, edge 0)."""
    if not isinstance(shape, dict) or shape.get('kind') not in KINDS:
        raise ValueError(f'stain shape: kind must be one of {sorted(KINDS)}')
    kind = shape['kind']
    allowed = set(COMMON) | set(KINDS[kind]) | set(OPTIONAL.get(kind, ()))
    extra, missing = set(shape) - allowed, set(KINDS[kind]) - set(shape)
    if extra or missing:
        raise ValueError(f'stain shape {kind}: unknown {sorted(extra)} missing {sorted(missing)}')
    out = {'kind': kind, 'level': _num(shape.get('level', 1.), 'level', 0., 1.),
           'edge': _num(shape.get('edge', 0.), 'edge', 0.)}
    for key in (*KINDS[kind], *OPTIONAL.get(kind, ())):
        if key not in shape:
            continue
        v = shape[key]
        if key == 'center':
            out[key] = _pair(v, key)
        elif key in ('radii', 'size'):
            out[key] = _pair(v, key, positive=True)
        elif key == 'points':
            out[key] = _points(v, key, 2 if kind == 'streak' else 3)
        elif key == 'bounds':
            lo, hi = _points(v, key, 2)[:2]
            if len(v) != 2 or lo[0] >= hi[0] or lo[1] >= hi[1]:
                raise ValueError('stain shape: bounds must be [[u0, v0], [u1, v1]] with u0 < u1 and v0 < v1')
            out[key] = [lo, hi]
        elif key in ('count', 'lobes', 'seed'):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f'stain shape: {key} must be an integer')
            bounds = {'count': (1, MAX_SCATTER), 'lobes': (3, 12), 'seed': (0, 2 ** 63 - 1)}[key]
            if not bounds[0] <= v <= bounds[1]:
                raise ValueError(f'stain shape: {key} must be in {list(bounds)}')
            out[key] = v
        elif key == 'roughness':
            out[key] = _num(v, key, 0., 1.)
        elif key == 'angle':
            out[key] = _num(v, key)
        else:  # radius, width
            out[key] = _num(v, key, positive=True)
    return out


def blob_outline(shape):
    """The closed outline of a blob: a radius modulated by `lobes` random sines (`roughness` of the radius)."""
    rng = random.Random(shape.get('seed', 0))
    lobes, rough = shape.get('lobes', 5), shape.get('roughness', .35)
    terms = [(k, rng.uniform(-1, 1) / k, rng.uniform(0, 2 * math.pi)) for k in range(2, lobes + 2)]
    norm = sum(abs(a) for _, a, _ in terms) or 1.
    out = []
    for i in range(BLOB_POINTS):
        th = 2 * math.pi * i / BLOB_POINTS
        r = shape['radius'] * (1 + rough * sum(a * math.sin(k * th + ph) for k, a, ph in terms) / norm)
        out.append([shape['center'][0] + r * math.cos(th), shape['center'][1] + r * math.sin(th)])
    return out


def scatter_centers(shape):
    """The dot centres of a scatter shape (seeded, inside its bounds)."""
    rng = random.Random(shape.get('seed', 0))
    (u0, v0), (u1, v1) = shape['bounds']
    return [[rng.uniform(u0, u1), rng.uniform(v0, v1)] for _ in range(shape['count'])]


def shape_bounds(shape):
    """Axis-aligned bounds of the shape, including the soft edge in local metres."""
    kind = shape['kind']
    edge = shape.get('edge', 0.) / 2
    if kind in ('rect', 'ellipse'):
        angle = shape.get('angle', 0.)
        c, s = abs(math.cos(angle)), abs(math.sin(angle))
        if kind == 'ellipse':
            a, b = shape['radii']
            scale = 1 + edge / min(a, b)
            extent = (math.hypot(c*a, s*b)*scale, math.hypot(s*a, c*b)*scale)
        else:
            a, b = (v/2 + edge for v in shape['size'])
            extent = (c*a+s*b, s*a+c*b)
        center = shape['center']
        return ([v-e for v, e in zip(center, extent)], [v+e for v, e in zip(center, extent)])
    if kind in ('disc', 'ring'):
        points = [shape['center']]
        edge += shape['radius'] + shape.get('width', 0.) / 2
    elif kind == 'scatter':
        points = scatter_centers(shape)
        edge += shape['radius']
    elif kind == 'blob':
        points = blob_outline(shape)
    else:
        points = shape['points']
        edge += shape.get('width', 0.) / 2
    return [min(axis)-edge for axis in zip(*points)], [max(axis)+edge for axis in zip(*points)]


def validate_mask(mask):
    """A shape mask with projection defaults, checked and normalised."""
    if not isinstance(mask, dict) or set(mask) - {'shapes', 'plane', 'background', 'projection', 'side', 'anchor'}:
        raise ValueError('stain mask: unknown mask field')
    shapes = mask.get('shapes')
    if not isinstance(shapes, list) or not shapes or len(shapes) > MAX_SHAPES:
        raise ValueError(f'stain mask: shapes must be a list of 1..{MAX_SHAPES} shapes')
    plane = mask.get('plane', 'xy')
    if plane not in PLANES:
        raise ValueError(f'stain mask: plane must be one of {list(PLANES)}')
    projection = mask.get('projection', 'surface')
    side = mask.get('side', '+')
    if projection not in ('flat', 'surface') or side not in ('+', '-'):
        raise ValueError('stain mask: expected projection surface|flat and side +|-')
    shapes = [validate_shape(s) for s in shapes]
    out = dict(shapes=shapes, plane=plane, projection=projection, side=side,
               background=_num(mask.get('background', 0.), 'background', 0., 1.))
    if 'anchor' in mask:
        if projection == 'flat':
            raise ValueError('flat projection cannot have an anchor')
        out['anchor'] = _pair(mask['anchor'], 'anchor')
    elif projection == 'surface':
        lo, hi = zip(*(shape_bounds(s) for s in shapes))
        out['anchor'] = [(min(lows) + max(highs)) / 2 for lows, highs in zip(zip(*lo), zip(*hi))]
    return out
