"""Generated primitive shapes: parametric solids MuJoCo has no geom type for (cone, frustum, torus, tube, cup,
hemisphere, wedge, rounded box, regular prism), as a watertight visual mesh plus convex collision pieces.

``shape(kind, params)`` returns a ``Shape``: ``visual`` (trimesh, watertight, outward normals), ``pieces`` (convex
trimeshes whose union covers ``visual``) and ``convex`` (``pieces`` is ``[visual]``). Parameters are SI (metres); the
shape frame has its axis on +Z and its origin at the centre of its bounding box, like MuJoCo's cylinder and box (a
prism with an odd number of sides: on its axis, half way up).

Collision: a convex shape is one convex mesh, the visual mesh itself. A non-convex one (torus, tube, cup) is cut into
``pieces`` equal sectors around the axis, each the convex hull of the visual vertices of its sector, so the pieces
contain the visual exactly and overshoot only on the inside of each sector (the chord across the inner arc, at most
15 % of the wall or tube thickness with the default piece count, at least 8 pieces). The cup adds one convex bottom disc.

Plain numpy + trimesh (``trimesh.creation.revolve`` / ``cylinder`` and ``convex_hull``); no decomposition library.
"""
from dataclasses import dataclass
import math

SEGMENTS = 48             # facets around the axis (visual and convex pieces); 0.3 % volume below the true circle
SEGMENT_RANGE = (8, 128)
TUBE_SEGMENTS = 24        # facets around a torus tube
LATITUDES = 12            # rings over a hemisphere's quarter circle
CORNER_STEPS = 4          # facets over a rounded box edge's quarter circle
PIECE_RANGE = (8, 32)
FILL_SHARE = .15          # auto piece count: inner chord fill at most this share of the wall / tube thickness
SIDE_RANGE = (3, 64)

# kind -> (required parameters, optional parameters, convex, one-line description). Lengths are metres.
SHAPES = {
    'cone': ({'radius', 'height'}, {'segments'}, True, 'base radius, height; base down at -height/2'),
    'frustum': ({'radius_bottom', 'radius_top', 'height'}, {'segments'}, True, 'truncated cone'),
    'hemisphere': ({'radius'}, {'segments'}, True, 'solid half ball, flat face down at -radius/2'),
    'wedge': ({'half_extents'}, set(), True, 'ramp: right-triangle prism in its box, slope rising along +x'),
    'rounded_box': ({'half_extents', 'radius'}, set(), True, 'box with edges and corners rounded by radius'),
    'prism': ({'sides', 'radius', 'height'}, set(), True, 'regular polygon prism, circumradius, a vertex on +x'),
    'torus': ({'radius', 'tube_radius'}, {'segments', 'pieces'}, False, 'donut: axis-to-tube-centre radius, tube radius'),
    'tube': ({'radius', 'inner_radius', 'height'}, {'segments', 'pieces'}, False, 'hollow cylinder / ring, open ends'),
    'cup': ({'radius', 'height', 'wall', 'bottom'}, {'segments', 'pieces'}, False,
            'open-top cylinder: outer radius, wall and bottom thickness'),
}


class ShapeError(ValueError):
    """Parameters that do not describe the shape."""


@dataclass(frozen=True)
class Shape:
    kind: str
    visual: object
    pieces: tuple
    convex: bool


def _length(params, key):
    value = params[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1e3:
        raise ShapeError(f'{key} must be a positive length in metres')
    return float(value)


def _count(params, key, default, bounds):
    value = params.get(key, default)
    if type(value) is not int or not bounds[0] <= value <= bounds[1]:
        raise ShapeError(f'{key} must be an integer {bounds[0]}..{bounds[1]}')
    return value


def _half_extents(params):
    value = params['half_extents']
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1e3 for v in value):
        raise ShapeError('half_extents must be 3 positive half lengths in metres')
    return [float(v) for v in value]


def _revolve(profile, segments):
    """Solid of revolution of a closed counter-clockwise (r, z) polygon (points on the axis allowed)."""
    import trimesh
    mesh = trimesh.creation.revolve(list(profile) + [profile[0]], sections=segments)
    return _solid(mesh)


def _solid(mesh):
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _hull(points):
    import numpy as np
    import trimesh
    return trimesh.Trimesh(vertices=np.asarray(points, dtype=np.float64)).convex_hull


def _sectors(profile, segments, count):
    """``count`` convex hulls, each of the revolved ``profile`` vertices over one sector (segments // count facets)."""
    import numpy as np
    step = segments // count
    r, z = np.asarray(profile, dtype=np.float64).T
    pieces = []
    for k in range(count):
        theta = 2 * math.pi * np.arange(k * step, (k + 1) * step + 1) / segments
        pieces.append(_hull(np.column_stack((np.outer(np.cos(theta), r).ravel(), np.outer(np.sin(theta), r).ravel(),
                                             np.tile(z, len(theta))))))
    return pieces


def _piece_count(params, inner, thickness):
    """The given piece count, or the smallest whose inner chord fill is at most FILL_SHARE of the thickness."""
    if 'pieces' in params:
        return _count(params, 'pieces', None, PIECE_RANGE)
    for count in range(PIECE_RANGE[0], PIECE_RANGE[1] + 1):
        if inner * (1 - math.cos(math.pi / count)) <= FILL_SHARE * thickness:
            return count
    return PIECE_RANGE[1]


def _segments(params, count=1):
    """Facets around the axis: the requested count rounded up to a multiple of the piece count."""
    segments = _count(params, 'segments', SEGMENTS, SEGMENT_RANGE)
    return count * -(-segments // count)


def _circle(radius, steps, start, stop, centre=(0., 0.)):
    return [(centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a))
            for a in (start + (stop - start) * i / steps for i in range(steps + 1))]


def _rounded_box(hx, hy, hz, r):
    """Convex hull of the eight corner octants of a sphere of radius r inset by r from each face."""
    import numpy as np
    angles = np.linspace(0, math.pi / 2, CORNER_STEPS + 1)
    polar, azimuth = np.meshgrid(angles, angles)
    octant = np.column_stack(((np.sin(polar) * np.cos(azimuth)).ravel(), (np.sin(polar) * np.sin(azimuth)).ravel(),
                              np.cos(polar).ravel())) * r
    inset = np.array([hx - r, hy - r, hz - r])
    corners = [octant * signs + inset * signs for signs in
               (np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))]
    return _hull(np.concatenate(corners))


def shape(kind, params):
    """The generated ``Shape`` of ``kind`` from ``params`` (see SHAPES); raises ShapeError for bad parameters."""
    import trimesh
    if kind not in SHAPES:
        raise ShapeError(f'kind must be one of {sorted(SHAPES)}')
    required, optional, convex, _ = SHAPES[kind]
    keys = set(params)
    if not required <= keys <= required | optional:
        raise ShapeError(f'{kind}: required {sorted(required)}, optional {sorted(optional)}; got {sorted(keys)}')
    if kind == 'cone':
        r, h = _length(params, 'radius'), _length(params, 'height')
        visual = _revolve([(0, -h / 2), (r, -h / 2), (0, h / 2)], _segments(params))
    elif kind == 'frustum':
        rb, rt, h = (_length(params, k) for k in ('radius_bottom', 'radius_top', 'height'))
        visual = _revolve([(0, -h / 2), (rb, -h / 2), (rt, h / 2), (0, h / 2)], _segments(params))
    elif kind == 'hemisphere':
        r = _length(params, 'radius')
        arc = _circle(r, LATITUDES, 0, math.pi / 2)
        visual = _revolve([(0, -r / 2)] + [(x, y - r / 2) for x, y in arc[:-1]] + [(0, r / 2)], _segments(params))
    elif kind == 'wedge':
        hx, hy, hz = _half_extents(params)
        visual = _hull([(x, y, z) for y in (-hy, hy) for x, z in ((-hx, -hz), (hx, -hz), (hx, hz))])
    elif kind == 'rounded_box':
        hx, hy, hz = _half_extents(params)
        r = _length(params, 'radius')
        if r > min(hx, hy, hz):
            raise ShapeError('rounded_box radius must not exceed the smallest half extent')
        visual = _rounded_box(hx, hy, hz, r)
    elif kind == 'prism':
        sides = _count(params, 'sides', None, SIDE_RANGE)
        r, h = _length(params, 'radius'), _length(params, 'height')
        visual = _solid(trimesh.creation.cylinder(radius=r, height=h, sections=sides))
    elif kind == 'torus':
        big, small = _length(params, 'radius'), _length(params, 'tube_radius')
        if small >= big:
            raise ShapeError('torus tube_radius must be smaller than radius (no hole otherwise)')
        count = _piece_count(params, big - small, 2 * small)
        segments = _segments(params, count)
        profile = _circle(small, TUBE_SEGMENTS, -math.pi / 2, 3 * math.pi / 2, (big, 0.))[:-1]
        visual, pieces = _revolve(profile, segments), _sectors(profile, segments, count)
    elif kind == 'tube':
        ro, ri, h = (_length(params, k) for k in ('radius', 'inner_radius', 'height'))
        if ri >= ro:
            raise ShapeError('tube inner_radius must be smaller than radius')
        count = _piece_count(params, ri, ro - ri)
        segments = _segments(params, count)
        profile = [(ri, -h / 2), (ro, -h / 2), (ro, h / 2), (ri, h / 2)]
        visual, pieces = _revolve(profile, segments), _sectors(profile, segments, count)
    else:  # cup
        ro, h, wall, bottom = (_length(params, k) for k in ('radius', 'height', 'wall', 'bottom'))
        if wall >= ro or bottom >= h:
            raise ShapeError('cup wall must be smaller than radius and bottom smaller than height')
        ri, floor = ro - wall, bottom - h / 2
        count = _piece_count(params, ri, wall)
        segments = _segments(params, count)
        visual = _revolve([(0, -h / 2), (ro, -h / 2), (ro, h / 2), (ri, h / 2), (ri, floor), (0, floor)], segments)
        wall_profile = [(ri, floor), (ro, floor), (ro, h / 2), (ri, h / 2)]
        pieces = [_revolve([(0, -h / 2), (ro, -h / 2), (ro, floor), (0, floor)], segments),
                  *_sectors(wall_profile, segments, count)]
    if not visual.is_watertight or not visual.is_winding_consistent or visual.volume <= 0:
        raise ShapeError(f'{kind}: the generated mesh is not a closed solid (parameters too extreme?)')
    return Shape(kind, visual, (visual,) if convex else tuple(pieces), convex)
