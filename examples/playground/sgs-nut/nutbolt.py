"""M16 x 2 hex nut and threaded stud as MJCF models with explicit convex collision pieces (helical thread).

The thread is real geometry: both parts carry a right-hand ISO metric ridge (60 deg flanks, pitch 2 mm), so the nut
only goes down by turning and only as far as it is turned. Nothing is constrained, welded or driven. The stud's ridge
is continuous, STUD_SEGMENTS convex pieces per turn that overlap their neighbours; the nut's ridge is cut into
NUT_LUGS short lugs per turn, because two many-sided helices bind on each other's facets. Dimensions (metres) follow
ISO 4032 / ISO 68-1 for M16 and the SGS clip `ur5e-real-nut-1`; the clearances are wider than a 6H/6g fit so that
2.5 ms contact steps do not jam (README.md). Every collision piece is convex and in geom group 3 (not drawn). What is
drawn is in group 2, without mass or contact: the same hull for every piece but the thread, and for the thread one
smooth swept ridge per part with the collision ridge's profile (`thread_visual`).
"""
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

PITCH = .002
MAJOR_R = .008                          # M16
THREAD_H = 5 / 8 * math.sqrt(3) / 2 * PITCH      # basic thread height, 1.083 mm
MINOR_R = MAJOR_R - THREAD_H
RADIAL_CLEARANCE = .0001                # bolt crest and nut crest each pulled back by this much
FLANK_CLEARANCE = .000075               # each flank thinned axially: 0.15 mm gap per flank pair, 0.3 mm axial play
STUD_SEGMENTS = 24                      # convex pieces per turn of the stud's ridge (continuous)
NUT_LUGS = 8                            # the nut's ridge is cut into this many short lugs per turn ...
NUT_LUG_TURN = 1 / 48                   # ... each this long: two many-sided helices bind on each other's facets
END_OVERLAP = 1 / 3                     # a continuous ridge piece reaches this far into its neighbours ...
END_RELIEF = .00003                     # ... with end sections this much smaller than the ridge
VISUAL_PER_TURN = 72                    # sections per turn of the drawn ridge
COLLISION_GROUP, VISUAL_GROUP = '3', '2'    # MuJoCo geom groups: 0-2 are drawn, 3 is not
LEAD_IN_TURNS = .25                     # ridge height ramps up over this much at a thread start
NUT_FLATS = .024                        # across flats (ISO 4032 M16)
NUT_HEIGHT = .013
NUT_CHAMFER = .0008
CHAMFER_ANGLE = math.pi / 12            # the corner chamfer runs out this far from each corner
STUD_THREAD = .0100                     # threaded length above the plate
PILOT_H = .0040                         # plain pilot above the thread: the nut drops over it and rests on the thread start
PILOT_R = .00692                        # 0.1 mm inside the nut ridge: keeps the resting nut from cross-threading
STEEL = 7850.
_HEX, _BORE = 2 * math.sqrt(3) * (NUT_FLATS / 2) ** 2, (MAJOR_R + RADIAL_CLEARANCE) ** 2
BODY_FILL = (_HEX - math.pi * _BORE) / (_HEX - 2 * math.sqrt(3) * _BORE)     # body density factor: the collision bore is a hexagon, the mass is that of a round bore
STEEL_FRICTION = .08                    # oiled steel thread, nut on stud: a flicked nut spins on, as in the clip
SOLREF = '0.005 1'                      # steel on steel: the stiffest contact a 2.5 ms step resolves (2 x step)
ZINC, BLACK = '0.78 0.79 0.8 1', '0.06 0.06 0.065 1'
PLATE = (.48, .40, .010)                # blue plate, full sizes, read off the clip
PLATE_TOP = .025
PLATE_FRICTION = .5
STUD_XY = (.17, -.15)                   # plate centre = origin, +x right and +y away from the clip camera
SPARE_STUD_XY = (-.178, -.08)           # the second stud of the clip's board (not used; plain cylinder)


def lathe(profile, sides=32):
    """Convex solid of revolution about +z from (radius, z) points."""
    angles = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    return np.vstack([np.c_[r * np.cos(angles), r * np.sin(angles), np.full(sides, z)] for r, z in profile])


def box(half, centre):
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return corners * half + centre


def hull_obj(points):
    """OBJ text of the convex hull of `points`, faces wound outward."""
    hull = ConvexHull(points)
    index = {v: k for k, v in enumerate(hull.vertices)}
    vertices = points[hull.vertices]
    centre = vertices.mean(axis=0)
    lines = [f'v {x:.7f} {y:.7f} {z:.7f}' for x, y, z in vertices]
    for simplex in hull.simplices:
        a, b, c = (index[v] for v in simplex)
        if np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]) @ (vertices[a] - centre) < 0:
            b, c = c, b
        lines.append(f'f {a + 1} {b + 1} {c + 1}')
    return '\n'.join(lines) + '\n', float(hull.volume)


def ridge_profile(internal, grown):
    """((radius, half width) at the base, (radius, half width) at the crest) of the thread ridge, `grown` in 0..1 of
    its full height. External: base on the minor cylinder, crest at the major radius. Internal: the other way round."""
    if internal:
        base = (MAJOR_R + RADIAL_CLEARANCE, 7 / 16 * PITCH - FLANK_CLEARANCE)
        crest = (MINOR_R + RADIAL_CLEARANCE, PITCH / 8 - FLANK_CLEARANCE)
    else:
        base = (MINOR_R - RADIAL_CLEARANCE, 3 / 8 * PITCH - FLANK_CLEARANCE)
        crest = (MAJOR_R - RADIAL_CLEARANCE, PITCH / 16 - FLANK_CLEARANCE)
    return base, tuple(b + grown * (c - b) for b, c in zip(base, crest))


def thread_pieces(z0, z1, *, internal, segments, lug=None, lead_in=(), embed=.0003, prefix='thread'):
    """{name: points} of a right-hand helical ridge whose centre line climbs from z0 to z1 (anticlockwise seen from
    above, PITCH per turn). `lead_in` names the ends ('low', 'high') where the ridge height ramps up from zero over
    LEAD_IN_TURNS. Piece k starts at k/segments of a turn. A continuous ridge (`lug` None) reaches END_OVERLAP of a
    piece into both neighbours; a lug is `lug` turns long. Either way the two end sections are END_RELIEF smaller than
    the ridge, so a part sliding along never meets the end face of the next piece (with soft contacts that face acts
    as a wall: the convex solver separates a shallow corner overlap sideways). The base is sunk `embed` into the
    part that carries the ridge."""
    turns = (z1 - z0) / PITCH
    count = math.ceil(turns * segments)

    def section(turn, relief=0.):
        grown = 1.
        if 'low' in lead_in:
            grown = min(grown, turn / LEAD_IN_TURNS)
        if 'high' in lead_in:
            grown = min(grown, (turns - turn) / LEAD_IN_TURNS)
        (rb, wb), (rc, wc) = ridge_profile(internal, min(1., max(0., grown)))
        rb += embed if internal else -embed
        rc += relief if internal else -relief
        angle, z = 2 * math.pi * turn, z0 + PITCH * turn
        c, s = math.cos(angle), math.sin(angle)
        return [[r * c, r * s, z + side * max(w - relief, 1e-5)] for r, w in ((rb, wb), (rc, wc)) for side in (-1, 1)]

    pieces = {}
    for k in range(count):
        start = k / segments
        if lug is None:
            reach = END_OVERLAP / segments
            marks = ((start - reach, END_RELIEF), (start, 0.), (start + 1 / segments, 0.), (start + 1 / segments + reach, END_RELIEF))
        else:
            marks = ((start, END_RELIEF), (start + lug / 4, 0.), (start + 3 * lug / 4, 0.), (start + lug, END_RELIEF))
        pieces[f'{prefix}{k:03d}'] = np.array([point for turn, relief in marks for point in section(turn, relief)])
    return pieces


def thread_visual(z0, z1, *, internal, lead_in=(), embed=.0003):
    """OBJ text of the ridge of `thread_pieces` (same centre line, profile and lead-in) as one closed swept surface with
    VISUAL_PER_TURN sections per turn. For drawing only."""
    turns = (z1 - z0) / PITCH
    count = math.ceil(turns * VISUAL_PER_TURN)
    vertices = []
    for k in range(count + 1):
        turn = turns * k / count
        grown = 1.
        if 'low' in lead_in:
            grown = min(grown, turn / LEAD_IN_TURNS)
        if 'high' in lead_in:
            grown = min(grown, (turns - turn) / LEAD_IN_TURNS)
        (rb, wb), (rc, wc) = ridge_profile(internal, max(.02, grown))
        rb += embed if internal else -embed
        angle, z = 2 * math.pi * turn, z0 + PITCH * turn
        c, s = math.cos(angle), math.sin(angle)
        ring = ((rb, -wb), (rb, wb), (rc, wc), (rc, -wc))       # anticlockwise seen along the direction of travel (external)
        vertices += [[r * c, r * s, z + w] for r, w in (ring[::-1] if internal else ring)]
    faces = [(0, 1, 2), (0, 2, 3), (4 * count, 4 * count + 2, 4 * count + 1), (4 * count, 4 * count + 3, 4 * count + 2)]
    for k in range(count):
        for j in range(4):
            a, b = 4 * k + j, 4 * k + (j + 1) % 4
            faces += [(a, a + 4, b + 4), (a, b + 4, b)]
    return ('\n'.join([f'v {x:.7f} {y:.7f} {z:.7f}' for x, y, z in vertices] + [f'f {a + 1} {b + 1} {c + 1}' for a, b, c in faces])
            + '\n')


def nut_visuals():
    half = 7 / 16 * PITCH
    return {'thread_visual': (thread_visual(half, NUT_HEIGHT - half, internal=True), ZINC)}


def stud_visuals(xy=STUD_XY, base_z=PLATE_TOP):
    half = 3 / 8 * PITCH
    return {'stud_thread_visual': (thread_visual(-half, STUD_THREAD - half, internal=False, lead_in=('high',)), BLACK, [xy[0], xy[1], base_z])}


def nut_pieces():
    """Hex body as six convex pieces, one per flat, around a hexagonal bore whose flats clear the stud's crest (major
    radius plus clearance), chamfered at the corners of both faces, plus the internal thread over the full height.
    Six pieces because a nut lying on the plate gets four contacts per piece and every piece is a candidate pair for
    every stud piece near it: 24 narrow sectors gave 96 plate contacts and four times the candidate pairs for the
    same outer surface. Origin: axis, bottom face."""
    corner = math.pi / 6                              # flat midpoints at 0, 60, ... deg, corners in between
    bore = (MAJOR_R + RADIAL_CLEARANCE) / math.cos(corner)
    flat = NUT_FLATS / 2

    def outer(angle):       # the hexagon's radius in this direction
        return flat / math.cos((angle + corner) % (2 * corner) - corner)

    pieces = {}
    for k in range(6):
        a0 = corner + k * 2 * corner
        points = []
        for a in (a0, a0 + CHAMFER_ANGLE, a0 + 2 * corner - CHAMFER_ANGLE, a0 + 2 * corner):
            c, s = math.cos(a), math.sin(a)
            full, cut = outer(a), min(outer(a), flat / math.cos(corner) - NUT_CHAMFER)
            points += [[cut * c, cut * s, 0.], [cut * c, cut * s, NUT_HEIGHT],
                       [full * c, full * s, NUT_CHAMFER], [full * c, full * s, NUT_HEIGHT - NUT_CHAMFER]]
        for a in (a0, a0 + 2 * corner):
            points += [[bore * math.cos(a), bore * math.sin(a), 0.], [bore * math.cos(a), bore * math.sin(a), NUT_HEIGHT]]
        pieces[f'body{k}'] = np.array(points)
    half = 7 / 16 * PITCH
    pieces.update(thread_pieces(half, NUT_HEIGHT - half, internal=True, segments=NUT_LUGS, lug=NUT_LUG_TURN))
    return pieces


def stud_pieces(xy=STUD_XY, base_z=PLATE_TOP):
    """Threaded stud standing on the plate: core, plain pilot with a chamfer, external thread with a lead-in at the top."""
    core_r = MINOR_R - RADIAL_CLEARANCE
    pieces = {'stud_core': lathe([(core_r, -.002), (core_r, STUD_THREAD)]),
              'stud_pilot': lathe([(PILOT_R, STUD_THREAD - .0005), (PILOT_R, STUD_THREAD + PILOT_H - .001),
                                   (PILOT_R - .001, STUD_THREAD + PILOT_H)])}
    half = 3 / 8 * PITCH
    pieces.update(thread_pieces(-half, STUD_THREAD - half, internal=False, segments=STUD_SEGMENTS, lead_in=('high',), prefix='stud_thread'))
    return {name: points + [xy[0], xy[1], base_z] for name, points in pieces.items()}


def board_pieces():
    """Static board: base sheet, spacers, blue plate and the threaded stud."""
    sx, sy, sz = PLATE
    blue, steel, card = '0.03 0.12 0.62 1', '0.5 0.5 0.52 1', '0.72 0.6 0.45 1'
    pieces = {'base_sheet': (box([sx / 2 + .01, sy / 2 + .01, .0015], [0, 0, .0015]), 700., card),
              'plate': (box([sx / 2, sy / 2, sz / 2], [0, 0, PLATE_TOP - sz / 2]), 1190., blue)}
    for k, (ex, ey) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        pieces[f'spacer{k}'] = (lathe([(.006, .003), (.006, PLATE_TOP - sz)], sides=16) + [ex * (sx / 2 - .02), ey * (sy / 2 - .02), 0],
                                STEEL, steel)
    for name, points in stud_pieces().items():
        pieces[name] = (points, STEEL, BLACK, STEEL_FRICTION)
    pieces['spare_stud'] = (lathe([(MAJOR_R, -.002), (MAJOR_R, STUD_THREAD + PILOT_H)]) + [*SPARE_STUD_XY, PLATE_TOP], STEEL, BLACK)
    return pieces


def write_model(folder, name, pieces, *, free=False, friction=.5, visuals=None):
    """Write <folder>/<name>.xml + meshes/. pieces: {piece: (points, density, rgba[, friction])}; visuals: {name: (OBJ text,
    rgba[, position])}, drawn only. Every piece collides and is not drawn itself; every piece but the thread's gets a
    drawn copy. All drawn geoms come after all colliding ones. Returns {mass_kg, pieces}."""
    folder = Path(folder)
    (folder / 'meshes').mkdir(parents=True, exist_ok=True)
    root = ET.Element('mujoco', model=name)
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', autolimits='true')
    asset = ET.SubElement(root, 'asset')
    body = ET.SubElement(ET.SubElement(root, 'worldbody'), 'body', name=name)
    if free:
        ET.SubElement(body, 'freejoint', name=f'{name}_free')
    mass = 0.
    for piece, (points, density, rgba, *own) in pieces.items():
        text, volume = hull_obj(np.asarray(points, float))
        (folder / 'meshes' / f'{piece}.obj').write_text(text, encoding='utf-8')
        ET.SubElement(asset, 'mesh', name=piece, file=f'{piece}.obj')
        ET.SubElement(body, 'geom', name=piece, type='mesh', mesh=piece, density=f'{density:g}', rgba=rgba,
                      friction=f'{(own[0] if own else friction):g} 0.005 0.0001', solref=SOLREF,
                      group=COLLISION_GROUP)
        mass += volume * density
    drawn = dict(group=VISUAL_GROUP, contype='0', conaffinity='0', mass='0')
    for piece, (_, _, rgba, *_) in pieces.items():
        if 'thread' not in piece:
            ET.SubElement(body, 'geom', name=f'{piece}_visual', type='mesh', mesh=piece, rgba=rgba, **drawn)
    for piece, (text, rgba, *position) in (visuals or {}).items():
        (folder / 'meshes' / f'{piece}.obj').write_text(text, encoding='utf-8')
        ET.SubElement(asset, 'mesh', name=piece, file=f'{piece}.obj')
        ET.SubElement(body, 'geom', name=piece, type='mesh', mesh=piece, rgba=rgba, **drawn, **(dict(pos=' '.join(f'{v:g}' for v in position[0])) if position else {}))
    ET.indent(root)
    (folder / f'{name}.xml').write_bytes(ET.tostring(root, encoding='unicode').encode('utf-8') + b'\n')
    return dict(mass_kg=mass, pieces=len(pieces))


def write_all(source):
    """Write the board and the nut under `source/<name>/`; returns {name: {mass_kg, pieces}}."""
    source = Path(source)
    nut = {k: (v, STEEL * (1. if k.startswith('thread') else BODY_FILL), ZINC) for k, v in nut_pieces().items()}
    return {'board': write_model(source / 'board', 'board', board_pieces(), friction=PLATE_FRICTION, visuals=stud_visuals()),
            'nut': write_model(source / 'nut', 'nut', nut, free=True, friction=STEEL_FRICTION, visuals=nut_visuals())}
