"""Rod-in-hole board parts as MJCF models with explicit convex collision pieces.

Dimensions (metres) follow the SGS clip `ur5e-real-rod-5` (NIST assembly task board 1): a 16 mm x 50 mm steel dowel
and a 400 x 400 x 10 mm plate on 12 mm spacers over a base sheet. The hole goes through the plate; the seated rod
stands on the base sheet, 22 mm deep and 28 mm proud, as in the last frames of the clip. Every collision piece is
convex and is also the displayed geometry. See README.md for the source of each number.
"""
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

STEEL = 7850.
ROD_R = .008                 # 16 mm rod (paper)
ROD_L = .050                 # NIST board 1 round peg; 50 +- 2 mm measured in the clip
ROD_CHAMFER = .001           # dowel lead-in
ROD_SIDES = 32
ROD_FRICTION = .3            # ground steel
HOLE_CLEARANCE = .00025      # radial; the real fit is tighter (not stated in the paper)
HOLE_SECTORS = 24
HOLE_BLOCK = .030            # half side of the square plate block that carries the hole sectors
HOLE_XY = (.069, -.076)      # plate centre = origin, +x right and +y away from the clip camera
PLATE = (.40, .40, .010)     # blue plate, full sizes
PLATE_TOP = .025             # plate top above the table: 3 mm base sheet, 12 mm spacers, 10 mm plate
BASE_TOP = .003
PLATE_FRICTION = .4          # taped acrylic against steel
ROD_START = (-.105, -.123)   # rod centre in the first clip frame
ROD_START_YAW = math.radians(-20.6)   # rod axis from +x
SEATED_Z = BASE_TOP + ROD_L / 2       # rod centre height when it stands on the base sheet
# Bolts and pins standing on the plate in the clip: name -> ((x, y), radius, height above the plate).
STUDS = dict(bolt_left=((-.1615, -.071), .007, .012), bolt_right=((.151, -.149), .008, .014),
             post_back=((.152, .1765), .004, .012), pin=((.073, .013), .002, .008))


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
        normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        if normal @ (vertices[a] - centre) < 0:
            b, c = c, b
        lines.append(f'f {a + 1} {b + 1} {c + 1}')
    return '\n'.join(lines) + '\n', float(hull.volume)


def rod_points():
    """Rod with chamfered ends, origin at its centre, axis +z."""
    h, c = ROD_L / 2, ROD_CHAMFER
    return lathe([(ROD_R - c, -h), (ROD_R, -h + c), (ROD_R, h - c), (ROD_R - c, h)], sides=ROD_SIDES)


def hole_vertex_radius():
    """Vertex radius of the hole polygon whose flats clear the rod by HOLE_CLEARANCE."""
    return (ROD_R + HOLE_CLEARANCE) / math.cos(math.pi / HOLE_SECTORS)


def hole_sectors():
    """{name: points}: the square plate block around the hole as HOLE_SECTORS convex pieces. Each piece runs from one
    flat of the hole polygon out to the block edge; the block corners fall on sector boundaries."""
    inner, step = hole_vertex_radius(), 2 * math.pi / HOLE_SECTORS
    z0, z1 = PLATE_TOP - PLATE[2], PLATE_TOP
    edge = lambda a: HOLE_BLOCK / max(abs(math.cos(a)), abs(math.sin(a)))
    pieces = {}
    for k in range(HOLE_SECTORS):
        ring = [(r * math.cos(a) + HOLE_XY[0], r * math.sin(a) + HOLE_XY[1]) for a in (k * step, (k + 1) * step) for r in (inner, edge(a))]
        pieces[f'hole{k:02d}'] = np.array([[x, y, z] for x, y in ring for z in (z0, z1)])
    return pieces


def board_pieces():
    """Static board: base sheet, spacers, the blue plate (four slabs around the hole block) and the bolts seen in the clip."""
    sx, sy, sz = PLATE
    blue, steel, dark, card = '0.03 0.12 0.62 1', '0.5 0.5 0.52 1', '0.12 0.12 0.13 1', '0.72 0.6 0.45 1'
    pieces = {'base_sheet': (box([sx / 2 + .01, sy / 2 + .01, BASE_TOP / 2], [0, 0, BASE_TOP / 2]), 700., card, .5)}
    zc, hz = PLATE_TOP - sz / 2, sz / 2
    (hx, hy), b = HOLE_XY, HOLE_BLOCK
    slabs = dict(left=(-sx / 2, hx - b, -sy / 2, sy / 2), right=(hx + b, sx / 2, -sy / 2, sy / 2),
                 front=(hx - b, hx + b, -sy / 2, hy - b), back=(hx - b, hx + b, hy + b, sy / 2))
    for name, (x0, x1, y0, y1) in slabs.items():
        pieces[f'plate_{name}'] = (box([(x1 - x0) / 2, (y1 - y0) / 2, hz], [(x0 + x1) / 2, (y0 + y1) / 2, zc]), 1190., blue)
    for name, points in hole_sectors().items():
        pieces[name] = (points, 1190., blue)
    for k, (ex, ey) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        pieces[f'spacer{k}'] = (lathe([(.006, BASE_TOP), (.006, PLATE_TOP - sz)], sides=16) + [ex * (sx / 2 - .02), ey * (sy / 2 - .02), 0],
                                STEEL, steel)
    for name, ((x, y), radius, height) in STUDS.items():
        pieces[name] = (lathe([(radius, 0.), (radius, height)], sides=16) + [x, y, PLATE_TOP], STEEL, dark)
    return pieces


def write_model(folder, name, pieces, *, free=False, friction=.5):
    """Write <folder>/<name>.xml + meshes/. pieces: {piece: (points, density, rgba[, friction])}. Returns {mass_kg, pieces}."""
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
                      friction=f'{(own[0] if own else friction):g} 0.005 0.0001')
        mass += volume * density
    ET.indent(root)
    (folder / f'{name}.xml').write_bytes(ET.tostring(root, encoding='unicode').encode('utf-8') + b'\n')
    return dict(mass_kg=mass, pieces=len(pieces))


def write_all(source):
    """Write the two models under `source/<name>/`; returns {name: {mass_kg, pieces}}."""
    source = Path(source)
    return {'board': write_model(source / 'board', 'board', board_pieces(), friction=PLATE_FRICTION),
            'rod': write_model(source / 'rod', 'rod', {'rod': (rod_points(), STEEL, '0.72 0.72 0.74 1')}, free=True,
                               friction=ROD_FRICTION)}
