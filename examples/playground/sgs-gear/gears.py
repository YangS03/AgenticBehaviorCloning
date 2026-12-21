"""Gear-mesh board parts as MJCF models with explicit convex collision pieces (one hull per tooth, bore sectors).

Dimensions (metres) follow the NIST task board 1 gear set as seen in the SGS clip `ur5e-real-gear-mesh-4` and the
Factory/IsaacLab gear-mesh layout: module 1 spur gears with 20 / 40 / 60 teeth, shaft centre distances 30.5 mm and
50.5 mm (0.5 mm backlash allowance), 8 mm shafts. Every collision piece is convex and also the displayed geometry, so
display and collision cannot differ (asset contract AC-06). See README.md for the sources of each number.
"""
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

MODULE = .001
PRESSURE = math.radians(20.)
FACE = .010                  # tooth face width
CHAMFER = .0008              # tooth end chamfer (lead-in when a gear is lowered into mesh)
TOOTH_THINNING = .00005      # per flank, the usual backlash allowance of cut/moulded gears
POM_FRICTION = .25           # acetal on acetal / steel, dry: 0.2-0.35
POM = 1410.                  # acetal gears, kg/m3
STEEL = 7850.
WHITE = '0.93 0.93 0.9 1'
SHAFT_R = .004               # 8 mm shafts
SHAFT_H = .020
BORE_CLEARANCE = .0004       # radial; 0.8 mm on the diameter
BORE_SECTORS = 16
CENTRE_SMALL = .0305         # small-medium shaft distance
CENTRE_LARGE = .0505         # medium-large shaft distance
PLATE = (.40, .40, .010)     # blue plate, full sizes
PLATE_TOP = .025             # plate top above the table: 3 mm base sheet, 12 mm spacers, 10 mm plate
SHAFT_XY = (0., -.06)        # medium shaft on the plate, plate centre = origin, +x right and +y away from the clip camera
# bearing = (damping N m s/rad, frictionloss N m) of a neighbour gear on its shaft: dry acetal on steel under the
# gear's own weight (mu * weight * (shaft radius + 2/3 face radius)); an undriven gear stays where it is.
GEARS = dict(small=dict(teeth=20, hub_r=.008, height=.020, bearing=(1e-4, 2e-4)), medium=dict(teeth=40, hub_r=.015, height=.022),
             large=dict(teeth=60, hub_r=.016, height=.020, bearing=(5e-4, 2e-3)))


def tooth_outline(teeth, inner_r, samples=5):
    """Counter-clockwise xy outline of one tooth centred on +x: involute flanks from the base (or root) circle to the
    tip, closed at `inner_r` across one full angular pitch (so neighbouring pieces touch there)."""
    pitch_r = MODULE * teeth / 2
    base_r, tip_r, root_r = pitch_r * math.cos(PRESSURE), pitch_r + MODULE, pitch_r - 1.25 * MODULE
    inv = lambda a: math.tan(a) - a
    half = lambda r: math.pi / (2 * teeth) - TOOTH_THINNING / pitch_r + inv(PRESSURE) - inv(math.acos(min(1., base_r / r)))
    radii = np.linspace(max(base_r, root_r), tip_r, samples)
    flank = [(r, half(r)) for r in radii]
    if root_r < base_r:
        flank.insert(0, (root_r, half(base_r)))
    flank.insert(0, (inner_r, math.pi / teeth))
    polar = [(r, -a) for r, a in flank] + [(r, a) for r, a in reversed(flank)]
    return np.array([[r * math.cos(a), r * math.sin(a)] for r, a in polar])


def prism(outline, z0, z1, chamfer=0.):
    """Convex prism over an xy outline; with `chamfer` both end faces shrink towards the outline's inner edge."""
    outline = np.asarray(outline)
    if not chamfer:
        return np.vstack([np.c_[outline, np.full(len(outline), z)] for z in (z0, z1)])
    radius = np.linalg.norm(outline, axis=1)
    angle = np.arctan2(outline[:, 1], outline[:, 0])
    scale = np.where(radius > radius.min() + 1e-9, .55, 1.)   # narrower flanks at the faces, same radii
    ends = np.c_[radius * np.cos(angle * scale), radius * np.sin(angle * scale)]
    return np.vstack([np.c_[ends, np.full(len(ends), z0)], np.c_[outline, np.full(len(outline), z0 + chamfer)],
                      np.c_[outline, np.full(len(outline), z1 - chamfer)], np.c_[ends, np.full(len(ends), z1)]])


def ring_sector(inner_r, outer_r, a0, a1, z0, z1, arc=3):
    """Convex annular sector: the outer arc is sampled, the inner side is the chord between its two end points."""
    outer = [(outer_r * math.cos(a), outer_r * math.sin(a)) for a in np.linspace(a0, a1, arc + 1)]
    inner = [(inner_r * math.cos(a), inner_r * math.sin(a)) for a in (a1, a0)]
    return prism(outer + inner, z0, z1)


def lathe(profile, sides=32):
    """Convex solid of revolution about +z from (radius, z) points."""
    angles = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    return np.vstack([np.c_[r * np.cos(angles), r * np.sin(angles), np.full(sides, z)] for r, z in profile])


def rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def hull_obj(points):
    """OBJ text of the convex hull of `points`, faces wound outward."""
    hull = ConvexHull(points)
    index = {v: k for k, v in enumerate(hull.vertices)}
    vertices = points[hull.vertices]
    centre = vertices.mean(axis=0)
    lines = [f'v {x:.7f} {y:.7f} {z:.7f}' for x, y, z in vertices]
    for simplex, equation in zip(hull.simplices, hull.equations):
        a, b, c = (index[v] for v in simplex)
        normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        if normal @ (vertices[a] - centre) < 0:
            b, c = c, b
        lines.append(f'f {a + 1} {b + 1} {c + 1}')
    return '\n'.join(lines) + '\n', float(hull.volume)


def bore_vertex_radius():
    """Vertex radius of the bore polygon whose flats clear the shaft by BORE_CLEARANCE."""
    return (SHAFT_R + BORE_CLEARANCE) / math.cos(math.pi / BORE_SECTORS)


def gear_pieces(kind, bore):
    """{piece name: points} of one gear, origin on the axis at the bottom face."""
    spec = GEARS[kind]
    teeth, hub_r, height = spec['teeth'], spec['hub_r'], spec['height']
    root_r = MODULE * teeth / 2 - 1.25 * MODULE
    pieces = {}
    if bore:
        inner = bore_vertex_radius()
        step = 2 * math.pi / BORE_SECTORS
        for k in range(BORE_SECTORS):
            pieces[f'hub{k:02d}'] = ring_sector(inner, hub_r, k * step, (k + 1) * step, 0., height)
        tooth_inner = hub_r - .0003
    else:
        pieces['hub'] = lathe([(hub_r, 0.), (hub_r, height)])
        if root_r - hub_r > .002:
            pieces['web'] = lathe([(root_r - .0002, 0.), (root_r - .0002, FACE)], sides=48)
            tooth_inner = root_r - .0008
        else:
            tooth_inner = hub_r - .0005
    tooth = prism(tooth_outline(teeth, tooth_inner), 0., FACE, CHAMFER)
    for k in range(teeth):
        pieces[f'tooth{k:02d}'] = rotate(tooth, 2 * math.pi * k / teeth)
    return pieces


def write_model(folder, name, pieces, *, joint=None, friction=.5, bearing=(0., 0.), body_pos=(0., 0., 0.)):
    """Write <folder>/<name>.xml + meshes/. pieces: {piece: (points, density, rgba[, friction])}; joint: None (static),
    'free' or a hinge about +z with `bearing` (damping, frictionloss). Returns {mass_kg, pieces}."""
    folder = Path(folder)
    (folder / 'meshes').mkdir(parents=True, exist_ok=True)
    root = ET.Element('mujoco', model=name)
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', autolimits='true')
    asset = ET.SubElement(root, 'asset')
    body = ET.SubElement(ET.SubElement(root, 'worldbody'), 'body', name=name, pos=' '.join(f'{v:.6f}' for v in body_pos))
    if joint == 'free':
        ET.SubElement(body, 'freejoint', name=f'{name}_free')
    elif joint == 'hinge':
        # The hinge is the shaft bearing (the board has no collider inside these hubs). The armature keeps the tiny
        # rotor inertia well conditioned.
        ET.SubElement(body, 'joint', name='spin', type='hinge', axis='0 0 1', range='-1000 1000', damping=f'{bearing[0]:g}',
                      frictionloss=f'{bearing[1]:g}', armature='2e-6')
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


def box(half, centre):
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return corners * half + centre


def shaft_points(xy, base_z, height=SHAFT_H, radius=SHAFT_R, chamfer=.0015):
    points = lathe([(radius, 0.), (radius, height - chamfer), (radius - chamfer, height)])
    return points + [xy[0], xy[1], base_z]


def shaft_positions():
    """World xy of the small, medium and large gear shafts when the board sits at the origin."""
    x, y = SHAFT_XY
    return dict(small=(x - CENTRE_SMALL, y), medium=(x, y), large=(x + CENTRE_LARGE, y))


def board_pieces():
    """Static board: base sheet, spacers, blue plate, the empty shaft, a bolt and two corner posts (as in the clip)."""
    sx, sy, sz = PLATE
    blue, steel, dark, card = '0.03 0.12 0.62 1', '0.5 0.5 0.52 1', '0.12 0.12 0.13 1', '0.72 0.6 0.45 1'
    pieces = {'base_sheet': (box([sx / 2 + .01, sy / 2 + .01, .0015], [0, 0, .0015]), 700., card),
              'plate': (box([sx / 2, sy / 2, sz / 2], [0, 0, PLATE_TOP - sz / 2]), 1190., blue)}
    for k, (ex, ey) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        pieces[f'spacer{k}'] = (lathe([(.006, .003), (.006, PLATE_TOP - sz)], sides=16) + [ex * (sx / 2 - .02), ey * (sy / 2 - .02), 0],
                                STEEL, steel)
    # Only the empty shaft collides. The small and the large gear are solid hubs on hinge joints: a shaft collider
    # inside them is a permanent deep overlap whose contact forces spin the gears.
    pieces['shaft_medium'] = (shaft_points(shaft_positions()['medium'], PLATE_TOP), STEEL, steel, POM_FRICTION)
    pieces['bolt'] = (lathe([(.008, 0.), (.008, .022)], sides=20) + [-.145, -.075, PLATE_TOP], STEEL, dark)
    pieces['post_right'] = (lathe([(.004, 0.), (.004, .012)], sides=12) + [.145, -.07, PLATE_TOP], STEEL, dark)
    pieces['post_back'] = (lathe([(.004, 0.), (.004, .012)], sides=12) + [.05, .15, PLATE_TOP], STEEL, dark)
    return pieces


def write_all(source):
    """Write the four models under `source/<name>/`; returns {name: {mass_kg, pieces}}."""
    source = Path(source)
    report = {'board': write_model(source / 'board', 'board', board_pieces(), friction=.5)}
    for kind in ('small', 'large'):
        pieces = {k: (v, POM, WHITE) for k, v in gear_pieces(kind, bore=False).items()}
        report[f'gear_{kind}'] = write_model(source / f'gear_{kind}', f'gear_{kind}', pieces, joint='hinge', friction=POM_FRICTION,
                                             bearing=GEARS[kind]['bearing'])
    pieces = {k: (v, POM, WHITE) for k, v in gear_pieces('medium', bore=True).items()}
    report['gear_medium'] = write_model(source / 'gear_medium', 'gear_medium', pieces, joint='free', friction=POM_FRICTION)
    return report
