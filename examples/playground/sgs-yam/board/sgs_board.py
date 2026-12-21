"""One printable baseplate for the YAM gear, rod and nut tasks: layout, simulation model and CAD from one set of numbers.

Every part is 3D-printed PLA (README: materials, print settings, fits). The plate is a tray (top skin on a perimeter
wall and a rib grid) that carries
  - the gear set: three printed 8 mm dowel pins pressed into blind holes (the medium gear's dowel collides; the small
    and the large gear turn on theirs, modelled as hinges as in sgs-gear),
  - the rod hole: a 16.6 mm blind bore, 22 mm deep, its floor 3 mm above the table (the seated rod stands 28 mm proud,
    as on the clip's board),
  - the nut stud: a printed M16 x 2 stud with a hex head, pushed up from below, its head held in a hex pocket,
    standing 14 mm proud.
Functional dimensions are those of the per-task boards (sgs-gear/gears.py, sgs-rod/board.py, sgs-nut/nutbolt.py);
only the positions on the plate are new. Board frame: origin on the table at the nominal pose of the per-task boards
(the gear shafts keep their coordinates), +x right, +y towards the robot, z up.

The simulation pieces and the CAD are built from the same prisms (`printed_prisms`): every printed piece is a vertical
prism over a convex outline, so the MuJoCo collision hulls and the CadQuery solids coincide. The CAD then cuts the
holes that the separate printed parts fill (pin holes, stud bore, head pocket); the simulation keeps those regions
solid, since the pins and the stud occupy them. `export_parts` writes the loose parts (rod, nut, stud, dowels, gears)
from the simulation's own generators. `check_consistency` measures what differs.
"""
import importlib.util
import math
import os
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
PLAYGROUND = HERE.parents[1]


def _load(name, path):
    """The module at `path`; reuses the one a task script already imported by its plain name (one instance, so the
    print fits below apply to both)."""
    plain = sys.modules.get(path.stem)
    if plain is not None and Path(getattr(plain, '__file__', '')).resolve() == path.resolve():
        return plain
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gears = _load('sgs_gears', PLAYGROUND / 'sgs-gear' / 'gears.py')
rodboard = _load('sgs_rodboard', PLAYGROUND / 'sgs-rod' / 'board.py')
nutbolt = _load('sgs_nutbolt', PLAYGROUND / 'sgs-nut' / 'nutbolt.py')

# ------------------------------------------------------------------------------------------------------------- layout
ROBOT_XY = (0., .27)                  # YAM base for all three tasks (the gear task's base)
ROBOT_YAW = -math.pi / 2              # arm faces -y
FOOTPRINT = (-.105, .105, -.16, .05)  # x0, x1, y0, y1: 210 x 210 mm
PLATE_TOP = .025                      # as the clip's boards: the experts and Goals use this height
SKIN = .004                           # printed top skin
WALL = .003                           # perimeter wall
RIB = .002                            # rib thickness
RIBS_X = (-.05, .02, .065)            # ribs along y at these x
RIBS_Y = (-.11, -.035, .01)           # ribs along x at these y
SHAFTS = gears.shaft_positions()      # small (-30.5, -60), medium (0, -60), large (50.5, -60) mm, as sgs-gear
GEAR_START = (.015, 0.)               # medium gear lying hub down (sgs-gear)
HOLE_XY = (-.08, -.02)                # rod hole
ROD_START = (-.075, -.12)             # rod lying on the plate
ROD_START_YAW = math.radians(-20.6)
STUD_XY = (.075, -.12)                # nut stud
NUT_START = (.02, -.13)               # nut lying on the plate, beside the stud
NUT_ZONE = ((.005, .035), (-.145, -.115))  # NUT_START +- 15 mm: free plate for the nut's start jitter (x range, y range)
# ------------------------------------------------------------------------------------------------- functional sizes
ROD_R, ROD_L = rodboard.ROD_R, rodboard.ROD_L
HOLE_SECTORS = rodboard.HOLE_SECTORS
FLOOR = .003                          # rod hole floor = BASE_TOP of the clip's board
BASE_TOP = FLOOR
SEATED_Z = BASE_TOP + ROD_L / 2
HOLE_BLOCK = .0115                    # half side of the square block around the rod bore (3.25 mm wall)
PIN_R, PIN_HOLE_D, PIN_DEPTH = gears.SHAFT_R, .0080, .020   # 8 mm printed dowel, press fit in an 8.0 mm printed hole
SHAFT_BOSS_R = .0085
BOLT_BORE_D = .0166                   # stud shank through the plate (0.6 mm clearance, not functional)
HEX_POCKET_AF, HEX_POCKET_H = .0244, .0105   # stud head (24 mm AF, 10 mm high) held from below, 0.4 mm clearance
STUD_BOSS_R = .0175
# ----------------------------------------------------------------------------------------------- material and fits
# All parts are printed PLA, 100 % infill (README, Materials). One sliding friction for every PLA-on-PLA pair (MuJoCo
# takes the larger of the two geoms' values; the YAM pads have priority and keep their own 1).
PLA = 1200.                           # kg/m3: 100 % infill PLA plate 1.20 g/cm3 (Islam et al. 2025); solid 1.24 (4043D TDS)
PLA_FRICTION = .25                    # PLA on PLA, static 0.12-0.38 by raster angles (Santana et al. 2021): mid value
PLA_COLOUR, STEEL_COLOUR = '0.93 0.55 0.12 1', '0.5 0.5 0.52 1'
# Designed clearances of the printed fits (radial unless stated). Printed surfaces move outward by GROWTH (FDM:
# outer XY +0..+0.12 mm per side, holes -0.05..-0.085 mm on the radius; README, Fits), which takes 2 x GROWTH off a
# shaft-in-hole clearance and GROWTH off each mating thread or tooth surface.
HOLE_CLEARANCE_DESIGN = .0003         # rod in its bore: 16.6 mm bore for the 16 mm rod
BORE_CLEARANCE_DESIGN = .0004         # medium gear on its dowel: 8.8 mm bore (sgs-gear's)
THREAD_RADIAL_DESIGN = .0002          # each thread's crest and root pulled back by this (0.4 mm on the diameter)
THREAD_FLANK_DESIGN = .00015          # each ridge thinned axially by this per flank (0.6 mm axial play)
TOOTH_THINNING_DESIGN = .00015        # per flank, printed-gear backlash allowance
GROWTH_RANGE = (-.00005, .0001)       # per-surface growth corners: loosest, tightest (README, Fits)
GROWTH = float(os.environ.get('SGS_GROWTH_MM', '0')) / 1000.   # as-printed growth of this build (expert corner checks)
PLA_FRICTION = float(os.environ.get('SGS_PLA_MU', PLA_FRICTION))  # friction corner checks (training: task.randomization)


def apply_fits(growth=GROWTH):
    """Set the generators' clearances to the designed fits grown by `growth` (m, per surface)."""
    rodboard.HOLE_CLEARANCE = HOLE_CLEARANCE_DESIGN - 2 * growth
    gears.BORE_CLEARANCE = BORE_CLEARANCE_DESIGN - 2 * growth
    gears.TOOTH_THINNING = TOOTH_THINNING_DESIGN - growth
    nutbolt.RADIAL_CLEARANCE = THREAD_RADIAL_DESIGN - growth
    nutbolt.FLANK_CLEARANCE = THREAD_FLANK_DESIGN - growth / math.cos(math.pi / 6)
    nutbolt.PILOT_R = nutbolt.MINOR_R + nutbolt.RADIAL_CLEARANCE - .0001   # 0.1 mm inside the nut's crest
    hexagon, bore = 2 * math.sqrt(3) * (nutbolt.NUT_FLATS / 2) ** 2, (nutbolt.MAJOR_R + nutbolt.RADIAL_CLEARANCE) ** 2
    nutbolt.BODY_FILL = (hexagon - math.pi * bore) / (hexagon - 2 * math.sqrt(3) * bore)
    if min(rodboard.HOLE_CLEARANCE, gears.BORE_CLEARANCE, gears.TOOTH_THINNING, nutbolt.FLANK_CLEARANCE) <= 0:
        raise ValueError(f'growth {growth * 1000:g} mm closes a fit')


apply_fits()
HOLE_CLEARANCE = rodboard.HOLE_CLEARANCE


def rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def circle(xy, r, sides=24):
    return [(xy[0] + r * math.cos(a), xy[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)]


def printed_prisms():
    """{name: (convex xy outline, z0, z1)} of the printed plate. Overlaps are fine: one static body, one solid."""
    x0, x1, y0, y1 = FOOTPRINT
    under = PLATE_TOP - SKIN
    hx, hy = HOLE_XY
    b = HOLE_BLOCK
    prisms = {}
    # Top skin around the rod block, in four slabs.
    for name, box in dict(left=(x0, hx - b, y0, y1), right=(hx + b, x1, y0, y1), front=(hx - b, hx + b, y0, hy - b),
                          back=(hx - b, hx + b, hy + b, y1)).items():
        prisms[f'skin_{name}'] = (rect(*box), under, PLATE_TOP)
    # Rod block: the bore as HOLE_SECTORS convex sectors from the floor to the top, the floor under it.
    inner, step = rodboard.hole_vertex_radius(), 2 * math.pi / HOLE_SECTORS
    edge = lambda a: b / max(abs(math.cos(a)), abs(math.sin(a)))
    for k in range(HOLE_SECTORS):
        outline = [(hx + r * math.cos(a), hy + r * math.sin(a)) for a, r in
                   ((k * step, inner), (k * step, edge(k * step)), ((k + 1) * step, edge((k + 1) * step)), ((k + 1) * step, inner))]
        prisms[f'hole{k:02d}'] = (outline, FLOOR, PLATE_TOP)
    prisms['hole_floor'] = (rect(hx - b, hx + b, hy - b, hy + b), 0., FLOOR)
    # Perimeter wall and ribs under the skin.
    for name, box in dict(wall_front=(x0, x1, y0, y0 + WALL), wall_back=(x0, x1, y1 - WALL, y1),
                          wall_left=(x0, x0 + WALL, y0, y1), wall_right=(x1 - WALL, x1, y0, y1)).items():
        prisms[name] = (rect(*box), 0., under)
    for k, x in enumerate(RIBS_X):
        prisms[f'rib_x{k}'] = (rect(x - RIB / 2, x + RIB / 2, y0, y1), 0., under)
    for k, y in enumerate(RIBS_Y):
        prisms[f'rib_y{k}'] = (rect(x0, x1, y - RIB / 2, y + RIB / 2), 0., under)
    # Bosses: the pins and the bolt sit in them (solid in simulation, cut in the CAD).
    for kind, xy in SHAFTS.items():
        prisms[f'boss_{kind}'] = (circle(xy, SHAFT_BOSS_R), 0., under)
    prisms['boss_stud'] = (circle(STUD_XY, STUD_BOSS_R), 0., under)
    return prisms


def prism_points(outline, z0, z1):
    return np.array([[x, y, z] for x, y in outline for z in (z0, z1)])


def board_pieces():
    """{name: (points, density, rgba[, extras])}: the plate, the medium gear's dowel and the threaded stud (all PLA)."""
    pieces = {name: (prism_points(*spec), PLA, PLA_COLOUR) for name, spec in printed_prisms().items()}
    # Only the empty shaft collides (see sgs-gear/gears.py: a collider inside a hinged gear's hub spins it).
    pieces['shaft_medium'] = (gears.shaft_points(SHAFTS['medium'], PLATE_TOP), PLA, gears.WHITE)
    for name, points in nutbolt.stud_pieces(STUD_XY, PLATE_TOP).items():
        pieces[name] = (points, PLA, nutbolt.BLACK, dict(solref=nutbolt.SOLREF))
    return pieces


def write_board(folder):
    """Write <folder>/board.xml + meshes/ (MJCF, one static body 'board'). As in sgs-nut/nutbolt.py, every piece
    collides in geom group 3 (not drawn) and every piece but the stud's thread has a drawn copy in group 2; the drawn
    thread is nutbolt's swept ridge. Returns {mass_kg, pieces}."""
    folder = Path(folder)
    (folder / 'meshes').mkdir(parents=True, exist_ok=True)
    root = ET.Element('mujoco', model='board')
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', autolimits='true')
    asset = ET.SubElement(root, 'asset')
    body = ET.SubElement(ET.SubElement(root, 'worldbody'), 'body', name='board')
    mass = 0.
    for piece, (points, density, rgba, *extra) in board_pieces().items():
        extra = extra[0] if extra else {}
        text, volume = gears.hull_obj(np.asarray(points, float))
        (folder / 'meshes' / f'{piece}.obj').write_text(text, encoding='utf-8')
        ET.SubElement(asset, 'mesh', name=piece, file=f'{piece}.obj')
        attributes = dict(name=piece, type='mesh', mesh=piece, density=f'{density:g}', rgba=rgba,
                          friction=f'{extra.get("friction", PLA_FRICTION):g} 0.005 0.0001')
        if 'solref' in extra:
            attributes['solref'] = extra['solref']
        ET.SubElement(body, 'geom', **attributes, group=nutbolt.COLLISION_GROUP)
        mass += volume * density
    drawn = dict(group=nutbolt.VISUAL_GROUP, contype='0', conaffinity='0', mass='0')
    for piece, (_, _, rgba, *_) in board_pieces().items():
        if 'thread' not in piece:
            ET.SubElement(body, 'geom', name=f'{piece}_visual', type='mesh', mesh=piece, rgba=rgba, **drawn)
    for piece, (text, rgba, position) in nutbolt.stud_visuals(STUD_XY, PLATE_TOP).items():
        (folder / 'meshes' / f'{piece}.obj').write_text(text, encoding='utf-8')
        ET.SubElement(asset, 'mesh', name=piece, file=f'{piece}.obj')
        ET.SubElement(body, 'geom', name=piece, type='mesh', mesh=piece, rgba=rgba, pos=' '.join(f'{v:g}' for v in position), **drawn)
    ET.indent(root)
    (folder / 'board.xml').write_bytes(ET.tostring(root, encoding='unicode').encode('utf-8') + b'\n')
    return dict(mass_kg=mass, pieces=len(board_pieces()))


# Things standing on the plate in every task's scene: name -> ((x, y), radius, height above the plate).
OBSTACLES = dict(stud=(STUD_XY, nutbolt.MAJOR_R, nutbolt.STUD_THREAD + nutbolt.PILOT_H),
                 **{f'gear_{kind}': (SHAFTS[kind], gears.MODULE * (gears.GEARS[kind]['teeth'] / 2 + 1), gears.GEARS[kind]['height'])
                    for kind in ('small', 'large')})
BEARING_GAP = .0003                  # the hinged gears ride this far above the plate (sgs-gear/build.py)
TOP_CAMERA = dict(id='top', width=1024, height=1024, fx=1900., eye=[0., -.42, .62], target=[0., -.06, .01])   # high front view (the arm is behind the board)
ROD_SEAT_XY_M, ROD_SEAT_Z_M = .0025, .0015                       # sgs-rod/build.py gates, at this board's hole
ROD_UPRIGHT_SIN = math.sin(math.radians(5.)) / math.sqrt(2.)


def write_parts(source, task, *, rod_density=PLA, rod_friction=None):
    """Write the board and the parts of one task ('gear', 'rod' or 'nut') under source/<name>/. The small and the
    large gear are part of the board's fixtures and are in every task's scene; the medium gear only in 'gear', the
    rod only in 'rod'; the nut is the nut task's own. Returns {name: {mass_kg, pieces}}.
    The rod is printed PLA by default (`rod_density`, friction PLA_FRICTION like the plate). No geom priority: MuJoCo
    takes the larger friction of a pair, so rod on plate is PLA_FRICTION and rod on the table is the table's 0.6.
    `rod_friction` is for a rod of another material (steel: 0.5)."""
    source = Path(source)
    report = {'board': write_board(source / 'board')}
    for kind in ('small', 'large'):
        pieces = {k: (v, PLA, gears.WHITE) for k, v in gears.gear_pieces(kind, bore=False).items()}
        report[f'gear_{kind}'] = gears.write_model(source / f'gear_{kind}', f'gear_{kind}', pieces, joint='hinge',
                                                   friction=PLA_FRICTION, bearing=gears.GEARS[kind]['bearing'])
    if task == 'gear':
        pieces = {k: (v, PLA, gears.WHITE) for k, v in gears.gear_pieces('medium', bore=True).items()}
        report['gear_medium'] = gears.write_model(source / 'gear_medium', 'gear_medium', pieces, joint='free', friction=PLA_FRICTION)
    elif task == 'rod':
        report['rod'] = rodboard.write_model(source / 'rod', 'rod', {'rod': (rodboard.rod_points(), rod_density, '0.72 0.72 0.74 1')},
                                             free=True, friction=PLA_FRICTION if rod_friction is None else rod_friction)
    return report


def fixture_pose(name):
    """(position, xyzw quaternion) of a board-mounted object (the board, the small or the large gear), board frame."""
    if name == 'board':
        return [0., 0., 0.], [0., 0., 0., 1.]
    kind = name.split('_')[1]
    yaw = math.pi / gears.GEARS[kind]['teeth'] if kind == 'small' else math.pi + math.pi / gears.GEARS[kind]['teeth']
    return [*SHAFTS[kind], PLATE_TOP + BEARING_GAP], [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]


def rod_goal():
    """sgs-rod's Goal at this board's hole: rod centre on the hole axis, standing on the hole floor, upright, 0.2 s."""
    x, y = HOLE_XY
    leaf = lambda **k: dict(kind='object_link_axis', subject='rod/rod', frame='board/board', **k)
    return dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=[
        leaf(index=0, lower=x - ROD_SEAT_XY_M, upper=x + ROD_SEAT_XY_M),
        leaf(index=1, lower=y - ROD_SEAT_XY_M, upper=y + ROD_SEAT_XY_M),
        leaf(index=2, lower=SEATED_Z - .001, upper=SEATED_Z + ROD_SEAT_Z_M),
        leaf(index=0, axis=2, lower=-ROD_UPRIGHT_SIN, upper=ROD_UPRIGHT_SIN),
        leaf(index=1, axis=2, lower=-ROD_UPRIGHT_SIN, upper=ROD_UPRIGHT_SIN)])])


# ----------------------------------------------------------------------------------------------------------------- CAD
def cad():
    """CadQuery solid of the printed plate, in millimetres (slicer units): the union of `printed_prisms` minus the
    pin holes, the bolt bore and the bolt head pocket."""
    import cadquery as cq
    mm = 1000.
    solid = None
    for outline, z0, z1 in printed_prisms().values():
        part = (cq.Workplane('XY').workplane(offset=z0 * mm).polyline([(x * mm, y * mm) for x, y in outline]).close()
                .extrude((z1 - z0) * mm))
        solid = part if solid is None else solid.union(part, clean=False)
    solid = solid.clean()
    cut = lambda xy, r, z0, z1: cq.Workplane('XY').workplane(offset=z0 * mm).center(xy[0] * mm, xy[1] * mm).circle(r * mm).extrude((z1 - z0) * mm)
    for xy in SHAFTS.values():
        solid = solid.cut(cut(xy, PIN_HOLE_D / 2, PLATE_TOP - PIN_DEPTH, PLATE_TOP + .001))
    solid = solid.cut(cut(STUD_XY, BOLT_BORE_D / 2, 0., PLATE_TOP + .001))
    pocket = (cq.Workplane('XY').workplane(offset=-1.).center(STUD_XY[0] * mm, STUD_XY[1] * mm)
              .polygon(6, HEX_POCKET_AF / math.cos(math.pi / 6) * mm).extrude(HEX_POCKET_H * mm + 1.))
    solid = solid.cut(pocket)
    # The rod bore stays the simulation's 24-gon: flats at 8.25 mm (a 16.5 mm bore), corners at 8.32 mm.
    return solid


def export(folder):
    """Write <folder>/sgs-baseplate.step and .stl (mm). Returns the file paths."""
    import cadquery as cq
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    solid = cad()
    step, stl = folder / 'sgs-baseplate.step', folder / 'sgs-baseplate.stl'
    cq.exporters.export(solid, str(step))
    cq.exporters.export(solid, str(stl), tolerance=.02, angularTolerance=.05)
    return step, stl


STUD_HEAD_H = .010                    # printed stud: hex head in the pocket (24 mm AF, 0.4 mm clearance), shank in the bore


def loose_parts():
    """{part: (count, [convex point sets])} of the printed loose parts, from the simulation's own generators (origin on
    the part axis, its print bed at z = 0 except the stud, whose head bottom is at z = -PLATE_TOP). The nut's thread is
    the continuous ridge of the same helix whose lugs the simulation collides with (`nutbolt.thread_pieces` with
    `lug=None`); the dowels and the stud add the length below the plate top that the simulation keeps solid."""
    nb, half = nutbolt, 7 / 16 * nutbolt.PITCH
    nut = [v for k, v in nb.nut_pieces().items() if k.startswith('body')]
    nut += list(nb.thread_pieces(half, nb.NUT_HEIGHT - half, internal=True, segments=nb.STUD_SEGMENTS).values())
    head_r = (HEX_POCKET_AF - .0004) / 2 / math.cos(math.pi / 6)
    head = np.array([[head_r * math.cos(a), head_r * math.sin(a), z] for a in np.arange(6) * math.pi / 3 + math.pi / 6
                     for z in (-PLATE_TOP, -PLATE_TOP + STUD_HEAD_H)])
    shank = nb.lathe([(nb.MAJOR_R - nb.RADIAL_CLEARANCE, -PLATE_TOP + STUD_HEAD_H - .0005), (nb.MAJOR_R - nb.RADIAL_CLEARANCE, -.0015),
                      (nb.MINOR_R - nb.RADIAL_CLEARANCE, 0.)], sides=48)
    stud = [head, shank, *nb.stud_pieces((0., 0.), 0.).values()]
    length = PIN_DEPTH + gears.SHAFT_H   # 20 mm in the plate, 20 mm proud with sgs-gear's 1.5 mm top chamfer
    dowel = [gears.lathe([(PIN_R - .0005, 0.), (PIN_R, .0005), (PIN_R, length - .0015), (PIN_R - .0015, length)])]
    parts = dict(rod=(1, [rodboard.rod_points() + [0., 0., ROD_L / 2]]), nut=(1, nut), stud=(1, stud), dowel=(3, dowel))
    for kind in ('small', 'medium', 'large'):
        parts[f'gear_{kind}'] = (1, list(gears.gear_pieces(kind, bore=True).values()))
    return parts


def export_parts(folder):
    """Write <folder>/sgs-<part>.stl (mm, the union of the part's convex pieces) for every loose part.
    Returns {part: {count, volume_cm3, mass_g, watertight, file}}."""
    import manifold3d
    import trimesh
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    for part, (count, pieces) in loose_parts().items():
        solid = manifold3d.Manifold.batch_boolean([manifold3d.Manifold.hull_points(np.asarray(p, float) * 1000.) for p in pieces],
                                                  manifold3d.OpType.Add)
        mesh = solid.to_mesh()
        tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
        tm.export(folder / f'sgs-{part}.stl')
        report[part] = dict(count=count, volume_cm3=round(tm.volume / 1000., 3), mass_g=round(tm.volume / 1000. * PLA / 1000., 2),
                            watertight=bool(tm.is_watertight), file=f'sgs-{part}.stl')
    return report


def check_consistency(stl, samples=400000, seed=0):
    """Sample points over the plate's bounding box and compare 'inside the printed STL' with 'inside a simulation
    hull of a printed piece'. Points inside the holes that steel parts fill (pins, bolt) are counted separately.
    Returns a dict of volumes in cm3."""
    import trimesh
    from scipy.spatial import ConvexHull
    mesh = trimesh.load(stl)
    mesh.apply_scale(.001)
    x0, x1, y0, y1 = FOOTPRINT
    rng = np.random.default_rng(seed)
    points = rng.uniform([x0, y0, 0.], [x1, y1, PLATE_TOP], (samples, 3))
    in_cad = mesh.contains(points)
    in_sim = np.zeros(samples, bool)
    for outline, z0, z1 in printed_prisms().values():
        hull = ConvexHull(prism_points(outline, z0, z1))
        in_sim |= np.all(points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-9, axis=1)
    filled = np.zeros(samples, bool)
    near = lambda xy, r: np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1]) <= r
    for xy in SHAFTS.values():
        filled |= near(xy, PIN_HOLE_D / 2 + 1e-4)
    filled |= near(STUD_XY, HEX_POCKET_AF / math.cos(math.pi / 6) / 2 + 1e-4)
    cell = (x1 - x0) * (y1 - y0) * PLATE_TOP / samples * 1e6
    return dict(printed_cm3=round(float(in_cad.sum() * cell), 1), sim_cm3=round(float(in_sim.sum() * cell), 1),
                sim_only_hardware_cm3=round(float((in_sim & ~in_cad & filled).sum() * cell), 2),
                sim_only_other_cm3=round(float((in_sim & ~in_cad & ~filled).sum() * cell), 2),
                cad_only_cm3=round(float((in_cad & ~in_sim).sum() * cell), 2), watertight=bool(mesh.is_watertight),
                mesh_volume_cm3=round(float(mesh.volume * 1e6), 1), extents_mm=[round(float(v) * 1000, 2) for v in mesh.extents])


def sketch(path):
    """Top-view layout sketch (PNG) of the board, fixtures, part starts and the robot base."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
    mm = 1000.
    x0, x1, y0, y1 = FOOTPRINT
    fig, ax = plt.subplots(figsize=(7, 8.5))
    ax.add_patch(Rectangle((x0 * mm, y0 * mm), (x1 - x0) * mm, (y1 - y0) * mm, fc='#f4c48a', ec='k'))
    for x in RIBS_X:
        ax.plot([x * mm] * 2, [y0 * mm, y1 * mm], color='#c98a3e', lw=.6, ls=':')
    for y in RIBS_Y:
        ax.plot([x0 * mm, x1 * mm], [y * mm] * 2, color='#c98a3e', lw=.6, ls=':')
    for kind, xy in SHAFTS.items():
        spec = gears.GEARS[kind]
        tip = gears.MODULE * spec['teeth'] / 2 + gears.MODULE
        ax.add_patch(Circle((xy[0] * mm, xy[1] * mm), tip * mm, fc='none' if kind == 'medium' else '#ffffffaa', ec='k',
                            ls='--' if kind == 'medium' else '-'))
        ax.add_patch(Circle((xy[0] * mm, xy[1] * mm), PIN_R * mm, fc='grey'))
        ax.annotate(f'{kind} shaft', (xy[0] * mm, (xy[1] - tip) * mm - 5), ha='center', fontsize=7)
    tip = gears.MODULE * gears.GEARS['medium']['teeth'] / 2 + gears.MODULE
    ax.add_patch(Circle((GEAR_START[0] * mm, GEAR_START[1] * mm), tip * mm, fc='#ffffff88', ec='b', ls='-.'))
    ax.annotate('medium gear start', (GEAR_START[0] * mm, GEAR_START[1] * mm), ha='center', fontsize=7, color='b')
    ax.add_patch(Circle((0., 20.), tip * mm, fc='none', ec='b', ls=':'))
    ax.annotate('gear lean spot\n(robot frame)', (0., 28.), ha='center', fontsize=7, color='b')
    ax.add_patch(Circle((HOLE_XY[0] * mm, HOLE_XY[1] * mm), (ROD_R + HOLE_CLEARANCE) * mm, fc='k'))
    ax.annotate('rod hole 16.5', (HOLE_XY[0] * mm, HOLE_XY[1] * mm + 11), ha='center', fontsize=7)
    u = np.array([math.cos(ROD_START_YAW), math.sin(ROD_START_YAW)])
    n = np.array([-u[1], u[0]])
    c = np.array(ROD_START)
    corners = [c + s * u * ROD_L / 2 + t * n * ROD_R for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_patch(Polygon([p * mm for p in corners], fc='#aaaaaa', ec='k'))
    ax.annotate('rod start', (c[0] * mm, c[1] * mm - 14), ha='center', fontsize=7)
    ax.add_patch(Circle((STUD_XY[0] * mm, STUD_XY[1] * mm), nutbolt.MAJOR_R * mm, fc='k'))
    ax.add_patch(Circle((STUD_XY[0] * mm, STUD_XY[1] * mm), nutbolt.NUT_FLATS / math.cos(math.pi / 6) / 2 * mm, fc='none', ec='k', ls='--'))
    ax.annotate('M16 stud', (STUD_XY[0] * mm, STUD_XY[1] * mm + 17), ha='center', fontsize=7)
    (zx0, zx1), (zy0, zy1) = NUT_ZONE
    ax.add_patch(Rectangle((zx0 * mm, zy0 * mm), (zx1 - zx0) * mm, (zy1 - zy0) * mm, fc='none', ec='g', ls=':'))
    ax.add_patch(Circle((NUT_START[0] * mm, NUT_START[1] * mm), nutbolt.NUT_FLATS / math.cos(math.pi / 6) / 2 * mm, fc='#cccccc', ec='k'))
    ax.annotate('nut start', (NUT_START[0] * mm, zy0 * mm - 6), ha='center', fontsize=7)
    ax.annotate('robot base\n(0, 270)', (0., (y1 * mm) + 22), ha='center', fontsize=8)
    ax.annotate('', xy=(0., y1 * mm + 2), xytext=(0., y1 * mm + 20), arrowprops=dict(arrowstyle='->'))
    ax.set_xlim(x0 * mm - 10, x1 * mm + 10)
    ax.set_ylim(y0 * mm - 10, y1 * mm + 40)
    ax.set_aspect('equal')
    ax.set_xlabel('x mm (board frame)')
    ax.set_ylabel('y mm (towards robot)')
    ax.set_title(f'SGS shared baseplate {round((x1 - x0) * mm)} x {round((y1 - y0) * mm)} mm, top {PLATE_TOP * mm:g} mm')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=HERE / 'print')
    parser.add_argument('--sketch', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--parts', action='store_true', help='also write the loose parts (rod, nut, stud, dowels, gears)')
    args = parser.parse_args()
    if args.sketch:
        sketch(args.sketch)
    step, stl = export(args.out)
    print(step, stl)
    if args.parts:
        print(json.dumps(export_parts(args.out)))
    if args.check:
        print(json.dumps(check_consistency(stl)))
