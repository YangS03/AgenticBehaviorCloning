"""Visual meshes of the Adept MobileRobots (Laser) PowerBot, built in Blender from the vendor datasheet.

No vendor CAD exists: the only public model (amr-ros-config powerbot.urdf, after ubc-ros-pkg powerbot_defs) is
boxes. Shapes follow the photos and the side/top drawings of the Laser PowerBot datasheet
(https://www.generationrobots.com/media/PowerBot-PWRB-RevA.pdf): yellow powder-coated body, black anodized top plate
with front and rear arcs, a sonar ring under each arc (28 transducers), segmented black bumpers at floor level, the
laser under the front arc, pneumatic drive tyres with grey rims and solid rubber rear casters. Sizes follow the
PowerBot manual (PowerBotMan3.pdf, chapter 3): 900 x 660 x 480 mm overall, a roughly 625 x 830 mm oval deck, 263 mm
tyres, two stop buttons near the rear of the deck, laser beam 220 mm above the floor. The collision primitives in
model.xml follow these meshes (chassis boxes along the deck and bumper arcs, laser box, fork boxes).

    blender -b --factory-startup --disable-autoexec --python build_visual.py -- <out dir>

writes one Wavefront OBJ per (body, material), in that body's frame (metres, MJCF axes), into <out dir>.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

OUT = Path(sys.argv[sys.argv.index('--') + 1])
PLATE_R, PLATE_Y = .40, .3125            # top plate arc radius, half width (625 mm deck)
FRONT_X, REAR_X = .315, -.515            # deck tips (830 mm deck centred on x = -0.1)
BUMPER_OUT, BUMPER_IN = PLATE_R + .035, PLATE_R - .005  # bumper arc radii: tips at 0.35 / -0.55 (900 mm overall)
FRONT_C, REAR_C = FRONT_X - PLATE_R, REAR_X + PLATE_R
BODY = (-.47, .19, .235, .075, .465)     # yellow hull: x0, x1, half width, z0, z1
CORNER_R = .035
LASER = Vector((.27, 0, .145))           # laser body origin in the chassis frame
CASTERS = [(-.37, .2), (-.37, -.2)]      # swivel axes; wheel trails 0.045 m behind
ESTOP_X, ESTOPS = -.40, (.235, -.235)     # stop buttons on the deck
parts = []                               # (object, file stem)


def obj_from(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    mesh.validate()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    return ob


def prism(name, outline, z0, z1):
    """Closed prism over a counter-clockwise outline [(x, y)]."""
    n = len(outline)
    verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return obj_from(name, verts, faces)


def revolve(name, profile, segments, radius_fn=None):
    """Solid of revolution about the y axis; profile [(r, y)] is a closed loop; r == 0 points become poles."""
    verts, rings = [], []
    for j, (r, y) in enumerate(profile):
        ring = []
        for i in range(segments):
            a = 2 * math.pi * i / segments
            rr = radius_fn(r, y, a) if radius_fn else r
            if r == 0 and i:
                ring.append(ring[0])
                continue
            ring.append(len(verts))
            verts.append((rr * math.cos(a), y, rr * math.sin(a)))
        rings.append(ring)
    faces = []
    m = len(profile)
    for j in range(m):
        a, b = rings[j], rings[(j + 1) % m]
        for i in range(segments):
            quad = [a[i], a[(i + 1) % segments], b[(i + 1) % segments], b[i]]
            quad = [v for k, v in enumerate(quad) if v not in quad[:k]]
            if len(quad) >= 3:
                faces.append(quad)
    return obj_from(name, verts, faces)


def cylinder(name, r, depth, segments=48):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, vertices=segments)
    ob = bpy.context.active_object
    ob.name = name
    return ob


def box(name, lo, hi):
    lo, hi = Vector(lo), Vector(hi)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(lo + hi) / 2)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = hi - lo
    apply(ob)
    return ob


def apply(ob):
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def bevel(ob, width, segments=3, angle=30):
    mod = ob.modifiers.new('bevel', 'BEVEL')
    mod.width, mod.segments, mod.limit_method = width, segments, 'ANGLE'
    mod.angle_limit = math.radians(angle)
    mod.harden_normals = False
    finish(ob)


def cut(ob, cutter, operation='DIFFERENCE'):
    mod = ob.modifiers.new('bool', 'BOOLEAN')
    mod.operation, mod.object, mod.solver = operation, cutter, 'EXACT'
    finish(ob)
    bpy.data.objects.remove(cutter)


def finish(ob):
    bpy.context.view_layer.objects.active = ob
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def place(ob, matrix):
    ob.matrix_world = matrix @ ob.matrix_world
    apply(ob)
    return ob


def keep(ob, stem):
    parts.append((ob, stem))
    return ob


def rounded_rect(x0, x1, y0, y1, r, seg=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def plate_outline(inset=0., n=40):
    """Top plate: straight sides joined by front and rear arcs of PLATE_R (datasheet top view)."""
    r, half = PLATE_R - inset, PLATE_Y - inset
    phi = math.asin(half / r)
    pts = [(FRONT_C + r * math.cos(a), r * math.sin(a)) for a in (-phi + 2 * phi * k / n for k in range(n + 1))]
    pts += [(REAR_C - r * math.cos(a), r * math.sin(a)) for a in (phi - 2 * phi * k / n for k in range(n + 1))]
    return pts


def arc_band(name, centre, sign, r0, r1, a0, a1, z0, z1, n=12):
    """Ring sector between radii r0 < r1 and angles a0 < a1 around (centre, 0); sign -1 mirrors it to the rear."""
    outer = [(centre + sign * r1 * math.cos(a), r1 * math.sin(a)) for a in (a0 + (a1 - a0) * k / n for k in range(n + 1))]
    inner = [(centre + sign * r0 * math.cos(a), r0 * math.sin(a)) for a in (a1 - (a1 - a0) * k / n for k in range(n + 1))]
    pts = outer + inner
    if sign < 0:
        pts.reverse()
    return prism(name, pts, z0, z1)


def join(objects, name):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    objects[0].name = name
    return objects[0]


# --- chassis -----------------------------------------------------------------------------------------------------
x0, x1, half, z0, z1 = BODY
hull = prism('hull', rounded_rect(x0, x1, -half, half, CORNER_R), z0, z1)
bevel(hull, .006)
def caster_wells(ob):
    """Cut the rear caster wells: a swivelling 0.095 m caster with 0.045 m trail sweeps r 0.142."""
    for cx, cy in CASTERS:
        well = cylinder('well', .158, .3, 64)
        well.location = (cx, cy, z0 + .14 - .15)
        apply(well)
        cut(ob, well)


caster_wells(hull)
keep(hull, 'chassis_body')

plate = prism('plate', plate_outline(), .465, .48)
bevel(plate, .004, 2)
keep(plate, 'chassis_plate')

housings = []
for centre, sign in ((FRONT_C, 1), (REAR_C, -1)):  # sonar housings under each plate arc
    inset = .014
    r = PLATE_R - inset
    phi = math.asin((PLATE_Y - inset) / r)
    h = arc_band('sonar_housing', centre, sign, r - .095, r, -phi, phi, .405, .465, 40)
    cut(h, box('clip', (x0, -half, .3), (x1, half, .5)))  # only the part outside the yellow hull
    bevel(h, .003, 2)
    housings.append(h)

discs = []
for centre, sign in ((FRONT_C, 1), (REAR_C, -1)):  # 14 transducers per arc = the 28-module ring
    r = PLATE_R - .014
    span = math.radians(44)
    for k in range(14):
        a = -span + 2 * span * k / 13
        d = cylinder('sonar', .0185, .008, 32)
        d.rotation_euler = (0, math.pi / 2, 0)
        apply(d)
        place(d, Matrix.Translation((centre + sign * (r + .001) * math.cos(a), r * math.sin(a), .435))
              @ Matrix.Rotation(a if sign > 0 else math.pi - a, 4, 'Z'))
        discs.append(d)
keep(join(discs, 'discs'), 'chassis_sonar')

bumpers = []
for centre, sign in ((FRONT_C, 1), (REAR_C, -1)):  # five-segment rubber bumpers at floor level
    span, gap = math.radians(47), math.radians(1.2)
    for k in range(5):
        a0 = -span + 2 * span * k / 5 + gap / 2
        a1 = -span + 2 * span * (k + 1) / 5 - gap / 2
        seg = arc_band('bumper', centre, sign, BUMPER_IN, BUMPER_OUT, a0, a1, .075, .125, 10)
        bevel(seg, .006, 3)
        if sign < 0:
            caster_wells(seg)
            finish(seg)
            if not seg.data.polygons:
                continue
        bumpers.append(seg)
keep(join(bumpers, 'bumpers'), 'chassis_bumper')

trim = []
for centre, sign in ((FRONT_C, 1), (REAR_C, -1)):  # dark decks between hull ends and bumpers
    r = BUMPER_IN
    phi = math.asin(.2 / r)
    d = arc_band('deck', centre, sign, .05, r, -phi, phi, .08, .12, 24)
    clip = box('clip', (x1 - .02, -1, 0), (1, 1, 1)) if sign > 0 else box('clip', (-1, -1, 0), (x0 + .02, 1, 1))
    cut(d, clip, 'INTERSECT')
    if sign < 0:
        caster_wells(d)
    trim.append(d)
for side in (1, -1):  # cooling fans on the side panels (datasheet side view)
    for fx in (-.33, -.19):
        fan = cylinder('fan', .047, .006, 48)
        fan.rotation_euler = (math.pi / 2, 0, 0)
        fan.location = (fx, side * (half + .002), .33)
        apply(fan)
        bevel(fan, .0015, 2)
        housings.append(fan)
        for bar in range(4):
            g = box('grille', (fx - .043, side * (half + .006) - .0015, .312 + .012 * bar),
                    (fx + .043, side * (half + .006) + .0015, .318 + .012 * bar))
            trim.append(g)
    panel = box('panel', (-.08, side * (half + .001) - .002, .3), (.08, side * (half + .001) + .002, .38))
    bevel(panel, .002, 2)
    trim.append(panel)
console = box('console', (-.40, .04, .4795), (-.24, .19, .484))  # top panel: switches, indicators, joystick port
bevel(console, .002, 2)
trim.append(console)
for ey in ESTOPS:
    collar = cylinder('collar', .022, .006, 40)
    collar.location = (ESTOP_X, ey, .483)
    apply(collar)
    trim.append(collar)
keep(join(trim, 'trim'), 'chassis_trim')
keep(join(housings, 'plastic'), 'chassis_plastic')  # sonar housings and fan guards

stops = []
for ey in ESTOPS:  # two emergency stops near the rear corners of the deck
    s = cylinder('estop', .016, .014, 40)
    s.location = (ESTOP_X, ey, .493)
    apply(s)
    bevel(s, .003, 3)
    stops.append(s)
for k in range(3):  # console indicators
    lamp = cylinder('lamp', .006, .004, 20)
    lamp.location = (-.37 + .04 * k, .15, .485)
    apply(lamp)
    stops.append(lamp)
keep(join(stops, 'estops'), 'chassis_estop')

# --- laser (body frame at LASER) ---------------------------------------------------------------------------------
to_laser = Matrix.Translation(-LASER)
base = box('laser_base', (.198, -.072, .127), (.335, .072, .178))
bevel(base, .008, 3)
head = cylinder('laser_head', .066, .03, 64)
head.location = (.262, 0, .2045)
apply(head)
neck = box('laser_neck', (.198, -.06, .176), (.29, .06, .22))
cap = cylinder('laser_cap', .066, .007, 64)
cap.location = (.262, 0, .2155)
apply(cap)
for part in (head, neck, cap):  # one closed surface, no faces inside it
    cut(base, part, 'UNION')
laser = base
bevel(laser, .002, 2)
keep(place(laser, to_laser), 'laser_body')
window = revolve('laser_window', [(.0675, .178), (.0675, .212), (.0645, .212), (.0645, .178)], 64)
window.rotation_euler = (math.pi / 2, 0, 0)  # revolve() spins about y; the scan window spins about z
apply(window)
window.location = (.262, 0, 0)
apply(window)
clip = box('clip', (.262, -1, -1), (1, 1, 1))
cut(window, clip, 'INTERSECT')
keep(place(window, to_laser), 'laser_window')

# --- wheels (each in its own body frame: axle along y, outer face +y) ---------------------------------------------
def tyre_profile(r_in, r_out, half_w, n=28, p=4.):
    rc, a = (r_in + r_out) / 2, (r_out - r_in) / 2
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        pts.append((rc + a * math.copysign(abs(c) ** (2 / p), c), half_w * math.copysign(abs(s) ** (2 / p), s)))
    return pts


def tread(blocks, depth, r_out, half_w):
    def fn(r, y, a):
        if r < r_out - .006 or abs(y) > half_w * .85:
            return r
        if abs(y) < half_w * .08:
            return r - depth  # centre groove
        phase = (a * blocks / (2 * math.pi) + (.5 if y > 0 else 0)) % 1
        return r - depth if phase < .22 else r
    return fn


drive_tyre = revolve('drive_tyre', tyre_profile(.072, .1315, .045, 24), 360, tread(45, .005, .1315, .045))
keep(drive_tyre, 'drive_tyre')
rim = revolve('drive_rim', [(0, .047), (.026, .047), (.03, .04), (.05, .034), (.069, .037), (.077, .043),
                            (.079, .039), (.073, .031), (.0725, -.031), (.078, -.038), (.077, -.043), (.06, -.036),
                            (.02, -.034), (0, -.034)], 96)
lugs = []
for k in range(5):
    a = 2 * math.pi * k / 5
    lug = cylinder('lug', .0055, .008, 16)
    lug.rotation_euler = (math.pi / 2, 0, 0)
    lug.location = (.042 * math.cos(a), .037, .042 * math.sin(a))
    apply(lug)
    lugs.append(lug)
keep(join([rim] + lugs, 'drive_rim'), 'drive_rim')

caster_tyre = revolve('caster_tyre', tyre_profile(.052, .095, .0225, 24, 6.), 120)
keep(caster_tyre, 'caster_tyre')
keep(revolve('caster_rim', [(0, .025), (.02, .025), (.03, .019), (.053, .018), (.054, -.018), (.03, -.019),
                            (.02, -.025), (0, -.025)], 64), 'caster_rim')

# fork in the fork body frame: swivel axis z through the origin, wheel axle at (-0.045, 0, 0)
fork = []
top = cylinder('swivel', .05, .012, 48)
top.location = (0, 0, .112)
apply(top)
fork.append(top)
stem = cylinder('stem', .018, .02, 32)
stem.location = (0, 0, .126)
apply(stem)
fork.append(stem)
for side in (1, -1):
    leg = prism('leg', [(-.06, -.02), (.02, -.02), (.02, .106), (-.06, .106)], -.0035, .0035)
    leg.rotation_euler = (math.pi / 2, 0, 0)  # outline x-z, thickness along y
    apply(leg)
    leg.location = (0, side * .0305, 0)
    apply(leg)
    fork.append(leg)
bridge = box('bridge', (-.03, -.034, .1), (.025, .034, .108))
fork.append(bridge)
axle = cylinder('axle', .008, .076, 20)
axle.rotation_euler = (math.pi / 2, 0, 0)
axle.location = (-.045, 0, 0)
apply(axle)
fork.append(axle)
keep(join(fork, 'fork'), 'caster_fork')

# --- export -------------------------------------------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
for ob, stem in parts:
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    bpy.ops.wm.obj_export(filepath=str(OUT / (stem + '.obj')), export_selected_objects=True, export_uv=False,
                          export_normals=True, export_materials=False, export_triangulated_mesh=True,
                          forward_axis='Y', up_axis='Z', apply_modifiers=True)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    manifold = all(e.is_manifold for e in bm.edges)
    lo = [min(v.co[i] for v in bm.verts) for i in range(3)]
    hi = [max(v.co[i] for v in bm.verts) for i in range(3)]
    print(f'PART {stem} faces={len(bm.faces)} manifold={manifold} lo={[round(v, 4) for v in lo]} '
          f'hi={[round(v, 4) for v in hi]}')
    bm.free()
