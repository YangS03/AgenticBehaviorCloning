"""Blender model of the tape measure, the big-button remote and the drawer's intermediate slide rail.

    blender -b --factory-startup --python models.py -- <output folder>

Writes one OBJ per part and material (metres, Blender axes = MJCF axes: +Z up; the tape blade and the drawer pull
along -Y). mechanisms.py places them in the MJCF; the meshes are visual only, the colliders are authored there.
Frames (the MJCF body each mesh belongs to):
  tape_case_*, tape_clip, tape_mouth: housing, origin at the centre of its bottom face, mouth at y = -CASE_Y/2
  tape_button: lock slider, origin at its bottom centre
  tape_blade: one blade segment, origin at its front (-Y) end, running +Y, top face edges at z = 0
  tape_hook: end hook, origin at the back end of its top plate on the blade top; the lip is HOOK_L further -Y
  remote_body: remote, origin at the centre of its bottom face
  key_cap, key_power, label_<key>: one key, origin at the centre of its bottom face
  rail: one intermediate slide member, origin at its front (-Y) end, bottom centre
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy

OUT = Path(sys.argv[sys.argv.index('--') + 1])
OUT.mkdir(parents=True, exist_ok=True)

# Tape measure (5 m / 25 mm class, metres).
CASE = (0.040, 0.070, 0.068)
BLADE_W, BLADE_L, BLADE_T, BLADE_CUP = 0.025, 0.056, 0.0006, 0.0018
HOOK_W, HOOK_L, HOOK_H, HOOK_T = 0.0275, 0.030, 0.012, 0.0012
BUTTON = (0.014, 0.022, 0.007)
# Remote with 13 keys.
REMOTE = (0.090, 0.200, 0.020)
KEY = (0.019, 0.017, 0.008)
KEYS = {'1': (-0.026, 0.042), '2': (0., 0.042), '3': (0.026, 0.042),
        '4': (-0.026, 0.018), '5': (0., 0.018), '6': (0.026, 0.018),
        '7': (-0.026, -0.006), '8': (0., -0.006), '9': (0.026, -0.006),
        'star': (-0.026, -0.030), '0': (0., -0.030), 'hash': (0.026, -0.030)}
LABELS = {'star': '*', 'hash': '#'}
# Intermediate slide member: galvanised C channel.
RAIL = (0.006, 0.330, 0.028, 0.0012)


def clear():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for block in (bpy.data.meshes, bpy.data.curves, bpy.data.materials):
        for item in list(block):
            block.remove(item)


def bevelled_box(name, size, centre, radius, segments=4):
    bpy.ops.mesh.primitive_cube_add(size=1., location=centre)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    mod = obj.modifiers.new('bevel', 'BEVEL')
    mod.width, mod.segments, mod.limit_method = radius, segments, 'NONE'
    bpy.ops.object.modifier_apply(modifier='bevel')
    for face in obj.data.polygons:
        face.use_smooth = True
    return obj


def join(name, objects):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    objects[0].name = name
    return objects[0]


def export(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(filepath=str(OUT / f'{obj.name}.obj'), export_selected_objects=True, export_materials=False,
                          apply_modifiers=True, export_uv=False, export_normals=False, forward_axis='Y', up_axis='Z')


def strip(name, width, length, thickness, cup, cuts=8):
    """Cupped strip along +Y from y = 0, top surface through z = 0 at its edges."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    xs = [width * (i / cuts - .5) for i in range(cuts + 1)]
    top = lambda x: cup * ((2 * x / width) ** 2 - 1)
    rows = []
    for y in (0., length):
        rows.append([bm.verts.new((x, y, top(x))) for x in xs] + [bm.verts.new((x, y, top(x) - thickness)) for x in reversed(xs)])
    n = len(rows[0])
    for i in range(n):
        bm.faces.new((rows[0][i], rows[0][(i + 1) % n], rows[1][(i + 1) % n], rows[1][i]))
    bm.faces.new(rows[0][::-1])
    bm.faces.new(rows[1])
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def channel(name, depth, length, height, wall):
    """C channel open towards +X (the drawer side), along -Y from y = 0, bottom at z = 0."""
    d, h, t = depth, height, wall
    profile = [(-d / 2, 0.), (d / 2, 0.), (d / 2, t), (-d / 2 + t, t), (-d / 2 + t, h - t), (d / 2, h - t), (d / 2, h), (-d / 2, h)]
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    front = [bm.verts.new((x, 0., z)) for x, z in profile]
    back = [bm.verts.new((x, -length, z)) for x, z in profile]
    n = len(profile)
    for i in range(n):
        bm.faces.new((front[i], front[(i + 1) % n], back[(i + 1) % n], back[i]))
    for ring in (front, back):
        # The C profile is not convex: two quads and a bar cover it.
        bm.faces.new((ring[0], ring[1], ring[2], ring[3]))
        bm.faces.new((ring[0], ring[3], ring[4], ring[7]))
        bm.faces.new((ring[7], ring[4], ring[5], ring[6]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def label(name, text, height):
    bpy.ops.object.text_add(location=(0., 0., 0.))
    obj = bpy.context.object
    obj.data.body = text
    obj.data.size = height
    obj.data.extrude = 0.00025
    obj.data.align_x, obj.data.align_y = 'CENTER', 'CENTER'
    bpy.ops.object.convert(target='MESH')
    obj.name = name
    return obj


clear()
# ---- tape measure housing
cx, cy, cz = CASE
case = bevelled_box('tape_case_shell', (cx, cy, cz), (0., 0., cz / 2), 0.014, 5)
# The blade guide slot: a cut-out lip at the bottom front where the blade leaves.
export(case)
panels = []
for side in (-1, 1):
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.027, depth=0.003,
                                        location=(side * (cx / 2 + 0.0008), 0.004, 0.036), rotation=(0., math.pi / 2, 0.))
    disc = bpy.context.object
    mod = disc.modifiers.new('bevel', 'BEVEL')
    mod.width, mod.segments, mod.limit_method = 0.001, 1, 'NONE'
    bpy.ops.object.modifier_apply(modifier='bevel')
    panels.append(disc)
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.006, depth=0.0016,
                                        location=(side * (cx / 2 + 0.0028), 0.004, 0.036), rotation=(0., math.pi / 2, 0.))
    panels.append(bpy.context.object)          # the drum screw boss
export(join('tape_case_grip', panels))
clip = join('tape_clip', [bevelled_box('c1', (0.0016, 0.016, 0.046), (cx / 2 + 0.0045, 0.012, 0.031), 0.0006, 2),
                          bevelled_box('c2', (0.0055, 0.016, 0.0016), (cx / 2 + 0.002, 0.012, 0.0538), 0.0006, 2)])
export(clip)
mouth = join('tape_mouth', [bevelled_box('m1', (0.032, 0.006, 0.0035), (0., -cy / 2 + 0.0015, 0.0022), 0.001, 2),
                            bevelled_box('m2', (0.032, 0.006, 0.003), (0., -cy / 2 + 0.0015, 0.0098), 0.001, 2)])
export(mouth)
bx, by, bz = BUTTON
export(bevelled_box('tape_button', BUTTON, (0., 0., bz / 2), 0.003, 3))

clear()
# ---- blade segment and hook
export(strip('tape_blade', BLADE_W, BLADE_L, BLADE_T, BLADE_CUP))
plates = [bevelled_box('h_top', (HOOK_W, HOOK_L, HOOK_T), (0., -HOOK_L / 2, HOOK_T / 2), 0.0004, 1),
          bevelled_box('h_lip', (HOOK_W, HOOK_T, HOOK_H), (0., -HOOK_L + HOOK_T / 2, HOOK_T - HOOK_H / 2), 0.0004, 1)]
for side in (-1, 1):
    plates.append(bevelled_box('h_side', (HOOK_T, HOOK_L - 0.006, HOOK_H - 0.002),
                               (side * (HOOK_W - HOOK_T) / 2, -HOOK_L / 2 - 0.003, HOOK_T - (HOOK_H - 0.002) / 2), 0.0004, 1))
for x in (-0.006, 0.006):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=0.0017, location=(x, -0.007, HOOK_T))
    rivet = bpy.context.object
    rivet.scale = (1., 1., 0.45)
    bpy.ops.object.transform_apply(scale=True)
    plates.append(rivet)
export(join('tape_hook', plates))

clear()
# ---- remote
rx, ry, rz = REMOTE
body = bevelled_box('remote_body', REMOTE, (0., 0., rz / 2), 0.008, 5)
export(body)
kx, ky, kz = KEY
export(bevelled_box('key_cap', KEY, (0., 0., kz / 2), 0.0028, 3))
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.010, depth=kz, location=(0., 0., kz / 2))
power = bpy.context.object
power.name = 'key_power'
mod = power.modifiers.new('bevel', 'BEVEL')
mod.width, mod.segments, mod.limit_method = 0.0025, 2, 'NONE'
bpy.ops.object.modifier_apply(modifier='bevel')
export(power)
for key in KEYS:
    text = label(f'label_{key}', LABELS.get(key, key), 0.0105)
    text.location = (0., -0.0006 if key in LABELS else 0., kz)
    export(text)
# Power symbol: a broken ring and a bar.
bpy.ops.mesh.primitive_torus_add(major_radius=0.0042, minor_radius=0.0007, major_segments=32, minor_segments=8, location=(0., 0., kz))
ring = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
bm = bmesh.from_edit_mesh(ring.data)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y > 0.0025 and abs(v.co.x) < 0.0022], context='VERTS')
bmesh.update_edit_mesh(ring.data)
bpy.ops.object.mode_set(mode='OBJECT')
bar = bevelled_box('bar', (0.0014, 0.0055, 0.0014), (0., 0.0032, kz), 0.0003, 1)
export(join('label_power', [ring, bar]))

clear()
# ---- intermediate slide member
dx, ly, hz, wall = RAIL
export(channel('rail', dx, ly, hz, wall))
print('MODELS', sorted(p.name for p in OUT.glob('*.obj')))
