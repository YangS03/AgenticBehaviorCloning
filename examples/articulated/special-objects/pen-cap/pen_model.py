"""Blender model of the pen-cap example's ballpoint pen in its desk holder (visual meshes only; pen.xml keeps the
colliders). The asset library has no pen whose cap is a separate part, so the pen is modelled here.

    blender -b --factory-startup --python pen_model.py -- <out dir>

Writes one OBJ per part, metres, Z up, in the frame of its MJCF body: holder.obj, barrel.obj, trim.obj (pen body,
origin at the pen object's origin) and cap.obj, clip.obj (cap body, origin at the barrel end the cap seats on).
Colours are set on the geoms in pen.xml.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy

OUT = Path(sys.argv[sys.argv.index('--') + 1])
SEGMENTS = 48


def lathe(name, profile, closed_top=False):
    """Surface of revolution about Z of the (r, z) polyline `profile` (r = 0 ends close on the axis)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for k in range(SEGMENTS):
        a = 2 * math.pi * k / SEGMENTS
        rings.append([bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for r, z in profile])
    for k in range(SEGMENTS):
        a, b = rings[k], rings[(k + 1) % SEGMENTS]
        for i in range(len(profile) - 1):
            quad = [a[i], b[i], b[i + 1], a[i + 1]]
            if len({v.co.to_tuple(9) for v in quad}) >= 3:
                bm.faces.new([v for j, v in enumerate(quad) if v.co.to_tuple(9) not in {w.co.to_tuple(9) for w in quad[:j]}])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def arc(r0, z0, radius, start, stop, n=8):
    return [(r0 + radius * math.cos(start + (stop - start) * i / n), z0 + radius * math.sin(start + (stop - start) * i / n))
            for i in range(n + 1)]


def box(name, centre, half, bevel=0.0004):
    bpy.ops.mesh.primitive_cube_add(size=2, location=centre)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = half
    bpy.ops.object.transform_apply(scale=True)
    mod = obj.modifiers.new('bevel', 'BEVEL')
    mod.width, mod.segments = bevel, 3
    bpy.ops.object.modifier_apply(modifier='bevel')
    return obj


def join(name, objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    objs[0].name = name
    return objs[0]


def export(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(filepath=str(OUT / f'{obj.name}.obj'), export_selected_objects=True, forward_axis='Y',
                          up_axis='Z', export_materials=False, export_uv=False, apply_modifiers=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
OUT.mkdir(parents=True, exist_ok=True)

# Pen body frame: the holder stands on z = -0.05 (the floor), the barrel runs from the holder mouth (z 0.02) to the
# barrel end the cap seats on (z 0.13). Colliders: holder cylinder r 9 mm, barrel cylinder r 5 mm.
holder = lathe('holder', [(0, -0.05), (0.021, -0.05), *arc(0.021, -0.047, 0.003, -math.pi / 2, 0, 4)[1:],
                          (0.024, -0.046), (0.0115, -0.040), (0.0105, 0.012), (0.0112, 0.019),
                          *arc(0.0105, 0.019, 0.0007, 0, math.pi, 4)[1:], (0.0092, 0.016), (0.0092, -0.030), (0, -0.030)])
barrel = lathe('barrel', [(0, 0.012), (0.0048, 0.012), (0.005, 0.03), (0.00515, 0.075), (0.005, 0.118),
                          (0.0046, 0.121), (0.0046, 0.128), *arc(0.0041, 0.128, 0.0005, 0, math.pi / 2, 3)[1:], (0, 0.1285)])
trim = lathe('trim', [(0.00505, 0.0335), (0.0054, 0.034), (0.0054, 0.037), (0.00505, 0.0375)])

# Cap frame: the cap seats with its top on the barrel end (z 0); walls 30 mm deep, outer r 7.5 mm, inner r 5.8 mm.
cap = lathe('cap', [(0.0058, -0.003), (0.0058, -0.0285), *arc(0.0068, -0.0285, 0.001, math.pi, 1.5 * math.pi, 3)[1:],
                    (0.0075, -0.0295), (0.0076, -0.012), (0.0074, 0.0), *arc(0.0054, 0.0, 0.002, 0, math.pi / 2, 5)[1:],
                    (0, 0.002), (0, 0.0012), (0.0052, 0.0012), (0.0058, 0.0), (0.0058, -0.003)])
# Pocket clip: a bridge off the cap top, then a steel strip 1.5 mm thick standing off the wall down to a ball end; pen.xml's
# clip colliders follow the bridge and the strip.
clip = join('clip', [box('bridge', (0, 0.0095, -0.0013), (0.0015, 0.0022, 0.0014)),
                     box('strip', (0, 0.01275, -0.0115), (0.0015, 0.00075, 0.0115)),
                     box('end', (0, 0.0123, -0.0228), (0.0016, 0.0013, 0.0012), bevel=0.001)])
for obj in (holder, barrel, trim, cap, clip):
    export(obj)
print('pen model written to', OUT)
