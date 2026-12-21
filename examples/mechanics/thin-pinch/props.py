"""Blender background script. Write visual meshes in metres to the path after --."""
import json
from pathlib import Path
import sys

import bpy

meshes = {}


def finish(name, width=0):
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if width:
        bevel = obj.modifiers.new('rolled edge', 'BEVEL')
        bevel.width, bevel.segments = width, 3
        bpy.ops.object.modifier_apply(modifier=bevel.name)
    mesh = obj.data
    mesh.calc_loop_triangles()
    meshes[name] = [[x*.001 for v in mesh.vertices for x in v.co], [i for t in mesh.loop_triangles for i in t.vertices]]


def block(name, size, pos, bevel):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    bpy.context.object.dimensions = size
    finish(name, bevel)


block('top', (400, 500, 40), (0, 0, 0), 1.2)
block('trim', (400.2, 500.2, 2), (0, 0, 11), .5)
block('stop', (20, 400, 16), (0, 0, 0), 1)
for mm in (3, 6):
    h = mm/2
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=22, depth=mm)
    finish(f'coin{mm}', .45)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=22, depth=mm)
    ring = bpy.context.object
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=8, depth=12)
    hole = bpy.context.object
    mod = ring.modifiers.new('bore', 'BOOLEAN')
    mod.operation, mod.object = 'DIFFERENCE', hole
    bpy.context.view_layer.objects.active = ring
    bpy.ops.object.modifier_apply(modifier=mod.name)
    finish(f'washer{mm}', .55)
    block(f'card{mm}', (54, 86, mm), (0, 0, 0), 1.3)
    block(f'chip{mm}', (12, 15, .3), (-8, -22, h), .12)
    block(f'stripe{mm}', (52, 7, .2), (0, 23, h), .08)
    bpy.ops.mesh.primitive_torus_add(major_radius=19, minor_radius=.35, location=(0, 0, h))
    finish(f'rim{mm}')
    for i in range(3):
        block(f'mark{mm}_{i}', (3, 8+5*i, .45), (-6+6*i, 0, h), .19)
Path(sys.argv[-1]).write_text(json.dumps(meshes))
