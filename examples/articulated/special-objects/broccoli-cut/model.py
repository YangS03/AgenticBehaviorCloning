"""Generate the CC0 broccoli surface in Blender background mode (metres)."""
import math
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
rng = np.random.default_rng(42)


def stalk(start, end, base, tip):
    a, b = Vector(start), Vector(end)
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=base, radius2=tip,
                                    depth=(b-a).length, location=(a+b)/2)
    bpy.context.object.rotation_euler = (b-a).to_track_quat('Z', 'Y').to_euler()


def bud(center, radii):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=center)
    bpy.context.object.scale = radii


stalk((0, 0, 0), (0, 0, .044), .021, .015)
for i in range(4):
    angle = i * math.pi / 2
    radial = np.array([math.cos(angle), math.sin(angle), 0.])
    elbow = radial*.036 + [0, 0, .057]
    crown = radial*.054 + [0, 0, .084 + .003*math.sin(i)]
    stalk(radial*.006 + [0, 0, .030], elbow, .011, .008)
    stalk(elbow - [0, 0, .006], crown, .008, .006)
    bud(crown, (.015, .015, .013))
    for j in range(11):
        phi = j*2.4
        r = .014*math.sqrt(j/10)
        center = crown + [r*math.cos(phi), r*math.sin(phi), .010*(1-r/.014)]
        s = rng.uniform(.007, .010)
        bud(center, (s, s*.92, s*.9))
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.join()
obj = bpy.context.object
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
obj.data.remesh_voxel_size = .0011
bpy.ops.object.voxel_remesh()
mod = obj.modifiers.new("Triangulated silhouette", 'DECIMATE')
mod.ratio = .18
bpy.ops.object.modifier_apply(modifier=mod.name)
obj.data.calc_loop_triangles()
np.savez_compressed(Path(__file__).with_name("broccoli.npz"),
                    vertices=np.array([tuple(v.co) for v in obj.data.vertices]),
                    faces=np.array([tuple(t.vertices) for t in obj.data.loop_triangles]))
