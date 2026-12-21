"""Terracotta cushion with an ochre welt, UVs and smooth linen panels."""
from math import copysign
import sys
import bpy

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6)
cushion = bpy.context.object
cushion.name = "Linen cushion"

# Two ochre rows in the fabric texture mark the welt.
linen = (0.55, 0.14, 0.065, 1)
welt = (0.85, 0.46, 0.16, 1)
fabric = bpy.data.images.new("Linen and welt", width=2, height=64)
fabric.pixels[:] = [channel for row in range(64) for channel in
                    (welt if row in (31, 32) else linen) * 2]
fabric.pack()
material = bpy.data.materials.new("Terracotta linen")
material.use_nodes = True
nodes = material.node_tree.nodes
shader = nodes.get("Principled BSDF")
shader.inputs["Roughness"].default_value = 0.94
texture = nodes.new("ShaderNodeTexImage")
texture.image = fabric
material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
cushion.data.materials.append(material)

# Round the footprint into a rectangle, leaving a raised edge at the equator.
for face in cushion.data.polygons:
    face.use_smooth = True
for vertex in cushion.data.vertices:
    x, y, z = vertex.co
    rim = 1.015 if abs(z) < 0.01 else 1.0
    vertex.co = (0.21 * rim * copysign(abs(x) ** 0.55, x),
                 0.165 * rim * copysign(abs(y) ** 0.55, y),
                 0.06 * copysign(abs(z) ** 1.25, z))
# Project the stripe by height so it wraps continuously around the cushion.
uvs = cushion.data.uv_layers.active.data
for loop in cushion.data.loops:
    x, _, z = cushion.data.vertices[loop.vertex_index].co
    uvs[loop.index].uv = (0.5 + x / 0.44, 0.5 + z / 0.12)

bpy.ops.export_scene.gltf(filepath=sys.argv[sys.argv.index("--") + 1], export_apply=True)
