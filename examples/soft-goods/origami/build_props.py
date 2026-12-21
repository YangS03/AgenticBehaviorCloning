"""Generate Blender 4.5 beveled/chamfered craft props for examples/soft-goods/origami (zero bare primitives).

Run headless:
  blender --background --python build_props.py -- <out_dir>
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _export_obj(obj, path: Path):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(path),
        export_selected_objects=True,
        export_materials=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
        forward_axis='Y',
        up_axis='Z',
    )


def _box_uv(mesh_obj, scale=1.0):
    me = mesh_obj.data
    uv_layer = me.uv_layers.new(name='UVMap') if not me.uv_layers else me.uv_layers.active
    for poly in me.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer.data[li].uv = (co.x * scale + 0.5, co.y * scale + 0.5)
            elif ax >= ay:
                uv_layer.data[li].uv = (co.y * scale + 0.5, co.z * scale + 0.5)
            else:
                uv_layer.data[li].uv = (co.x * scale + 0.5, co.z * scale + 0.5)


def make_cutting_mat_deck(out_dir: Path):
    """Beveled self-healing cutting mat deck (0.45 x 0.45 x 0.012 m, top surface at z = 0)."""
    _reset()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.45, 0.45, 0.012), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, -0.006), verts=bm.verts)
    # Subtle bevel on top & side edges for realistic specular catchlight
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.002, segments=2, affect='EDGES', clamp_overlap=True)
    me = bpy.data.meshes.new('CuttingMatDeck')
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new('CuttingMatDeck', me)
    bpy.context.collection.objects.link(obj)
    _box_uv(obj, scale=1.0 / 0.45)
    _export_obj(obj, out_dir / 'cutting_mat_deck.obj')


def make_craft_table_frame(out_dir: Path):
    """Beveled oak workbench apron, recessed skirt, and 4 tapered legs supporting the cutting mat (z in [-0.75, -0.011])."""
    _reset()
    bm = bmesh.new()

    def add_beveled_box(size, center, bevel=0.003):
        ret = bmesh.ops.create_cube(bm, size=1.0)
        verts = ret['verts']
        bmesh.ops.scale(bm, vec=size, verts=verts)
        bmesh.ops.translate(bm, vec=center, verts=verts)
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)

    # Oak tabletop slab under the cutting mat (z = -0.011 down to -0.045)
    add_beveled_box((0.466, 0.466, 0.034), (0.0, 0.0, -0.028), bevel=0.004)
    # Apron rails under the slab
    add_beveled_box((0.40, 0.022, 0.055), (0.0, 0.195, -0.072), bevel=0.002)
    add_beveled_box((0.40, 0.022, 0.055), (0.0, -0.195, -0.072), bevel=0.002)
    add_beveled_box((0.022, 0.37, 0.055), (0.195, 0.0, -0.072), bevel=0.002)
    add_beveled_box((0.022, 0.37, 0.055), (-0.195, 0.0, -0.072), bevel=0.002)

    # 4 tapered oak legs from z = -0.045 down to -0.750 (floor)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ret = bmesh.ops.create_cube(bm, size=1.0)
            verts = ret['verts']
            for v in verts:
                if v.co.z > 0:
                    v.co.x *= 0.042
                    v.co.y *= 0.042
                    v.co.z = -0.045
                else:
                    v.co.x *= 0.028
                    v.co.y *= 0.028
                    v.co.z = -0.750
                v.co.x += sx * 0.190
                v.co.y += sy * 0.190
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(bm, geom=edges, offset=0.003, segments=2, affect='EDGES', clamp_overlap=True)

    me = bpy.data.meshes.new('CraftTableFrame')
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new('CraftTableFrame', me)
    bpy.context.collection.objects.link(obj)
    _box_uv(obj, scale=2.0)
    _export_obj(obj, out_dir / 'craft_table_frame.obj')


def make_straightedge(out_dir: Path):
    """Chamfered brass drafting straightedge (0.22 x 0.024 x 0.008 m, centered at origin) with beveled working edge
    and recessed finger ridge."""
    _reset()
    bm = bmesh.new()
    # Profile in YZ plane extruded along X in [-0.11, +0.11]
    hx = 0.110
    profile_yz = [
        (-0.012, -0.004),
        ( 0.012, -0.004),
        ( 0.012,  0.0005),
        ( 0.008,  0.004),   # beveled measuring edge along +Y
        (-0.008,  0.004),
        (-0.012,  0.002),   # chamfered back edge
    ]
    v_left = [bm.verts.new((-hx, y, z)) for y, z in profile_yz]
    v_right = [bm.verts.new((+hx, y, z)) for y, z in profile_yz]
    bm.faces.new(list(reversed(v_left)))
    bm.faces.new(v_right)
    n = len(profile_yz)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((v_left[i], v_right[i], v_right[j], v_left[j]))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0005, segments=2, affect='EDGES', clamp_overlap=True)

    # Raised machined grip spine along top center
    ret = bmesh.ops.create_cube(bm, size=1.0)
    gverts = ret['verts']
    bmesh.ops.scale(bm, vec=(0.18, 0.005, 0.003), verts=gverts)
    bmesh.ops.translate(bm, vec=(0.0, -0.001, 0.0052), verts=gverts)
    gedges = list({e for v in gverts for e in v.link_edges})
    bmesh.ops.bevel(bm, geom=gedges, offset=0.0006, segments=2, affect='EDGES', clamp_overlap=True)

    me = bpy.data.meshes.new('BrassStraightedge')
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new('BrassStraightedge', me)
    bpy.context.collection.objects.link(obj)
    _box_uv(obj, scale=1.0 / 0.22)
    _export_obj(obj, out_dir / 'straightedge.obj')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['.']
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    make_cutting_mat_deck(out_dir)
    make_craft_table_frame(out_dir)
    make_straightedge(out_dir)
    print('Exported Blender origami props to', out_dir)


if __name__ == '__main__':
    main()
