"""Build smooth café props (ceramic cappuccino cup, saucer, stainless barista pitcher, beveled counter) in Blender 4.5.

Run with: blender --background --python examples/fluids-granular/latte-art/build_assets.py
"""
import math
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

OUT = Path(__file__).resolve().parent / "rig" / "meshes"
OUT.mkdir(parents=True, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export_obj(obj, filename: str):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    # Smooth shade + triangulate for clean MJCF / Nyx rendering
    for poly in obj.data.polygons:
        poly.use_smooth = True
    bpy.ops.wm.obj_export(
        filepath=str(OUT / filename),
        export_selected_objects=True,
        export_triangulated_mesh=True,
        export_normals=True,
        export_uv=True,
        export_materials=False,
        forward_axis='Y',
        up_axis='Z',
    )


def make_lathe_object(name: str, profile_rz, segs: int = 56):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            v = bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
            ring.append(v)
        rings.append(ring)
    bm.verts.ensure_lookup_table()
    for i in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
    # Cylindrical UV projection
    uv_layer = bm.loops.layers.uv.new("UVMap")
    z_min = min(z for _, z in profile_rz)
    z_span = max(1e-4, max(z for _, z in profile_rz) - z_min)
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            u = (math.atan2(co.y, co.x) / (2.0 * math.pi)) % 1.0
            v = (co.z - z_min) / z_span
            loop[uv_layer].uv = (u, v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_handle_tube(bm, pts, r_a: float, r_b: float, n_ring: int = 14):
    uv_layer = bm.loops.layers.uv.verify()
    rings = []
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        side = Vector((0.0, 1.0, 0.0))
        norm = t.cross(side).normalized()
        side = norm.cross(t).normalized()
        ring = []
        for k in range(n_ring):
            ang = 2.0 * math.pi * k / n_ring
            off = norm * (r_a * math.cos(ang)) + side * (r_b * math.sin(ang))
            ring.append(bm.verts.new(p + off))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            f = bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
            for loop in f.loops:
                loop[uv_layer].uv = (k / n_ring, i / max(1, len(rings) - 1))


def build_cup():
    """Turned porcelain cappuccino cup (inner r_bot=33 mm, r_top=44 mm, h=52 mm, ~218 mL, sculpted ear handle)."""
    profile = [
        (0.001, 0.000), (0.025, 0.000), (0.028, 0.002), (0.032, 0.005),
        (0.038, 0.012), (0.043, 0.024), (0.047, 0.037), (0.0495, 0.048),
        (0.0500, 0.052), (0.0490, 0.0545), (0.0470, 0.0555), (0.0448, 0.0540),
        (0.0440, 0.052), (0.0415, 0.039), (0.0385, 0.026), (0.0355, 0.014),
        (0.0330, 0.007), (0.0260, 0.0045), (0.001, 0.0045),
    ]
    obj = make_lathe_object("cup_visual", profile, segs=56)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # Sculpted ear handle on -X side
    pts = []
    for k in range(21):
        t = k / 20.0
        x = -0.047 - 0.021 * math.sin(math.pi * t)
        z = 0.044 - 0.027 * t + 0.005 * math.sin(2.0 * math.pi * t)
        pts.append(Vector((x, 0.0, z)))
    add_handle_tube(bm, pts, 0.0042, 0.0058, n_ring=14)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    export_obj(obj, "cup_visual.obj")


def build_saucer():
    """Matching turned ceramic saucer under the cappuccino cup."""
    profile = [
        (0.001, 0.000), (0.042, 0.000), (0.048, 0.002), (0.066, 0.008),
        (0.076, 0.014), (0.079, 0.017), (0.078, 0.019), (0.075, 0.0185),
        (0.063, 0.012), (0.044, 0.006), (0.034, 0.004), (0.031, 0.0045),
        (0.001, 0.0045),
    ]
    obj = make_lathe_object("saucer_visual", profile, segs=56)
    export_obj(obj, "saucer_visual.obj")


def build_pitcher():
    """Brushed stainless-steel barista milk frothing pitcher with flared pouring spout & curved ribbon handle.
    Inner cavity: r_bot=36 mm, r_top=30 mm, h=96 mm, spout projecting along +X to x=+44 mm at z=96 mm."""
    segs = 56
    z_steps = 20
    wall = 0.0032
    h = 0.096
    r_bot, r_top = 0.036, 0.030

    def spout_bump(z_frac: float, ang: float) -> float:
        # Smooth V-channel spout flaring along +X near top rim
        d_ang = math.atan2(math.sin(ang), math.cos(ang))
        az = math.exp(-((d_ang / 0.34) ** 2))
        zt = max(0.0, (z_frac - 0.52) / 0.48)
        return 0.0145 * (zt * zt) * az

    def rim_lift(ang: float) -> float:
        d_ang = math.atan2(math.sin(ang), math.cos(ang))
        return 0.004 * math.exp(-((d_ang / 0.38) ** 2))

    mesh = bpy.data.meshes.new("pitcher_visual")
    bm = bmesh.new()
    outer_rings, inner_rings = [], []
    # Bottom outer center -> bottom rim -> outer wall -> lip -> inner wall -> inner floor center
    c_bot_out = bm.verts.new((0.0, 0.0, 0.0))
    for iz in range(z_steps + 1):
        t = iz / z_steps
        z_base = t * h
        r_base = r_bot + (r_top - r_bot) * t
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            sp = spout_bump(t, ang)
            r = r_base + wall + sp + (0.0012 if iz == z_steps else 0.0)
            z = z_base + (rim_lift(ang) * (t ** 2))
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        outer_rings.append(ring)

    for iz in range(z_steps, -1, -1):
        t = iz / z_steps
        z_base = max(0.004, t * h)
        r_base = r_bot + (r_top - r_bot) * t
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            sp = spout_bump(t, ang)
            r = r_base + sp
            z = z_base + (rim_lift(ang) * (t ** 2))
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        inner_rings.append(ring)
    c_bot_in = bm.verts.new((0.0, 0.0, 0.004))

    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((c_bot_out, outer_rings[0][sn], outer_rings[0][s]))
    for i in range(len(outer_rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((outer_rings[i][s], outer_rings[i][sn], outer_rings[i + 1][sn], outer_rings[i + 1][s]))
    # Lip connecting outer top to inner top
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((outer_rings[-1][s], outer_rings[-1][sn], inner_rings[0][sn], inner_rings[0][s]))
    for i in range(len(inner_rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((inner_rings[i][s], inner_rings[i][sn], inner_rings[i + 1][sn], inner_rings[i + 1][s]))
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((inner_rings[-1][s], inner_rings[-1][sn], c_bot_in))

    # Ribbon barista handle on -X side
    pts = []
    for k in range(23):
        t = k / 22.0
        x = -(r_top + wall) - 0.005 * t - 0.026 * math.sin(math.pi * t) ** 0.85
        z = 0.086 - 0.068 * t + 0.004 * math.sin(2.0 * math.pi * t)
        pts.append(Vector((x, 0.0, z)))
    add_handle_tube(bm, pts, 0.0024, 0.0072, n_ring=14)

    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            u = (math.atan2(co.y, co.x) / (2.0 * math.pi)) % 1.0
            v = max(0.0, min(1.0, co.z / h))
            loop[uv_layer].uv = (u, v)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("pitcher_visual", mesh)
    bpy.context.collection.objects.link(obj)
    export_obj(obj, "pitcher_visual.obj")


def build_counter_and_backdrop():
    """Beveled solid-wood café espresso counter slab + ceramic tile backsplash (no bare box primitives)."""
    # Counter slab: 0.90 m x 0.65 m x 0.04 m with top at z=0.0, beveled front & side edges
    mesh = bpy.data.meshes.new("counter_visual")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.90, 0.65, 0.04), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.0, 0.04, -0.02), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.006, segments=3, affect='EDGES')
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * 1.4 + 0.5, co.y * 1.4 + 0.5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("counter_visual", mesh)
    bpy.context.collection.objects.link(obj)
    export_obj(obj, "counter_visual.obj")

    # Tiled café backsplash wall behind counter (y = +0.34 m)
    mesh2 = bpy.data.meshes.new("backdrop_visual")
    bm2 = bmesh.new()
    bmesh.ops.create_cube(bm2, size=1.0)
    bmesh.ops.scale(bm2, vec=(1.10, 0.02, 0.60), verts=bm2.verts)
    bmesh.ops.translate(bm2, vec=(0.0, 0.35, 0.28), verts=bm2.verts)
    bmesh.ops.bevel(bm2, geom=list(bm2.edges), offset=0.003, segments=2, affect='EDGES')
    uv2 = bm2.loops.layers.uv.new("UVMap")
    for face in bm2.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv2].uv = (co.x * 1.6 + 0.5, co.z * 1.6)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(mesh2)
    bm2.free()
    obj2 = bpy.data.objects.new("backdrop_visual", mesh2)
    bpy.context.collection.objects.link(obj2)
    export_obj(obj2, "backdrop_visual.obj")


def main():
    clear_scene()
    build_cup()
    clear_scene()
    build_saucer()
    clear_scene()
    build_pitcher()
    clear_scene()
    build_counter_and_backdrop()
    print("Exported Blender latte-art assets to", OUT)


if __name__ == "__main__":
    main()
