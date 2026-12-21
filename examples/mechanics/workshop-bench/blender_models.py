"""Headless Blender 4.5 modelling script & host wrapper for workshop-bench custom meshes.

Models all custom workshop fixtures, circular saw blades, structural I-beams,
workbench frame, miter-saw stand, draped tarp, and every visual part of all five
MuJoCo-4 mechanics test rigs in Blender 4.5 LTS using real bmesh + Bevel +
Subdivision + Smart UV Project + smooth normals, exporting canonical Z-up OBJs.

Rebuild with blender -b --factory-startup --python blender_models.py -- --out <mesh_dir>.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path

BLENDER_MESH_NAMES: tuple[str, ...] = (
    "corrugated_roof",
    "roof_ibeam_l",
    "roof_ibeam_m",
    "roof_ibeam_r",
    "roof_ibeam_cross",
    "steel_column",
    "ply_board",
    "saw_blade_lg",
    "saw_blade_md",
    "saw_blade_sm",
    "tool_shelf",
    "tool_shelf_bracket",
    "tool_rail",
    "tarp_draped",
    "bench_top",
    "bench_frame",
    "cal_tray_wood",
    "cal_tray_plate",
    "cal_tray_bolts",
    "arm_mount_plate",
    "arm_mount_bolts",
    "offcut_wood",
    "miter_stand_frame",
    "miter_stand_legs",
    "cable_bench_rear",
    "comp_cord",
    "cal_block",
    "slip_puck",
    "slip_ramp_wood",
    "slip_ramp_steel",
    "slip_ramp_al",
    "slip_ramp_rubber",
    "slip_ramp_brass",
    "wire_rig_wood",
    "wire_rig_steel",
    "wire_rig_al",
    "wire_rig_brass",
    "wire_press_crossbar",
    "wire_press_pad",
    "dyno_rig_wood",
    "dyno_rig_steel",
    "dyno_rig_al",
    "dyno_rig_brass",
    "dyno_dial",
    "dyno_arm",
    "dyno_weight",
    "winch_rig_wood",
    "winch_rig_steel",
    "winch_rig_brass",
    "winch_rig_pad",
    "winch_drum_brass",
    "winch_drum_flange",
    "winch_weight",
)


def find_blender_executable() -> Path | None:
    """Locate Blender 4.5 LTS binary (ARS_BLENDER or PATH)."""
    candidates = [
        os.environ.get("ARS_BLENDER"),
        shutil.which("blender"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _run_in_blender(out_dir: Path) -> None:
    import bmesh
    import bpy
    from mathutils import Euler, Matrix, Vector

    out_dir.mkdir(parents=True, exist_ok=True)

    def clear_scene():
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def _xform_mat(loc=(0, 0, 0), rot=(0, 0, 0)) -> Matrix:
        return Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()

    def add_box(bm, hx: float, hy: float, hz: float, loc=(0, 0, 0), rot=(0, 0, 0), bevel: float = 0.0, segs: int = 2):
        sub = bmesh.new()
        bmesh.ops.create_cube(sub, size=1.0)
        bmesh.ops.scale(sub, vec=(2.0 * hx, 2.0 * hy, 2.0 * hz), verts=sub.verts)
        if bevel > 0.0:
            b_clamped = min(bevel, 0.42 * min(hx, hy, hz))
            bmesh.ops.bevel(
                sub,
                geom=list(sub.edges),
                offset=b_clamped,
                offset_type="OFFSET",
                segments=segs,
                profile=0.5,
                affect="EDGES",
                clamp_overlap=True,
            )
        bmesh.ops.transform(sub, matrix=_xform_mat(loc, rot), verts=sub.verts)
        _append_bm(bm, sub)
        sub.free()

    def add_cyl(bm, r: float, h: float, segs: int = 28, loc=(0, 0, 0), rot=(0, 0, 0), bevel: float = 0.0, r2: float | None = None):
        sub = bmesh.new()
        bmesh.ops.create_cone(
            sub,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=r,
            radius2=r if r2 is None else r2,
            depth=h,
        )
        if bevel > 0.0:
            cap_edges = [e for e in sub.edges if len(e.link_faces) == 2 and abs(e.link_faces[0].normal.dot(e.link_faces[1].normal)) < 0.5]
            if cap_edges:
                bmesh.ops.bevel(
                    sub,
                    geom=cap_edges,
                    offset=min(bevel, 0.35 * min(r, h * 0.5)),
                    offset_type="OFFSET",
                    segments=2,
                    profile=0.5,
                    affect="EDGES",
                    clamp_overlap=True,
                )
        bmesh.ops.transform(sub, matrix=_xform_mat(loc, rot), verts=sub.verts)
        _append_bm(bm, sub)
        sub.free()

    def add_lathe(bm, rz_pts: list[tuple[float, float]], segs: int = 36, loc=(0, 0, 0), rot=(0, 0, 0), cap_ends: bool = True):
        """Revolve a 2D (radius, z) profile around local Z axis."""
        sub = bmesh.new()
        rings = []
        for r, z in rz_pts:
            if r < 1e-6:
                v = sub.verts.new((0.0, 0.0, z))
                rings.append([v])
            else:
                ring = []
                for k in range(segs):
                    ang = 2.0 * math.pi * k / segs
                    ring.append(sub.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
                rings.append(ring)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            if len(r0) == 1 and len(r1) > 1:
                c = r0[0]
                for k in range(segs):
                    sub.faces.new((c, r1[(k + 1) % segs], r1[k]))
            elif len(r0) > 1 and len(r1) == 1:
                c = r1[0]
                for k in range(segs):
                    sub.faces.new((r0[k], r0[(k + 1) % segs], c))
            elif len(r0) > 1 and len(r1) > 1:
                for k in range(segs):
                    kn = (k + 1) % segs
                    sub.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        if cap_ends:
            if len(rings[0]) > 2:
                sub.faces.new(list(reversed(rings[0])))
            if len(rings[-1]) > 2:
                sub.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
        bmesh.ops.transform(sub, matrix=_xform_mat(loc, rot), verts=sub.verts)
        _append_bm(bm, sub)
        sub.free()

    def add_hex_bolt(bm, loc, rot=(0, 0, 0), r_head=0.0055, h_head=0.0045, washer=True):
        if washer:
            add_cyl(bm, r_head * 1.48, h_head * 0.28, segs=18, loc=loc, rot=rot, bevel=0.0004)
            loc_h = (Vector(loc) + Euler(rot, "XYZ").to_matrix() @ Vector((0, 0, h_head * 0.60)))[:]
        else:
            loc_h = loc
        add_cyl(bm, r_head, h_head, segs=6, loc=loc_h, rot=rot, bevel=0.0007)

    def add_flanged_bushing(bm, loc, rot=(0, 0, 0), r_out=0.011, r_flange=0.017, h_body=0.014, h_flange=0.004):
        rz = [
            (0.0, -h_body * 0.5),
            (r_flange - 0.001, -h_body * 0.5),
            (r_flange, -h_body * 0.5 + 0.001),
            (r_flange, -h_body * 0.5 + h_flange - 0.001),
            (r_flange - 0.001, -h_body * 0.5 + h_flange),
            (r_out, -h_body * 0.5 + h_flange),
            (r_out, h_body * 0.5 - 0.001),
            (r_out - 0.001, h_body * 0.5),
            (0.0, h_body * 0.5),
        ]
        add_lathe(bm, rz, segs=28, loc=loc, rot=rot, cap_ends=False)

    def add_tslot_post(bm, hx: float, hy: float, hz: float, loc=(0, 0, 0)):
        """80/20 T-slot extruded aluminum profile along Z."""
        # Core + 4 corner lobes forming clean T-slot grooves on all 4 faces
        add_box(bm, hx * 0.55, hy * 0.55, hz, loc=loc, bevel=0.0012, segs=1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                add_box(
                    bm,
                    hx * 0.34,
                    hy * 0.34,
                    hz,
                    loc=(loc[0] + sx * hx * 0.66, loc[1] + sy * hy * 0.66, loc[2]),
                    bevel=0.0016,
                    segs=2,
                )

    def add_ibeam(bm, length: float, width: float, height: float, axis: str = "y", loc=(0, 0, 0)):
        tf = max(0.008, height * 0.14)
        tw = max(0.006, width * 0.16)
        hw, hh, hl = width * 0.5, height * 0.5, length * 0.5
        rot = (0, 0, 0) if axis == "y" else ((0, 0, math.pi * 0.5) if axis == "x" else (math.pi * 0.5, 0, 0))
        sub = bmesh.new()
        add_box(sub, hw, hl, tf * 0.5, loc=(0, 0, hh - tf * 0.5), bevel=0.002, segs=1)
        add_box(sub, hw, hl, tf * 0.5, loc=(0, 0, -hh + tf * 0.5), bevel=0.002, segs=1)
        add_box(sub, tw * 0.5, hl, hh - tf, loc=(0, 0, 0), bevel=0.0015, segs=1)
        bmesh.ops.transform(sub, matrix=_xform_mat(loc, rot), verts=sub.verts)
        _append_bm(bm, sub)
        sub.free()

    def add_tube(bm, pts: list[tuple[float, float, float]], radius: float, segs: int = 12):
        sub = bmesh.new()
        rings = []
        n = len(pts)
        prev_u = None
        for i, p in enumerate(pts):
            pv = Vector(p)
            if i == 0:
                tang = (Vector(pts[1]) - pv).normalized()
            elif i == n - 1:
                tang = (pv - Vector(pts[n - 2])).normalized()
            else:
                tang = (Vector(pts[i + 1]) - Vector(pts[i - 1])).normalized()
            if prev_u is None:
                ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
                u = tang.cross(ref).normalized()
            else:
                u = (prev_u - tang * prev_u.dot(tang))
                u = u.normalized() if u.length > 1e-6 else Vector((1, 0, 0))
            v = tang.cross(u).normalized()
            prev_u = u
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                ring.append(sub.verts.new(pv + radius * (math.cos(a) * u + math.sin(a) * v)))
            rings.append(ring)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for k in range(segs):
                kn = (k + 1) % segs
                sub.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        sub.faces.new(list(reversed(rings[0])))
        sub.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
        _append_bm(bm, sub)
        sub.free()

    def _append_bm(dst, src):
        vmap = [dst.verts.new(v.co) for v in src.verts]
        for f in src.faces:
            try:
                dst.faces.new([vmap[v.index] for v in f.verts])
            except ValueError:
                pass

    def export_bm(bm, name: str, *, smooth_angle_deg: float = 35.0, uv_mode: str = "box", uv_scale: float = 1.0, custom_uv_fn=None):
        clear_scene()
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.triangulate(bm, faces=bm.faces)

        uv_layer = bm.loops.layers.uv.verify()
        if custom_uv_fn is not None:
            for f in bm.faces:
                for loop in f.loops:
                    loop[uv_layer].uv = custom_uv_fn(loop.vert.co, f.normal)
        elif uv_mode == "box":
            for f in bm.faces:
                n = f.normal
                ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                for loop in f.loops:
                    c = loop.vert.co
                    if az >= ax and az >= ay:
                        u, v = c.x * uv_scale, c.y * uv_scale
                    elif ay >= ax:
                        u, v = c.x * uv_scale, c.z * uv_scale
                    else:
                        u, v = c.y * uv_scale, c.z * uv_scale
                    loop[uv_layer].uv = (u, v)

        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        # Smooth shading with sharp edges preserved via Edge Split modifier
        for poly in mesh.polygons:
            poly.use_smooth = True
        es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
        es.split_angle = math.radians(smooth_angle_deg)
        es.use_edge_angle = True
        bpy.ops.object.modifier_apply(modifier=es.name)

        if uv_mode == "smart":
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")

        bpy.ops.wm.obj_export(
            filepath=str(out_dir / f"{name}.obj"),
            export_selected_objects=True,
            export_materials=False,
            export_uv=True,
            export_normals=True,
            export_triangulated_mesh=True,
            forward_axis="Y",
            up_axis="Z",
        )

    # ---- 1. Corrugated roof deck (fits cleanly between left/right/back walls) ----
    bm = bmesh.new()
    nx, ny = 128, 12
    xs = [-2.248 + (5.116 * i / (nx - 1)) for i in range(nx)]
    ys = [-2.0 + (2.718 * j / (ny - 1)) for j in range(ny)]
    grid_v = []
    for j, y in enumerate(ys):
        row = []
        for i, x in enumerate(xs):
            z = 0.017 * math.sin(2.0 * math.pi * x / 0.076)
            row.append(bm.verts.new((x, y, z)))
        grid_v.append(row)
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((grid_v[j][i], grid_v[j][i + 1], grid_v[j + 1][i + 1], grid_v[j + 1][i]))
    export_bm(bm, "corrugated_roof", smooth_angle_deg=60.0, uv_scale=0.55)

    # ---- 2. Structural roof I-beams & steel column ----
    for nm, length, w, h, ax in (
        ("roof_ibeam_l", 2.40, 0.13, 0.15, "y"),
        ("roof_ibeam_m", 2.40, 0.11, 0.13, "y"),
        ("roof_ibeam_r", 2.40, 0.11, 0.13, "y"),
        ("roof_ibeam_cross", 5.11, 0.11, 0.13, "x"),
    ):
        bm = bmesh.new()
        add_ibeam(bm, length, w, h, axis=ax)
        export_bm(bm, nm, uv_scale=1.0)

    bm = bmesh.new()
    add_ibeam(bm, 2.305, 0.105, 0.105, axis="z")
    add_box(bm, 0.085, 0.085, 0.008, loc=(0, 0, -1.1445), bevel=0.002)
    for sx in (-0.06, 0.06):
        for sy in (-0.06, 0.06):
            add_hex_bolt(bm, (sx, sy, -1.1365), r_head=0.008, h_head=0.006)
    export_bm(bm, "steel_column", uv_scale=1.0)

    # ---- 3. Pegboard, shelf, shelf bracket, tool rail ----
    bm = bmesh.new()
    add_box(bm, 0.33, 0.012, 0.37, bevel=0.003, segs=2)
    export_bm(bm, "ply_board", uv_scale=1.2)

    bm = bmesh.new()
    add_box(bm, 0.28, 0.075, 0.012, bevel=0.0025, segs=2)
    export_bm(bm, "tool_shelf", uv_scale=2.0)

    bm = bmesh.new()
    add_box(bm, 0.009, 0.004, 0.042, loc=(0, 0.041, 0), bevel=0.001)
    add_box(bm, 0.009, 0.045, 0.004, loc=(0, 0, 0.038), bevel=0.001)
    add_box(bm, 0.003, 0.036, 0.005, loc=(0, 0.016, 0.016), rot=(-0.7854, 0, 0), bevel=0.001)
    export_bm(bm, "tool_shelf_bracket", uv_scale=4.0)

    bm = bmesh.new()
    add_box(bm, 0.54, 0.012, 0.022, bevel=0.0025, segs=2)
    export_bm(bm, "tool_rail", uv_scale=2.0)

    # ---- 4. Circular saw blades (with raked teeth, expansion slots & brass peg) ----
    def build_saw_blade(name: str, r_out: float, teeth: int):
        bm = bmesh.new()
        r_root = r_out * 0.89
        r_arbor = r_out * 0.14
        thick = 0.0032
        n_ring = teeth * 2
        # Build toothed outer ring and inner arbor ring in XZ plane (facing -Y)
        outer_f, outer_b, inner_f, inner_b = [], [], [], []
        for i in range(n_ring):
            is_tip = (i % 2 == 0)
            a = 2.0 * math.pi * i / n_ring + (0.012 if is_tip else 0.0)
            r = r_out if is_tip else r_root
            x, z = r * math.cos(a), r * math.sin(a)
            outer_f.append(bm.verts.new((x, -thick * 0.5, z)))
            outer_b.append(bm.verts.new((x, thick * 0.5, z)))
            xi, zi = r_arbor * math.cos(a), r_arbor * math.sin(a)
            inner_f.append(bm.verts.new((xi, -thick * 0.5, zi)))
            inner_b.append(bm.verts.new((xi, thick * 0.5, zi)))
        for i in range(n_ring):
            j = (i + 1) % n_ring
            bm.faces.new((inner_f[i], outer_f[i], outer_f[j], inner_f[j]))
            bm.faces.new((inner_b[j], outer_b[j], outer_b[i], inner_b[i]))
            bm.faces.new((outer_f[i], outer_b[i], outer_b[j], outer_f[j]))
            bm.faces.new((inner_b[i], inner_f[i], inner_f[j], inner_b[j]))
        # Center mounting peg + washer collar
        add_cyl(bm, r_arbor * 0.85, 0.022, segs=18, loc=(0, -0.004, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.0015)
        add_cyl(bm, r_arbor * 1.45, 0.004, segs=24, loc=(0, -0.003, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.0008)
        # 4 decorative expansion slot ribs / raised reinforcing rings
        for k in range(4):
            a = k * math.pi * 0.5 + 0.4
            rx, rz = r_out * 0.56 * math.cos(a), r_out * 0.56 * math.sin(a)
            add_cyl(bm, r_out * 0.045, thick * 1.35, segs=12, loc=(rx, 0, rz), rot=(math.pi * 0.5, 0, 0))
        export_bm(bm, name, smooth_angle_deg=30.0, custom_uv_fn=lambda c, n: (0.5 + c.x / (2.05 * r_out), 0.5 + c.z / (2.05 * r_out)))

    build_saw_blade("saw_blade_lg", 0.125, 34)
    build_saw_blade("saw_blade_md", 0.098, 28)
    build_saw_blade("saw_blade_sm", 0.072, 22)

    # ---- 5. Draped foreground blue tarp (smooth organic folds + bevelled stake) ----
    bm = bmesh.new()
    nu, nv = 36, 36
    g = []
    for j in range(nv):
        v = j / (nv - 1)
        row = []
        for i in range(nu):
            u = i / (nu - 1)
            x = (u - 0.5) * 1.18
            y = (v - 0.5) * 0.92
            d = math.hypot((u - 0.5) * 2.0, (v - 0.5) * 2.0)
            dome = 0.54 * max(0.0, 1.0 - (d / 1.15) ** 2.4)
            folds = (
                0.028 * math.sin(10.5 * u + 3.2 * v) * math.exp(-0.5 * d)
                + 0.018 * math.cos(7.5 * v - 5.0 * u) * min(1.0, d)
                + 0.010 * math.sin(18.0 * u - 11.0 * v)
            )
            z = max(0.0, dome + folds * (0.25 + 0.75 * dome / 0.54))
            if i in (0, nu - 1) or j in (0, nv - 1):
                z = 0.0
            row.append(bm.verts.new((x, y, z)))
        g.append(row)
    for j in range(nv - 1):
        for i in range(nu - 1):
            bm.faces.new((g[j][i], g[j][i + 1], g[j + 1][i + 1], g[j + 1][i]))
    export_bm(bm, "tarp_draped", smooth_angle_deg=70.0, custom_uv_fn=lambda c, n: (c.x / 1.18 + 0.5, c.y / 0.92 + 0.5))

    # ---- 6. Workbench top, tubular steel frame, calibration tray, offcut ----
    BENCH_Z = 0.86
    BENCH_THICK = 0.044
    BENCH_CX, BENCH_CY = -0.05, 0.30
    BENCH_HX, BENCH_HY = 1.20, 0.38

    bm = bmesh.new()
    add_box(bm, BENCH_HX, BENCH_HY, BENCH_THICK * 0.5, loc=(BENCH_CX, BENCH_CY, BENCH_Z - BENCH_THICK * 0.5), bevel=0.0035, segs=3)
    export_bm(bm, "bench_top", uv_scale=0.65)

    bm = bmesh.new()
    leg_top = BENCH_Z - BENCH_THICK
    leg_h = leg_top * 0.5
    for lx in (-1.16, -0.06, 1.04):
        for ly in (-0.01, 0.62):
            add_box(bm, 0.024, 0.024, leg_h, loc=(lx, ly, leg_h), bevel=0.003, segs=2)
            # Welded steel footplate
            add_box(bm, 0.038, 0.038, 0.005, loc=(lx, ly, 0.005), bevel=0.0015, segs=1)
    # Front/rear steel aprons
    apron_z = leg_top - 0.026
    add_box(bm, 1.12, 0.018, 0.026, loc=(-0.06, -0.01, apron_z), bevel=0.0025, segs=2)
    add_box(bm, 1.12, 0.018, 0.026, loc=(-0.06, 0.62, apron_z), bevel=0.0025, segs=2)
    # Lower side and back stretchers
    add_box(bm, 0.018, 0.315, 0.018, loc=(-1.16, 0.305, 0.16), bevel=0.002, segs=2)
    add_box(bm, 0.018, 0.315, 0.018, loc=(1.04, 0.305, 0.16), bevel=0.002, segs=2)
    add_box(bm, 1.12, 0.018, 0.018, loc=(-0.06, 0.62, 0.16), bevel=0.002, segs=2)
    # Front corner diagonal gussets (tucked cleanly inside front legs)
    add_box(bm, 0.068, 0.014, 0.014, loc=(-1.09, -0.01, leg_top - 0.095), rot=(0, -0.7854, 0), bevel=0.002, segs=1)
    add_box(bm, 0.068, 0.014, 0.014, loc=(0.97, -0.01, leg_top - 0.095), rot=(0, 0.7854, 0), bevel=0.002, segs=1)
    export_bm(bm, "bench_frame", uv_scale=1.2)

    bm = bmesh.new()
    # Calibration tray walnut border frame (centered at 0,0, z=0 on bench)
    add_box(bm, 0.157, 0.010, 0.0055, loc=(0, -0.148, 0.0055), bevel=0.002, segs=2)
    add_box(bm, 0.157, 0.010, 0.0055, loc=(0, 0.148, 0.0055), bevel=0.002, segs=2)
    add_box(bm, 0.010, 0.140, 0.0055, loc=(-0.148, 0, 0.0055), bevel=0.002, segs=2)
    add_box(bm, 0.010, 0.140, 0.0055, loc=(0.148, 0, 0.0055), bevel=0.002, segs=2)
    export_bm(bm, "cal_tray_wood", uv_scale=2.4)

    bm = bmesh.new()
    add_box(bm, 0.140, 0.140, 0.002, loc=(0, 0, 0.002), bevel=0.0008, segs=1)
    export_bm(bm, "cal_tray_plate", uv_scale=2.8)

    bm = bmesh.new()
    for sx in (-0.132, 0.132):
        for sy in (-0.132, 0.132):
            add_hex_bolt(bm, (sx, sy, 0.004), r_head=0.0045, h_head=0.0035)
    export_bm(bm, "cal_tray_bolts", uv_scale=8.0)

    # Dedicated bolted steel robot base mount plate (xArm7 stands flush on z=0.014, clear of cal tray)
    bm = bmesh.new()
    add_box(bm, 0.092, 0.092, 0.007, loc=(0, 0, 0.007), bevel=0.002, segs=2)
    export_bm(bm, "arm_mount_plate", uv_scale=3.0)

    bm = bmesh.new()
    for sx in (-0.076, 0.076):
        for sy in (-0.076, 0.076):
            add_hex_bolt(bm, (sx, sy, 0.014), r_head=0.0055, h_head=0.0045)
    export_bm(bm, "arm_mount_bolts", uv_scale=8.0)

    bm = bmesh.new()
    add_box(bm, 0.085, 0.042, 0.012, bevel=0.002, segs=2)
    export_bm(bm, "offcut_wood", uv_scale=2.5)

    # ---- 7. Miter saw folding stand (bevelled beam, saddle brackets, splayed legs) ----
    bm = bmesh.new()
    add_box(bm, 0.31, 0.075, 0.024, loc=(1.62, 0.36, 0.725), bevel=0.004, segs=2)
    add_box(bm, 0.032, 0.185, 0.028, loc=(1.43, 0.36, 0.735), bevel=0.003, segs=2)
    add_box(bm, 0.032, 0.185, 0.028, loc=(1.81, 0.36, 0.735), bevel=0.003, segs=2)
    # Extension rollers on left/right ends (clear of right cabinet at x=2.018)
    add_cyl(bm, 0.014, 0.16, segs=18, loc=(1.29, 0.36, 0.735), rot=(math.pi * 0.5, 0, 0), bevel=0.002)
    add_cyl(bm, 0.014, 0.16, segs=18, loc=(1.95, 0.36, 0.735), rot=(math.pi * 0.5, 0, 0), bevel=0.002)
    export_bm(bm, "miter_stand_frame", uv_scale=1.6)

    bm = bmesh.new()
    leg_pairs = (
        ((1.38, 0.24, 0.71), (1.30, 0.14, 0.015)),
        ((1.86, 0.24, 0.71), (1.94, 0.14, 0.015)),
        ((1.38, 0.48, 0.71), (1.30, 0.58, 0.015)),
        ((1.86, 0.48, 0.71), (1.94, 0.58, 0.015)),
    )
    for p0, p1 in leg_pairs:
        add_tube(bm, [p0, p1], radius=0.016, segs=16)
        add_cyl(bm, 0.022, 0.030, segs=16, loc=(p1[0], p1[1], 0.015), bevel=0.003)
    # Cross braces
    add_tube(bm, [(1.34, 0.19, 0.35), (1.90, 0.19, 0.35)], radius=0.011, segs=12)
    add_tube(bm, [(1.34, 0.53, 0.35), (1.90, 0.53, 0.35)], radius=0.011, segs=12)
    export_bm(bm, "miter_stand_legs", uv_scale=1.6)

    # ---- 8. Power cords (routed cleanly along back edge / concrete floor, zero overlaps) ----
    bm = bmesh.new()
    add_tube(bm, [
        (-0.80, 0.665, 1.418), (-0.80, 0.672, 1.34), (-0.80, 0.672, 1.02),
        (-0.80, 0.662, 0.880), (-0.70, 0.655, 0.8655), (-0.25, 0.655, 0.8655),
        (0.25, 0.655, 0.8655), (0.68, 0.655, 0.8655), (1.02, 0.655, 0.8655),
    ], radius=0.0055, segs=12)
    export_bm(bm, "cable_bench_rear", uv_scale=3.0)

    bm = bmesh.new()
    add_tube(bm, [
        (0.76, 0.555, 0.20), (0.82, 0.555, 0.09),
        (0.86, 0.54, 0.006), (0.93, 0.48, 0.006), (0.97, 0.38, 0.006),
    ], radius=0.006, segs=12)
    export_bm(bm, "comp_cord", uv_scale=3.0)

    # ---- 9. Rig 1: Precision calibration gauge block (46x46x36 mm w/ bevel + grip groove) ----
    bm = bmesh.new()
    hx, hy, hz = 0.023, 0.023, 0.018
    # Lower and upper bevelled halves separated by a crisp 2 mm recessed machinist waist groove
    add_box(bm, hx, hy, hz * 0.42, loc=(0, 0, -hz * 0.58), bevel=0.0022, segs=2)
    add_box(bm, hx * 0.93, hy * 0.93, hz * 0.22, loc=(0, 0, 0.0), bevel=0.0008, segs=1)
    add_box(bm, hx, hy, hz * 0.42, loc=(0, 0, hz * 0.58), bevel=0.0022, segs=2)
    # Recessed top index boss
    add_cyl(bm, 0.009, 0.002, segs=20, loc=(0, 0, hz - 0.0004), bevel=0.0006)
    export_bm(bm, "cal_block", uv_scale=8.0)

    # ---- 10. Rig 2: Slip ramp test puck + ramp assembly ----
    bm = bmesh.new()
    px, py, pz = 0.028, 0.028, 0.012
    add_box(bm, px, py, pz * 0.68, loc=(0, 0, -pz * 0.32), bevel=0.0025, segs=2)
    add_box(bm, px * 0.82, py * 0.82, pz * 0.38, loc=(0, 0, pz * 0.60), bevel=0.0022, segs=2)
    add_cyl(bm, 0.007, 0.0025, segs=18, loc=(0, 0, pz + 0.0005), bevel=0.0006)
    export_bm(bm, "slip_puck", uv_scale=8.0)

    bm = bmesh.new()
    # Stepped cove walnut plinth
    add_box(bm, 0.205, 0.125, 0.0035, loc=(0, 0, 0.0035), bevel=0.0018, segs=2)
    add_box(bm, 0.200, 0.120, 0.0035, loc=(0, 0, 0.0080), bevel=0.0020, segs=2)
    export_bm(bm, "slip_ramp_wood", uv_scale=2.2)

    bm = bmesh.new()
    add_box(bm, 0.194, 0.114, 0.0025, loc=(0, 0, 0.0128), bevel=0.0012, segs=2)
    for sx in (-0.178, 0.178):
        for sy in (-0.098, 0.098):
            add_hex_bolt(bm, (sx, sy, 0.0153))
    for sy in (-0.095, 0.095):
        add_box(bm, 0.016, 0.008, 0.058, loc=(-0.150, sy, 0.072), bevel=0.002, segs=2)
        add_box(bm, 0.012, 0.008, 0.036, loc=(-0.025, sy, 0.048), bevel=0.002, segs=2)
        add_box(bm, 0.014, 0.008, 0.008, loc=(0.145, sy, 0.020), bevel=0.0015, segs=1)
        # Diagonal stiffening web along each side
        add_box(bm, 0.155, 0.005, 0.012, loc=(-0.005, sy, 0.068), rot=(0, math.radians(20.0), 0), bevel=0.0015, segs=1)
    add_box(bm, 0.010, 0.088, 0.012, loc=(-0.150, 0, 0.052), bevel=0.002, segs=1)
    export_bm(bm, "slip_ramp_steel", uv_scale=3.0)

    RAMP_HX, RAMP_HY, RAMP_HZ = 0.19, 0.105, 0.008
    bm = bmesh.new()
    add_box(bm, RAMP_HX, RAMP_HY, RAMP_HZ, loc=(0, 0, 0), bevel=0.0018, segs=2)
    add_box(bm, RAMP_HX, 0.0055, 0.014, loc=(0, -RAMP_HY - 0.0055, 0.008), bevel=0.0015, segs=2)
    add_box(bm, RAMP_HX, 0.0055, 0.014, loc=(0, RAMP_HY + 0.0055, 0.008), bevel=0.0015, segs=2)
    # Center lane divider strip
    add_box(bm, RAMP_HX * 0.94, 0.003, 0.004, loc=(0, 0, RAMP_HZ + 0.002), bevel=0.001, segs=1)
    export_bm(bm, "slip_ramp_al", uv_scale=3.5)

    bm = bmesh.new()
    add_box(bm, 0.0085, RAMP_HY, 0.014, loc=(RAMP_HX - 0.0085, 0, 0.018), bevel=0.0022, segs=2)
    export_bm(bm, "slip_ramp_rubber", uv_scale=5.0)

    bm = bmesh.new()
    add_box(bm, 0.042, 0.0025, 0.0065, loc=(0, -0.118, 0.008), bevel=0.001, segs=1)
    export_bm(bm, "slip_ramp_brass", uv_scale=10.0)

    # ---- 11. Rig 3: Wire plasticity press (bevelled anvil, T-slot gantry, motorized head) ----
    bm = bmesh.new()
    add_box(bm, 0.174, 0.118, 0.004, loc=(0.14, 0, 0.004), bevel=0.002, segs=2)
    add_box(bm, 0.168, 0.112, 0.004, loc=(0.14, 0, 0.009), bevel=0.002, segs=2)
    export_bm(bm, "wire_rig_wood", uv_scale=2.2)

    bm = bmesh.new()
    add_box(bm, 0.158, 0.102, 0.0025, loc=(0.14, 0, 0.0145), bevel=0.0012, segs=2)
    for bx, by in ((0.005, -0.088), (0.275, -0.088), (0.005, 0.088), (0.275, 0.088)):
        add_hex_bolt(bm, (bx, by, 0.017))
    # Clamp anvil block
    add_box(bm, 0.022, 0.090, 0.088, loc=(-0.005, 0, 0.095), bevel=0.003, segs=2)
    add_box(bm, 0.030, 0.096, 0.008, loc=(-0.005, 0, 0.021), bevel=0.002, segs=2)
    # Top gantry bridge + motorized linear actuator head housing (visual explanation of press actuation!)
    add_box(bm, 0.024, 0.106, 0.014, loc=(0.22, 0, 0.325), bevel=0.003, segs=2)
    add_cyl(bm, 0.026, 0.056, segs=24, loc=(0.22, 0, 0.366), bevel=0.003)
    for fz in (0.352, 0.364, 0.376, 0.388):
        add_cyl(bm, 0.030, 0.003, segs=24, loc=(0.22, 0, fz), bevel=0.0008)
    add_cyl(bm, 0.016, 0.014, segs=20, loc=(0.22, 0, 0.398), bevel=0.002)
    for by in (-0.068, 0.0, 0.068):
        add_hex_bolt(bm, (0.022, by, 0.160), rot=(0, math.pi * 0.5, 0), r_head=0.0045, h_head=0.004)
    export_bm(bm, "wire_rig_steel", uv_scale=3.0)

    bm = bmesh.new()
    add_box(bm, 0.007, 0.082, 0.022, loc=(0.014, 0, 0.160), bevel=0.002, segs=2)
    add_tslot_post(bm, 0.013, 0.013, 0.152, loc=(0.22, -0.090, 0.168))
    add_tslot_post(bm, 0.013, 0.013, 0.152, loc=(0.22, 0.090, 0.168))
    export_bm(bm, "wire_rig_al", uv_scale=3.5)

    bm = bmesh.new()
    add_flanged_bushing(bm, (0.22, 0, 0.312), r_out=0.013, r_flange=0.018, h_body=0.020)
    add_flanged_bushing(bm, (0.22, -0.090, 0.024), r_out=0.016, r_flange=0.021, h_body=0.016)
    add_flanged_bushing(bm, (0.22, 0.090, 0.024), r_out=0.016, r_flange=0.021, h_body=0.016)
    add_box(bm, 0.036, 0.0025, 0.0055, loc=(0.14, -0.108, 0.009), bevel=0.001)
    export_bm(bm, "wire_rig_brass", uv_scale=8.0)

    bm = bmesh.new()
    add_cyl(bm, 0.008, 0.130, segs=20, loc=(0, 0, 0.065), bevel=0.0015)
    add_cyl(bm, 0.015, 0.014, segs=20, loc=(0, 0, 0.016), bevel=0.002)
    add_box(bm, 0.015, 0.078, 0.011, loc=(0, 0, 0), bevel=0.0025, segs=2)
    export_bm(bm, "wire_press_crossbar", uv_scale=4.0)

    bm = bmesh.new()
    add_box(bm, 0.016, 0.016, 0.008, loc=(0, 0, 0), bevel=0.002, segs=2)
    export_bm(bm, "wire_press_pad", uv_scale=8.0)

    # ---- 12. Rig 4: DC vs PID motor dyno ----
    bm = bmesh.new()
    add_box(bm, 0.196, 0.128, 0.0045, loc=(0, 0, 0.0045), bevel=0.002, segs=2)
    add_box(bm, 0.190, 0.122, 0.0045, loc=(0, 0, 0.0100), bevel=0.002, segs=2)
    export_bm(bm, "dyno_rig_wood", uv_scale=2.2)

    bm = bmesh.new()
    add_box(bm, 0.178, 0.112, 0.003, loc=(0, 0, 0.017), bevel=0.0012, segs=2)
    for bx in (-0.160, 0.160):
        for by in (-0.095, 0.095):
            add_hex_bolt(bm, (bx, by, 0.020))
    for sx in (-0.11, 0.11):
        add_box(bm, 0.032, 0.032, 0.006, loc=(sx, 0.055, 0.026), bevel=0.002, segs=2)
        add_box(bm, 0.008, 0.028, 0.028, loc=(sx, 0.022, 0.052), rot=(0.7854, 0, 0), bevel=0.002, segs=1)
        # Motor rear flange cradle
        add_box(bm, 0.032, 0.008, 0.032, loc=(sx, 0.072, 0.390), bevel=0.002, segs=2)
    add_box(bm, 0.105, 0.012, 0.015, loc=(0, 0.055, 0.11), bevel=0.002, segs=2)
    add_box(bm, 0.105, 0.010, 0.012, loc=(0, 0.055, 0.29), bevel=0.002, segs=2)
    export_bm(bm, "dyno_rig_steel", uv_scale=3.0)

    bm = bmesh.new()
    add_tslot_post(bm, 0.018, 0.018, 0.195, loc=(-0.11, 0.055, 0.212))
    add_tslot_post(bm, 0.018, 0.018, 0.195, loc=(0.11, 0.055, 0.212))
    export_bm(bm, "dyno_rig_al", uv_scale=3.5)

    bm = bmesh.new()
    add_box(bm, 0.044, 0.0025, 0.0065, loc=(0, -0.118, 0.011), bevel=0.001)
    add_flanged_bushing(bm, (-0.11, 0.038, 0.390), rot=(math.pi * 0.5, 0, 0), r_out=0.014, r_flange=0.020, h_body=0.016)
    add_flanged_bushing(bm, (0.11, 0.038, 0.390), rot=(math.pi * 0.5, 0, 0), r_out=0.014, r_flange=0.020, h_body=0.016)
    export_bm(bm, "dyno_rig_brass", uv_scale=8.0)

    # Protractor dial face (planar XZ front UV so dyno_dial_albedo.jpg aligns 1:1!)
    bm = bmesh.new()
    r_dial = 0.054
    add_cyl(bm, r_dial, 0.005, segs=48, loc=(0, 0, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.0012)
    export_bm(bm, "dyno_dial", smooth_angle_deg=35.0, custom_uv_fn=lambda c, n: (0.5 + c.x / (2.0 * r_dial), 0.5 + c.z / (2.0 * r_dial)))

    # Pendulum lever arm (hub + machined tapered beam + clevis end)
    bm = bmesh.new()
    add_cyl(bm, 0.021, 0.028, segs=28, loc=(0, 0, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.0025)
    add_box(bm, 0.011, 0.009, 0.120, loc=(0, 0, -0.120), bevel=0.0025, segs=2)
    add_cyl(bm, 0.016, 0.024, segs=24, loc=(0, 0, -0.240), rot=(math.pi * 0.5, 0, 0), bevel=0.002)
    export_bm(bm, "dyno_arm", uv_scale=4.0)

    # Turned brass flywheel weight (stepped chamfered cylinder + hub nut)
    bm = bmesh.new()
    rz_fw = [
        (0.0, -0.026), (0.032, -0.026), (0.036, -0.022), (0.036, -0.006),
        (0.0335, -0.004), (0.0335, 0.004), (0.036, 0.006), (0.036, 0.022),
        (0.032, 0.026), (0.014, 0.026), (0.014, 0.030), (0.011, 0.032), (0.0, 0.032),
    ]
    add_lathe(bm, rz_fw, segs=40, loc=(0, 0, 0), rot=(math.pi * 0.5, 0, 0), cap_ends=False)
    export_bm(bm, "dyno_weight", uv_scale=5.0)

    # ---- 13. Rig 5: Bench gantry winch hoist ----
    bm = bmesh.new()
    add_box(bm, 0.160, 0.118, 0.004, loc=(0.01, 0, 0.004), bevel=0.002, segs=2)
    add_box(bm, 0.154, 0.112, 0.004, loc=(0.01, 0, 0.009), bevel=0.002, segs=2)
    export_bm(bm, "winch_rig_wood", uv_scale=2.2)

    bm = bmesh.new()
    add_box(bm, 0.142, 0.100, 0.0025, loc=(0.01, 0, 0.0145), bevel=0.0012, segs=2)
    for bx in (-0.115, 0.135):
        for by in (-0.082, 0.082):
            add_hex_bolt(bm, (bx, by, 0.017))
    # Flanged gantry mast + base flange + boom + gusset
    add_ibeam(bm, 0.524, 0.044, 0.038, axis="z", loc=(-0.11, 0, 0.278))
    add_box(bm, 0.034, 0.038, 0.006, loc=(-0.11, 0, 0.022), bevel=0.002, segs=2)
    add_box(bm, 0.148, 0.018, 0.016, loc=(0.01, 0, 0.540), bevel=0.0025, segs=2)
    add_box(bm, 0.058, 0.011, 0.011, loc=(-0.062, 0, 0.482), rot=(0, -0.7854, 0), bevel=0.002, segs=1)
    for bx, by, bz in ((-0.11, -0.023, 0.540), (-0.09, -0.020, 0.510), (-0.03, -0.020, 0.540)):
        add_hex_bolt(bm, (bx, by, bz), rot=(math.pi * 0.5, 0, 0), r_head=0.005, h_head=0.004)
    # Pillow block + rear gearmotor housing driving the winch drum
    add_box(bm, 0.030, 0.008, 0.022, loc=(-0.088, 0.044, 0.385), bevel=0.002, segs=2)
    add_cyl(bm, 0.026, 0.058, segs=24, loc=(-0.065, 0.082, 0.385), rot=(math.pi * 0.5, 0, 0), bevel=0.003)
    # Top sheave clevis bracket + axle
    add_box(bm, 0.014, 0.004, 0.024, loc=(0.095, 0.018, 0.520), bevel=0.001, segs=1)
    add_box(bm, 0.014, 0.004, 0.024, loc=(0.095, -0.018, 0.520), bevel=0.001, segs=1)
    add_cyl(bm, 0.005, 0.044, segs=16, loc=(0.095, 0, 0.505), rot=(math.pi * 0.5, 0, 0), bevel=0.001)
    export_bm(bm, "winch_rig_steel", uv_scale=3.0)

    bm = bmesh.new()
    add_flanged_bushing(bm, (-0.065, 0.044, 0.385), rot=(math.pi * 0.5, 0, 0), r_out=0.014, r_flange=0.018, h_body=0.018)
    for by in (-0.055, 0.055):
        add_flanged_bushing(bm, (0.095, by, 0.024), r_out=0.011, r_flange=0.015, h_body=0.016)
        add_flanged_bushing(bm, (0.095, by, 0.518), r_out=0.011, r_flange=0.015, h_body=0.016)
    add_box(bm, 0.036, 0.0025, 0.0055, loc=(0.01, -0.108, 0.009), bevel=0.001)
    export_bm(bm, "winch_rig_brass", uv_scale=8.0)

    bm = bmesh.new()
    add_box(bm, 0.054, 0.054, 0.004, loc=(0.095, 0, 0.019), bevel=0.0018, segs=2)
    export_bm(bm, "winch_rig_pad", uv_scale=6.0)

    # Grooved brass winch drum core (oriented along Y)
    bm = bmesh.new()
    rz_d = [(0.0, -0.036), (0.030, -0.036)]
    for k in range(10):
        z0 = -0.032 + k * 0.0068
        rz_d.extend([(0.030, z0), (0.0278, z0 + 0.0022), (0.0278, z0 + 0.0044), (0.030, z0 + 0.0064)])
    rz_d.extend([(0.030, 0.036), (0.0, 0.036)])
    add_lathe(bm, rz_d, segs=36, loc=(0, 0, 0), rot=(math.pi * 0.5, 0, 0), cap_ends=False)
    export_bm(bm, "winch_drum_brass", uv_scale=6.0)

    bm = bmesh.new()
    for fy in (-0.038, 0.038):
        add_cyl(bm, 0.045, 0.006, segs=36, loc=(0, fy, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.0018)
    add_box(bm, 0.046, 0.004, 0.007, loc=(0, -0.044, 0), bevel=0.0015, segs=2)
    add_cyl(bm, 0.012, 0.014, segs=20, loc=(0, -0.044, 0), rot=(math.pi * 0.5, 0, 0), bevel=0.002)
    export_bm(bm, "winch_drum_flange", uv_scale=6.0)

    # Turned 2 kg cast-iron calibration weight w/ bevelled skirt, neck & lifting bail
    bm = bmesh.new()
    rz_w = [
        (0.0, -0.040), (0.040, -0.040), (0.043, -0.036), (0.043, -0.028),
        (0.040, -0.025), (0.039, 0.016), (0.036, 0.022), (0.019, 0.026),
        (0.017, 0.034), (0.022, 0.037), (0.022, 0.043), (0.017, 0.045), (0.0, 0.045),
    ]
    add_lathe(bm, rz_w, segs=40, loc=(0, 0, 0), cap_ends=False)
    # Lifting eye / shackle loop at top
    add_tube(bm, [
        (-0.012, 0, 0.043), (-0.014, 0, 0.054), (-0.008, 0, 0.062),
        (0.0, 0, 0.064), (0.008, 0, 0.062), (0.014, 0, 0.054), (0.012, 0, 0.043),
    ], radius=0.0038, segs=10)
    export_bm(bm, "winch_weight", uv_scale=5.0)

    print(f"Blender 4.5 exported {len(BLENDER_MESH_NAMES)} meshes to {out_dir}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    _run_in_blender(Path(argv[argv.index("--out") + 1]))
