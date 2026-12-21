"""Headless Blender 4.5 asset pipeline for examples/soft-goods/pen-letter.

Asset source priority:
  1. Configured asset library ( non-NC: SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 textures (Poly Haven CC0 / Cleveland Museum of Art CC0, already committed in showcase tex/)
  3. Blender 4.5 procedural modeling (bevels, lathe spin, split normals, UVs) for study-room architecture,
     hardcover books, walnut/leather writing box, robot floor pedestals, fountain pen, and brass ruler.
Zero primitive-built props/furniture.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

DESK_TOP = 0.740
TOP = 0.860
ARM_Z = 0.660
ARM_X = 0.600
ARM_Y = -0.040
PEN_CUP_POS = (0.315, -0.095, DESK_TOP)
BIN_POS = (0.260, -0.320, 0.0)
KNOB_Y = -0.090
BLOTTER_HALF = (0.080, 0.200, 0.0600)
BLOTTER_CENTER = (0.0, 0.085)

ASSETS = Path(os.environ.get("ARS_PEN_LETTER_ASSETS", "assets"))


def _clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_obj(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


def _transform_objs(objs, *, scale=(1, 1, 1), rot_z_deg=0.0, rot_xyz_deg=None, loc=(0, 0, 0)):
    sx, sy, sz = scale
    M_s = Matrix.Diagonal((sx, sy, sz, 1.0))
    if rot_xyz_deg is not None:
        M_r = Euler([math.radians(a) for a in rot_xyz_deg], "XYZ").to_matrix().to_4x4()
    else:
        M_r = Euler((0.0, 0.0, math.radians(rot_z_deg)), "XYZ").to_matrix().to_4x4()
    M_t = Matrix.Translation(loc)
    M = M_t @ M_r @ M_s
    for o in objs:
        o.matrix_world = M @ o.matrix_world


def _export(objs: list[bpy.types.Object], out_path: Path, *,
            target_faces: int | None = None,
            smooth_angle_deg: float = 40.0,
            write_uv: bool = False,
            recalc_normals: bool = True):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meshes = [o for o in objs if o.type == "MESH" and len(o.data.polygons) > 0]
    assert meshes, f"No polygons for {out_path}"
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()

    n_faces = len(obj.data.polygons)
    if target_faces is not None and n_faces > target_faces:
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.015, min(1.0, target_faces / float(n_faces)))
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if smooth_angle_deg > 0:
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if smooth_angle_deg < 179.0:
            es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
            es.use_edge_angle = True
            es.split_angle = math.radians(smooth_angle_deg)
            bpy.ops.object.modifier_apply(modifier=es.name)
    else:
        for poly in obj.data.polygons:
            poly.use_smooth = False

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(out_path),
        export_selected_objects=True,
        export_uv=write_uv,
        export_normals=True,
        export_materials=False,
        forward_axis="Y",
        up_axis="Z",
    )
    print(f"  [export] {out_path.name}: {len(obj.data.polygons)} tris ({out_path.stat().st_size/1024:.1f} KiB)", flush=True)


def _bevel_box(name: str, center, half, bevel: float = 0.004, segs: int = 2) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co.x = v.co.x * half[0] + center[0]
        v.co.y = v.co.y * half[1] + center[1]
        v.co.z = v.co.z * half[2] + center[2]
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=segs, affect="EDGES", clamp_overlap=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _lathe(name: str, profile: list[tuple[float, float]], segs: int = 32, center=(0, 0, 0)) -> bpy.types.Object:
    """Create solid of revolution from (radius, z) profile."""
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        if r <= 1e-6:
            v = bm.verts.new((center[0], center[1], center[2] + z))
            rings.append([v])
        else:
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                ring.append(bm.verts.new((center[0] + r * math.cos(a), center[1] + r * math.sin(a), center[2] + z)))
            rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        if len(r0) == 1 and len(r1) == segs:
            for k in range(segs):
                bm.faces.new((r0[0], r1[(k + 1) % segs], r1[k]))
        elif len(r0) == segs and len(r1) == 1:
            for k in range(segs):
                bm.faces.new((r0[k], r0[(k + 1) % segs], r1[0]))
        elif len(r0) == segs and len(r1) == segs:
            for k in range(segs):
                k1 = (k + 1) % segs
                bm.faces.new((r0[k], r0[k1], r1[k1], r1[k]))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_writing_box(m: Path):
    """Walnut box with an inlaid leather pad, the same size as its collider in build.py (top at TOP)."""
    (bx, by), (hx, hy) = BLOTTER_CENTER, BLOTTER_HALF[:2]
    front = by - hy
    _clear()
    wb_walnut = [
        _bevel_box("wb_base", (bx, by, DESK_TOP + 0.008), (hx + 0.002, hy + 0.002, 0.008), bevel=0.003),
        _bevel_box("wb_carcass", (bx, by, DESK_TOP + 0.060), (hx, hy, 0.056), bevel=0.004),
        # Decorative recessed front drawer panel facing -Y
        _bevel_box("wb_drawer", (bx, front - 0.001, DESK_TOP + 0.056), (0.75 * hx, 0.004, 0.032), bevel=0.002),
    ]
    _export(wb_walnut, m / "writing_box_wood.obj", smooth_angle_deg=35)

    _clear()
    pad = _bevel_box("wb_pad", (bx, by, TOP - 0.004), (hx - 0.002, hy - 0.003, 0.004), bevel=0.002)
    _export([pad], m / "writing_box_leather.obj", smooth_angle_deg=35)

    _clear()
    # Turned brass drawer pull knob on the front (-Y)
    knob_prof = [(0.0, 0.0), (0.005, 0.0), (0.004, 0.006), (0.009, 0.011), (0.008, 0.016), (0.0, 0.017)]
    knob = _lathe("wb_knob", knob_prof, segs=20)
    _transform_objs([knob], rot_xyz_deg=(90.0, 0.0, 0.0), loc=(bx, front - 0.004, DESK_TOP + 0.056))
    _export([knob], m / "writing_box_brass.obj", smooth_angle_deg=45)


def build_study_room(out_dir: Path):
    m = out_dir / "study_room" / "meshes"
    m.mkdir(parents=True, exist_ok=True)
    print("[study_room] Building architecture & asset-library furniture...", flush=True)

    # 1. Floor, back wall, left wall (with window opening), right wall, ceiling
    _clear()
    _export([_bevel_box("floor", (0.0, -0.15, -0.025), (2.20, 1.85, 0.025), bevel=0.0)], m / "room_floor.obj", smooth_angle_deg=0)

    _clear()
    back_wall = _bevel_box("back_wall", (0.10, 1.24, 1.35), (2.20, 0.04, 1.35), bevel=0.0)
    right_wall = _bevel_box("right_wall", (1.65, -0.15, 1.35), (0.04, 1.85, 1.35), bevel=0.0)
    # Left wall at x = -1.28 with recessed window bay y in [-0.15, +0.75], z in [0.90, 2.02]
    lw_bot = _bevel_box("lw_bot", (-1.28, -0.15, 0.45), (0.05, 1.85, 0.45), bevel=0.0)
    lw_top = _bevel_box("lw_top", (-1.28, -0.15, 2.36), (0.05, 1.85, 0.34), bevel=0.0)
    lw_front = _bevel_box("lw_front", (-1.28, -1.075, 1.46), (0.05, 0.925, 0.56), bevel=0.0)
    lw_back = _bevel_box("lw_back", (-1.28, 0.975, 1.46), (0.05, 0.225, 0.56), bevel=0.0)
    _export([back_wall, right_wall, lw_bot, lw_top, lw_front, lw_back], m / "room_walls.obj", smooth_angle_deg=0)

    # Wainscoting trim, baseboards, window casing, mullions, sill
    _clear()
    trims = [
        _bevel_box("bb_back", (0.10, 1.192, 0.065), (2.15, 0.012, 0.065), bevel=0.004),
        _bevel_box("cr_back", (0.10, 1.190, 0.920), (2.15, 0.016, 0.022), bevel=0.005),
        _bevel_box("bb_left", (-1.222, -0.15, 0.065), (0.012, 1.80, 0.065), bevel=0.004),
        _bevel_box("cr_left", (-1.220, -0.15, 0.900), (0.016, 1.80, 0.022), bevel=0.005),
        _bevel_box("bb_right", (1.602, -0.15, 0.065), (0.012, 1.80, 0.065), bevel=0.004),
        # Window casing + sill + mullions on left wall (x = -1.25, y in [-0.15, 0.75], z in [0.90, 2.02])
        _bevel_box("win_sill", (-1.20, 0.30, 0.90), (0.08, 0.52, 0.020), bevel=0.006),
        _bevel_box("win_top", (-1.23, 0.30, 2.02), (0.05, 0.50, 0.032), bevel=0.005),
        _bevel_box("win_jamb_f", (-1.23, -0.15, 1.46), (0.05, 0.032, 0.58), bevel=0.005),
        _bevel_box("win_jamb_b", (-1.23, 0.75, 1.46), (0.05, 0.032, 0.58), bevel=0.005),
        _bevel_box("win_mull_v", (-1.26, 0.30, 1.46), (0.02, 0.018, 0.55), bevel=0.003),
        _bevel_box("win_mull_h1", (-1.26, 0.30, 1.28), (0.02, 0.45, 0.016), bevel=0.003),
        _bevel_box("win_mull_h2", (-1.26, 0.30, 1.66), (0.02, 0.45, 0.016), bevel=0.003),
    ]
    _export(trims, m / "room_trim.obj", smooth_angle_deg=35)

    # Window luminous morning daylight glass pane
    _clear()
    _export([_bevel_box("win_glass", (-1.31, 0.30, 1.46), (0.008, 0.46, 0.56), bevel=0.0)], m / "window_pane.obj", smooth_angle_deg=0)

    # 2. Writing Desk (USDCraft ds_R121_06, scaled to 1.04m x 0.66m x 0.74m, centered at (0, 0.16, 0))
    _clear()
    desk_wood, desk_brass = [], []
    for p in sorted((ASSETS / "desk").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, scale=(0.75, 0.95, 1.0), loc=(0.0, 0.16, 0.0))
        if "brass" in p.name:
            desk_brass.extend(obs)
        else:
            desk_wood.extend(obs)
    _export(desk_wood, m / "desk_wood.obj", smooth_angle_deg=38)
    _export(desk_brass, m / "desk_brass.obj", smooth_angle_deg=45)

    # 3. Walnut and green-leather writing box
    build_writing_box(m)

    # 4. Robot Floor Pedestals (grounding both Franka Panda bases cleanly from z=0 to z=ARM_Z=0.660)
    _clear()
    peds = []
    for side, sx in (("L", -ARM_X), ("R", ARM_X)):
        # Turned heavy steel base plate + dark column + walnut accent collar + top mounting plate
        prof = [
            (0.0, 0.0), (0.145, 0.0), (0.145, 0.020), (0.135, 0.028),
            (0.068, 0.032), (0.065, ARM_Z - 0.030), (0.105, ARM_Z - 0.024),
            (0.110, ARM_Z - 0.004), (0.105, ARM_Z), (0.0, ARM_Z),
        ]
        peds.append(_lathe(f"ped_{side}", prof, segs=24, center=(sx, ARM_Y, 0.0)))
    _export(peds, m / "robot_pedestals.obj", smooth_angle_deg=40)

    # 5. Green Banker's Articulated Desk Lamp (USDCraft ds_R139_03) at (-0.37, +0.32, DESK_TOP), yaw -26 deg
    _clear()
    lamp_brass, lamp_green, lamp_base, lamp_bulb = [], [], [], []
    for p in sorted((ASSETS / "lamp").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, scale=(0.95, 0.95, 0.95), rot_z_deg=-26.0, loc=(-0.37, 0.32, DESK_TOP))
        if "green" in p.name:
            lamp_green.extend(obs)
        elif "bulb" in p.name:
            lamp_bulb.extend(obs)
        elif "cast_iron" in p.name or "bakelite" in p.name:
            lamp_base.extend(obs)
        else:
            lamp_brass.extend(obs)
    _export(lamp_brass, m / "lamp_brass.obj", smooth_angle_deg=42)
    _export(lamp_green, m / "lamp_green.obj", smooth_angle_deg=42)
    _export(lamp_base, m / "lamp_base.obj", smooth_angle_deg=40)
    _export(lamp_bulb, m / "lamp_bulb.obj", smooth_angle_deg=45)

    # 6. Bookcase (USDCraft ds_R114_03) back-left + Open Bookshelf (ds_R166_03) back-right
    _clear()
    bc_wood, bc_brass = [], []
    for p in sorted((ASSETS / "bookcase").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, loc=(-0.58, 0.98, 0.0))
        if "brass" in p.name:
            bc_brass.extend(obs)
        else:
            bc_wood.extend(obs)
    for p in sorted((ASSETS / "shelf").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, loc=(0.48, 0.99, 0.0))
        bc_wood.extend(obs)
    _export(bc_wood, m / "bookcases_wood.obj", target_faces=None, smooth_angle_deg=35)
    _export(bc_brass, m / "bookcases_brass.obj", smooth_angle_deg=45)

    # 7. Hardcover Books filling the bookcase & open bookshelf (3 rich cloth/leather color groups)
    book_groups = [[], [], []]
    _clear()
    import random
    rng = random.Random(2026)
    # Bookcase ds_R114_03 open upper shelves (x in [-0.93, -0.23], y=0.98, z shelves at ~0.75, 1.00, 1.25)
    for sz in (0.73, 0.99, 1.25):
        x = -0.92
        while x < -0.28:
            bw = rng.uniform(0.022, 0.042)
            bh = rng.uniform(0.18, 0.23)
            bd = rng.uniform(0.16, 0.21)
            if x + bw > -0.25:
                break
            b = _bevel_box(f"b_{x:.2f}_{sz}", (x + 0.5 * bw, 0.98, sz + 0.5 * bh), (0.48 * bw, 0.5 * bd, 0.5 * bh), bevel=0.003, segs=1)
            book_groups[rng.randrange(3)].append(b)
            x += bw + rng.uniform(0.002, 0.006)
    # Open bookshelf ds_R166_03 (x in [-0.06, +1.02], y=0.99, shelves at ~0.12, 0.42, 0.72)
    for sz in (0.12, 0.42, 0.72):
        x = -0.05
        while x < 0.98:
            if rng.random() < 0.14:
                x += rng.uniform(0.06, 0.12)
                continue
            bw = rng.uniform(0.024, 0.046)
            bh = rng.uniform(0.19, 0.25)
            bd = rng.uniform(0.16, 0.21)
            if x + bw > 1.00:
                break
            b = _bevel_box(f"s_{x:.2f}_{sz}", (x + 0.5 * bw, 0.99, sz + 0.5 * bh), (0.48 * bw, 0.5 * bd, 0.5 * bh), bevel=0.003, segs=1)
            book_groups[rng.randrange(3)].append(b)
            x += bw + rng.uniform(0.002, 0.006)
    for gi, grp in enumerate(book_groups):
        _export(grp, m / f"shelf_books_{gi}.obj", smooth_angle_deg=35)

    # 8. Desk Stacked SimReady Notebooks (misc_notebook_a02/a03/a04) + SimReady Blue Marker on Left Desk
    for name, key, z_off, yaw in (
        ("nb_blue", "nb_blue", 0.000, 8.0),
        ("nb_green", "nb_green", 0.0105, -4.0),
        ("nb_red", "nb_red", 0.0210, 14.0),
    ):
        _clear()
        cover, pages = [], []
        for p in sorted((ASSETS / key).rglob("meshes/*.obj")):
            obs = _import_obj(p)
            _transform_objs(obs, rot_z_deg=yaw, loc=(-0.33, 0.01, DESK_TOP + z_off))
            if "cardboard" in p.name:
                pages.extend(obs)
            else:
                cover.extend(obs)
        _export(cover, m / f"{name}_cover.obj", target_faces=350, smooth_angle_deg=35)
        if pages:
            _export(pages, m / f"{name}_pages.obj", target_faces=200, smooth_angle_deg=35)

    _clear()
    mk = []
    for p in sorted((ASSETS / "marker").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, scale=(1.25, 1.25, 1.25), rot_z_deg=26.0, loc=(-0.355, 0.00, DESK_TOP + 0.032))
        mk.extend(obs)
    _export(mk, m / "spare_marker.obj", target_faces=350, smooth_angle_deg=45)

    # 9. Brass Desk Clock (USDCraft ds_R150_02) on Back-Right Desk at (+0.37, +0.34, DESK_TOP)
    _clear()
    clk_brass, clk_dial, clk_hands = [], [], []
    for p in sorted((ASSETS / "clock").rglob("meshes/*.obj")):
        if "EmbeddedMaterial" in p.name:
            continue
        obs = _import_obj(p)
        _transform_objs(obs, rot_z_deg=-24.0, loc=(0.37, 0.34, DESK_TOP))
        if "dial" in p.name:
            clk_dial.extend(obs)
        elif "hand" in p.name or "steel" in p.name:
            clk_hands.extend(obs)
        else:
            clk_brass.extend(obs)
    _export(clk_brass, m / "clock_brass.obj", smooth_angle_deg=42)
    _export(clk_dial, m / "clock_dial.obj", smooth_angle_deg=40)
    _export(clk_hands, m / "clock_hands.obj", smooth_angle_deg=40)

    # 10. Terracotta Planter Pot (USDCraft ds_R522_01) + Sculpted Foliage on Low Bookshelf
    _clear()
    pot_obs = []
    for p in sorted((ASSETS / "pot").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, scale=(0.64, 0.64, 0.64), loc=(0.82, 0.96, 1.000))
        pot_obs.extend(obs)
    _export(pot_obs, m / "planter_pot.obj", target_faces=9000, smooth_angle_deg=45)

    _clear()
    # Sculpted curved indoor plant leaves emerging from pot soil
    leaves = []
    cx, cy, cz = 0.82, 0.96, 1.12
    for li in range(11):
        ang = li * (2.0 * math.pi / 11.0) + (0.2 if li % 2 else 0.0)
        tilt = 0.35 + 0.30 * (li % 3) / 2.0
        length = 0.14 + 0.06 * ((li * 5) % 3) / 2.0
        bm = bmesh.new()
        n_seg = 6
        prev_ring = None
        for si in range(n_seg + 1):
            t = si / n_seg
            w = 0.024 * math.sin(math.pi * t) ** 0.7 + 0.002
            r_out = length * math.sin(tilt) * t + 0.03 * (t ** 2)
            z_up = length * math.cos(tilt) * t - 0.035 * (t ** 2)
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = -sa, ca
            pL = bm.verts.new((cx + ca * r_out + nx * w, cy + sa * r_out + ny * w, cz + z_up))
            pR = bm.verts.new((cx + ca * r_out - nx * w, cy + sa * r_out - ny * w, cz + z_up))
            if prev_ring is not None:
                bm.faces.new((prev_ring[0], prev_ring[1], pR, pL))
            prev_ring = (pL, pR)
        mesh = bpy.data.meshes.new(f"leaf_{li}")
        bm.to_mesh(mesh)
        bm.free()
        o = bpy.data.objects.new(f"leaf_{li}", mesh)
        bpy.context.collection.objects.link(o)
        leaves.append(o)
    _export(leaves, m / "planter_foliage.obj", smooth_angle_deg=55)

    # 11. Framed Art (SimReady decor_photoFrame_b01) on Back Wall above Low Bookshelf
    _clear()
    fr_wood, fr_art = [], []
    for p in sorted((ASSETS / "frame").rglob("part0/meshes/*.obj")):
        if "glass" in p.name:
            continue
        obs = _import_obj(p)
        # Original frame normal is +X, rotate +90 deg about Z -> faces -Y (towards camera!), scale 1.8x
        _transform_objs(obs, scale=(1.4, 1.8, 1.8), rot_z_deg=-90.0, loc=(0.32, 1.185, 1.26))
        if "paper" in p.name:
            _transform_objs(obs, loc=(0.0, -0.003, 0.0))
            fr_art.extend(obs)
        else:
            fr_wood.extend(obs)
    _export(fr_wood, m / "wall_frame_wood.obj", target_faces=500, smooth_angle_deg=35)
    _export(fr_art, m / "wall_frame_art.obj", smooth_angle_deg=0)

    # 12. Pen Holder Cup (SimReady dishware_glass_tumbler_a01, scaled to OD=52mm, H=92mm at PEN_CUP_POS)
    _clear()
    cup_obs = []
    for p in sorted((ASSETS / "tumbler").rglob("meshes/*.obj")):
        obs = _import_obj(p)
        # Original tumbler is 0.0796 x 0.0796 x 0.0853 -> scale to 0.052 x 0.052 x 0.092
        _transform_objs(obs, scale=(0.058 / 0.0796, 0.058 / 0.0796, 0.092 / 0.0853), loc=PEN_CUP_POS)
        cup_obs.extend(obs)
    _export(cup_obs, m / "pen_holder_cup.obj", target_faces=700, smooth_angle_deg=45)


def build_interactive_props(out_dir: Path):
    print("[props] Building fountain pen, brass ruler, mug visual, and waste bin visual...", flush=True)
    # 1. Classic Navy & Gold Fountain Pen (tip at z=-0.076, top at z=+0.080, total 156 mm)
    pm = out_dir / "pen" / "meshes"
    pm.mkdir(parents=True, exist_ok=True)

    # Navy resin barrel (subtle octagonal facet profile for authentic look + parallel-jaw hold)
    _clear()
    barrel_prof = [
        (0.0, -0.032), (0.0074, -0.032), (0.0080, -0.028),
        (0.0082, 0.055), (0.0076, 0.068), (0.0062, 0.074), (0.0, 0.074),
    ]
    _export([_lathe("pen_barrel", barrel_prof, segs=12)], pm / "pen_barrel.obj", smooth_angle_deg=35)

    # Tapered dark grip section + fine fountain nib (z = -0.076 to -0.032)
    _clear()
    nib_prof = [
        (0.0, -0.076), (0.0018, -0.074), (0.0028, -0.064), (0.0042, -0.052),
        (0.0066, -0.044), (0.0072, -0.032), (0.0, -0.032),
    ]
    _export([_lathe("pen_nib", nib_prof, segs=20)], pm / "pen_nib.obj", smooth_angle_deg=45)

    # Gold trim ring + finial + clip
    _clear()
    ring_prof = [(0.0076, -0.035), (0.0085, -0.035), (0.0085, -0.029), (0.0076, -0.029)]
    fin_prof = [(0.0, 0.073), (0.0068, 0.073), (0.0068, 0.079), (0.0045, 0.081), (0.0, 0.081)]
    clip = _bevel_box("pen_clip", (0.0092, 0.0, 0.046), (0.0014, 0.0020, 0.024), bevel=0.0006, segs=1)
    _export([_lathe("pen_ring", ring_prof, segs=24), _lathe("pen_fin", fin_prof, segs=20), clip],
            pm / "pen_gold.obj", smooth_angle_deg=40)

    # 2. Brushed-Brass Straightedge Ruler / Bone Folder
    rm = out_dir / "ruler" / "meshes"
    rm.mkdir(parents=True, exist_ok=True)
    _clear()
    blade = _bevel_box("ruler_blade", (0.0, -0.010, 0.0), (0.022, 0.090, 0.0025), bevel=0.0010, segs=2)
    _export([blade], rm / "ruler_blade.obj", smooth_angle_deg=35)

    _clear()
    # Turned fluted brass grip knob at (0, KNOB_Y, 0.0025..0.038)
    knob_prof = [
        (0.0, 0.002), (0.0092, 0.002), (0.0092, 0.007), (0.0072, 0.010),
        (0.0084, 0.016), (0.0086, 0.034), (0.0074, 0.038), (0.0, 0.038),
    ]
    _export([_lathe("ruler_knob", knob_prof, segs=16, center=(0.0, KNOB_Y, 0.0))], rm / "ruler_knob.obj", smooth_angle_deg=40)

    # 3. Water Mug visual (SimReady dishware_mug_a01, decimated compactly while keeping crisp silhouette)
    mm = out_dir / "water_cup" / "meshes"
    mm.mkdir(parents=True, exist_ok=True)
    _clear()
    mug_obs = []
    for p in sorted((ASSETS / "mug" / "part0" / "meshes").glob("*.obj")):
        mug_obs.extend(_import_obj(p))
    _export(mug_obs, mm / "mug_visual.obj", target_faces=2400, smooth_angle_deg=45, recalc_normals=False)

    # 4. Floor-standing Office Wastebasket (SimReady trashCan_office_black_a03, scaled to 0.25x0.21x0.44m)
    bm_dir = out_dir / "waste_bin" / "meshes"
    bm_dir.mkdir(parents=True, exist_ok=True)
    _clear()
    bin_obs = []
    for p in sorted((ASSETS / "bin" / "part0" / "meshes").glob("*.obj")):
        obs = _import_obj(p)
        _transform_objs(obs, scale=(0.25 / 0.40, 0.21 / 0.30, 0.44 / 0.50))
        bin_obs.extend(obs)
    _export(bin_obs, bm_dir / "bin_visual.obj", target_faces=900, smooth_angle_deg=42)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out = args.out.resolve()
    build_study_room(out)
    build_interactive_props(out)
    print("[model_blender] Done.", flush=True)


if __name__ == "__main__":
    main()
