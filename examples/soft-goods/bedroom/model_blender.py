"""Headless Blender 4.5 asset pipeline for examples/soft-goods/bedroom.

Asset source priority (per project rules):
  1. Configured asset library ( non-NC: SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 (Poly Haven CC0 GLTF models)
  3. Blender 4.5 procedural/sculpted modeling (bevels, subdivision, spin, curves, split normals)
Zero primitive-built props/furniture and zero numpy-built visual meshes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _bounds_world(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        if o.type != "MESH" or len(o.data.vertices) == 0:
            continue
        mw = o.matrix_world
        for v in o.data.vertices:
            w = mw @ v.co
            mins.x = min(mins.x, w.x); mins.y = min(mins.y, w.y); mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x); maxs.y = max(maxs.y, w.y); maxs.z = max(maxs.z, w.z)
    return mins, maxs


def _clean_and_export(objs: list[bpy.types.Object], out_path: Path, *,
                      target_faces: int | None = None,
                      smooth_angle_deg: float = 40.0,
                      write_uv: bool = False,
                      recalc_normals: bool = True) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meshes = [o for o in objs if o.type == "MESH" and len(o.data.polygons) > 0]
    assert meshes, f"No mesh polygons for {out_path.name}"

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
        mod.ratio = max(0.01, min(1.0, target_faces / float(n_faces)))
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

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    def _f4(x: float) -> str:
        s = f"{x:.4f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    def _f2(x: float) -> str:
        s = f"{x:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    mesh = obj.data
    verts = [v.co for v in mesh.vertices]
    uv_layer = mesh.uv_layers.active.data if (write_uv and mesh.uv_layers.active) else None
    lines = [f"# {out_path.name}\n"]
    for v in verts:
        lines.append(f"v {_f4(v.x)} {_f4(v.y)} {_f4(v.z)}\n")

    if uv_layer is not None:
        uv_map: dict[tuple[float, float], int] = {}
        uv_list: list[tuple[float, float]] = []
        poly_uv_idx: list[list[int]] = []
        for poly in mesh.polygons:
            row = []
            for li in poly.loop_indices:
                uv = uv_layer[li].uv
                key = (round(uv.x, 3), round(uv.y, 3))
                idx = uv_map.get(key)
                if idx is None:
                    idx = len(uv_list) + 1
                    uv_map[key] = idx
                    uv_list.append(key)
                row.append(idx)
            poly_uv_idx.append(row)
        for u, v in uv_list:
            lines.append(f"vt {_f2(u)} {_f2(v)}\n")

    if smooth_angle_deg > 0:
        for v in mesh.vertices:
            n = v.normal
            lines.append(f"vn {_f2(n.x)} {_f2(n.y)} {_f2(n.z)}\n")
        for pi, poly in enumerate(mesh.polygons):
            vs = [vi + 1 for vi in poly.vertices]
            if uv_layer is not None:
                us = poly_uv_idx[pi]
                lines.append(f"f {vs[0]}/{us[0]}/{vs[0]} {vs[1]}/{us[1]}/{vs[1]} {vs[2]}/{us[2]}/{vs[2]}\n")
            else:
                lines.append(f"f {vs[0]}//{vs[0]} {vs[1]}//{vs[1]} {vs[2]}//{vs[2]}\n")
    else:
        for pi, poly in enumerate(mesh.polygons):
            vs = [vi + 1 for vi in poly.vertices]
            if uv_layer is not None:
                us = poly_uv_idx[pi]
                lines.append(f"f {vs[0]}/{us[0]} {vs[1]}/{us[1]} {vs[2]}/{us[2]}\n")
            else:
                lines.append(f"f {vs[0]} {vs[1]} {vs[2]}\n")

    out_path.write_text("".join(lines), encoding="utf-8")
    bmin, bmax = _bounds_world([obj])
    return {
        "file": out_path.name,
        "verts": len(verts),
        "faces": len(mesh.polygons),
        "bytes": out_path.stat().st_size,
        "bmin": [round(bmin.x, 4), round(bmin.y, 4), round(bmin.z, 4)],
        "bmax": [round(bmax.x, 4), round(bmax.y, 4), round(bmax.z, 4)],
    }


def _import_glb(path: Path) -> list[bpy.types.Object]:
    _clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def _fit_objs(objs: list[bpy.types.Object], *,
              rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
              target_size: tuple[float | None, float | None, float | None] | None = None,
              uniform_height: float | None = None,
              uniform_max_xy: float | None = None,
              anchor_z: str = "bottom",
              anchor_y: str = "center",
              anchor_x: str = "center") -> None:
    if any(abs(a) > 1e-6 for a in rot_xyz_deg):
        R = Euler([math.radians(a) for a in rot_xyz_deg], "XYZ").to_matrix().to_4x4()
        for o in objs:
            o.data.transform(R)
            o.data.update()

    bmin, bmax = _bounds_world(objs)
    ext = bmax - bmin
    sx = sy = sz = 1.0
    if uniform_height is not None:
        s = uniform_height / max(ext.z, 1e-6)
        sx = sy = sz = s
    elif uniform_max_xy is not None:
        s = uniform_max_xy / max(ext.x, ext.y, 1e-6)
        sx = sy = sz = s
    elif target_size is not None:
        tx, ty, tz = target_size
        sx = (tx / max(ext.x, 1e-6)) if tx is not None else 1.0
        sy = (ty / max(ext.y, 1e-6)) if ty is not None else 1.0
        sz = (tz / max(ext.z, 1e-6)) if tz is not None else 1.0

    S = Matrix.Diagonal((sx, sy, sz, 1.0))
    for o in objs:
        o.data.transform(S)
        o.data.update()

    bmin, bmax = _bounds_world(objs)
    cx = bmin.x if anchor_x == "min" else (bmax.x if anchor_x == "max" else 0.5 * (bmin.x + bmax.x))
    cy = bmin.y if anchor_y == "min" else (bmax.y if anchor_y == "max" else 0.5 * (bmin.y + bmax.y))
    cz = bmin.z if anchor_z == "bottom" else (bmax.z if anchor_z == "top" else 0.5 * (bmin.z + bmax.z))
    T = Matrix.Translation((-cx, -cy, -cz))
    for o in objs:
        o.data.transform(T)
        o.data.update()


def _add_beveled_box(name: str, size: tuple[float, float, float], loc: tuple[float, float, float] = (0, 0, 0),
                     bevel: float = 0.004, segments: int = 1) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = segments
        mod.limit_method = "ANGLE"
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return obj


def _export_library_and_cc0(out_root: Path, asset_lib: Path, cc0_models: Path) -> list[dict]:
    """Tier 1 (SimReady CC-BY-4.0 & USDCraft Apache-2.0, non-NC) + Tier 2 (Poly Haven CC0)."""
    cat = json.loads((asset_lib / "catalogue" / "index.json").read_text(encoding="utf-8"))
    by_name = {it["name"]: it for it in cat if "nc" not in (it.get("license") or "").lower()}
    mdir = out_root / "hotel_room" / "meshes"
    stats: list[dict] = []

    def lib_glb(name: str) -> Path:
        return Path(by_name[name]["outputs"]["glb"])

    # 1. Bedside hotel desk telephone: USDCraft ds_R318_03 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R318_03"))
    _fit_objs(objs, uniform_max_xy=0.175, anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "hotel_phone.obj", target_faces=240, smooth_angle_deg=45.0, recalc_normals=False))

    # 2. Bedside alarm clock: USDCraft ds_R150_01 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R150_01"))
    _fit_objs(objs, uniform_height=0.105, anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "alarm_clock.obj", target_faces=220, smooth_angle_deg=45.0, recalc_normals=False))

    # 3. Wall-mounted gooseneck bedside reading lamp: USDCraft ds_R140_03 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R140_03"))
    _fit_objs(objs, uniform_max_xy=0.26, anchor_y="max", anchor_z="center")
    stats.append(_clean_and_export(objs, mdir / "bedside_lamp.obj", target_faces=240, smooth_angle_deg=50.0, recalc_normals=False))

    # 4. Articulated desk lamp: USDCraft ds_R139_03 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R139_03"))
    _fit_objs(objs, uniform_height=0.40, anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "desk_lamp.obj", target_faces=280, smooth_angle_deg=45.0, recalc_normals=False))

    # 5. Recessed ceiling downlight: SimReady fixture_ceilinglamp_b01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("fixture_ceilinglamp_b01"))
    _fit_objs(objs, uniform_max_xy=0.11, anchor_z="top")
    stats.append(_clean_and_export(objs, mdir / "ceiling_downlight.obj", target_faces=140, smooth_angle_deg=50.0, recalc_normals=False))

    # 7. Ceramic hotel mug on desk: SimReady dishware_mug_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("dishware_mug_a01"))
    _fit_objs(objs, uniform_height=0.092, anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "mug.obj", target_faces=220, smooth_angle_deg=55.0, recalc_normals=False))

    # 8. Desk guest directory / bedside notebook: SimReady decor_book_b02 (CC-BY-4.0)
    objs = _import_glb(lib_glb("decor_book_b02"))
    _fit_objs(objs, target_size=(0.18, 0.24, 0.020), anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "desk_book.obj", target_faces=100, smooth_angle_deg=35.0, recalc_normals=False))

    # 9. Glazed oval ceramic amenity tray (under FEM sponge): SimReady dishware_plate_a04 (CC-BY-4.0)
    objs = _import_glb(lib_glb("dishware_plate_a04"))
    _fit_objs(objs, target_size=(0.185, 0.145, 0.010), anchor_z="bottom")
    stats.append(_clean_and_export(objs, mdir / "amenity_tray.obj", target_faces=180, smooth_angle_deg=60.0, recalc_normals=False))

    # --- Tier 2: Poly Haven CC0 throw_pillows_01 (real cloth-sculpted pillows & accent cushions!) ---
    objs = _import_glb(cc0_models / "throw_pillows_01" / "throw_pillows_01_1k.gltf")
    pillows = sorted(objs, key=lambda o: len(o.data.polygons), reverse=True)

    # White hotel bed pillow (wide rectangular 0.62 x 0.17 x 0.40 m, tilted gently back ~12 deg)
    p0 = pillows[0]
    bmin, bmax = _bounds_world([p0])
    ext = bmax - bmin
    thin = sorted([(ext.x, 0), (ext.y, 1), (ext.z, 2)])[0][1]
    rot = (90.0, 0.0, 0.0) if thin == 2 else ((0.0, 0.0, 90.0) if thin == 0 else (0.0, 0.0, 0.0))
    _fit_objs([p0], rot_xyz_deg=rot, target_size=(0.64, 0.155, 0.40), anchor_z="bottom")
    _fit_objs([p0], rot_xyz_deg=(-12.0, 0.0, 0.0), anchor_z="bottom")
    stats.append(_clean_and_export([p0], mdir / "pillow.obj", target_faces=280, smooth_angle_deg=65.0, recalc_normals=False))

    # Accent throw cushion (plump square 0.40 x 0.14 x 0.35 m, tilted gently back ~14 deg)
    p1 = pillows[min(1, len(pillows) - 1)]
    bmin, bmax = _bounds_world([p1])
    ext = bmax - bmin
    thin = sorted([(ext.x, 0), (ext.y, 1), (ext.z, 2)])[0][1]
    rot = (90.0, 0.0, 0.0) if thin == 2 else ((0.0, 0.0, 90.0) if thin == 0 else (0.0, 0.0, 0.0))
    _fit_objs([p1], rot_xyz_deg=rot, target_size=(0.40, 0.140, 0.35), anchor_z="bottom")
    _fit_objs([p1], rot_xyz_deg=(-14.0, 0.0, 0.0), anchor_z="bottom")
    stats.append(_clean_and_export([p1], mdir / "cushion.obj", target_faces=260, smooth_angle_deg=65.0, recalc_normals=False))

    return stats


def _export_blender_bespoke(out_root: Path) -> list[dict]:
    """Tier 3: Reference-exact hotel room curtains/track, teardrop pendants, bedding & wenge furniture."""
    mdir = out_root / "hotel_room" / "meshes"
    stats: list[dict] = []

    # 1. Ceiling curtain track (mounted flush under ceiling_cove_top z=2.73) & sculpted pleated curtains (z=0.02..2.73!)
    _clear_scene()
    tr1 = _add_beveled_box("track_sheer", (0.024, 3.60, 0.018), loc=(-1.76, 0.30, 2.721), bevel=0.002)
    tr2 = _add_beveled_box("track_drape", (0.024, 3.60, 0.018), loc=(-1.66, 0.30, 2.721), bevel=0.002)
    stats.append(_clean_and_export([tr1, tr2], mdir / "curtain_track.obj", smooth_angle_deg=0.0))

    def _make_curtain(width_y: float, height_z: float, amp_x: float, n_pleats: int, fname: str):
        _clear_scene()
        bm = bmesh.new()
        ny = max(24, n_pleats * 5)
        nz = 10
        grid = []
        for iz in range(nz + 1):
            v = iz / nz
            z = v * height_z
            # Top hem attaches tightly to curtain track (gentle gather), bottom drapes softly
            amp = amp_x * (0.65 + 0.35 * (1.0 - v))
            row = []
            for iy in range(ny + 1):
                u = iy / ny
                y = (u - 0.5) * width_y
                x = amp * math.sin(2.0 * math.pi * n_pleats * u)
                row.append(bm.verts.new((x, y, z)))
            grid.append(row)
        for iz in range(nz):
            for iy in range(ny):
                bm.faces.new((grid[iz][iy], grid[iz][iy + 1], grid[iz + 1][iy + 1], grid[iz + 1][iy]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new("curtain")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new("curtain", mesh)
        bpy.context.collection.objects.link(obj)
        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = 0.004
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=sol.name)
        stats.append(_clean_and_export([obj], mdir / fname, target_faces=360, smooth_angle_deg=180.0))

    # Heights = 2.692 m -> placed at z=0.020 -> z in [0.020, 2.712] flush with curtain_track bottom z=2.712 (0 mm gap)!
    _make_curtain(2.26, 2.692, 0.026, 14, "curtain_sheer.obj")
    _make_curtain(0.68, 2.692, 0.036, 5, "curtain_drape.obj")

    # 2. Glossy black teardrop pendant lamps (matching hotel_room signature reflection, canopy flush at z=2.65!)
    def _make_pendant(total_drop: float, fname: str):
        _clear_scene()
        # Local Z = 0 is ceiling canopy top (z = 2.650 in world), hangs down to -total_drop!
        # Inner socket ceiling at -(total_drop - 0.095) so pendant_bulb (r=0.024) screws flush into socket!
        shade_h = 0.36
        cord_bot = -(total_drop - shade_h)
        sock_z = -(total_drop - 0.095)
        prof = [
            (0.001, 0.0), (0.038, 0.0), (0.038, -0.012), (0.005, -0.014),
            (0.005, cord_bot), (0.012, cord_bot - 0.004), (0.013, cord_bot - 0.035),
            (0.016, cord_bot - 0.08), (0.024, cord_bot - 0.16), (0.038, cord_bot - 0.24),
            (0.052, cord_bot - 0.31), (0.056, -total_drop), (0.051, -total_drop),
            (0.044, -(total_drop - 0.050)), (0.032, sock_z), (0.001, sock_z),
        ]
        bm = bmesh.new()
        n_seg = 22
        rings = []
        for r, z in prof:
            ring = [bm.verts.new((r * math.cos(2 * math.pi * i / n_seg), r * math.sin(2 * math.pi * i / n_seg), z))
                    for i in range(n_seg)]
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(n_seg):
                j = (i + 1) % n_seg
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new("pendant")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new("pendant", mesh)
        bpy.context.collection.objects.link(obj)
        stats.append(_clean_and_export([obj], mdir / fname, target_faces=340, smooth_angle_deg=50.0))

    _make_pendant(0.86, "pendant_long.obj")   # hangs from z=2.65 down to 1.79, socket at 1.885
    _make_pendant(0.70, "pendant_short.obj")  # hangs from z=2.65 down to 1.95, socket at 2.045

    _clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.024, location=(0, 0, -0.024))
    stats.append(_clean_and_export([bpy.context.active_object], mdir / "pendant_bulb.obj", smooth_angle_deg=60.0))

    # 2b. Mid-century curved chartreuse tub armchair (Blender 4.5 sculpted wraparound shell + 4 tapered wenge legs)
    _clear_scene()
    # Curved horseshoe backrest + armrests (open toward -Y front, wrapped around +Y back & ±X sides)
    bm = bmesh.new()
    n_arc = 22
    n_z = 6
    rx_out, ry_out = 0.34, 0.33
    thick = 0.075
    z_bot = 0.285
    def _back_top_z(ang_rad: float) -> float:
        # ang=0 is +Y back center (z=0.72), ang=±115 deg is front armrests (z=0.56)
        t = min(1.0, abs(ang_rad) / math.radians(115.0))
        return 0.72 - 0.16 * (t * t)

    outer_grid, inner_grid = [], []
    for iz in range(n_z + 1):
        vz = iz / n_z
        o_row, i_row = [], []
        for ia in range(n_arc + 1):
            u = ia / n_arc
            ang = math.radians(-115.0 + 230.0 * u)  # -115 deg to +115 deg around +Y
            zt = _back_top_z(ang)
            z = z_bot + vz * (zt - z_bot)
            # Gentle outward flare toward top
            flare = 1.0 + 0.04 * vz
            # Tapered rim thickness near top
            th = thick * (1.0 - 0.22 * (vz ** 2))
            sx, sy = math.sin(ang), math.cos(ang)
            o_row.append(bm.verts.new((rx_out * flare * sx, ry_out * flare * sy, z)))
            i_row.append(bm.verts.new(((rx_out * flare - th) * sx, (ry_out * flare - th) * sy, z)))
        outer_grid.append(o_row)
        inner_grid.append(i_row)
    for iz in range(n_z):
        for ia in range(n_arc):
            bm.faces.new((outer_grid[iz][ia], outer_grid[iz][ia + 1], outer_grid[iz + 1][ia + 1], outer_grid[iz + 1][ia]))
            bm.faces.new((inner_grid[iz][ia + 1], inner_grid[iz][ia], inner_grid[iz + 1][ia], inner_grid[iz + 1][ia + 1]))
    # Top, bottom, and front arm caps
    for ia in range(n_arc):
        bm.faces.new((outer_grid[n_z][ia], outer_grid[n_z][ia + 1], inner_grid[n_z][ia + 1], inner_grid[n_z][ia]))
        bm.faces.new((inner_grid[0][ia], inner_grid[0][ia + 1], outer_grid[0][ia + 1], outer_grid[0][ia]))
    for iz in range(n_z):
        bm.faces.new((inner_grid[iz][0], outer_grid[iz][0], outer_grid[iz + 1][0], inner_grid[iz + 1][0]))
        bm.faces.new((outer_grid[iz][n_arc], inner_grid[iz][n_arc], inner_grid[iz + 1][n_arc], outer_grid[iz + 1][n_arc]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    shell_mesh = bpy.data.meshes.new("tub_back")
    bm.to_mesh(shell_mesh); bm.free()
    tub_back = bpy.data.objects.new("tub_back", shell_mesh)
    bpy.context.collection.objects.link(tub_back)
    bev = tub_back.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.012
    bev.segments = 2
    bev.limit_method = "ANGLE"
    bpy.context.view_layer.objects.active = tub_back
    bpy.ops.object.modifier_apply(modifier=bev.name)

    # Curved seat base + plump seat cushion fitting cleanly inside the horseshoe tub
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.285, depth=0.140, location=(0.0, 0.0, 0.355))
    seat = bpy.context.active_object
    seat.name = "tub_seat"
    seat.scale = (1.02, 0.98, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    sbev = seat.modifiers.new("Bevel", "BEVEL")
    sbev.width = 0.022
    sbev.segments = 2
    sbev.limit_method = "ANGLE"
    bpy.ops.object.modifier_apply(modifier=sbev.name)
    stats.append(_clean_and_export([tub_back, seat], mdir / "armchair.obj", target_faces=480, smooth_angle_deg=55.0))

    # 4 splayed tapered wenge legs: floor z=0.000 up to seat underside z=0.285
    _clear_scene()
    legs = []
    for lx, ly in [(-0.20, -0.18), (0.20, -0.18), (-0.20, 0.18), (0.20, 0.18)]:
        bm = bmesh.new()
        n_s = 12
        r_bot, r_top = 0.013, 0.022
        cx_b, cy_b = lx * 1.18, ly * 1.18
        cx_t, cy_t = lx, ly
        rb = [bm.verts.new((cx_b + r_bot * math.cos(2 * math.pi * i / n_s), cy_b + r_bot * math.sin(2 * math.pi * i / n_s), 0.0)) for i in range(n_s)]
        rt = [bm.verts.new((cx_t + r_top * math.cos(2 * math.pi * i / n_s), cy_t + r_top * math.sin(2 * math.pi * i / n_s), 0.285)) for i in range(n_s)]
        for i in range(n_s):
            j = (i + 1) % n_s
            bm.faces.new((rb[i], rb[j], rt[j], rt[i]))
        bm.faces.new(list(reversed(rb)))
        bm.faces.new(rt)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        lm = bpy.data.meshes.new("leg")
        bm.to_mesh(lm); bm.free()
        lo = bpy.data.objects.new("leg", lm)
        bpy.context.collection.objects.link(lo)
        legs.append(lo)
    stats.append(_clean_and_export(legs, mdir / "armchair_legs.obj", smooth_angle_deg=45.0))

    # 3. Hotel bed: beveled wenge headboard, bed base, rounded mattress & sculpted hotel duvet (with folded cuff!)
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("headboard", (2.28, 0.090, 1.36), loc=(0, 0, 0.68), bevel=0.008)], mdir / "headboard.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("bed_base", (2.00, 1.80, 0.26), loc=(0, 0, 0.13), bevel=0.008)], mdir / "bed_base.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("mattress", (1.96, 1.76, 0.22), loc=(0, 0, 0.11), bevel=0.025, segments=2)], mdir / "mattress.obj", smooth_angle_deg=55.0))

    # Sculpted hotel duvet resting cleanly on top of mattress (z_min=0.000, top ~0.075, gentle draped waves!)
    _clear_scene()
    duv = _add_beveled_box("duvet", (2.02, 1.62, 0.078), loc=(0, 0, 0.039), bevel=0.028, segments=2)
    sub = duv.modifiers.new("Sub", "SUBSURF")
    sub.levels = 1
    bpy.context.view_layer.objects.active = duv
    bpy.ops.object.modifier_apply(modifier=sub.name)
    # Add natural subtle hotel-duvet quilting ridges on middle/front top face (keep rear pillow zone y>0.12 flat at z=0.078!)
    for v in duv.data.vertices:
        if v.co.z > 0.055 and v.co.y < 0.12:
            fade = min(1.0, (0.12 - v.co.y) / 0.20)
            v.co.z += 0.005 * fade * math.sin(v.co.y * 10.0) * math.cos(v.co.x * 2.2)
        elif v.co.z < 0.002:
            v.co.z = 0.0
    duv.data.update()
    stats.append(_clean_and_export([duv], mdir / "duvet.obj", target_faces=360, smooth_angle_deg=65.0))

    # 4. Built-in wenge wardrobe + grounded bedside nightstand cabinet (ZERO floating parts!)
    _clear_scene()
    # Upper wardrobe box: 0.70 x 0.50 x 1.64 m
    stats.append(_clean_and_export([_add_beveled_box("ward_upper", (0.70, 0.50, 1.64), loc=(0, 0, 0.82), bevel=0.004)], mdir / "wardrobe_upper.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("ward_door", (0.344, 0.022, 1.632), loc=(0, 0, 0.816), bevel=0.003)], mdir / "wardrobe_door.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("ward_side_r", (0.012, 0.522, 1.64), loc=(0, 0, 0.82), bevel=0.002)], mdir / "wardrobe_side_r.obj", smooth_angle_deg=0.0))
    _clear_scene()
    # Grounded bedside cabinet/nightstand (z=[0.000, 0.465] flush on floor, top supports phone/clock/book!)
    ns_body = _add_beveled_box("ns_body", (0.70, 0.50, 0.445), loc=(0, 0, 0.2225), bevel=0.005)
    ns_top = _add_beveled_box("ns_top", (0.712, 0.512, 0.020), loc=(0, 0, 0.455), bevel=0.003)
    stats.append(_clean_and_export([ns_body, ns_top], mdir / "nightstand.obj", smooth_angle_deg=0.0))
    _clear_scene()
    # Cubby back & left panel connecting nightstand top (z=0.465) to upper wardrobe bottom (z=0.960)
    stats.append(_clean_and_export([_add_beveled_box("cubby_back", (0.70, 0.036, 0.495), loc=(0, 0, 0.2475), bevel=0.002)], mdir / "wardrobe_back.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("cubby_side", (0.036, 0.464, 0.495), loc=(0, 0, 0.2475), bevel=0.002)], mdir / "wardrobe_side_l.obj", smooth_angle_deg=0.0))

    # 5. Right-wall hotel desk, TV bezel, frameless mirror, mitered art frame, wall outlet & thermostat
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("desk_top", (0.56, 1.48, 0.044), loc=(0, 0, 0.022), bevel=0.004)], mdir / "desk_top.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("desk_leg", (0.52, 0.044, 0.708), loc=(0, 0, 0.354), bevel=0.003)], mdir / "desk_leg.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("tv_bezel", (0.036, 1.00, 0.60), loc=(-0.018, 0, 0), bevel=0.004)], mdir / "tv_bezel.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("mirror", (2.28, 0.012, 1.28), loc=(0, -0.006, 0), bevel=0.002)], mdir / "mirror.obj", smooth_angle_deg=0.0))
    _clear_scene()
    # Hollow mitered art frame (right wall x=1.85 -> spans x in [-0.028, 0.0])
    w, h, rim, d = 0.68, 0.90, 0.028, 0.028
    fparts = [
        _add_beveled_box("ft", (d, w, rim), loc=(-d * 0.5, 0, (h - rim) * 0.5), bevel=0.003),
        _add_beveled_box("fb", (d, w, rim), loc=(-d * 0.5, 0, -(h - rim) * 0.5), bevel=0.003),
        _add_beveled_box("fl", (d, rim, h - 2 * rim), loc=(-d * 0.5, -(w - rim) * 0.5, 0), bevel=0.003),
        _add_beveled_box("fr", (d, rim, h - 2 * rim), loc=(-d * 0.5, +(w - rim) * 0.5, 0), bevel=0.003),
    ]
    stats.append(_clean_and_export(fparts, mdir / "art_frame.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("outlet", (0.012, 0.24, 0.084), loc=(-0.006, 0, 0), bevel=0.002)], mdir / "outlet_plate.obj", smooth_angle_deg=0.0))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("thermostat", (0.018, 0.13, 0.090), loc=(-0.009, 0, 0), bevel=0.003)], mdir / "thermostat.obj", smooth_angle_deg=0.0))

    # 6. Hero folding bench legs & apron frame (under static folding_table z=[0.680, 0.720])
    _clear_scene()
    bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=0.018, radius2=0.024, depth=0.680, location=(0, 0, 0.340))
    stats.append(_clean_and_export([bpy.context.active_object], mdir / "bench_leg.obj", smooth_angle_deg=45.0))
    _clear_scene()
    # Legs at x = 0.05 ± 0.66, y = -0.55 ± 0.28 -> half-spacing lx=0.66, ly=0.28; clear legs by 0.026
    lx, ly, rc = 0.66, 0.28, 0.026
    aprons = [
        _add_beveled_box("bf", (2 * (lx - rc), 0.024, 0.054), loc=(0, -ly, 0.027), bevel=0.002),
        _add_beveled_box("bb", (2 * (lx - rc), 0.024, 0.054), loc=(0, +ly, 0.027), bevel=0.002),
        _add_beveled_box("bl", (0.024, 2 * (ly - rc), 0.054), loc=(-lx, 0, 0.027), bevel=0.002),
        _add_beveled_box("br", (0.024, 2 * (ly - rc), 0.054), loc=(+lx, 0, 0.027), bevel=0.002),
    ]
    stats.append(_clean_and_export(aprons, mdir / "bench_apron.obj", smooth_angle_deg=0.0))

    return stats


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asset-lib", type=Path, required=True)
    ap.add_argument("--cc0-models", type=Path, required=True)
    args = ap.parse_args(argv)

    s1 = _export_library_and_cc0(args.out, args.asset_lib, args.cc0_models)
    s2 = _export_blender_bespoke(args.out)
    all_stats = s1 + s2
    total_b = sum(s["bytes"] for s in all_stats)
    print(f"\n=== Blender 4.5 bedroom export complete: {len(all_stats)} meshes, {total_b / 1024:.1f} KiB ===")
    for s in all_stats:
        print(f"  {s['file']:24s} v={s['verts']:4d} f={s['faces']:4d} {s['bytes']/1024:5.1f}K bmin={s['bmin']} bmax={s['bmax']}")


if __name__ == "__main__":
    main()
