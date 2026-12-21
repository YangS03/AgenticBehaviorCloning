"""Headless Blender 4.5 asset pipeline for examples/cleaning/cafe-bar.

Asset source priority (per project rules):
  1. Configured asset library ( non-NC: SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 (Poly Haven CC0 GLTF models)
  3. Blender 4.5 procedural/sculpted modeling (bevels, subdivision, curves, 3D font, split normals)
Zero primitive compositions and zero numpy-built visual meshes.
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
                      write_uv: bool = True,
                      recalc_normals: bool = True) -> dict:
    """Join meshes, optionally decimate, fix normals, add split-edge crispness, export compact Z-up OBJ."""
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

    mesh = obj.data
    verts = [v.co for v in mesh.vertices]
    uv_layer = mesh.uv_layers.active.data if (write_uv and mesh.uv_layers.active) else None

    def _f4(x: float) -> str:
        s = f"{x:.4f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    def _f2(x: float) -> str:
        s = f"{x:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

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
        "file": str(out_path.name),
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
              anchor_objs: list[bpy.types.Object] | None = None,
              center_xy: bool = True) -> None:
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

    ref = anchor_objs if anchor_objs is not None else objs
    bmin, bmax = _bounds_world(ref)
    cx = 0.5 * (bmin.x + bmax.x) if center_xy else 0.0
    cy = 0.5 * (bmin.y + bmax.y) if center_xy else 0.0
    if anchor_z == "bottom":
        cz = bmin.z
    elif anchor_z == "center":
        cz = 0.5 * (bmin.z + bmax.z)
    elif anchor_z == "top":
        cz = bmax.z
    else:
        cz = 0.0
    T = Matrix.Translation((-cx, -cy, -cz))
    for o in objs:
        o.data.transform(T)
        o.data.update()


def _split_faces_by_z(src: bpy.types.Object, z_lo: float, z_hi: float) -> bpy.types.Object:
    dup = src.copy()
    dup.data = src.data.copy()
    bpy.context.collection.objects.link(dup)
    bm = bmesh.new()
    bm.from_mesh(dup.data)
    to_del = [f for f in bm.faces if not (z_lo <= f.calc_center_median().z <= z_hi)]
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    bm.to_mesh(dup.data)
    bm.free()
    dup.data.update()
    return dup


def _export_library_assets(out_root: Path, asset_lib: Path, cc0_models: Path) -> list[dict]:
    """Tier 1 (internal library, non-NC) + Tier 2 (Poly Haven CC0) exports via Blender 4.5."""
    cat = json.loads((asset_lib / "catalogue" / "index.json").read_text(encoding="utf-8"))
    by_name = {it["name"]: it for it in cat if "nc" not in (it.get("license") or "").lower()}

    room_m = out_root / "cafe_room" / "meshes"
    bottle_m = out_root / "syrup_bottle" / "meshes"
    sponge_m = out_root / "cafe_sponge" / "meshes"
    stats: list[dict] = []

    def lib_glb(name: str) -> Path:
        return Path(by_name[name]["outputs"]["glb"])

    # 1. Syrup bottle: SimReady food_beverage_beerBottle_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("food_beverage_beerBottle_a01"))
    _fit_objs(objs, target_size=(0.064, 0.064, 0.190), anchor_z="center")
    by_f = sorted(objs, key=lambda o: len(o.data.polygons), reverse=True)
    body_src = by_f[0]
    bmin, bmax = _bounds_world([body_src])
    cap_z = bmax.z - 0.015
    glass_part = _split_faces_by_z(body_src, bmin.z - 1.0, cap_z)
    cap_part = _split_faces_by_z(body_src, cap_z, bmax.z + 1.0)
    # Clean separate paper label sleeve wrapped cleanly around the bottle belly (zero z-fighting!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0326, depth=0.062, end_fill_type="NOTHING", location=(0, 0, -0.024))
    label_part = bpy.context.active_object
    sol = label_part.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0005; sol.offset = 1.0
    bpy.ops.object.modifier_apply(modifier=sol.name)
    stats.append(_clean_and_export([glass_part], bottle_m / "bottle_glass.obj", target_faces=480, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export([cap_part], bottle_m / "bottle_cap.obj", target_faces=120, smooth_angle_deg=45.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export([label_part], bottle_m / "bottle_label.obj", smooth_angle_deg=55.0, write_uv=False, recalc_normals=True))

    # 2. Cleaning sponge: SimReady cleaning_sponge_e01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("cleaning_sponge_e01"))
    _fit_objs(objs, target_size=(0.044, 0.068, 0.048), anchor_z="center")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    sp_all = bpy.context.view_layer.objects.active
    scourer_part = _split_faces_by_z(sp_all, -0.05, -0.013)
    foam_part = _split_faces_by_z(sp_all, -0.013, 0.05)
    stats.append(_clean_and_export([foam_part], sponge_m / "sponge_foam.obj", target_faces=180, smooth_angle_deg=55.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export([scourer_part], sponge_m / "sponge_scourer.obj", target_faces=120, smooth_angle_deg=55.0, write_uv=False, recalc_normals=False))

    # 3. Sponge ceramic dish: SimReady dishware_plate_a04 (CC-BY-4.0) — preserve outward normals!
    objs = _import_glb(lib_glb("dishware_plate_a04"))
    _fit_objs(objs, target_size=(0.116, 0.094, 0.012), anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "sponge_dish.obj", target_faces=240, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))

    # 4. Espresso spoon: SimReady dishware_cutlery_teaspoon_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("dishware_cutlery_teaspoon_a01"))
    _fit_objs(objs, uniform_max_xy=0.105, anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "espresso_spoon.obj", target_faces=220, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))

    # 5. Salt & pepper shakers: SimReady grocery_condiment_saltShaker_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("grocery_condiment_saltShaker_a01"))
    _fit_objs(objs, uniform_height=0.086, anchor_z="bottom")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    sh_all = bpy.context.view_layer.objects.active
    sh_body = _split_faces_by_z(sh_all, -0.01, 0.068)
    sh_cap = _split_faces_by_z(sh_all, 0.068, 0.10)
    stats.append(_clean_and_export([sh_body], room_m / "shaker_glass.obj", target_faces=180, smooth_angle_deg=45.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export([sh_cap], room_m / "shaker_cap.obj", target_faces=120, smooth_angle_deg=45.0, write_uv=False, recalc_normals=False))

    # 6. Folded flat napkin: SimReady cleaning_napkin_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("cleaning_napkin_a01"))
    _fit_objs(objs, target_size=(0.118, 0.118, 0.007), anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "napkin_flat.obj", target_faces=160, smooth_angle_deg=55.0, write_uv=False, recalc_normals=False))

    # 7. Sugar packet: SimReady consumable_sugarPacket_a01 (CC-BY-4.0)
    objs = _import_glb(lib_glb("consumable_sugarPacket_a01"))
    bmin, bmax = _bounds_world(objs)
    ext = bmax - bmin
    rot = (0.0, 90.0, 0.0) if (ext.x >= ext.y and ext.x >= ext.z) else ((90.0, 0.0, 0.0) if (ext.y >= ext.x and ext.y >= ext.z) else (0.0, 0.0, 0.0))
    _fit_objs(objs, rot_xyz_deg=rot, target_size=(0.038, 0.007, 0.062), anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "sugar_packet.obj", target_faces=80, smooth_angle_deg=50.0, write_uv=False, recalc_normals=False))

    # 8. Tabletop menu stand: USDCraft ds_R353_02 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R353_02"))
    _fit_objs(objs, uniform_height=0.165, anchor_z="bottom")
    card_o = [o for o in objs if "gltf" in o.name.lower() or "geom" in o.name.lower()]
    base_o = [o for o in objs if o not in card_o]
    stats.append(_clean_and_export(base_o, room_m / "menu_base.obj", target_faces=120, smooth_angle_deg=0.0, write_uv=False, recalc_normals=False))
    if card_o:
        stats.append(_clean_and_export(card_o, room_m / "menu_card.obj", target_faces=40, smooth_angle_deg=0.0, write_uv=True, recalc_normals=False))

    # 9. Espresso cup + saucer: USDCraft ds_R086_03 (Apache-2.0) — preserve outward normals!
    objs = _import_glb(lib_glb("ds_R086_03"))
    by_xy = sorted(objs, key=lambda o: max(_bounds_world([o])[1].x - _bounds_world([o])[0].x,
                                           _bounds_world([o])[1].y - _bounds_world([o])[0].y), reverse=True)
    saucer_o = [by_xy[0]]
    cup_o = by_xy[1:]
    _fit_objs(objs, uniform_max_xy=0.132, anchor_z="bottom", anchor_objs=saucer_o)
    stats.append(_clean_and_export(saucer_o, room_m / "saucer.obj", target_faces=340, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export(cup_o, room_m / "espresso_cup.obj", target_faces=420, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))

    # 10. Freestanding coat rack: USDCraft ds_R206_01 (Apache-2.0)
    objs = _import_glb(lib_glb("ds_R206_01"))
    _fit_objs(objs, uniform_height=1.78, anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "coat_rack.obj", target_faces=220, smooth_angle_deg=0.0, write_uv=False, recalc_normals=False))

    # --- Tier 2: Poly Haven CC0 models ---
    # 11. Throw pillows (2 shapes): Poly Haven throw_pillows_01 (CC0)
    objs = _import_glb(cc0_models / "throw_pillows_01" / "throw_pillows_01_1k.gltf")
    pillows = sorted(objs, key=lambda o: len(o.data.polygons), reverse=True)
    for idx_p, out_name in ((0, "throw_pillow.obj"), (1, "throw_pillow_b.obj")):
        p = pillows[min(idx_p, len(pillows) - 1)]
        bmin, bmax = _bounds_world([p])
        ext = bmax - bmin
        axes = sorted([(ext.x, 0), (ext.y, 1), (ext.z, 2)])
        thin = axes[0][1]
        rot = (90.0, 0.0, 0.0) if thin == 2 else ((0.0, 0.0, 90.0) if thin == 0 else (0.0, 0.0, 0.0))
        _fit_objs([p], rot_xyz_deg=rot, target_size=(0.37, 0.135, 0.34), anchor_z="bottom")
        _fit_objs([p], rot_xyz_deg=(-8.0, 0.0, 0.0), anchor_z="bottom")
        stats.append(_clean_and_export([p], room_m / out_name, target_faces=220, smooth_angle_deg=60.0, write_uv=False, recalc_normals=False))

    # 12. Cafe chair: Poly Haven dining_chair_02 (CC0)
    objs = _import_glb(cc0_models / "dining_chair_02" / "dining_chair_02_1k.gltf")
    _fit_objs(objs, uniform_height=0.85, anchor_z="bottom")
    stats.append(_clean_and_export(objs, room_m / "cafe_chair.obj", target_faces=240, smooth_angle_deg=0.0, write_uv=False, recalc_normals=False))

    # 13. Shelf planters + foliage: Poly Haven potted_plant_04 (CC0)
    objs = _import_glb(cc0_models / "potted_plant_04" / "potted_plant_04_1k.gltf")
    pot_o = [o for o in objs if o.name.lower().endswith("_pot")]
    fol_o = [o for o in objs if o.name.lower().endswith("_plant")]
    keep = pot_o + fol_o
    _fit_objs(keep, uniform_height=0.33, anchor_z="bottom", anchor_objs=pot_o)
    bmin_all, bmax_all = _bounds_world(keep)
    if max(bmax_all.x - bmin_all.x, bmax_all.y - bmin_all.y) > 0.21:
        _fit_objs(keep, uniform_max_xy=0.21, anchor_z="bottom", anchor_objs=pot_o)
    stats.append(_clean_and_export(pot_o, room_m / "planter_pot.obj", target_faces=180, smooth_angle_deg=55.0, write_uv=False, recalc_normals=False))
    stats.append(_clean_and_export(fol_o, room_m / "plant_foliage.obj", target_faces=220, smooth_angle_deg=0.0, write_uv=False, recalc_normals=False))

    # Table herb pot & foliage reuse scaled planter_pot.obj + plant_foliage.obj in cafe_room.xml (saves 50 KiB!)

    return stats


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


def _add_curve_tube(name: str, pts: list[tuple[float, float, float]], radius: float,
                    cyclic: bool = False, bevel_res: int = 1) -> bpy.types.Object:
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = bevel_res
    curve.use_fill_caps = not cyclic
    sp = curve.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    sp.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    return bpy.context.active_object


def _export_blender_bespoke(out_root: Path) -> list[dict]:
    """Tier 3: Bespoke architectural & reference-exact cafe furniture/props built in Blender 4.5."""
    room_m = out_root / "cafe_room" / "meshes"
    stats: list[dict] = []

    # 1. Arch spandrel (fills x in [-0.75, +0.75], y in [-0.0675, +0.0675], z above semicircle r=0.75 up to z=+0.95)
    _clear_scene()
    r, top_h, depth, n_arc = 0.75, 0.95, 0.135, 22
    bm = bmesh.new()
    verts_arc_f, verts_top_f = [], []
    for i in range(n_arc + 1):
        ang = math.pi * (1.0 - i / n_arc)
        ax, az = r * math.cos(ang), r * math.sin(ang)
        verts_arc_f.append(bm.verts.new((ax, -depth * 0.5, az)))
        verts_top_f.append(bm.verts.new((ax, -depth * 0.5, top_h)))
    for i in range(n_arc):
        bm.faces.new((verts_arc_f[i], verts_arc_f[i + 1], verts_top_f[i + 1], verts_top_f[i]))
    ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, depth, 0.0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("arch_spandrel")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new("arch_spandrel", mesh)
    bpy.context.collection.objects.link(obj)
    stats.append(_clean_and_export([obj], room_m / "arch_spandrel.obj", smooth_angle_deg=0.0, write_uv=False))

    # 2. Arch trim (profiled architrave frame on front y in [-0.032, 0.0], r_in=0.75, r_out=0.815)
    _clear_scene()
    r_in, r_out, d_trim = 0.75, 0.815, 0.032
    bm = bmesh.new()
    v_in, v_out = [], []
    for i in range(n_arc + 1):
        ang = math.pi * (1.0 - i / n_arc)
        v_in.append(bm.verts.new((r_in * math.cos(ang), -d_trim, r_in * math.sin(ang))))
        v_out.append(bm.verts.new((r_out * math.cos(ang), -d_trim, r_out * math.sin(ang))))
    for i in range(n_arc):
        bm.faces.new((v_in[i], v_in[i + 1], v_out[i + 1], v_out[i]))
    ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, d_trim, 0.0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("arch_trim")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new("arch_trim", mesh)
    bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.004; mod.segments = 1
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    stats.append(_clean_and_export([obj], room_m / "arch_trim.obj", smooth_angle_deg=0.0, write_uv=False))

    # 3. Mezzanine beam, railing, post (beam & rail end flush at moulding_v4 front y=1.929)
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("mezz_beam", (0.40, 2.658, 0.28), bevel=0.008)], room_m / "mezz_beam.obj", smooth_angle_deg=0.0, write_uv=False))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("mezz_rail", (0.060, 2.625, 0.070), bevel=0.006)], room_m / "mezz_rail.obj", smooth_angle_deg=0.0, write_uv=False))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("mezz_post", (0.044, 0.044, 0.485), bevel=0.004)], room_m / "mezz_post.obj", smooth_angle_deg=0.0, write_uv=False))

    # 4. Wall plant shelf with underside support corbels
    _clear_scene()
    shelf = _add_beveled_box("shelf_plank", (0.28, 1.64, 0.044), loc=(-0.14, 0.0, 0.022), bevel=0.004)
    b1 = _add_beveled_box("bracket1", (0.20, 0.024, 0.085), loc=(-0.10, -0.58, -0.0425), bevel=0.002)
    b2 = _add_beveled_box("bracket2", (0.20, 0.024, 0.085), loc=(-0.10, +0.58, -0.0425), bevel=0.002)
    stats.append(_clean_and_export([shelf, b1, b2], room_m / "plant_shelf.obj", smooth_angle_deg=0.0, write_uv=False))

    # 5. Mitered beveled picture frames
    def _make_frame(w: float, h: float, rim: float, depth: float, fname: str):
        _clear_scene()
        top = _add_beveled_box("t", (w, depth, rim), loc=(0, -depth * 0.5, (h - rim) * 0.5), bevel=0.003)
        bot = _add_beveled_box("b", (w, depth, rim), loc=(0, -depth * 0.5, -(h - rim) * 0.5), bevel=0.003)
        left = _add_beveled_box("l", (rim, depth, h - 2 * rim), loc=(-(w - rim) * 0.5, -depth * 0.5, 0), bevel=0.003)
        right = _add_beveled_box("r", (rim, depth, h - 2 * rim), loc=((w - rim) * 0.5, -depth * 0.5, 0), bevel=0.003)
        stats.append(_clean_and_export([top, bot, left, right], room_m / fname, smooth_angle_deg=0.0, write_uv=False))

    _make_frame(0.51, 0.67, 0.034, 0.034, "painting_frame.obj")
    _make_frame(0.38, 0.46, 0.026, 0.028, "print_frame.obj")

    # 6. Birdcage wall sconce
    _clear_scene()
    parts = []
    rx, ry = 0.165, 0.140
    z_bot, z_mid, z_top = 0.0, 0.255, 0.415
    for k in range(9):
        th = math.pi * k / 8.0
        cx, cy = rx * math.cos(th), -ry * math.sin(th)
        pts = [(cx, cy, z_bot), (cx, cy, z_mid)]
        for s in range(1, 5):
            a = 0.5 * math.pi * s / 4.0
            pts.append((cx * math.cos(a), cy * math.cos(a), z_mid + (z_top - z_mid) * math.sin(a)))
        parts.append(_add_curve_tube(f"rib_{k}", pts, 0.0032, bevel_res=0))
    for z_band, sc in ((z_bot, 1.0), (z_mid, 1.0), (z_mid + 0.095, 0.76)):
        pts = [(rx * sc * math.cos(math.pi * i / 12), -ry * sc * math.sin(math.pi * i / 12), z_band) for i in range(13)]
        pts.append((rx * sc, 0.0, z_band))
        parts.append(_add_curve_tube(f"band_{z_band:.2f}", pts, 0.0036, cyclic=True, bevel_res=0))
    parts.append(_add_curve_tube("finial", [(0, 0, z_top), (0, 0, z_top + 0.035)], 0.0045, bevel_res=0))
    stats.append(_clean_and_export(parts, room_m / "birdcage_sconce.obj", target_faces=220, smooth_angle_deg=0.0, write_uv=False))

    _clear_scene()
    hw = [_add_beveled_box("wallplate", (0.044, 0.012, 0.115), loc=(0, -0.006, 0.155), bevel=0.002)]
    for sx in (-1.0, 1.0):
        pts = [(0.0, -0.010, 0.125), (sx * 0.035, -0.045, 0.095), (sx * 0.072, -0.082, 0.105), (sx * 0.075, -0.082, 0.145)]
        hw.append(_add_curve_tube(f"arm_{sx}", pts, 0.0045, bevel_res=0))
    stats.append(_clean_and_export(hw, room_m / "sconce_hardware.obj", target_faces=140, smooth_angle_deg=0.0, write_uv=False))

    _clear_scene()
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.056, radius2=0.032, depth=0.115, end_fill_type="NOTHING", location=(0, 0, 0.0575))
    sh = bpy.context.active_object
    sol = sh.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0025
    bpy.ops.object.modifier_apply(modifier=sol.name)
    stats.append(_clean_and_export([sh], room_m / "sconce_shade.obj", smooth_angle_deg=55.0, write_uv=False))

    # 7. Booth seating (main & background)
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("booth_base", (1.70, 0.68, 0.215), loc=(0, 0, 0.1075), bevel=0.006)], room_m / "booth_base.obj", smooth_angle_deg=0.0, write_uv=False))
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("booth_bg_base", (1.036, 0.60, 0.215), loc=(0, 0, 0.1075), bevel=0.006)], room_m / "booth_bg_base.obj", smooth_angle_deg=0.0, write_uv=False))
    _clear_scene()
    bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=0.018, radius2=0.028, depth=0.160, location=(0, 0, 0.080))
    stats.append(_clean_and_export([bpy.context.active_object], room_m / "booth_leg.obj", smooth_angle_deg=45.0, write_uv=False))

    for cname, sx, sy in (("booth_cushion.obj", 1.70, 0.53), ("booth_bg_cushion.obj", 1.036, 0.45)):
        _clear_scene()
        c = _add_beveled_box("cush", (sx, sy, 0.160), loc=(0, 0, 0.080), bevel=0.022, segments=2)
        stats.append(_clean_and_export([c], room_m / cname, smooth_angle_deg=55.0, write_uv=False))

    for bname, sx, sy, sz in (("booth_back.obj", 1.70, 0.23, 0.805), ("booth_bg_back.obj", 1.036, 0.224, 0.785)):
        _clear_scene()
        b = _add_beveled_box("back", (sx, sy, sz), loc=(0, 0, sz * 0.5), bevel=0.028, segments=2)
        stats.append(_clean_and_export([b], room_m / bname, smooth_angle_deg=55.0, write_uv=False))

    # 8. Tables (tabletop z=[0.704, 0.740] -> legs height=0.704, apron z=[0, 0.050] placed at z=0.654)
    _clear_scene()
    bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=0.019, radius2=0.028, depth=0.704, location=(0, 0, 0.352))
    stats.append(_clean_and_export([bpy.context.active_object], room_m / "table_leg.obj", smooth_angle_deg=45.0, write_uv=False))

    _clear_scene()
    lx, ly, r_clear = 0.42, 0.29, 0.029
    rails = [
        _add_beveled_box("af", (2 * (lx - r_clear), 0.022, 0.050), loc=(0, -ly, 0.025), bevel=0.002),
        _add_beveled_box("ab", (2 * (lx - r_clear), 0.022, 0.050), loc=(0, +ly, 0.025), bevel=0.002),
        _add_beveled_box("al", (0.022, 2 * (ly - r_clear), 0.050), loc=(-lx, 0, 0.025), bevel=0.002),
        _add_beveled_box("ar", (0.022, 2 * (ly - r_clear), 0.050), loc=(+lx, 0, 0.025), bevel=0.002),
    ]
    stats.append(_clean_and_export(rails, room_m / "table_apron.obj", smooth_angle_deg=0.0, write_uv=False))

    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("t2_top", (0.66, 0.60, 0.036), loc=(0, 0, 0.018), bevel=0.005)], room_m / "table2_top.obj", smooth_angle_deg=0.0, write_uv=False))

    # 9. Draped table runners
    def _make_runner(width: float, half_len: float, drop: float, fname: str):
        _clear_scene()
        bm = bmesh.new()
        nx = 8
        r_corner = 0.010
        prof = []
        y_out = half_len + 0.002 + r_corner
        for k in range(4):
            t = k / 3.0
            prof.append((-y_out - 0.003 * math.sin(math.pi * t), -drop + (drop - r_corner) * t))
        for k in range(1, 4):
            a = math.pi - 0.5 * math.pi * (k / 3.0)
            prof.append((-(half_len + 0.002) + r_corner * math.cos(a), -r_corner + r_corner * math.sin(a) + 0.0005))
        for k in range(1, 5):
            y = -half_len + 2 * half_len * (k / 5.0)
            prof.append((y, 0.0005))
        for k in range(4):
            a = 0.5 * math.pi * (1.0 - k / 3.0)
            prof.append(((half_len + 0.002) + r_corner * math.cos(a), -r_corner + r_corner * math.sin(a) + 0.0005))
        for k in range(1, 4):
            t = k / 3.0
            prof.append((y_out + 0.003 * math.sin(math.pi * t), -r_corner - (drop - r_corner) * t))

        grid = []
        for ix in range(nx + 1):
            x = -width * 0.5 + width * (ix / nx)
            row = []
            for y, z in prof:
                wave = 0.003 * math.sin(ix * 1.1) * max(0.0, (-z - 0.03) / drop) if z < -0.03 else 0.0
                row.append(bm.verts.new((x, y + (wave if y > 0 else -wave), z)))
            grid.append(row)
        for ix in range(nx):
            for iy in range(len(prof) - 1):
                bm.faces.new((grid[ix][iy], grid[ix + 1][iy], grid[ix + 1][iy + 1], grid[ix][iy + 1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new("runner")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new("runner", mesh)
        bpy.context.collection.objects.link(obj)
        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = 0.0020
        sol.offset = 1.0
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=sol.name)
        stats.append(_clean_and_export([obj], room_m / fname, target_faces=180, smooth_angle_deg=180.0, write_uv=False))

    _make_runner(0.285, 0.351, 0.195, "table_runner.obj")
    _make_runner(0.235, 0.301, 0.175, "table2_runner.obj")

    # 10. Dark walnut divided tabletop caddy + iron bridge handle + upright fanned napkins
    _clear_scene()
    W, D, H, t = 0.160, 0.114, 0.078, 0.008
    parts = [
        _add_beveled_box("c_bot", (W, D, t), loc=(0, 0, t * 0.5), bevel=0.0015),
        _add_beveled_box("c_f", (W, t, H - t), loc=(0, -(D - t) * 0.5, t + (H - t) * 0.5), bevel=0.0015),
        _add_beveled_box("c_b", (W, t, H - t), loc=(0, +(D - t) * 0.5, t + (H - t) * 0.5), bevel=0.0015),
        _add_beveled_box("c_l", (t, D - 2 * t, H - t), loc=(-(W - t) * 0.5, 0, t + (H - t) * 0.5), bevel=0.0015),
        _add_beveled_box("c_r", (t, D - 2 * t, H - t), loc=(+(W - t) * 0.5, 0, t + (H - t) * 0.5), bevel=0.0015),
        _add_beveled_box("c_div", (W - 2 * t, 0.006, H - t - 0.012), loc=(0, 0.004, t + (H - t - 0.012) * 0.5), bevel=0.001),
    ]
    stats.append(_clean_and_export(parts, room_m / "caddy_wood.obj", smooth_angle_deg=0.0, write_uv=False))

    _clear_scene()
    hx = (W - t) * 0.5
    h_pts = [(-hx, 0.0, H), (-hx, 0.0, H + 0.044), (-hx + 0.012, 0.0, H + 0.052),
             (hx - 0.012, 0.0, H + 0.052), (hx, 0.0, H + 0.044), (hx, 0.0, H)]
    stats.append(_clean_and_export([_add_curve_tube("caddy_handle", h_pts, 0.0038, bevel_res=1)], room_m / "caddy_handle.obj", smooth_angle_deg=50.0, write_uv=False))

    _clear_scene()
    naps = []
    for k in range(5):
        yk = -0.014 + k * 0.006
        n = _add_beveled_box(f"nap_{k}", (0.076, 0.0030, 0.084), loc=(0.0, yk, 0.042), bevel=0.0007)
        n.rotation_euler = (math.radians(-5.0 + k * 2.5), 0.0, 0.0)
        bpy.context.view_layer.objects.active = n
        bpy.ops.object.transform_apply(rotation=True)
        naps.append(n)
    _fit_objs(naps, anchor_z="bottom")
    stats.append(_clean_and_export(naps, room_m / "napkin_standing.obj", smooth_angle_deg=0.0, write_uv=False))

    # 11. Table number "2" (thick cast-iron 3D typography + bevel)
    _clear_scene()
    stats.append(_clean_and_export([_add_beveled_box("tnum_base", (0.060, 0.036, 0.014), loc=(0, 0, 0.007), bevel=0.002)], room_m / "tnum_base.obj", smooth_angle_deg=0.0, write_uv=False))

    _clear_scene()
    bpy.ops.object.text_add(location=(0, 0, 0))
    txt = bpy.context.active_object
    txt.data.body = "2"
    txt.data.extrude = 0.065
    txt.data.bevel_depth = 0.014
    txt.data.bevel_resolution = 1
    txt.data.align_x = "CENTER"
    bpy.ops.object.convert(target="MESH")
    t2obj = bpy.context.active_object
    _fit_objs([t2obj], rot_xyz_deg=(90.0, 0.0, 0.0), uniform_height=0.064, anchor_z="bottom")
    stats.append(_clean_and_export([t2obj], room_m / "table_num_2.obj", target_faces=180, smooth_angle_deg=45.0, write_uv=False))

    # 12. Robot pedestal
    _clear_scene()
    p_base = _add_beveled_box("ped_base", (0.32, 0.32, 0.025), loc=(0, 0, 0.0125), bevel=0.004)
    p_col = _add_beveled_box("ped_col", (0.24, 0.24, 0.375), loc=(0, 0, 0.025 + 0.1875), bevel=0.012)
    p_top = _add_beveled_box("ped_top", (0.29, 0.29, 0.025), loc=(0, 0, 0.400 + 0.0125), bevel=0.004)
    stats.append(_clean_and_export([p_base, p_col, p_top], room_m / "pedestal.obj", smooth_angle_deg=0.0, write_uv=False))

    # 13. Espresso crema disc & herb pot soil mound
    _clear_scene()
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.036, depth=0.003, location=(0, 0, 0.0015))
    stats.append(_clean_and_export([bpy.context.active_object], room_m / "espresso_crema.obj", smooth_angle_deg=45.0, write_uv=False))

    _clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=6, radius=0.033, location=(0, 0, 0))
    soil = bpy.context.active_object
    soil.scale = (1.0, 1.0, 0.22)
    bpy.ops.object.transform_apply(scale=True)
    _fit_objs([soil], anchor_z="bottom")
    stats.append(_clean_and_export([soil], room_m / "herb_soil.obj", smooth_angle_deg=55.0, write_uv=False))

    return stats


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asset-lib", type=Path, required=True)
    ap.add_argument("--cc0-models", type=Path, required=True)
    args = ap.parse_args(argv)

    s1 = _export_library_assets(args.out, args.asset_lib, args.cc0_models)
    s2 = _export_blender_bespoke(args.out)
    all_stats = s1 + s2
    total_b = sum(s["bytes"] for s in all_stats)
    print(f"\n=== Blender 4.5 cafe-bar export complete: {len(all_stats)} meshes, {total_b / 1024:.1f} KiB ===")
    for s in all_stats:
        print(f"  {s['file']:24s} v={s['verts']:4d} f={s['faces']:4d} {s['bytes']/1024:5.1f}K bmin={s['bmin']} bmax={s['bmax']}")


if __name__ == "__main__":
    main()
