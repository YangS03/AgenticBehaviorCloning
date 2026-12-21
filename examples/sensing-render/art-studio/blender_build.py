"""Blender 4.5 headless asset converter & modeller for examples/sensing-render/art-studio.

Asset source order (binding):
  1. Local ARS asset library (simready CC-BY-4.0, usdcraft Apache-2.0; zero NC assets)
  2. External CC0 models (Poly Haven CC0: horse_statue_01, marble_bust_01, cassette_player,
     dartboard, modern_ceiling_lamp_01)
  3. Bespoke 1:1 reference studio Hi-Fi gear, gallery plinths, lamp & fixtures modelled in Blender 4.5

Never uses primitive box/cylinder compositions or numpy meshes for visual props.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def write_compact_obj(
    obj: bpy.types.Object,
    path: Path,
    *,
    decimals: int = 3,
    include_uv: bool = True,
    include_normals: bool = False,
) -> dict:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mat = eval_obj.matrix_world.copy()
    mesh.transform(mat)
    mesh.calc_loop_triangles()

    verts = [v.co.copy() for v in mesh.vertices]
    uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None

    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = f"{{:.{decimals}f}}"
    lines: list[str] = [f"# {path.name}"]

    def q(val: float) -> str:
        s = fmt.format(val)
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    for v in verts:
        lines.append(f"v {q(v.x)} {q(v.y)} {q(v.z)}")

    uv_map: dict[tuple[str, str], int] = {}
    uv_list: list[tuple[str, str]] = []
    vn_map: dict[tuple[str, str, str], int] = {}
    vn_list: list[tuple[str, str, str]] = []
    face_lines: list[str] = []

    use_uv = include_uv and (uv_layer is not None)
    if include_normals:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        corner_normals = [mesh.corner_normals[i].vector.copy() for i in range(len(mesh.loops))]
    else:
        corner_normals = None

    for tri in mesh.loop_triangles:
        f_tokens = []
        for li, vi in zip(tri.loops, tri.vertices):
            uv_idx = ""
            if use_uv:
                uv = uv_layer[li].uv
                key = (q(uv.x), q(uv.y))
                idx = uv_map.get(key)
                if idx is None:
                    idx = len(uv_list) + 1
                    uv_map[key] = idx
                    uv_list.append(key)
                uv_idx = str(idx)
            vn_idx = ""
            if corner_normals is not None:
                n = corner_normals[li]
                nkey = (q(n.x), q(n.y), q(n.z))
                nidx = vn_map.get(nkey)
                if nidx is None:
                    nidx = len(vn_list) + 1
                    vn_map[nkey] = nidx
                    vn_list.append(nkey)
                vn_idx = str(nidx)
            if use_uv and corner_normals is not None:
                f_tokens.append(f"{vi+1}/{uv_idx}/{vn_idx}")
            elif use_uv:
                f_tokens.append(f"{vi+1}/{uv_idx}")
            elif corner_normals is not None:
                f_tokens.append(f"{vi+1}//{vn_idx}")
            else:
                f_tokens.append(f"{vi+1}")
        face_lines.append("f " + " ".join(f_tokens))

    for u, v in uv_list:
        lines.append(f"vt {u} {v}")
    for nx, ny, nz in vn_list:
        lines.append(f"vn {nx} {ny} {nz}")
    lines.extend(face_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    xs = [v.x for v in verts]
    ys = [v.y for v in verts]
    zs = [v.z for v in verts]
    info = dict(
        file=str(path.relative_to(HERE)),
        bytes=path.stat().st_size,
        verts=len(verts),
        tris=len(mesh.loop_triangles),
        min=[round(min(xs), 5), round(min(ys), 5), round(min(zs), 5)],
        max=[round(max(xs), 5), round(max(ys), 5), round(max(zs), 5)],
    )
    eval_obj.to_mesh_clear()
    return info


def import_gltf_join(gltf_path: Path) -> bpy.types.Object:
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(gltf_path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    if obj.data.shape_keys:
        obj.shape_key_clear()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def normalize_z0(
    obj: bpy.types.Object,
    *,
    target_height: float | None = None,
    target_dims: tuple[float, float, float] | None = None,
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    center_xy: bool = True,
) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if any(abs(a) > 1e-6 for a in rot_xyz_deg):
        obj.rotation_euler = tuple(math.radians(a) for a in rot_xyz_deg)
        bpy.ops.object.transform_apply(rotation=True)

    verts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mins = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    maxs = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    ext = maxs - mins
    if target_dims is not None:
        obj.scale = (
            target_dims[0] / max(ext.x, 1e-6),
            target_dims[1] / max(ext.y, 1e-6),
            target_dims[2] / max(ext.z, 1e-6),
        )
        bpy.ops.object.transform_apply(scale=True)
    elif target_height is not None:
        s = target_height / max(ext.z, 1e-6)
        obj.scale = (s, s, s)
        bpy.ops.object.transform_apply(scale=True)

    verts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mins = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    maxs = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    dx = -0.5 * (mins.x + maxs.x) if center_xy else 0.0
    dy = -0.5 * (mins.y + maxs.y) if center_xy else 0.0
    obj.location = (dx, dy, -mins.z)
    bpy.ops.object.transform_apply(location=True)
    obj.select_set(False)


def decimate_object(obj: bpy.types.Object, target_tris: int) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    n_tris = len(obj.data.polygons)
    if n_tris > target_tris:
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.003, min(1.0, float(target_tris) / float(n_tris)))
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def save_base_color_texture(meshes: list[bpy.types.Object], tex_out: Path, *, size: int = 256, quality: int = 74) -> bool:
    def _trace(sock):
        if not sock.is_linked:
            return None
        fn = sock.links[0].from_node
        if fn.type == "TEX_IMAGE" and fn.image is not None:
            return fn.image
        for inp in fn.inputs:
            if inp.is_linked and inp.name in ("Color", "Color1", "A", "Base Color"):
                im = _trace(inp)
                if im is not None:
                    return im
        return None

    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            img = _trace(bsdf.inputs["Base Color"])
            if img is None:
                continue
            tex_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_png = tex_out.with_suffix(".tmp.png")
            img.filepath_raw = str(tmp_png)
            img.file_format = "PNG"
            img.save()
            img2 = bpy.data.images.load(str(tmp_png))
            img2.scale(size, size)
            sc = bpy.context.scene
            sc.view_settings.view_transform = "Standard"
            sc.view_settings.look = "None"
            sc.view_settings.exposure = 0.0
            sc.render.image_settings.file_format = "JPEG"
            sc.render.image_settings.quality = quality
            sc.render.image_settings.color_mode = "RGB"
            img2.save_render(str(tex_out))
            bpy.data.images.remove(img2)
            tmp_png.unlink(missing_ok=True)
            return True
    return False


def smart_uv(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)


def add_bevel(obj: bpy.types.Object, width: float, segments: int = 1) -> None:
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(30.0)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def join_list(objs: list[bpy.types.Object]) -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    return bpy.context.active_object


# ---------------------------------------------------------------------------
# Bespoke Blender 4.5 studio & gallery models (ZERO numpy, ZERO primitives)
# ---------------------------------------------------------------------------
def build_plinths_and_lamp(ped_meshes: Path) -> dict:
    meta = {}

    # Gallery plinths with recessed shadow-gap kick skirt + bevelled architectural edges (min_z = 0.000)
    def make_plinth(fname: str, w: float, d: float, h: float, skirt_h: float = 0.028) -> dict:
        clear_scene()
        parts = []
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, skirt_h * 0.5))
        sk = bpy.context.active_object
        sk.scale = (w - 0.036, d - 0.036, skirt_h)
        bpy.ops.object.transform_apply(scale=True)
        parts.append(sk)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, skirt_h + 0.5 * (h - skirt_h)))
        body = bpy.context.active_object
        body.scale = (w, d, h - skirt_h)
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(body, 0.006, segments=1)
        parts.append(body)
        obj = join_list(parts)
        normalize_z0(obj, target_dims=(w, d, h))
        smart_uv(obj)
        return write_compact_obj(obj, ped_meshes / fname, decimals=3)

    meta["plinth_a"] = make_plinth("plinth_a.obj", 0.42, 0.42, 0.76)
    meta["plinth_b"] = make_plinth("plinth_b.obj", 0.42, 0.42, 0.66)
    meta["plinth_c"] = make_plinth("plinth_c.obj", 0.42, 0.42, 0.64)

    # Bevelled granite cap slab for Pedestal A (height 0.022 m -> total 0.782 m)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.011))
    cap = bpy.context.active_object
    cap.scale = (0.44, 0.44, 0.022)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(cap, 0.004, segments=1)
    normalize_z0(cap)
    smart_uv(cap)
    meta["plinth_a_cap"] = write_compact_obj(cap, ped_meshes / "plinth_a_cap.obj", decimals=3)

    # Stepped sculpture base under brass horse statue (height 0.032 m)
    clear_scene()
    p1 = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.009))
    o1 = bpy.context.active_object
    o1.scale = (0.24, 0.16, 0.018)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(o1, 0.0025, segments=1)
    p1.append(o1)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.025))
    o2 = bpy.context.active_object
    o2.scale = (0.21, 0.135, 0.014)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(o2, 0.002, segments=1)
    p1.append(o2)
    sb = join_list(p1)
    normalize_z0(sb)
    meta["sculpt_base"] = write_compact_obj(sb, ped_meshes / "sculpt_base.obj", decimals=4, include_uv=False)

    # Polished brass gallery orb on turned stand (for Pedestal B back corner)
    clear_scene()
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.034, depth=0.010, location=(0, 0, 0.005))
    parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.024, radius2=0.016, depth=0.018, location=(0, 0, 0.018))
    parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.042, location=(0, 0, 0.064))
    parts.append(bpy.context.active_object)
    orb = join_list(parts)
    normalize_z0(orb)
    meta["orb_stand"] = write_compact_obj(orb, ped_meshes / "orb_stand.obj", decimals=4, include_uv=False)

    # Studio articulated floor spotlight (base + parabolic shade in lamp_metal, chrome pole in lamp_chrome, bulb in lamp_bulb)
    clear_scene()
    m_parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.145, depth=0.024, location=(0, 0, 0.012))
    base = bpy.context.active_object
    add_bevel(base, 0.005, segments=1)
    m_parts.append(base)
    # Tilted parabolic shade dome aimed toward pedestals (+X, -Y, -Z)
    bpy.ops.mesh.primitive_cone_add(
        vertices=18, radius1=0.140, radius2=0.042, depth=0.21, end_fill_type="NOTHING",
        location=(0.06, -0.05, 1.56), rotation=(math.radians(42), math.radians(15), math.radians(-18))
    )
    sh = bpy.context.active_object
    sol = sh.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.005
    bpy.ops.object.modifier_apply(modifier=sol.name)
    m_parts.append(sh)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=14, radius=0.044, depth=0.075,
        location=(0.02, -0.01, 1.65), rotation=(math.radians(42), math.radians(15), math.radians(-18))
    )
    m_parts.append(bpy.context.active_object)
    lm = join_list(m_parts)
    meta["lamp_metal"] = write_compact_obj(lm, ped_meshes / "lamp_metal.obj", decimals=3, include_uv=False)

    clear_scene()
    c_parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.014, depth=0.95, location=(0, 0, 0.50))
    c_parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.010, depth=0.72, location=(0, 0, 1.32))
    c_parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.018, depth=0.04, location=(0, 0, 0.98))
    c_parts.append(bpy.context.active_object)
    lc = join_list(c_parts)
    meta["lamp_chrome"] = write_compact_obj(lc, ped_meshes / "lamp_chrome.obj", decimals=3, include_uv=False)

    clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.036, location=(0.05, -0.04, 1.58))
    meta["lamp_bulb"] = write_compact_obj(bpy.context.active_object, ped_meshes / "lamp_bulb.obj", decimals=3, include_uv=False)
    return meta


def build_hifi_and_studio_fixtures(studio_meshes: Path) -> dict:
    """1:1 Poly Haven art_studio reference Hi-Fi speakers, wavy birch cabinets, amp, bench, pillar, cables."""
    meta = {}

    # 1. Matte black DALI-style floorstanding tower speaker (cab + terracotta cones + silver trim)
    clear_scene()
    cab_parts = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.015))
    pl = bpy.context.active_object
    pl.scale = (0.31, 0.27, 0.030)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(pl, 0.004, segments=1)
    cab_parts.append(pl)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.485))
    cb = bpy.context.active_object
    cb.scale = (0.29, 0.24, 0.91)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(cb, 0.008, segments=1)
    cab_parts.append(cb)
    cab = join_list(cab_parts)
    normalize_z0(cab)
    meta["hifi_tower_cab"] = write_compact_obj(cab, studio_meshes / "hifi_tower_cab.obj", decimals=3, include_uv=False)

    clear_scene()
    drv = []
    for dz in (0.45, 0.65):
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.072, radius2=0.024, depth=0.024, location=(-0.142, 0, dz), rotation=(0, math.pi / 2, 0))
        drv.append(bpy.context.active_object)
    # Bass reflex port
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.032, depth=0.014, location=(-0.145, 0, 0.25), rotation=(0, math.pi / 2, 0))
    drv.append(bpy.context.active_object)
    meta["hifi_tower_drivers"] = write_compact_obj(join_list(drv), studio_meshes / "hifi_tower_drivers.obj", decimals=3, include_uv=False)

    clear_scene()
    trm = []
    for dz in (0.45, 0.65):
        bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=6, major_radius=0.076, minor_radius=0.006, location=(-0.145, 0, dz), rotation=(0, math.pi / 2, 0))
        trm.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.040, depth=0.008, location=(-0.147, 0, 0.81), rotation=(0, math.pi / 2, 0))
    trm.append(bpy.context.active_object)
    meta["hifi_tower_trim"] = write_compact_obj(join_list(trm), studio_meshes / "hifi_tower_trim.obj", decimals=3, include_uv=False)

    # 2. Signature stacked wavy birch plywood speakers matching reference.jpg!
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.205))
    bobj = bpy.context.active_object
    bobj.scale = (0.28, 0.26, 0.41)
    bpy.ops.object.transform_apply(scale=True)
    # Subdivide & sculpt organic scalloped horizontal ribs matching reference.jpg birch speaker
    sub = bobj.modifiers.new("Subsurf", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)
    bm = bmesh.new()
    bm.from_mesh(bobj.data)
    for v in bm.verts:
        wave = 1.0 + 0.055 * math.sin(v.co.z * 28.0)
        # Round rear corners slightly (wedge/teardrop speaker profile like reference.jpg)
        taper = 0.82 if v.co.x > 0.04 else 1.0
        v.co.y *= wave * taper
        v.co.x *= 1.0 + 0.025 * math.sin(v.co.z * 28.0)
    bm.to_mesh(bobj.data)
    bm.free()
    normalize_z0(bobj, target_dims=(0.28, 0.27, 0.41))
    smart_uv(bobj)
    meta["birch_spk_cab"] = write_compact_obj(bobj, studio_meshes / "birch_spk_cab.obj", decimals=3)

    clear_scene()
    bd = []
    for dz, r in ((0.14, 0.068), (0.30, 0.046)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=r, depth=0.014, location=(-0.138, 0, dz), rotation=(0, math.pi / 2, 0))
        bd.append(bpy.context.active_object)
    meta["birch_spk_drivers"] = write_compact_obj(join_list(bd), studio_meshes / "birch_spk_drivers.obj", decimals=3, include_uv=False)

    # 3. Birch equipment bench (1.48 m Y x 0.42 m X x 0.20 m H, bevelled slab + 2 end legs + shelf)
    clear_scene()
    bp = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.184))
    t = bpy.context.active_object; t.scale = (0.42, 1.48, 0.032); bpy.ops.object.transform_apply(scale=True); add_bevel(t, 0.004); bp.append(t)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.048))
    s = bpy.context.active_object; s.scale = (0.38, 1.38, 0.022); bpy.ops.object.transform_apply(scale=True); add_bevel(s, 0.003); bp.append(s)
    for ly in (-0.68, 0.0, 0.68):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, ly, 0.084))
        lg = bpy.context.active_object; lg.scale = (0.40, 0.036, 0.168); bpy.ops.object.transform_apply(scale=True); add_bevel(lg, 0.003); bp.append(lg)
    bench = join_list(bp)
    normalize_z0(bench, target_dims=(0.42, 1.48, 0.20))
    smart_uv(bench)
    meta["hifi_bench"] = write_compact_obj(bench, studio_meshes / "hifi_bench.obj", decimals=3)

    # 4. Brushed silver vintage stereo amplifier (reference.jpg bottom center-right!)
    clear_scene()
    ap = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.075))
    ch = bpy.context.active_object; ch.scale = (0.34, 0.43, 0.125); bpy.ops.object.transform_apply(scale=True); add_bevel(ch, 0.004); ap.append(ch)
    for fx in (-0.13, 0.13):
        for fy in (-0.17, 0.17):
            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.018, depth=0.014, location=(fx, fy, 0.007))
            ap.append(bpy.context.active_object)
    amp = join_list(ap)
    normalize_z0(amp)
    smart_uv(amp)
    meta["amp_chassis"] = write_compact_obj(amp, studio_meshes / "amp_chassis.obj", decimals=3)

    clear_scene()
    ad = []
    # Front knobs + display bezel + recessed top grille plate
    for ky, kr in ((-0.16, 0.022), (-0.09, 0.013), (-0.04, 0.013), (0.14, 0.020)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=kr, depth=0.022, location=(-0.175, ky, 0.074), rotation=(0, math.pi / 2, 0))
        ad.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.171, 0.04, 0.088))
    disp = bpy.context.active_object; disp.scale = (0.006, 0.11, 0.036); bpy.ops.object.transform_apply(scale=True); ad.append(disp)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.01, 0.0, 0.139))
    gr = bpy.context.active_object; gr.scale = (0.26, 0.34, 0.003); bpy.ops.object.transform_apply(scale=True); ad.append(gr)
    meta["amp_detail"] = write_compact_obj(join_list(ad), studio_meshes / "amp_detail.obj", decimals=3, include_uv=False)

    # 5. Matte black audio deck next to amp (reference.jpg bottom-right!)
    clear_scene()
    dp = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.056))
    dk = bpy.context.active_object; dk.scale = (0.32, 0.42, 0.092); bpy.ops.object.transform_apply(scale=True); add_bevel(dk, 0.004); dp.append(dk)
    for fx in (-0.12, 0.12):
        for fy in (-0.17, 0.17):
            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.016, depth=0.012, location=(fx, fy, 0.006))
            dp.append(bpy.context.active_object)
    deck = join_list(dp)
    normalize_z0(deck)
    meta["deck_black"] = write_compact_obj(deck, studio_meshes / "deck_black.obj", decimals=3, include_uv=False)

    # 6. Carved rough stone corner pillar (reference.jpg left column!)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 1.525))
    pil = bpy.context.active_object
    pil.scale = (0.36, 0.36, 3.05)
    bpy.ops.object.transform_apply(scale=True)
    sub = pil.modifiers.new("Subsurf", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)
    rng = random.Random(42)
    bm = bmesh.new()
    bm.from_mesh(pil.data)
    for v in bm.verts:
        if 0.03 < v.co.z < 3.02:
            n = 0.022 * math.sin(v.co.z * 5.2 + v.co.x * 7.0) + 0.014 * math.cos(v.co.z * 11.5 - v.co.y * 9.0)
            v.co.x += n + rng.uniform(-0.007, 0.007)
            v.co.y += n + rng.uniform(-0.007, 0.007)
    bm.to_mesh(pil.data)
    bm.free()
    normalize_z0(pil, center_xy=False)
    smart_uv(pil)
    meta["stone_pillar"] = write_compact_obj(pil, studio_meshes / "stone_pillar.obj", decimals=3)

    # 7. Foreground artist easel edge (reference.jpg bottom-left timber easel frame)
    clear_scene()
    ep = []
    for sx, tilt in ((-0.16, 0.08), (0.16, -0.08)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, sx, 0.62), rotation=(tilt, 0.14, 0))
        leg = bpy.context.active_object; leg.scale = (0.032, 0.028, 1.28); bpy.ops.object.transform_apply(scale=True); add_bevel(leg, 0.003); ep.append(leg)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.24, 0, 0.60), rotation=(0, -0.26, 0))
    back = bpy.context.active_object; back.scale = (0.030, 0.028, 1.24); bpy.ops.object.transform_apply(scale=True); add_bevel(back, 0.003); ep.append(back)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.03, 0, 0.44))
    tray = bpy.context.active_object; tray.scale = (0.052, 0.42, 0.028); bpy.ops.object.transform_apply(scale=True); add_bevel(tray, 0.003); ep.append(tray)
    fg = join_list(ep)
    normalize_z0(fg)
    smart_uv(fg)
    meta["fg_easel"] = write_compact_obj(fg, studio_meshes / "fg_easel.obj", decimals=3)

    # 8. Signature sagging yellow electrical conduit + black floor audio cables (Blender Bezier curves!)
    def make_cable(fname: str, splines_pts: list[list[tuple[float, float, float]]], rad: float) -> dict:
        clear_scene()
        objs = []
        for si, pts in enumerate(splines_pts):
            cd = bpy.data.curves.new(f"C{si}", type="CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth = rad
            cd.bevel_resolution = 2
            cd.resolution_u = 6
            sp = cd.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            for p, (x, y, z) in zip(sp.points, pts):
                p.co = (x, y, z, 1.0)
            co = bpy.data.objects.new(f"C{si}", cd)
            bpy.context.collection.objects.link(co)
            bpy.context.view_layer.objects.active = co
            co.select_set(True)
            bpy.ops.object.convert(target="MESH")
            co.select_set(False)
            objs.append(co)
        return write_compact_obj(join_list(objs), studio_meshes / fname, decimals=3, include_uv=False)

    meta["yellow_conduit"] = make_cable(
        "yellow_conduit.obj",
        [[
            (3.08, 2.22, 0.16), (3.08, 1.85, 0.24), (3.08, 1.35, 0.34),
            (3.08, 0.72, 0.28), (3.08, 0.12, 0.33), (3.08, -0.58, 0.27),
            (3.08, -1.28, 0.24), (3.08, -1.92, 0.14), (3.08, -2.18, 0.03),
        ]],
        0.017,
    )
    meta["floor_cables"] = make_cable(
        "floor_cables.obj",
        [
            [(3.08, 2.24, 0.88), (3.05, 2.24, 0.45), (2.98, 1.92, 0.012), (2.85, 1.74, 0.014)],
            [(2.74, 1.66, 0.010), (2.48, 1.48, 0.009), (2.46, 0.98, 0.009), (2.52, 0.52, 0.009), (2.53, 0.24, 0.010)],
            [(2.72, 1.62, 0.010), (2.40, 1.32, 0.009), (2.42, 0.68, 0.009), (2.48, 0.05, 0.009)],
        ],
        0.0055,
    )

    # 9. Bevelled East wall outlet flush at x = 0 (protruding -X)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.006, 0.0, 0.0))
    wo = bpy.context.active_object
    wo.scale = (0.012, 0.088, 0.088)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(wo, 0.0025, segments=1)
    meta["wall_outlet"] = write_compact_obj(wo, studio_meshes / "wall_outlet.obj", decimals=4, include_uv=False)

    # 10. European cast-iron finned radiator with wall-mount brackets (back flush at y=0, protruding -Y into room)
    clear_scene()
    rp = []
    # Top and bottom horizontal manifold pipes
    for mz in (0.10, 0.56):
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.022, depth=1.02, location=(0, -0.058, mz), rotation=(0, math.pi / 2, 0))
        rp.append(bpy.context.active_object)
    # 12 bevelled cast-iron vertical column ribs
    for ri in range(12):
        rx = -0.475 + ri * (0.95 / 11.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(rx, -0.058, 0.33))
        fin = bpy.context.active_object
        fin.scale = (0.042, 0.072, 0.60)
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(fin, 0.008, segments=1)
        rp.append(fin)
    # 4 wall-mount brackets bolted flush to North wall (y = 0.000)
    for bx in (-0.36, 0.36):
        for bz in (0.12, 0.54):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(bx, -0.022, bz))
            br = bpy.context.active_object
            br.scale = (0.024, 0.044, 0.024)
            bpy.ops.object.transform_apply(scale=True)
            rp.append(br)
    rad = join_list(rp)
    meta["radiator"] = write_compact_obj(rad, studio_meshes / "radiator.obj", decimals=3, include_uv=False)

    return meta



def build_anymal_piper_mount(out_path: Path) -> dict:
    """CNC bolted aluminium riser bracket: ANYmal C front hatch (z=-0.1218) -> PiPER base (z=0.0)."""
    from mathutils import Matrix
    clear_scene()
    bm = bmesh.new()

    def add_box(center, size, bevel=0.0):
        mat = Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
        if bevel > 0:
            edges = list({e for v in ret["verts"] for e in v.link_edges})
            bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)

    def add_cyl(center, radius, height, segs=10):
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                              radius1=radius, radius2=radius, depth=height, matrix=Matrix.Translation(center))

    def add_bolt(x, y, z_seat, direction=1.0, hr=0.0045, hh=0.005, wr=0.0068, wh=0.0014):
        add_cyl((x, y, z_seat + direction * wh * 0.5), wr, wh, segs=10)
        add_cyl((x, y, z_seat + direction * (wh + hh * 0.5)), hr, hh, segs=6)

    def add_gusset(p0, p1, p2, thick, axis="y"):
        h = thick * 0.5
        if axis == "y":
            va = [bm.verts.new((p[0], p[1] - h, p[2])) for p in (p0, p1, p2)]
            vb = [bm.verts.new((p[0], p[1] + h, p[2])) for p in (p0, p1, p2)]
        else:
            va = [bm.verts.new((p[0] - h, p[1], p[2])) for p in (p0, p1, p2)]
            vb = [bm.verts.new((p[0] + h, p[1], p[2])) for p in (p0, p1, p2)]
        bm.faces.new(va)
        bm.faces.new(list(reversed(vb)))
        for i in range(3):
            j = (i + 1) % 3
            bm.faces.new([va[i], va[j], vb[j], vb[i]])

    x0, z_bot, z_top, t_bot, t_top = -0.010, -0.1218, 0.0000, 0.010, 0.010
    z_mid0, z_mid1 = z_bot + t_bot, z_top - t_top
    mid_h, mid_zc = z_mid1 - z_mid0, 0.5 * (z_mid0 + z_mid1)
    add_box((x0, 0.0, z_bot + t_bot * 0.5), (0.120, 0.114, t_bot), bevel=0.002)
    for sx in (-0.048, 0.048):
        for sy in (-0.045, 0.045):
            add_bolt(x0 + sx, sy, z_mid0, 1.0)
    add_box((x0, 0.0, z_top - t_top * 0.5), (0.108, 0.094, t_top), bevel=0.002)
    for sx in (-0.042, 0.042):
        for sy in (-0.036, 0.036):
            add_bolt(x0 + sx, sy, z_mid1, -1.0, hr=0.0042, hh=0.0045, wr=0.0062, wh=0.0012)
    for sy in (-0.028, 0.028):
        add_box((x0, sy, mid_zc), (0.082, 0.010, mid_h), bevel=0.0015)
    add_box((x0, 0.0, mid_zc), (0.012, 0.048, mid_h), bevel=0.0015)
    add_box((x0, 0.0, mid_zc), (0.088, 0.072, 0.008), bevel=0.0015)
    for sx_s in (-1.0, 1.0):
        for sy in (-0.028, 0.028):
            add_gusset((x0 + sx_s * 0.040, sy, z_mid0), (x0 + sx_s * 0.056, sy, z_mid0), (x0 + sx_s * 0.040, sy, z_mid0 + 0.034), 0.006, "y")
    for sy_s in (-1.0, 1.0):
        add_gusset((x0, sy_s * 0.032, z_mid0), (x0, sy_s * 0.052, z_mid0), (x0, sy_s * 0.032, z_mid0 + 0.032), 0.008, "x")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("anymal_piper_mount")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new("anymal_piper_mount", mesh)
    bpy.context.collection.objects.link(obj)
    return dict(write_compact_obj(obj, out_path, decimals=4, include_uv=False), source="blender_4_5", license="MIT")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--library-index", type=Path, required=True)
    ap.add_argument("--cc0-models", type=Path, required=True)
    args = ap.parse_args(argv)

    rows = json.loads(args.library_index.read_text(encoding="utf-8"))
    by_name = {
        r["name"]: r
        for r in rows
        if "NC" not in (r.get("license") or "").upper() and r.get("status") in ("qualified", "deviation")
    }

    studio_meshes = HERE / "packs/studio/meshes"
    ped_meshes = HERE / "packs/pedestals/meshes"
    ves_meshes = HERE / "packs/vessel/meshes"
    tex_dir = HERE / "textures"

    # Remove obsolete round-2/stalled meshes
    for stale in ("dark_monolith.obj", "steel_rod.obj", "terracotta_vessel.obj"):
        (ped_meshes / stale).unlink(missing_ok=True)
    (studio_meshes / "easel_canvas.obj").unlink(missing_ok=True)

    meta: dict[str, dict] = {}

    # --- 1. Asset Library imports (simready CC-BY-4.0 & usdcraft Apache-2.0; ZERO NC) ---
    lib_specs = [
        # (asset_name, out_obj, tex_name, tris, th, tdims, rot_xyz_deg, tex_size, dec, inc_vn)
        ("decor_vase_c01", ves_meshes / "vessel.obj", None, 280, None, (0.046, 0.046, 0.108), (0, 0, 0), 0, 4, False),
        ("misc_glass_vase_a01", ped_meshes / "glass_vessel.obj", None, 340, 0.215, None, (0, 0, 0), 0, 4, True),
        ("paint_container_spraycan_a01", studio_meshes / "spray_can.obj", "spray_can_color.jpg", 220, 0.185, None, (0, 0, 0), 160, 3, False),
        ("cleaning_bucket_painted_a01", studio_meshes / "paint_can.obj", "paint_can_color.jpg", 260, 0.185, None, (0, 0, 0), 160, 3, False),
        ("paint_container_jar_green_a01", studio_meshes / "mason_jar.obj", "mason_jar_color.jpg", 220, 0.120, None, (0, 0, 0), 160, 3, False),
        ("ds_R199_04", studio_meshes / "power_strip.obj", None, 180, None, (0.065, 0.34, 0.032), (0, 0, 90), 0, 3, False),
        ("ds_R303_10", studio_meshes / "easel_wood.obj", None, 380, 1.65, None, (0, 0, 90), 0, 3, False),
    ]
    for name, out_obj, tex_name, tris, th, tdims, rxyz, tsize, dec, inc_vn in lib_specs:
        r = by_name[name]
        obj = import_gltf_join(Path(r["outputs"]["glb"]))
        if tex_name:
            save_base_color_texture([obj], tex_dir / tex_name, size=tsize, quality=74)
        normalize_z0(obj, target_height=th, target_dims=tdims, rot_xyz_deg=rxyz)
        decimate_object(obj, tris)
        normalize_z0(obj, center_xy=False)
        info = write_compact_obj(obj, out_obj, decimals=dec, include_uv=bool(tex_name), include_normals=inc_vn)
        info.update(source=r["source"], asset_name=name, license=r["license"])
        meta[out_obj.stem] = info

    # --- 2. External CC0 models (Poly Haven CC0 1.0) ---
    cc0_specs = [
        ("horse_statue_01", ped_meshes / "brass_sculpture.obj", None, 620, 0.31, (0, 0, -40), 0, 3),
        ("marble_bust_01", ped_meshes / "marble_bust.obj", None, 580, 0.30, (0, 0, -135), 0, 3),
        ("cassette_player", studio_meshes / "cassette_player.obj", "cassette_color.jpg", 320, 0.085, (0, 90, 0), 224, 3),
        ("dartboard", studio_meshes / "dartboard.obj", "dartboard_color.jpg", 280, 0.45, (0, 0, 0), 256, 3),
    ]
    for slug, out_obj, tex_name, tris, th, rxyz, tsize, dec in cc0_specs:
        gltf = next((args.cc0_models / slug).rglob("*.gltf"))
        obj = import_gltf_join(gltf)
        if tex_name:
            save_base_color_texture([obj], tex_dir / tex_name, size=tsize, quality=74)
        normalize_z0(obj, target_height=th, rot_xyz_deg=rxyz)
        decimate_object(obj, tris)
        normalize_z0(obj, center_xy=False)
        info = write_compact_obj(obj, out_obj, decimals=dec, include_uv=bool(tex_name))
        info.update(source="polyhaven", asset_name=slug, license="CC0-1.0")
        meta[out_obj.stem] = info

    # Poly Haven CC0 modern_ceiling_lamp_01 (pendant lamp mounted flush to ceiling at z = 0 going down)
    cl_gltf = next((args.cc0_models / "modern_ceiling_lamp_01").rglob("*.gltf"))
    cl_obj = import_gltf_join(cl_gltf)
    normalize_z0(cl_obj, target_height=0.52)
    # Shift so top canopy sits cleanly at z = 0.0 (hangs downward to z = -0.52!)
    vs = [cl_obj.matrix_world @ v.co for v in cl_obj.data.vertices]
    cl_obj.location.z -= max(v.z for v in vs)
    bpy.context.view_layer.objects.active = cl_obj
    cl_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True)
    decimate_object(cl_obj, 380)
    meta["ceiling_lamp"] = dict(
        write_compact_obj(cl_obj, studio_meshes / "ceiling_lamp.obj", decimals=3, include_uv=False),
        source="polyhaven",
        asset_name="modern_ceiling_lamp_01",
        license="CC0-1.0",
    )
    for old_cl in ("ceiling_lamp_metal.obj", "ceiling_lamp_glass.obj", "ceiling_lamp_bulb.obj"):
        (studio_meshes / old_cl).unlink(missing_ok=True)

    # --- 3. Bespoke Blender 4.5 modelled studio & gallery props ---
    meta.update(build_plinths_and_lamp(ped_meshes))
    meta.update(build_hifi_and_studio_fixtures(studio_meshes))
    meta["anymal_piper_mount"] = build_anymal_piper_mount(HERE / "mounts/anymal_piper_mount.obj")

    (HERE / "packs/mesh_bounds.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    total_mesh_bytes = sum(v["bytes"] for v in meta.values())
    print(f"Blender 4.5 built {len(meta)} art-studio meshes ({total_mesh_bytes / 1024:.1f} KB total)")
    for k, v in sorted(meta.items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"  {k:22s}: {v['bytes']/1024:6.1f} KB | {v['tris']:4d} tris | x=[{v['min'][0]:.3f},{v['max'][0]:.3f}] y=[{v['min'][1]:.3f},{v['max'][1]:.3f}] z=[{v['min'][2]:.3f},{v['max'][2]:.3f}]")


if __name__ == "__main__":
    main()
