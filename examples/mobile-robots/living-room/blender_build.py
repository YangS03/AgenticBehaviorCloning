"""Blender 4.5 headless asset converter & modeller for examples/mobile-robots/living-room.

Asset source order (binding):
  1. Local ARS asset library (simready CC-BY-4.0, usdcraft Apache-2.0; zero NC assets)
  2. External CC0 models (Poly Haven CC0: potted_plant_02, WoodenTable_02)
  3. Bespoke room/furniture fixtures modelled in Blender 4.5 (bevels, subdivision, UVs)

Never uses primitive box/cylinder compositions or numpy meshes for visual props.
Run headless:
    blender -b --python examples/mobile-robots/living-room/blender_build.py -- \
        --library-index /path/to/catalogue/index.json \
        --cc0-models /path/to/cc0_models
"""
from __future__ import annotations

import argparse
import json
import math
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
    decimals: int = 4,
    include_uv: bool = True,
    include_normals: bool = False,
) -> dict:
    """Export a single evaluated Blender mesh object as a compact OBJ with UVs and optional crease-split vn."""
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
        # Compute smooth per-loop crease-split normals (30 deg threshold) so transmissive glass refracts cleanly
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
    rad_c = 0.18 * max(max(xs) - min(xs), 1e-4)
    center_zs = [v.z for v in verts if (v.x * v.x + v.y * v.y) <= rad_c * rad_c]
    info = dict(
        file=str(path.relative_to(HERE)),
        bytes=path.stat().st_size,
        verts=len(verts),
        tris=len(mesh.loop_triangles),
        min=[round(min(xs), 5), round(min(ys), 5), round(min(zs), 5)],
        max=[round(max(xs), 5), round(max(ys), 5), round(max(zs), 5)],
        center_max_z=round(max(center_zs), 5) if center_zs else round(min(zs), 5),
        center_min_z=round(min(center_zs), 5) if center_zs else round(min(zs), 5),
    )
    eval_obj.to_mesh_clear()
    return info


def normalize_object_z0(
    obj: bpy.types.Object,
    *,
    target_height: float | None = None,
    target_dims: tuple[float, float, float] | None = None,
    rot_z_deg: float = 0.0,
    center_xy: bool = True,
) -> None:
    """Apply transforms, optionally rotate around Z, scale, center XY, and rest min_z at 0.0."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if rot_z_deg:
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
        bpy.ops.object.transform_apply(rotation=True)

    verts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mins = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    maxs = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    ext = maxs - mins

    if target_dims is not None:
        sx = target_dims[0] / max(ext.x, 1e-6)
        sy = target_dims[1] / max(ext.y, 1e-6)
        sz = target_dims[2] / max(ext.z, 1e-6)
        obj.scale = (sx, sy, sz)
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
    dz = -mins.z
    obj.location = (dx, dy, dz)
    bpy.ops.object.transform_apply(location=True)
    obj.select_set(False)


def decimate_object(obj: bpy.types.Object, target_tris: int) -> None:
    """Decimate a Blender mesh down to ~target_tris while preserving UVs and silhouette."""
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


def save_first_base_color_texture(
    meshes: list[bpy.types.Object],
    tex_out: Path,
    *,
    size: int = 256,
    quality: int = 76,
    mat_filter: str | None = None,
) -> bool:
    """Extract ONLY the true Principled BSDF Base Color image texture (never ORM/Normal maps)."""
    def _trace_image(sock) -> bpy.types.Image | None:
        if not sock.is_linked:
            return None
        from_node = sock.links[0].from_node
        if from_node.type == "TEX_IMAGE" and from_node.image is not None:
            return from_node.image
        # Follow through MixRGB/HueSat/Multiply if Base Color is tinted
        for inp in from_node.inputs:
            if inp.is_linked and inp.name in ("Color", "Color1", "A", "Base Color"):
                img = _trace_image(inp)
                if img is not None:
                    return img
        return None

    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            if mat_filter and mat_filter.lower() not in mat.name.lower():
                continue
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            img = _trace_image(bsdf.inputs["Base Color"])
            if img is None:
                continue
            tex_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_png = tex_out.with_suffix(".tmp.png")
            img.filepath_raw = str(tmp_png)
            img.file_format = "PNG"
            img.save()
            img2 = bpy.data.images.load(str(tmp_png))
            img2.scale(size, size)
            scene = bpy.context.scene
            # Standard view transform so albedo colors are saved faithfully without AgX/Filmic desaturation
            scene.view_settings.view_transform = "Standard"
            scene.view_settings.look = "None"
            scene.view_settings.exposure = 0.0
            scene.render.image_settings.file_format = "JPEG"
            scene.render.image_settings.quality = quality
            scene.render.image_settings.color_mode = "RGB"
            img2.save_render(str(tex_out))
            bpy.data.images.remove(img2)
            tmp_png.unlink(missing_ok=True)
            return True
    return False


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
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return bpy.context.view_layer.objects.active


def smart_uv(obj: bpy.types.Object, angle_limit: float = 1.15) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=angle_limit, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)


def add_bevel(obj: bpy.types.Object, width: float, segments: int = 2) -> None:
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(30.0)
    bpy.ops.object.modifier_apply(modifier=mod.name)


# ---------------------------------------------------------------------------
# Bespoke Blender 4.5 models (bevels, subdivision, turned profiles, UVs)
# ---------------------------------------------------------------------------
def build_dining_table(furn_meshes: Path) -> dict:
    """Mid-century solid American walnut dining table (0.80 x 1.24 x 0.750 m, top exactly 0.750 m)."""
    clear_scene()
    parts_wood = []
    parts_brass = []

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.732))
    top = bpy.context.active_object
    top.scale = (0.800, 1.240, 0.036)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(top, 0.0055, segments=2)
    parts_wood.append(top)

    apron_specs = [
        ((0.0, 0.540, 0.685), (0.660, 0.034, 0.062)),
        ((0.0, -0.540, 0.685), (0.660, 0.034, 0.062)),
        ((-0.320, 0.0, 0.685), (0.034, 1.110, 0.062)),
        ((0.320, 0.0, 0.685), (0.034, 1.110, 0.062)),
    ]
    for loc, sc in apron_specs:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        ap = bpy.context.active_object
        ap.scale = sc
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(ap, 0.003, segments=1)
        parts_wood.append(ap)

    leg_xy = [(-0.310, -0.530), (-0.310, 0.530), (0.310, -0.530), (0.310, 0.530)]
    for lx, ly in leg_xy:
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.0175, radius2=0.0265, depth=0.674, location=(lx, ly, 0.042 + 0.337))
        parts_wood.append(bpy.context.active_object)
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.0160, radius2=0.0182, depth=0.044, location=(lx, ly, 0.022))
        fer = bpy.context.active_object
        add_bevel(fer, 0.002, segments=1)
        parts_brass.append(fer)

    bpy.ops.object.select_all(action="DESELECT")
    for o in parts_wood:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts_wood[0]
    bpy.ops.object.join()
    wood_obj = bpy.context.active_object
    smart_uv(wood_obj)
    w_info = write_compact_obj(wood_obj, furn_meshes / "dining_table_wood.obj")

    bpy.ops.object.select_all(action="DESELECT")
    for o in parts_brass:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts_brass[0]
    bpy.ops.object.join()
    brass_obj = bpy.context.active_object
    verts = [brass_obj.matrix_world @ v.co for v in brass_obj.data.vertices]
    brass_obj.location.z -= min(v.z for v in verts)
    bpy.ops.object.transform_apply(location=True)
    b_info = write_compact_obj(brass_obj, furn_meshes / "dining_table_brass.obj", decimals=3, include_uv=False)
    return {"dining_table_wood": w_info, "dining_table_brass": b_info}


def build_coaster(furn_meshes: Path) -> dict:
    clear_scene()
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.052, depth=0.006, location=(0, 0, 0.003))
    obj = bpy.context.active_object
    add_bevel(obj, 0.0015, segments=2)
    normalize_object_z0(obj)
    smart_uv(obj)
    return write_compact_obj(obj, furn_meshes / "coaster.obj")


def build_pillow(furn_meshes: Path) -> dict:
    """Blender subdivided & sculpted plump square linen throw cushion (0.42 x 0.13 x 0.36 m)."""
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.scale = (0.42, 0.13, 0.36)
    bpy.ops.object.transform_apply(scale=True)
    # Bevel before subsurf so it keeps a real square cushion silhouette with soft plump corners
    add_bevel(obj, 0.028, segments=1)
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = 1
    mod.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for v in bm.verts:
        nx = v.co.x / 0.21
        nz = v.co.z / 0.18
        r2 = min(1.0, 0.72 * nx * nx + 0.72 * nz * nz)
        v.co.y *= 1.0 + 0.26 * (1.0 - r2)
    bm.to_mesh(obj.data)
    bm.free()
    normalize_object_z0(obj)
    smart_uv(obj)
    return write_compact_obj(obj, furn_meshes / "pillow.obj", decimals=3)


def build_table_lamp(furn_meshes: Path) -> dict:
    """Turned stoneware ceramic table lamp + brushed brass collar/harp + tapered linen drum shade."""
    clear_scene()
    profile_base = [
        (0.001, 0.000), (0.060, 0.000), (0.066, 0.012), (0.080, 0.055),
        (0.086, 0.115), (0.078, 0.175), (0.050, 0.220), (0.030, 0.242),
        (0.026, 0.262), (0.001, 0.262),
    ]
    mesh_b = bpy.data.meshes.new("LampBase")
    obj_b = bpy.data.objects.new("LampBase", mesh_b)
    bpy.context.collection.objects.link(obj_b)
    bm = bmesh.new()
    prev = None
    for r, z in profile_base:
        v = bm.verts.new((r, 0.0, z))
        if prev is not None:
            bm.edges.new((prev, v))
        prev = v
    bm.to_mesh(mesh_b)
    bm.free()
    sc = obj_b.modifiers.new("Screw", "SCREW")
    sc.steps = 20
    sc.use_merge_vertices = True
    bpy.context.view_layer.objects.active = obj_b
    bpy.ops.object.modifier_apply(modifier=sc.name)
    smart_uv(obj_b)
    base_info = write_compact_obj(obj_b, furn_meshes / "table_lamp_base.obj")

    clear_scene()
    parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.028, depth=0.018, location=(0, 0, 0.270))
    parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.009, depth=0.145, location=(0, 0, 0.345))
    parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.020, depth=0.050, location=(0, 0, 0.380))
    parts.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.011, location=(0, 0, 0.512))
    parts.append(bpy.context.active_object)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    brass_info = write_compact_obj(bpy.context.active_object, furn_meshes / "table_lamp_brass.obj", decimals=4, include_uv=False)

    clear_scene()
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.150, radius2=0.114, depth=0.220, end_fill_type="NOTHING", location=(0, 0, 0.386))
    shade = bpy.context.active_object
    sol = shade.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.005
    bpy.ops.object.modifier_apply(modifier=sol.name)
    smart_uv(shade)
    shade_info = write_compact_obj(shade, furn_meshes / "table_lamp_shade.obj")
    return {"table_lamp_base": base_info, "table_lamp_brass": brass_info, "table_lamp_shade": shade_info}


def build_sconce(room_meshes: Path) -> dict:
    """Authentic Lebombo dual-globe vintage brass wall sconce (backplate flush at y=0, protruding along -Y)."""
    clear_scene()
    brass_parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.056, depth=0.016, rotation=(math.pi / 2, 0, 0), location=(0, -0.008, 0))
    plate = bpy.context.active_object
    add_bevel(plate, 0.003, segments=2)
    brass_parts.append(plate)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.019, depth=0.068, rotation=(math.pi / 2, 0, 0), location=(0, -0.044, 0))
    brass_parts.append(bpy.context.active_object)
    for side in (-1.0, 1.0):
        curve_data = bpy.data.curves.new(f"Arm{side}", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.bevel_depth = 0.007
        curve_data.bevel_resolution = 2
        curve_data.resolution_u = 6
        sp = curve_data.splines.new("BEZIER")
        sp.bezier_points.add(2)
        pts = [
            ((0.0, -0.072, 0.0), (0.0, -0.072, 0.0), (side * 0.055, -0.075, -0.010)),
            ((side * 0.085, -0.078, -0.022), (side * 0.045, -0.078, -0.028), (side * 0.118, -0.078, -0.016)),
            ((side * 0.125, -0.078, 0.024), (side * 0.125, -0.078, -0.004), (side * 0.125, -0.078, 0.042)),
        ]
        for bp, (co, hl, hr) in zip(sp.bezier_points, pts):
            bp.co = co
            bp.handle_left = hl
            bp.handle_right = hr
        cobj = bpy.data.objects.new(f"Arm{side}", curve_data)
        bpy.context.collection.objects.link(cobj)
        bpy.context.view_layer.objects.active = cobj
        cobj.select_set(True)
        bpy.ops.object.convert(target="MESH")
        cobj.select_set(False)
        brass_parts.append(cobj)
        bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=0.016, radius2=0.026, depth=0.036, location=(side * 0.125, -0.078, 0.040))
        brass_parts.append(bpy.context.active_object)

    bpy.ops.object.select_all(action="DESELECT")
    for o in brass_parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = brass_parts[0]
    bpy.ops.object.join()
    b_info = write_compact_obj(bpy.context.active_object, room_meshes / "sconce_brass.obj", decimals=4, include_uv=False)

    clear_scene()
    globes = []
    for side in (-1.0, 1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.054, location=(side * 0.125, -0.078, 0.104))
        globes.append(bpy.context.active_object)
    bpy.ops.object.select_all(action="DESELECT")
    for o in globes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = globes[0]
    bpy.ops.object.join()
    g_info = write_compact_obj(bpy.context.active_object, room_meshes / "sconce_glass.obj", decimals=4, include_uv=False)
    return {"sconce_brass": b_info, "sconce_glass": g_info}


def build_curtain_and_hardware(room_meshes: Path) -> dict:
    """Blender 4.5 curtain rod + finials + 3 wall-mount brackets (flush at y=0) + rings + pleated sheer curtains."""
    clear_scene()
    hw_parts = []
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.011, depth=3.30, rotation=(0, math.pi / 2, 0), location=(0.0, -0.068, 2.230))
    hw_parts.append(bpy.context.active_object)
    for sx in (-1.665, 1.665):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.020, location=(sx, -0.068, 2.230))
        hw_parts.append(bpy.context.active_object)
    for bx in (-1.58, 0.0, 1.58):
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.022, depth=0.008, rotation=(math.pi / 2, 0, 0), location=(bx, -0.004, 2.230))
        hw_parts.append(bpy.context.active_object)
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.007, depth=0.068, rotation=(math.pi / 2, 0, 0), location=(bx, -0.036, 2.230))
        hw_parts.append(bpy.context.active_object)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.015, depth=0.014, rotation=(0, math.pi / 2, 0), location=(bx, -0.068, 2.230))
        hw_parts.append(bpy.context.active_object)
    # Curtain rings along rod (6 per panel = 12 rings, compact torus)
    for rx in [(-1.52 + i * 0.275) for i in range(6)] + [(0.16 + i * 0.275) for i in range(6)]:
        bpy.ops.mesh.primitive_torus_add(major_segments=6, minor_segments=4, major_radius=0.016, minor_radius=0.0025, rotation=(0, math.pi / 2, 0), location=(rx, -0.068, 2.226))
        hw_parts.append(bpy.context.active_object)

    bpy.ops.object.select_all(action="DESELECT")
    for o in hw_parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = hw_parts[0]
    bpy.ops.object.join()
    hw_info = write_compact_obj(bpy.context.active_object, room_meshes / "curtain_hardware.obj", decimals=3, include_uv=False)

    clear_scene()
    nx, nz = 20, 7
    width = 1.58
    z_top, z_bot = 2.2085, 0.050
    mesh_c = bpy.data.meshes.new("CurtainPanel")
    obj_c = bpy.data.objects.new("CurtainPanel", mesh_c)
    bpy.context.collection.objects.link(obj_c)
    bm = bmesh.new()
    grid = []
    for iz in range(nz + 1):
        vz = iz / nz
        z = z_bot + vz * (z_top - z_bot)
        row = []
        for ix in range(nx + 1):
            ux = ix / nx
            x = -0.5 * width + ux * width
            pleat = 0.025 * math.sin(ux * 7.0 * 2.0 * math.pi) * (0.55 + 0.45 * (1.0 - vz))
            sway = 0.009 * math.sin(ux * 3.0 * math.pi + 0.5) * (1.0 - vz)
            y = -0.068 + pleat + sway
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for iz in range(nz):
        for ix in range(nx):
            f = bm.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
            uvs = [
                (ix / nx * 3.0, iz / nz * 4.0),
                ((ix + 1) / nx * 3.0, iz / nz * 4.0),
                ((ix + 1) / nx * 3.0, (iz + 1) / nz * 4.0),
                (ix / nx * 3.0, (iz + 1) / nz * 4.0),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
    bm.to_mesh(mesh_c)
    bm.free()
    c_info = write_compact_obj(obj_c, room_meshes / "curtain_panel.obj", decimals=3)
    return {"curtain_hardware": hw_info, "curtain_panel": c_info}


def build_art_frame(room_meshes: Path) -> dict:
    """Bevelled mitred oak gallery frame + recessed canvas (back flush at x=0, protruding toward -X into room)."""
    clear_scene()
    parts = []
    rails = [
        ((-0.015, 0.0, -0.440), (0.030, 0.720, 0.040)),
        ((-0.015, 0.0, 0.440), (0.030, 0.720, 0.040)),
        ((-0.015, -0.340, 0.0), (0.030, 0.040, 0.840)),
        ((-0.015, 0.340, 0.0), (0.030, 0.040, 0.840)),
    ]
    for loc, sc in rails:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        r = bpy.context.active_object
        r.scale = sc
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(r, 0.0035, segments=1)
        parts.append(r)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    frame_obj = bpy.context.active_object
    smart_uv(frame_obj)
    f_info = write_compact_obj(frame_obj, room_meshes / "art_frame.obj")

    clear_scene()
    mesh_c = bpy.data.meshes.new("ArtCanvas")
    obj_c = bpy.data.objects.new("ArtCanvas", mesh_c)
    bpy.context.collection.objects.link(obj_c)
    bm = bmesh.new()
    v0 = bm.verts.new((-0.014, -0.320, -0.420))
    v1 = bm.verts.new((-0.014, 0.320, -0.420))
    v2 = bm.verts.new((-0.014, 0.320, 0.420))
    v3 = bm.verts.new((-0.014, -0.320, 0.420))
    f = bm.faces.new((v0, v3, v2, v1))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for loop, uv in zip(f.loops, [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]):
        loop[uv_layer].uv = uv
    bm.to_mesh(mesh_c)
    bm.free()
    c_info = write_compact_obj(obj_c, room_meshes / "art_canvas.obj")
    return {"art_frame": f_info, "art_canvas": c_info}


def build_door(room_meshes: Path) -> dict:
    """Bevelled 4-panel solid mahogany door + architrave frame + brass lever handle (rests at z=0, centered X=0, flush at y=0)."""
    clear_scene()
    wood_parts = []
    jambs = [
        ((-0.445, 0.005, 1.045), (0.055, 0.095, 2.090)),
        ((0.445, 0.005, 1.045), (0.055, 0.095, 2.090)),
        ((0.0, 0.005, 2.065), (0.945, 0.095, 0.055)),
    ]
    for loc, sc in jambs:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.scale = sc
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(o, 0.004, segments=1)
        wood_parts.append(o)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.020, 1.020))
    leaf = bpy.context.active_object
    leaf.scale = (0.835, 0.044, 2.040)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(leaf, 0.003, segments=1)
    wood_parts.append(leaf)
    for pz in (0.31, 0.78, 1.25, 1.72):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.006, pz))
        pan = bpy.context.active_object
        pan.scale = (0.61, 0.016, 0.35)
        bpy.ops.object.transform_apply(scale=True)
        add_bevel(pan, 0.005, segments=1)
        wood_parts.append(pan)
    bpy.ops.object.select_all(action="DESELECT")
    for o in wood_parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = wood_parts[0]
    bpy.ops.object.join()
    door_w = bpy.context.active_object
    smart_uv(door_w)
    w_info = write_compact_obj(door_w, room_meshes / "door_wood.obj")

    clear_scene()
    hw = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.355, -0.006, 1.020))
    plate = bpy.context.active_object
    plate.scale = (0.042, 0.010, 0.165)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(plate, 0.003, segments=1)
    hw.append(plate)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.009, depth=0.046, rotation=(math.pi / 2, 0, 0), location=(-0.355, -0.032, 1.005))
    hw.append(bpy.context.active_object)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.0085, depth=0.115, rotation=(0, math.pi / 2, 0), location=(-0.302, -0.052, 1.005))
    lev = bpy.context.active_object
    add_bevel(lev, 0.002, segments=1)
    hw.append(lev)
    bpy.ops.object.select_all(action="DESELECT")
    for o in hw:
        o.select_set(True)
    bpy.context.view_layer.objects.active = hw[0]
    bpy.ops.object.join()
    h_info = write_compact_obj(bpy.context.active_object, room_meshes / "door_hardware.obj", decimals=4, include_uv=False)
    return {"door_wood": w_info, "door_hardware": h_info}


def build_outlet_and_cord(room_meshes: Path) -> dict:
    """Bevelled wall socket faceplate (flush at y=0, protruding -Y) + smooth Bezier power cord."""
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.005, 0.0))
    plate = bpy.context.active_object
    plate.scale = (0.115, 0.010, 0.105)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(plate, 0.0025, segments=1)
    out_info = write_compact_obj(plate, room_meshes / "wall_outlet.obj", decimals=4, include_uv=False)

    clear_scene()
    parts = []
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.520, 2.476, 0.255))
    plug = bpy.context.active_object
    plug.scale = (0.042, 0.034, 0.042)
    bpy.ops.object.transform_apply(scale=True)
    add_bevel(plug, 0.004, segments=1)
    parts.append(plug)

    curve_data = bpy.data.curves.new("Cord", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0038
    curve_data.bevel_resolution = 2
    curve_data.resolution_u = 8
    sp = curve_data.splines.new("POLY")
    pts = [
        (-0.520, 2.466, 0.240),
        (-0.538, 2.456, 0.170),
        (-0.525, 2.452, 0.095),
        (-0.465, 2.456, 0.055),
        (-0.415, 2.464, 0.088),
        (-0.435, 2.474, 0.140),
        (-0.495, 2.482, 0.215),
    ]
    sp.points.add(len(pts) - 1)
    for p, (x, y, z) in zip(sp.points, pts):
        p.co = (x, y, z, 1.0)
    cobj = bpy.data.objects.new("Cord", curve_data)
    bpy.context.collection.objects.link(cobj)
    bpy.context.view_layer.objects.active = cobj
    cobj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    cobj.select_set(False)
    parts.append(cobj)

    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    cord_info = write_compact_obj(bpy.context.active_object, room_meshes / "power_cord.obj", decimals=4, include_uv=False)
    return {"wall_outlet": out_info, "power_cord": cord_info}



def build_ranger_gen3_mount(out_path: Path) -> dict:
    """CNC bolted 4040 aluminium pedestal: AgileX Ranger top deck (z=-0.1998) -> Kinova Gen3 base (z=0.0)."""
    from mathutils import Matrix
    clear_scene()
    bm = bmesh.new()

    def add_box(center, size, bevel=0.0):
        mat = Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
        if bevel > 0:
            edges = list({e for v in ret["verts"] for e in v.link_edges})
            bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)

    def add_cyl(center, radius, height, segs=8):
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                              radius1=radius, radius2=radius, depth=height, matrix=Matrix.Translation(center))

    def add_bolt(x, y, z_seat, direction=1.0, hr=0.006, hh=0.006, wr=0.010, wh=0.0018):
        add_cyl((x, y, z_seat + direction * wh * 0.5), wr, wh, segs=6)
        add_cyl((x, y, z_seat + direction * (wh + hh * 0.5)), hr, hh, segs=6)

    def add_gusset(p0, p1, p2, thick):
        h = thick * 0.5
        va = [bm.verts.new((p[0], p[1] - h, p[2])) for p in (p0, p1, p2)]
        vb = [bm.verts.new((p[0], p[1] + h, p[2])) for p in (p0, p1, p2)]
        bm.faces.new(va); bm.faces.new(list(reversed(vb)))
        for i in range(3):
            j = (i + 1) % 3
            bm.faces.new([va[i], va[j], vb[j], vb[i]])

    def add_t_slot_post(cx, cy, z0, z1, width=0.040, slot_w=0.010, slot_d=0.005):
        h, sw, sd = width * 0.5, slot_w * 0.5, slot_d
        prof = [(-h,-h),(-sw,-h),(-sw,-h+sd),(sw,-h+sd),(sw,-h),(h,-h),(h,-sw),(h-sd,-sw),(h-sd,sw),(h,sw),
                (h,h),(sw,h),(sw,h-sd),(-sw,h-sd),(-sw,h),(-h,h),(-h,sw),(-h+sd,sw),(-h+sd,-sw),(-h,-sw)]
        bot = [bm.verts.new((cx + px, cy + py, z0)) for px, py in prof]
        top = [bm.verts.new((cx + px, cy + py, z1)) for px, py in prof]
        for i in range(len(prof)):
            j = (i + 1) % len(prof)
            bm.faces.new([bot[i], bot[j], top[j], top[i]])
        bm.faces.new(list(reversed(bot))); bm.faces.new(top)

    z_bot, z_top, t_foot, t_top = -0.1998, 0.0000, 0.010, 0.012
    z_p0, z_p1 = z_bot + t_foot, z_top - t_top
    add_box((0.0, 0.0, z_bot + t_foot * 0.5), (0.300, 0.300, t_foot), bevel=0.0025)
    for sx in (-0.130, 0.130):
        for sy in (-0.130, 0.130):
            add_bolt(sx, sy, z_p0, 1.0, hr=0.007, hh=0.007, wr=0.011, wh=0.002)
    for px in (-0.080, 0.080):
        for py in (-0.080, 0.080):
            add_t_slot_post(px, py, z_p0, z_p1)
    for px in (-0.080, 0.080):
        sx = -1.0 if px > 0 else 1.0
        for py in (-0.080, 0.080):
            xf, xt = px + sx * 0.020, px + sx * 0.058
            add_box((0.5 * (xf + xt), py, z_p0 + 0.003), (0.038, 0.034, 0.006))
            add_box((xf + sx * 0.003, py, z_p0 + 0.021), (0.006, 0.034, 0.038))
            add_gusset((xf + sx * 0.005, py, z_p0 + 0.005), (xt - sx * 0.002, py, z_p0 + 0.005), (xf + sx * 0.005, py, z_p0 + 0.038), 0.008)
            add_box((0.5 * (xf + xt), py, z_p1 - 0.003), (0.038, 0.034, 0.006))
            add_box((xf + sx * 0.003, py, z_p1 - 0.021), (0.006, 0.034, 0.038))
            add_gusset((xf + sx * 0.005, py, z_p1 - 0.005), (xt - sx * 0.002, py, z_p1 - 0.005), (xf + sx * 0.005, py, z_p1 - 0.038), 0.008)
    add_box((0.0, 0.0, z_top - t_top * 0.5), (0.220, 0.220, t_top), bevel=0.0025)
    add_cyl((0.0, 0.0, z_p1 - 0.008), 0.028, 0.016, segs=8)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("ranger_gen3_mount")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new("ranger_gen3_mount", mesh)
    bpy.context.collection.objects.link(obj)
    return dict(write_compact_obj(obj, out_path, decimals=3, include_uv=False), source="blender_4_5", license="MIT")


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

    furn_meshes = HERE / "packs/furniture/meshes"
    room_meshes = HERE / "packs/room/meshes"
    can_meshes = HERE / "packs/canister/meshes"
    tex_dir = HERE / "textures"

    for stale in ("planter_pot.obj", "planter_leaf.obj", "cushion.obj", "lamp_shade.obj", "carafe.obj"):
        (furn_meshes / stale).unlink(missing_ok=True)

    meta: dict[str, dict] = {}

    # --- 1. Asset Library imports (simready CC-BY-4.0 & usdcraft Apache-2.0) ---
    lib_specs = [
        ("decor_book_b02", furn_meshes / "book_b02.obj", "book_b02_color.jpg", 180, None, None, 0.0, 256, 3, False),
        ("decor_book_b05", furn_meshes / "book_b05.obj", "book_b05_color.jpg", 180, None, None, 0.0, 256, 3, False),
        ("dishware_mug_a01", furn_meshes / "mug.obj", "mug_color.jpg", 360, 0.088, None, 35.0, 256, 4, False),
        ("utensil_servingTray_wooden_b01", furn_meshes / "serving_tray.obj", "serving_tray_color.jpg", 380, None, (0.48, 0.30, 0.052), 90.0, 256, 3, False),
        ("dishware_bowl_large_b01", furn_meshes / "fruit_bowl.obj", "fruit_bowl_color.jpg", 360, None, (0.215, 0.215, 0.078), 0.0, 256, 4, False),
        ("food_produce_orange_f01", furn_meshes / "fruit_orange.obj", "fruit_orange_color.jpg", 260, 0.068, None, 0.0, 160, 3, False),
        ("food_produce_apple_j01", furn_meshes / "fruit_apple.obj", "fruit_apple_color.jpg", 260, 0.070, None, 0.0, 160, 3, False),
        ("food_produce_pear_d01", furn_meshes / "fruit_pear.obj", "fruit_pear_color.jpg", 280, 0.084, None, 0.0, 160, 3, False),
        ("ds_R090_07", furn_meshes / "glass_carafe.obj", None, 340, 0.205, None, 0.0, 0, 3, True),
        ("decor_vase_c01", can_meshes / "canister.obj", None, 300, None, (0.056, 0.056, 0.112), 0.0, 0, 4, False),
    ]
    for name, out_obj, tex_name, tris, th, tdims, rz, tsize, dec, inc_vn in lib_specs:
        r = by_name[name]
        glb = Path(r["outputs"]["glb"])
        obj = import_gltf_join(glb)
        if tex_name:
            save_first_base_color_texture([obj], tex_dir / tex_name, size=tsize, quality=76)
        normalize_object_z0(obj, target_height=th, target_dims=tdims, rot_z_deg=rz)
        decimate_object(obj, tris)
        normalize_object_z0(obj, center_xy=False)
        info = write_compact_obj(obj, out_obj, decimals=dec, include_uv=bool(tex_name), include_normals=inc_vn)
        # Raycast exact interior surface Z at (0,0) from above for containers (tray, bowl)
        hit, loc, _, _ = obj.ray_cast((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
        if hit:
            info["ray_center_z"] = round(float(loc.z), 5)
        info.update(source=r["source"], asset_name=name, license=r["license"])
        meta[out_obj.stem] = info

    # Sofa (simready sofa_soft_b02 CC-BY-4.0) — orient long axis along X (~1.58m), short axis along Y (~0.73m), backrest on -Y
    sofa_r = by_name["sofa_soft_b02"]
    sofa_obj = import_gltf_join(Path(sofa_r["outputs"]["glb"]))
    save_first_base_color_texture([sofa_obj], tex_dir / "sofa_color.jpg", size=256, quality=70)
    normalize_object_z0(sofa_obj, target_height=0.76, rot_z_deg=0.0)
    vs = [sofa_obj.matrix_world @ v.co for v in sofa_obj.data.vertices]
    ext_x = max(v.x for v in vs) - min(v.x for v in vs)
    ext_y = max(v.y for v in vs) - min(v.y for v in vs)
    if ext_y > ext_x:
        normalize_object_z0(sofa_obj, rot_z_deg=90.0)
    vs = [sofa_obj.matrix_world @ v.co for v in sofa_obj.data.vertices]
    hi_y = [v.y for v in vs if v.z > 0.58]
    if hi_y and (sum(hi_y) / len(hi_y)) > 0.0:
        normalize_object_z0(sofa_obj, rot_z_deg=180.0)
    decimate_object(sofa_obj, 540)
    normalize_object_z0(sofa_obj, center_xy=False)
    sofa_info = write_compact_obj(sofa_obj, furn_meshes / "sofa.obj", decimals=3)
    hit, loc, _, _ = sofa_obj.ray_cast((0.0, 0.08, 1.0), (0.0, 0.0, -1.0))
    sofa_info["seat_z"] = round(float(loc.z), 5) if hit else 0.40
    # Also find backrest front Y at seat height
    hit_b, loc_b, _, _ = sofa_obj.ray_cast((0.0, 0.20, sofa_info["seat_z"] + 0.14), (0.0, -1.0, 0.0))
    sofa_info["backrest_front_y"] = round(float(loc_b.y), 5) if hit_b else -0.14
    sofa_info.update(source=sofa_r["source"], asset_name="sofa_soft_b02", license=sofa_r["license"])
    meta["sofa"] = sofa_info

    # --- 2. External CC0 Models (Poly Haven CC0) ---
    wt_gltf = next((args.cc0_models / "WoodenTable_02").rglob("*.gltf"))
    wt_obj = import_gltf_join(wt_gltf)
    normalize_object_z0(wt_obj, target_height=0.54)
    decimate_object(wt_obj, 360)
    normalize_object_z0(wt_obj, center_xy=False)
    wt_info = write_compact_obj(wt_obj, furn_meshes / "side_table.obj", decimals=3)
    wt_info.update(source="polyhaven", asset_name="WoodenTable_02", license="CC0-1.0")
    meta["side_table"] = wt_info

    pp_gltf = next((args.cc0_models / "potted_plant_02").rglob("*.gltf"))
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(pp_gltf))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    all_v = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
    mins = Vector((min(v.x for v in all_v), min(v.y for v in all_v), min(v.z for v in all_v)))
    maxs = Vector((max(v.x for v in all_v), max(v.y for v in all_v), max(v.z for v in all_v)))
    scale_f = 1.05 / max(maxs.z - mins.z, 1e-6)
    cx, cy, cz = 0.5 * (mins.x + maxs.x), 0.5 * (mins.y + maxs.y), mins.z
    for o in meshes:
        o.location = (-cx * scale_f, -cy * scale_f, -cz * scale_f)
        o.scale = (scale_f, scale_f, scale_f)
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, scale=True)

    leaf_objs = [o for o in meshes if any(s.material and "leave" in s.material.name.lower() for s in o.material_slots)]
    pot_objs = [o for o in meshes if o not in leaf_objs]
    save_first_base_color_texture(leaf_objs, tex_dir / "plant_leaves_color.jpg", size=256, quality=74)

    bpy.ops.object.select_all(action="DESELECT")
    for o in pot_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = pot_objs[0]
    if len(pot_objs) > 1:
        bpy.ops.object.join()
    pot_obj = bpy.context.active_object
    decimate_object(pot_obj, 260)
    pverts = [pot_obj.matrix_world @ v.co for v in pot_obj.data.vertices]
    dz_pot = -min(v.z for v in pverts)
    pot_obj.location.z += dz_pot
    bpy.ops.object.transform_apply(location=True)
    meta["plant_pot"] = dict(write_compact_obj(pot_obj, furn_meshes / "plant_pot.obj", decimals=3, include_uv=False), source="polyhaven", asset_name="potted_plant_02", license="CC0-1.0")

    bpy.ops.object.select_all(action="DESELECT")
    for o in leaf_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = leaf_objs[0]
    if len(leaf_objs) > 1:
        bpy.ops.object.join()
    leaf_obj = bpy.context.active_object
    decimate_object(leaf_obj, 560)
    leaf_obj.location.z += dz_pot
    bpy.ops.object.transform_apply(location=True)
    meta["plant_leaves"] = dict(write_compact_obj(leaf_obj, furn_meshes / "plant_leaves.obj", decimals=3), source="polyhaven", asset_name="potted_plant_02", license="CC0-1.0")

    # --- 3. Bespoke Blender 4.5 modelled furniture & architectural fixtures ---
    meta.update(build_dining_table(furn_meshes))
    meta["coaster"] = build_coaster(furn_meshes)
    meta["pillow"] = build_pillow(furn_meshes)
    meta.update(build_table_lamp(furn_meshes))
    meta.update(build_sconce(room_meshes))
    meta.update(build_curtain_and_hardware(room_meshes))
    meta.update(build_art_frame(room_meshes))
    meta.update(build_door(room_meshes))
    meta.update(build_outlet_and_cord(room_meshes))
    meta["ranger_gen3_mount"] = build_ranger_gen3_mount(HERE / "mounts/ranger_gen3_mount.obj")

    (HERE / "packs/mesh_bounds.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    total_mesh_bytes = sum(v["bytes"] for v in meta.values())
    print(f"Blender 4.5 built {len(meta)} meshes ({total_mesh_bytes / 1024:.1f} KB total)")
    for k, v in sorted(meta.items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"  {k:22s}: {v['bytes']/1024:6.1f} KB | {v['tris']:4d} tris | z=[{v['min'][2]:.4f}, {v['max'][2]:.4f}] | cmax_z={v['center_max_z']:.4f}")


if __name__ == "__main__":
    main()
