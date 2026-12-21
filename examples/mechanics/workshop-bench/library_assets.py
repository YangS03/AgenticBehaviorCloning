"""Stage workshop 3D models from the local ARS asset library (Apache-2.0 / CC-BY-4.0).

Source priority (per project rules):
  1. Local ARS asset library (`ARS_ASSET_LIBRARY_ROOT`),
     read via `catalogue/index.json` (only permissive Apache-2.0 / CC-BY-4.0 models; zero NC).
  2. External Poly Haven CC0 (`cc0_assets.py`) for remaining workshop props & PBR textures.
  3. Blender 4.5 (`blender_models.py`) for custom workshop fixtures and mechanics rigs.

Each selected library GLB is converted once into a canonical Z-up OBJ (XY-centered,
min-Z = 0) and packed into one 2048x2048 4x4 PBR texture atlas (`library_atlas_{diff,orm}.jpg`)
inside a cache directory so OVRTX loads all 16 library assets with a single texture set.
On a plain GitHub clone without the local asset library, `ensure_library_assets()` returns
`False` cleanly and `build_assets.py` falls back to Poly Haven CC0 / Blender models without
failing or referencing any host-only path.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

LIB_VERSION = "lib_v3"

# 16 permissive-licence models (4x4 atlas, 512 px/cell -> 2048x2048 atlas)
# Each entry: (alias, catalogue_name, source, license, max_faces)
LIBRARY_MODELS: tuple[tuple[str, str, str, str, int], ...] = (
    ("lib_wall_cabinet", "ds_R021_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_base_cabinet", "ds_R020_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_miter_saw", "ds_R281_10", "usdcraft", "Apache-2.0", 6000),
    ("lib_blue_compressor", "ds_R826_03", "usdcraft", "Apache-2.0", 7000),
    ("lib_utility_bucket", "bucket_utility_gray_a01", "simready", "CC-BY-4.0", 5000),
    ("lib_bar_clamp", "ds_R827_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_drive_belt", "consumable_belt_serpentine_a01", "simready", "CC-BY-4.0", 4500),
    ("lib_speed_square", "measurement_ruler_speedsquare_a02", "simready", "CC-BY-4.0", 3000),
    ("lib_junction_box", "ds_R461_08", "usdcraft", "Apache-2.0", 4500),
    ("lib_wall_outlet", "ds_R222_03", "usdcraft", "Apache-2.0", 3500),
    ("lib_plastic_toolbox", "ds_R282_08", "usdcraft", "Apache-2.0", 6000),
    ("lib_black_crate", "crate_black_a02", "simready", "CC-BY-4.0", 6000),
    ("lib_vernier_caliper", "ds_R814_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_dc_motor", "ds_R389_07", "usdcraft", "Apache-2.0", 4000),
    ("lib_pid_motor", "ds_R389_08", "usdcraft", "Apache-2.0", 5000),
    ("lib_winch_pulley", "ds_R466_05", "usdcraft", "Apache-2.0", 5000),
)

_SLOT_MAP = {alias: idx for idx, (alias, *_rest) in enumerate(LIBRARY_MODELS)}


def default_library_root() -> Path | None:
    env = os.environ.get("ARS_ASSET_LIBRARY_ROOT")
    if env:
        p = Path(env)
        return p if (p / "catalogue" / "index.json").is_file() else None
    return None


def default_lib_cache_dir(repo_root: Path) -> Path:
    env = os.environ.get("ARS_WORKSHOP_LIB_CACHE")
    if env:
        return Path(env)
    ars_cache = os.environ.get("ARS_CACHE_ROOT")
    if ars_cache:
        return Path(ars_cache) / "workshop-lib-r4"
    return Path.home() / ".cache" / "ars-workshop-bench-lib"


def _srgb_from_factor(val) -> tuple[int, int, int]:
    arr = np.asarray(val, dtype=np.float64).ravel()[:3]
    if arr.size < 3:
        return (180, 180, 180)
    # trimesh stores PBR baseColorFactor as uint8(linear * 255) or float linear 0..1
    c = np.clip(arr / 255.0 if np.max(arr) > 1.5 else arr, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    rgb = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0)
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _extract_material_props(mat) -> tuple[Image.Image | None, Image.Image | None, tuple[int, int, int], float, float]:
    """Return (diff_img, mr_img, base_rgb_u8, roughness, metallic)."""
    diff_img = None
    mr_img = None
    rgb = (185, 185, 185)
    rough = 0.55
    metal = 0.05
    if mat is None:
        return diff_img, mr_img, rgb, rough, metal
    tex = getattr(mat, "baseColorTexture", None)
    if tex is None:
        tex = getattr(mat, "image", None)
    if tex is not None:
        try:
            diff_img = tex.convert("RGB")
        except Exception:
            diff_img = None
    mr = getattr(mat, "metallicRoughnessTexture", None)
    if mr is not None:
        try:
            mr_img = mr.convert("RGB")
        except Exception:
            mr_img = None
    bcf = getattr(mat, "baseColorFactor", None)
    if bcf is not None:
        rgb = _srgb_from_factor(bcf)
    rf = getattr(mat, "roughnessFactor", None)
    if rf is not None:
        rough = float(np.clip(rf, 0.05, 0.98))
    mf = getattr(mat, "metallicFactor", None)
    if mf is not None:
        metal = float(np.clip(mf, 0.0, 1.0))
    # Heuristic boost for pure-black/near-zero factors from USD->GLB export
    if diff_img is None and max(rgb) <= 5:
        rgb = (24, 25, 28)
    return diff_img, mr_img, rgb, rough, metal


def _decimate_if_huge(mesh, max_faces: int):
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        simplified = mesh.simplify_quadric_decimation(face_count=max_faces)
        if simplified is not None and len(simplified.faces) > 100:
            return simplified
    except Exception:
        pass
    return mesh


def _write_obj_with_uv(path: Path, verts: np.ndarray, uvs: np.ndarray, faces: np.ndarray) -> None:
    """Write a fast Wavefront OBJ with per-vertex UV and smooth auto-computed normals."""
    # Compute smooth vertex normals from faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))

    lines = ["# ARS workshop-bench library asset (Z-up, atlas UV)\n"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in verts)
    lines.extend(f"vt {u:.5f} {v:.5f}\n" for u, v in uvs)
    lines.extend(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n" for nx, ny, nz in vn)
    lines.extend(
        f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n"
        for a, b, c in faces
    )
    path.write_text("".join(lines), encoding="utf-8")


def _convert_glb_to_atlas_cell(
    glb_path: Path,
    cell_px: int,
    col: int,
    row: int,
    grid: int,
    max_faces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Image.Image, Image.Image, list[float]]:
    """Convert one Y-up GLB into Z-up mesh + cell albedo/ORM images + atlas-mapped UVs."""
    import trimesh

    scene = trimesh.load(str(glb_path), force="scene")
    Rx = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])

    parts: list[tuple[trimesh.Trimesh, object]] = []
    for node_name in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node_name]
        g = scene.geometry[geom_name].copy()
        g.apply_transform(Rx @ tf)
        mat = getattr(g.visual, "material", None)
        parts.append((g, mat))

    # Compute overall bounds in Z-up and center XY with min-Z = 0
    all_v = np.vstack([p[0].vertices for p in parts])
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    shift = np.array([-0.5 * (bmin[0] + bmax[0]), -0.5 * (bmin[1] + bmax[1]), -bmin[2]], dtype=np.float64)
    size_m = (bmax - bmin).round(4).tolist()

    # Check if this model uses an actual image texture (simready) vs solid PBR factors (usdcraft)
    textured_parts = []
    for g, mat in parts:
        diff_img, mr_img, rgb, rough, metal = _extract_material_props(mat)
        has_uv = hasattr(g.visual, "uv") and g.visual.uv is not None and len(g.visual.uv) == len(g.vertices)
        textured_parts.append((g, diff_img, mr_img, rgb, rough, metal, has_uv))

    # Count how many textured parts exist
    tex_indices = [i for i, p in enumerate(textured_parts) if p[1] is not None and p[6]]

    cell_diff = Image.new("RGB", (cell_px, cell_px), (180, 180, 180))
    cell_orm = Image.new("RGB", (cell_px, cell_px), (255, int(0.55 * 255), 0))

    verts_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0

    if len(tex_indices) == len(textured_parts) and len(tex_indices) > 0:
        # Fully textured asset (e.g. SimReady): split cell horizontally if multiple textured sub-meshes
        n_sub = len(textured_parts)
        sub_g = 1 if n_sub == 1 else (2 if n_sub <= 4 else 3)
        sub_px = cell_px // sub_g
        for idx, (g, diff_img, mr_img, rgb, rough, metal, has_uv) in enumerate(textured_parts):
            g = _decimate_if_huge(g, max_faces // max(1, n_sub))
            sc_col, sc_row = idx % sub_g, idx // sub_g
            cell_diff.paste(diff_img.resize((sub_px, sub_px), Image.Resampling.BILINEAR), (sc_col * sub_px, sc_row * sub_px))
            if mr_img is not None:
                mr_arr = np.asarray(mr_img.resize((sub_px, sub_px), Image.Resampling.BILINEAR), dtype=np.uint8)
                orm_arr = np.zeros_like(mr_arr)
                orm_arr[..., 0] = 255  # AO
                orm_arr[..., 1] = mr_arr[..., 1]  # Roughness (G in glTF metallicRoughness)
                orm_arr[..., 2] = mr_arr[..., 2]  # Metallic (B in glTF metallicRoughness)
                cell_orm.paste(Image.fromarray(orm_arr), (sc_col * sub_px, sc_row * sub_px))
            else:
                orm_tile = Image.new("RGB", (sub_px, sub_px), (255, int(rough * 255), int(metal * 255)))
                cell_orm.paste(orm_tile, (sc_col * sub_px, sc_row * sub_px))

            # Preserve UVs (after potential decimation, re-check UV availability)
            if hasattr(g.visual, "uv") and g.visual.uv is not None and len(g.visual.uv) == len(g.vertices):
                uv = np.mod(np.asarray(g.visual.uv, dtype=np.float64), 1.0)
            else:
                # Fallback tri-planar UV inside sub-cell
                v_rel = g.vertices - g.bounds[0]
                ext = np.maximum(g.bounds[1] - g.bounds[0], 1e-4)
                uv = np.stack([v_rel[:, 0] / ext[0], v_rel[:, 2] / ext[2]], axis=1)
            eps = 0.015
            u_local = (sc_col + eps + uv[:, 0] * (1.0 - 2.0 * eps)) / sub_g
            v_local = 1.0 - (sc_row + eps + (1.0 - uv[:, 1]) * (1.0 - 2.0 * eps)) / sub_g
            verts_list.append(np.asarray(g.vertices, dtype=np.float64) + shift)
            uvs_list.append(np.stack([u_local, v_local], axis=1))
            faces_list.append(np.asarray(g.faces, dtype=np.int32) + v_offset)
            v_offset += len(g.vertices)
    else:
        # Multi-material solid-PBR asset (e.g. USDCraft): allocate a 6x6 swatch grid in the cell
        # (if any sub-part also has a small decal texture, its mean color or swatch is used cleanly)
        sw_grid = 6
        sw_px = cell_px // sw_grid
        n_parts = len(textured_parts)
        per_part_cap = max(800, max_faces // max(1, min(n_parts, 8)))
        for idx, (g, diff_img, mr_img, rgb, rough, metal, has_uv) in enumerate(textured_parts):
            g = _decimate_if_huge(g, per_part_cap)
            slot = idx % (sw_grid * sw_grid)
            sc_col, sc_row = slot % sw_grid, slot // sw_grid
            if diff_img is not None:
                cell_diff.paste(diff_img.resize((sw_px, sw_px), Image.Resampling.BILINEAR), (sc_col * sw_px, sc_row * sw_px))
                u_c = (sc_col + 0.5) / sw_grid
                v_c = 1.0 - (sc_row + 0.5) / sw_grid
                if has_uv and hasattr(g.visual, "uv") and g.visual.uv is not None and len(g.visual.uv) == len(g.vertices):
                    uv_raw = np.mod(np.asarray(g.visual.uv, dtype=np.float64), 1.0)
                    eps = 0.06
                    u_arr = (sc_col + eps + uv_raw[:, 0] * (1.0 - 2.0 * eps)) / sw_grid
                    v_arr = 1.0 - (sc_row + eps + (1.0 - uv_raw[:, 1]) * (1.0 - 2.0 * eps)) / sw_grid
                    uv_sub = np.stack([u_arr, v_arr], axis=1)
                else:
                    uv_sub = np.tile(np.array([[u_c, v_c]]), (len(g.vertices), 1))
            else:
                cell_diff.paste(Image.new("RGB", (sw_px, sw_px), rgb), (sc_col * sw_px, sc_row * sw_px))
                u_c = (sc_col + 0.5) / sw_grid
                v_c = 1.0 - (sc_row + 0.5) / sw_grid
                uv_sub = np.tile(np.array([[u_c, v_c]]), (len(g.vertices), 1))
            orm_tile = Image.new("RGB", (sw_px, sw_px), (255, int(rough * 255), int(metal * 255)))
            cell_orm.paste(orm_tile, (sc_col * sw_px, sc_row * sw_px))

            verts_list.append(np.asarray(g.vertices, dtype=np.float64) + shift)
            uvs_list.append(uv_sub)
            faces_list.append(np.asarray(g.faces, dtype=np.int32) + v_offset)
            v_offset += len(g.vertices)

    verts = np.vstack(verts_list)
    uvs_local = np.vstack(uvs_list)
    faces = np.vstack(faces_list)

    # Map cell-local UVs into the 4x4 library atlas
    pad = 0.004
    u_atlas = (col + pad + uvs_local[:, 0] * (1.0 - 2.0 * pad)) / grid
    v_atlas = 1.0 - (row + pad + (1.0 - uvs_local[:, 1]) * (1.0 - 2.0 * pad)) / grid
    uvs_atlas = np.stack([u_atlas, v_atlas], axis=1)
    return verts, uvs_atlas, faces, cell_diff, cell_orm, size_m


def ensure_library_assets(cache_dir: Path, *, offline: bool = False) -> bool:
    """Build (once) canonical Z-up OBJs + 2048x2048 PBR atlas for our 16 library models."""
    out_dir = cache_dir / LIB_VERSION
    done = out_dir / ".done"
    if done.is_file() and (out_dir / "library_atlas_diff.jpg").is_file():
        return True
    if offline:
        return False
    lib_root = default_library_root()
    if lib_root is None:
        return False

    idx_path = lib_root / "catalogue" / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    entries = idx.get("entries", idx) if isinstance(idx, dict) else idx
    by_name = {e.get("name"): e for e in entries}

    out_dir.mkdir(parents=True, exist_ok=True)
    grid = 4
    cell_px = 512
    atlas_diff = Image.new("RGB", (grid * cell_px, grid * cell_px), (180, 180, 180))
    atlas_orm = Image.new("RGB", (grid * cell_px, grid * cell_px), (255, 140, 0))
    meta: dict[str, dict] = {}

    for slot, (alias, cat_name, src, lic, max_faces) in enumerate(LIBRARY_MODELS):
        e = by_name.get(cat_name)
        if not e:
            raise FileNotFoundError(f"Library model '{cat_name}' not found in {idx_path}")
        glb = Path((e.get("outputs") or {}).get("glb", ""))
        if not glb.is_file():
            raise FileNotFoundError(f"Library GLB missing for '{cat_name}': {glb}")
        col, row = slot % grid, slot // grid
        verts, uvs, faces, c_diff, c_orm, size_m = _convert_glb_to_atlas_cell(
            glb, cell_px, col, row, grid, max_faces
        )
        atlas_diff.paste(c_diff, (col * cell_px, row * cell_px))
        atlas_orm.paste(c_orm, (col * cell_px, row * cell_px))
        _write_obj_with_uv(out_dir / f"{alias}.obj", verts, uvs, faces)
        meta[alias] = {
            "name": cat_name,
            "source": src,
            "license": lic,
            "faces": int(len(faces)),
            "size_m": size_m,
        }

    atlas_diff.save(out_dir / "library_atlas_diff.jpg", quality=92)
    atlas_orm.save(out_dir / "library_atlas_orm.jpg", quality=92)
    _decimate_oversized_objs_in_blender(out_dir, meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    done.write_text("ok\n", encoding="utf-8")
    return True


def _decimate_oversized_objs_in_blender(out_dir: Path, meta: dict[str, dict]) -> None:
    """Use headless Blender 4.5 DECIMATE modifier to cap ultra-dense library OBJs while preserving UVs."""
    import subprocess
    import blender_models

    blender = blender_models.find_blender_executable()
    if blender is None:
        return
    caps = {alias: mf for alias, *_rest, mf in LIBRARY_MODELS}
    jobs = [
        (str(out_dir / f"{alias}.obj"), caps[alias] / max(1, info["faces"]), alias)
        for alias, info in meta.items()
        if info["faces"] > caps.get(alias, 999999) * 1.15
    ]
    if not jobs:
        return
    script = (
        "import bpy, json, sys\n"
        "jobs = json.loads(sys.argv[sys.argv.index('--') + 1])\n"
        "out_counts = {}\n"
        "for path, ratio, alias in jobs:\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    bpy.ops.wm.obj_import(filepath=path, forward_axis='Y', up_axis='Z')\n"
        "    for o in bpy.context.scene.objects:\n"
        "        if o.type == 'MESH':\n"
        "            bpy.context.view_layer.objects.active = o\n"
        "            o.select_set(True)\n"
        "            mod = o.modifiers.new('Dec', 'DECIMATE')\n"
        "            mod.ratio = max(0.05, min(1.0, float(ratio)))\n"
        "            bpy.ops.object.modifier_apply(modifier=mod.name)\n"
        "            out_counts[alias] = len(o.data.polygons)\n"
        "    bpy.ops.wm.obj_export(filepath=path, export_materials=False, export_uv=True, export_normals=True, export_triangulated_mesh=True, forward_axis='Y', up_axis='Z')\n"
        "print('DEC_COUNTS:' + json.dumps(out_counts))\n"
    )
    env = os.environ.copy()
    bl_cache = out_dir / "bl_tmp"
    (bl_cache / "config").mkdir(parents=True, exist_ok=True)
    (bl_cache / "cache").mkdir(parents=True, exist_ok=True)
    env["BLENDER_USER_CONFIG"] = str(bl_cache / "config")
    env["BLENDER_USER_CACHE"] = str(bl_cache / "cache")
    res = subprocess.run(
        [str(blender), "-b", "--factory-startup", "--python-expr", script, "--", json.dumps(jobs)],
        env=env, capture_output=True, text=True, check=False,
    )
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            if line.startswith("DEC_COUNTS:"):
                for alias, cnt in json.loads(line.split("DEC_COUNTS:", 1)[1]).items():
                    if alias in meta:
                        meta[alias]["faces"] = int(cnt)


def materialize_library_textures(cache_dir: Path, tex_dir: Path) -> bool:
    out_dir = cache_dir / LIB_VERSION
    if not (out_dir / ".done").is_file():
        return False
    tex_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("library_atlas_diff.jpg", "library_atlas_orm.jpg"):
        dst = tex_dir / fn
        if dst.exists():
            dst.unlink()
        shutil.copy2(out_dir / fn, dst)
    return True


def stage_library_model(
    cache_dir: Path,
    alias: str,
    mesh_dir: Path,
    geom_name: str,
    *,
    base_color: list[float] | None = None,
) -> tuple[Path, dict]:
    """Copy a cached atlas-mapped library OBJ into ``mesh_dir`` and return (obj_path, look_mat)."""
    out_dir = cache_dir / LIB_VERSION
    src_obj = out_dir / f"{alias}.obj"
    dst_obj = mesh_dir / f"{geom_name}.obj"
    if dst_obj.exists():
        dst_obj.unlink()
    shutil.copy2(src_obj, dst_obj)
    mat_doc = {
        "source": f"ARS asset library ({alias})",
        "base_color": base_color or [1.0, 1.0, 1.0],
        "metallic": 1.0,
        "roughness": 1.0,
        "base_color_texture": {"path": "textures/library_atlas_diff.jpg", "projection": "mesh"},
        "orm_texture": {"path": "textures/library_atlas_orm.jpg", "projection": "mesh"},
    }
    return dst_obj, mat_doc


if __name__ == "__main__":
    cdir = default_lib_cache_dir(Path(__file__).resolve().parents[2])
    ok = ensure_library_assets(cdir)
    print(f"ensure_library_assets({cdir}) -> {ok}")
    if ok:
        print((cdir / LIB_VERSION / "meta.json").read_text(encoding="utf-8"))
