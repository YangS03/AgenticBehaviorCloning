"""Stage dexterous-hand factory 3D models from the local ARS asset library (Apache-2.0 / CC-BY-4.0).

Source priority:
  1. Local ARS asset library (`ARS_ASSET_LIBRARY_ROOT`),
     read via `catalogue/index.json` (only permissive Apache-2.0 / CC-BY-4.0 models; zero NC).
  2. External Poly Haven CC0 (`cc0_assets.py`) for factory surfaces & PBR textures.
  3. Headless Blender 4.5 LTS (`blender_models.py`) for all custom factory fixtures and active parts.

Each selected library GLB is converted once into a canonical Z-up OBJ (XY-centered,
min-Z = 0) and packed into one 2048x2048 4x4 PBR texture atlas (`library_atlas_{diff,orm}.jpg`).
On a plain GitHub clone without the local asset library, `ensure_library_assets()` returns
`False` cleanly and `build_assets.py` falls back to Blender / offline meshes with zero
host-only paths in `scene.json`.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

LIB_VERSION = "dexhand_factory_lib_v4"

# 12 visually inspected permissive-licence models (packed into a 4x4 atlas, 512 px/cell -> 2048x2048)
# Each entry: (alias, catalogue_name, source, license, max_faces)
LIBRARY_MODELS: tuple[tuple[str, str, str, str, int], ...] = (
    ("lib_bench_wood", "ds_R398_01", "usdcraft", "Apache-2.0", 6000),
    ("lib_bench_lab", "ds_R398_03", "usdcraft", "Apache-2.0", 6000),
    ("lib_bench_esd", "ds_R398_05", "usdcraft", "Apache-2.0", 6000),
    ("lib_bench_red", "ds_R398_06", "usdcraft", "Apache-2.0", 6000),
    ("lib_parts_tray", "ds_R494_07", "usdcraft", "Apache-2.0", 4000),
    ("lib_toolbox", "ds_R282_08", "usdcraft", "Apache-2.0", 5000),
    ("lib_caliper", "ds_R814_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_shop_stool", "ds_R744_07", "usdcraft", "Apache-2.0", 5000),
    ("lib_wall_cabinet", "ds_R021_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_base_cabinet", "ds_R020_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_black_crate", "ds_R416_03", "usdcraft", "Apache-2.0", 5000),
    ("lib_junction_box", "ds_R461_08", "usdcraft", "Apache-2.0", 4000),
    ("lib_pallet", "ds_R408_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_tool_cart", "ds_R391_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_tool_chest", "ds_R283_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_cnc", "ds_R376_01", "usdcraft", "Apache-2.0", 6000),
    ("lib_lathe", "ds_R378_06", "usdcraft", "Apache-2.0", 6000),
    ("lib_drill_press", "ds_R377_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_welding_cart", "ds_R394_01", "usdcraft", "Apache-2.0", 5000),
    ("lib_steel_drum", "ds_R417_03", "usdcraft", "Apache-2.0", 4000),
    ("lib_cable_reel", "ds_R879_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_cable_tray", "ds_R403_01", "usdcraft", "Apache-2.0", 4000),
    ("lib_parts_bin", "ds_R392_01", "usdcraft", "Apache-2.0", 3000),
    ("lib_heavy_shelf", "ds_R413_06", "usdcraft", "Apache-2.0", 6000),
    ("lib_bench_vise", "ds_R849_06", "usdcraft", "Apache-2.0", 4000),
    ("lib_wrench", "ds_R262_01", "usdcraft", "Apache-2.0", 3000),
    ("lib_multimeter", "ds_R225_02", "usdcraft", "Apache-2.0", 4000),
    ("lib_screwdriver", "ds_R264_01", "usdcraft", "Apache-2.0", 3000),
    ("lib_barrier_fence", "barrier_fence_metal_a02", "simready", "CC-BY-4.0", 4000),
    ("lib_conveyor", "ds_R379_03", "usdcraft", "Apache-2.0", 5000),
)


def default_library_root() -> Path | None:
    env = os.environ.get("ARS_ASSET_LIBRARY_ROOT")
    if env:
        p = Path(env)
        return p if (p / "catalogue" / "index.json").is_file() else None
    return None


def default_lib_cache_dir(repo_root: Path) -> Path:
    env = os.environ.get("ARS_DEXHAND_LIB_CACHE")
    if env:
        return Path(env)
    ars_cache = os.environ.get("ARS_CACHE_ROOT")
    if ars_cache:
        return Path(ars_cache) / "dexhand-factory-lib"
    return Path.home() / ".cache" / "ars-dexhand-factory-lib"


def _srgb_from_factor(val) -> tuple[int, int, int]:
    arr = np.asarray(val, dtype=np.float64).ravel()[:3]
    if arr.size < 3:
        return (180, 180, 180)
    c = np.clip(arr / 255.0 if np.max(arr) > 1.5 else arr, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    rgb = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0)
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _extract_material_props(mat):
    diff_img = None
    mr_img = None
    rgb = (185, 185, 185)
    rough = 0.55
    metal = 0.05
    if mat is None:
        return diff_img, mr_img, rgb, rough, metal
    tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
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
    lines = ["# ARS dexhand-factory library asset (Z-up, atlas UV)\n"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in verts)
    lines.extend(f"vt {u:.5f} {v:.5f}\n" for u, v in uvs)
    lines.extend(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n" for nx, ny, nz in vn)
    lines.extend(
        f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n"
        for a, b, c in faces
    )
    path.write_text("".join(lines), encoding="utf-8")


def _convert_glb_to_atlas_cell(glb_path: Path, cell_px: int, col: int, row: int, grid: int, max_faces: int):
    import trimesh

    scene = trimesh.load(str(glb_path), force="scene")
    Rx = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
    parts = []
    for node_name in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node_name]
        g = scene.geometry[geom_name].copy()
        g.apply_transform(Rx @ tf)
        parts.append((g, getattr(g.visual, "material", None)))

    all_v = np.vstack([p[0].vertices for p in parts])
    bmin, bmax = all_v.min(axis=0), all_v.max(axis=0)
    shift = np.array([-0.5 * (bmin[0] + bmax[0]), -0.5 * (bmin[1] + bmax[1]), -bmin[2]], dtype=np.float64)
    size_m = (bmax - bmin).round(4).tolist()

    textured_parts = []
    for g, mat in parts:
        diff_img, mr_img, rgb, rough, metal = _extract_material_props(mat)
        has_uv = hasattr(g.visual, "uv") and g.visual.uv is not None and len(g.visual.uv) == len(g.vertices)
        textured_parts.append((g, diff_img, mr_img, rgb, rough, metal, has_uv))

    tex_indices = [i for i, p in enumerate(textured_parts) if p[1] is not None and p[6]]
    cell_diff = Image.new("RGB", (cell_px, cell_px), (180, 180, 180))
    cell_orm = Image.new("RGB", (cell_px, cell_px), (255, int(0.55 * 255), 0))
    verts_list, uvs_list, faces_list = [], [], []
    v_offset = 0

    if len(tex_indices) == len(textured_parts) and len(tex_indices) > 0:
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
                orm_arr[..., 0] = 255
                orm_arr[..., 1] = mr_arr[..., 1]
                orm_arr[..., 2] = mr_arr[..., 2]
                cell_orm.paste(Image.fromarray(orm_arr), (sc_col * sub_px, sc_row * sub_px))
            else:
                cell_orm.paste(Image.new("RGB", (sub_px, sub_px), (255, int(rough * 255), int(metal * 255))), (sc_col * sub_px, sc_row * sub_px))
            if hasattr(g.visual, "uv") and g.visual.uv is not None and len(g.visual.uv) == len(g.vertices):
                uv = np.mod(np.asarray(g.visual.uv, dtype=np.float64), 1.0)
            else:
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
        sw_grid = 6
        sw_px = cell_px // sw_grid
        per_part_cap = max(800, max_faces // max(1, min(len(textured_parts), 8)))
        for idx, (g, diff_img, mr_img, rgb, rough, metal, has_uv) in enumerate(textured_parts):
            g = _decimate_if_huge(g, per_part_cap)
            slot = idx % (sw_grid * sw_grid)
            sc_col, sc_row = slot % sw_grid, slot // sw_grid
            if diff_img is not None:
                cell_diff.paste(diff_img.resize((sw_px, sw_px), Image.Resampling.BILINEAR), (sc_col * sw_px, sc_row * sw_px))
            else:
                cell_diff.paste(Image.new("RGB", (sw_px, sw_px), rgb), (sc_col * sw_px, sc_row * sw_px))
            cell_orm.paste(Image.new("RGB", (sw_px, sw_px), (255, int(rough * 255), int(metal * 255))), (sc_col * sw_px, sc_row * sw_px))
            u_c = (sc_col + 0.5) / sw_grid
            v_c = 1.0 - (sc_row + 0.5) / sw_grid
            uv_sub = np.tile(np.array([[u_c, v_c]]), (len(g.vertices), 1))
            verts_list.append(np.asarray(g.vertices, dtype=np.float64) + shift)
            uvs_list.append(uv_sub)
            faces_list.append(np.asarray(g.faces, dtype=np.int32) + v_offset)
            v_offset += len(g.vertices)

    verts = np.vstack(verts_list)
    uvs_local = np.vstack(uvs_list)
    faces = np.vstack(faces_list)
    pad = 0.004
    u_atlas = (col + pad + uvs_local[:, 0] * (1.0 - 2.0 * pad)) / grid
    v_atlas = 1.0 - (row + pad + (1.0 - uvs_local[:, 1]) * (1.0 - 2.0 * pad)) / grid
    return verts, np.stack([u_atlas, v_atlas], axis=1), faces, cell_diff, cell_orm, size_m


def ensure_library_assets(cache_dir: Path, *, offline: bool = False) -> bool:
    """Build (once) canonical Z-up OBJs + 2048x2048 PBR atlas for our 12 factory library models."""
    cache_dir = Path(cache_dir)
    stamp = cache_dir / f".{LIB_VERSION}"
    meta_path = cache_dir / "library_meta.json"
    if stamp.is_file() and meta_path.is_file() and (cache_dir / "library_atlas_diff.jpg").is_file():
        return True
    if offline:
        return False
    root = default_library_root()
    if root is None:
        return False
    idx_path = root / "catalogue" / "index.json"
    if not idx_path.is_file():
        return False

    index = json.loads(idx_path.read_text(encoding="utf-8"))
    entries = index.get("entries", index) if isinstance(index, dict) else index
    by_name = {e.get("name"): e for e in entries if isinstance(e, dict) and e.get("name")}

    cache_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = cache_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    grid = 6
    cell_px = 384
    atlas_diff = Image.new("RGB", (grid * cell_px, grid * cell_px), (180, 180, 180))
    atlas_orm = Image.new("RGB", (grid * cell_px, grid * cell_px), (255, int(0.55 * 255), 0))
    meta = {}

    for slot, (alias, cat_name, src, lic, max_faces) in enumerate(LIBRARY_MODELS):
        rec = by_name.get(cat_name)
        if not rec:
            return False
        glb = Path((rec.get("outputs") or {}).get("glb", ""))
        if not glb.is_file():
            glb = root / str(glb)
        if not glb.is_file():
            return False
        col, row = slot % grid, slot // grid
        verts, uvs, faces, c_diff, c_orm, size_m = _convert_glb_to_atlas_cell(glb, cell_px, col, row, grid, max_faces)
        _write_obj_with_uv(obj_dir / f"{alias}.obj", verts, uvs, faces)
        atlas_diff.paste(c_diff, (col * cell_px, row * cell_px))
        atlas_orm.paste(c_orm, (col * cell_px, row * cell_px))
        meta[alias] = {"catalogue": cat_name, "source": src, "license": lic, "size_m": size_m}

    # Gentle industrial contrast curve so white/light-grey furniture albedos don't blow out under sunlit skylights
    _arr = np.asarray(atlas_diff, dtype=np.float32) / 255.0
    _arr = np.clip((_arr ** 1.24) * 0.88, 0.0, 1.0)
    Image.fromarray((_arr * 255.0).astype(np.uint8), mode="RGB").save(cache_dir / "library_atlas_diff.jpg", quality=92)
    atlas_orm.save(cache_dir / "library_atlas_orm.jpg", quality=92)
    flat_n = Image.new("RGB", (64, 64), (128, 128, 255))
    flat_n.save(cache_dir / "library_atlas_normal.jpg", quality=90)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    stamp.write_text("ok\n", encoding="utf-8")
    return True


def stage_library_textures(cache_dir: Path, tex_dir: Path) -> None:
    tex_dir.mkdir(parents=True, exist_ok=True)
    for stem in ("library_atlas_diff.jpg", "library_atlas_orm.jpg", "library_atlas_normal.jpg"):
        src = Path(cache_dir) / stem
        dst = tex_dir / stem
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)


def load_library_meta(cache_dir: Path) -> dict:
    p = Path(cache_dir) / "library_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def stage_library_model(cache_dir: Path, alias: str, mesh_dir: Path, *, base_color: list[float] | None = None) -> tuple[Path, dict]:
    src = Path(cache_dir) / "obj" / f"{alias}.obj"
    dst = Path(mesh_dir) / f"{alias}.obj"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    mat = {
        "source": f"ARS Asset Library ({alias}, Apache-2.0 / CC-BY-4.0)",
        "base_color": base_color if base_color is not None else [1.0, 1.0, 1.0],
        "metallic": 1.0,
        "roughness": 1.0,
        "base_color_texture": {"path": "textures/library_atlas_diff.jpg", "projection": "mesh"},
        "orm_texture": {"path": "textures/library_atlas_orm.jpg", "projection": "mesh"},
        "normal_texture": {"path": "textures/library_atlas_normal.jpg", "projection": "mesh"},
    }
    return dst, mat
