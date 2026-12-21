"""Poly Haven CC0 1.0 asset fetcher, glTF->OBJ converter, and worn-workshop texture deriver.

All external assets are CC0 1.0 Public Domain from Poly Haven (https://polyhaven.com).
Cache resolution order (no host-specific paths in code or scene.json):
  1. explicit ``cache_dir`` argument
  2. ``ARS_WORKSHOP_CC0_CACHE`` environment variable
  3. ``ARS_CACHE_ROOT/polyhaven-workshop`` (when ``ARS_CACHE_ROOT`` is set)
  4. ``~/.cache/ars/polyhaven-workshop``
When ``offline=True`` (or network is unavailable), callers fall back cleanly to
built-in procedural assets.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HEADERS = {"User-Agent": "ARS-Workshop-Bench/3.0"}
DERIVED_VERSION = "derived_v6"

POLYHAVEN_TEXTURES: tuple[str, ...] = (
    "factory_brick",
    "concrete_floor_worn_001",
    "plywood",
    "corrugated_iron_02",
    "metal_plate_02",
    "blue_metal_plate",
    "american_walnut_veneer",
    "white_plaster_02",
    "denim_fabric_03",
)

POLYHAVEN_MODELS: tuple[str, ...] = (
    "bench_vice_01",
    "old_military_compressor",
    "metal_tool_chest",
    "metal_toolbox",
    "garden_hose_wall_mounted_01",
    "power_box_01",
    "Drill_01",
    "wooden_hammer_01",
    "cross_pein_hammer",
    "handsaw_wood",
    "rusted_hacksaw",
    "adjustable_wrench",
    "combination_wrench",
    "pliers",
    "flathead_screwdriver",
    "screwdrivers_02",
    "measuring_tape_01",
    "hand_plane_no4",
    "spray_paint_bottles",
    "lubricant_spray",
    "small_oil_can_01",
    "cleaner_tin_01",
    "cardboard_box_01",
    "plastic_crate_01",
    "wooden_broom",
    "retro_multimeter",
    # Round 3 additions replacing primitive lights, outlets, conduit, cases, bins & clutter
    "mounted_fluorescent_lights",
    "modular_electric_cables",
    "plastic_container",
    "plastic_crate_02",
    "ratchet_wrench",
    "oil_tin",
)


def default_cache_dir() -> Path:
    env = os.environ.get("ARS_WORKSHOP_CC0_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    ars_cache = os.environ.get("ARS_CACHE_ROOT")
    if ars_cache:
        return (Path(ars_cache).expanduser() / "polyhaven-workshop").resolve()
    return (Path.home() / ".cache" / "ars" / "polyhaven-workshop").resolve()


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _download(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dest)
    return dest


def _link_or_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def _ensure_texture(cache_dir: Path, tid: str, offline: bool) -> bool:
    d = cache_dir / "textures" / tid
    needed = (d / "diffuse.jpg", d / "nor_gl.jpg", d / "arm.jpg")
    if all(p.is_file() and p.stat().st_size > 0 for p in needed):
        return True
    if offline:
        return False
    d.mkdir(parents=True, exist_ok=True)
    files = _get_json(f"https://api.polyhaven.com/files/{tid}")
    for slot in ("Diffuse", "nor_gl", "arm"):
        if slot not in files:
            continue
        res = "2k" if "2k" in files[slot] else ("1k" if "1k" in files[slot] else next(iter(files[slot])))
        fmt = "jpg" if "jpg" in files[slot][res] else next(iter(files[slot][res]))
        _download(files[slot][res][fmt]["url"], d / f"{slot.lower()}.{fmt}")
    return all(p.is_file() for p in needed)


def _export_obj_mesh(mesh, out_path: Path) -> None:
    import trimesh

    out_path.write_text(
        trimesh.exchange.obj.export_obj(mesh, include_normals=True, include_texture=True, include_color=False),
        encoding="utf-8",
    )


def _export_trimesh_zup(gltf_path: Path, out_dir: Path, mid: str) -> dict:
    """Convert a Poly Haven glTF (Y-up) into Z-up OBJ(s) with canonical centering."""
    import trimesh

    scene = trimesh.load(str(gltf_path), force="scene")
    Rx = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])

    by_mat: dict[str, list[trimesh.Trimesh]] = {}
    by_node: dict[str, trimesh.Trimesh] = {}
    all_meshes: list[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node_name]
        g = scene.geometry[geom_name].copy()
        g.apply_transform(Rx @ tf)
        mat = getattr(g.visual, "material", None)
        mname = getattr(mat, "name", None) or mid
        by_mat.setdefault(mname, []).append(g)
        by_node[node_name] = g
        all_meshes.append(g)

    merged_all = trimesh.util.concatenate(all_meshes) if len(all_meshes) > 1 else all_meshes[0]
    bounds = merged_all.bounds
    cx = 0.5 * (bounds[0, 0] + bounds[1, 0])
    cy = 0.5 * (bounds[0, 1] + bounds[1, 1])
    zmin = bounds[0, 2]
    shift = np.array([-cx, -cy, -zmin], dtype=np.float64)

    if mid == "spray_paint_bottles" and "spray_paint_bottles_dirty" in by_mat:
        g = trimesh.util.concatenate(by_mat["spray_paint_bottles_dirty"])
        gb = g.bounds
        g.apply_translation([-0.5 * (gb[0, 0] + gb[1, 0]), -0.5 * (gb[0, 1] + gb[1, 1]), -gb[0, 2]])
        _export_obj_mesh(g, out_dir / "mesh.obj")
        size_m = (g.bounds[1] - g.bounds[0]).round(4).tolist()
        parts = {
            "main": {
                "obj": "mesh.obj",
                "diff": "textures/spray_paint_bottles_dirty_diff_1k.jpg",
                "arm": "textures/spray_paint_bottles_dirty_arm_1k.jpg",
                "nor": "textures/spray_paint_bottles_dirty_nor_gl_1k.jpg",
            }
        }
    elif mid == "wooden_broom" and "wooden_broom" in by_mat and "wooden_broom_bristles" in by_mat:
        parts = {}
        for pname, mkey, diff_name in (
            ("handle", "wooden_broom", "textures/wooden_broom_diff_1k.jpg"),
            ("bristles", "wooden_broom_bristles", "textures/wooden_broom_bristles_diff_1k.jpg"),
        ):
            g = trimesh.util.concatenate(by_mat[mkey])
            g.apply_translation(shift)
            fname = f"mesh_{pname}.obj"
            _export_obj_mesh(g, out_dir / fname)
            parts[pname] = {
                "obj": fname,
                "diff": diff_name,
                "arm": "textures/wooden_broom_arm_1k.jpg",
                "nor": "textures/wooden_broom_nor_gl_1k.jpg",
            }
        merged_all.apply_translation(shift)
        size_m = (merged_all.bounds[1] - merged_all.bounds[0]).round(4).tolist()
    elif mid == "mounted_fluorescent_lights":
        # Extract single twin-tube workshop fixture 'mounted_fluorescent_lights_b' split into body & glass tubes
        body_nodes = [
            g for n, g in by_node.items()
            if n.startswith("mounted_fluorescent_lights_b")
            and getattr(getattr(g.visual, "material", None), "name", "") == "mounted_fluorescent_lights"
        ]
        tube_nodes = [
            g for n, g in by_node.items()
            if n.startswith("mounted_fluorescent_lights_b")
            and getattr(getattr(g.visual, "material", None), "name", "") == "mounted_fluorescent_lights_glass"
        ]
        g_body = trimesh.util.concatenate(body_nodes) if len(body_nodes) > 1 else body_nodes[0]
        g_tubes = trimesh.util.concatenate(tube_nodes) if len(tube_nodes) > 1 else tube_nodes[0]
        g_comb = trimesh.util.concatenate([g_body, g_tubes])
        cb = g_comb.bounds
        f_shift = np.array([-0.5 * (cb[0, 0] + cb[1, 0]), -0.5 * (cb[0, 1] + cb[1, 1]), -cb[1, 2]], dtype=np.float64)
        g_body.apply_translation(f_shift)
        g_tubes.apply_translation(f_shift)
        _export_obj_mesh(g_body, out_dir / "mesh_body.obj")
        _export_obj_mesh(g_tubes, out_dir / "mesh_tubes.obj")
        size_m = (cb[1] - cb[0]).round(4).tolist()
        parts = {
            "body": {
                "obj": "mesh_body.obj",
                "diff": "textures/mounted_fluorescent_lights_diff_1k.jpg",
                "arm": "textures/mounted_fluorescent_lights_arm_1k.jpg",
                "nor": "textures/mounted_fluorescent_lights_nor_gl_1k.jpg",
            },
            "tubes": {
                "obj": "mesh_tubes.obj",
                "diff": "textures/mounted_fluorescent_lights_diff_1k.jpg",
                "arm": "textures/mounted_fluorescent_lights_arm_1k.jpg",
                "nor": "textures/mounted_fluorescent_lights_nor_gl_1k.jpg",
            },
        }
    elif mid == "modular_electric_cables":
        # Extract individual wall-mount electrical outlet, junction box, and clamped conduit runs.
        # Canonical frame: X/Z centered, back wall-mount plane at Y = 0 (geometry extends into -Y).
        parts = {}
        node_specs = (
            ("plug4x", "cable_plug_4x", "modular_electric_cables_boxes"),
            ("junction", "cable_box_3way", "modular_electric_cables_boxes"),
            ("conduit", "cable_straight_long", "modular_electric_cables"),
            ("clip", "cable_mount", "modular_electric_cables"),
        )
        for pname, nkey, tex_prefix in node_specs:
            g = by_node[nkey].copy()
            gb = g.bounds
            g.apply_translation([-0.5 * (gb[0, 0] + gb[1, 0]), -gb[1, 1], -0.5 * (gb[0, 2] + gb[1, 2])])
            fname = f"mesh_{pname}.obj"
            _export_obj_mesh(g, out_dir / fname)
            parts[pname] = {
                "obj": fname,
                "diff": f"textures/{tex_prefix}_diff_1k.jpg",
                "arm": f"textures/{tex_prefix}_arm_1k.jpg",
                "nor": f"textures/{tex_prefix}_nor_gl_1k.jpg",
            }
        size_m = [0.607, 0.042, 0.200]
    else:
        merged_all.apply_translation(shift)
        _export_obj_mesh(merged_all, out_dir / "mesh.obj")
        tex_dir = out_dir / "textures"
        texs = sorted(p.name for p in tex_dir.iterdir()) if tex_dir.is_dir() else []
        diff = next((f for f in texs if "_diff_" in f), None)
        arm = next((f for f in texs if "_arm_" in f), None)
        nor = next((f for f in texs if "_nor_gl_" in f), None)
        size_m = (merged_all.bounds[1] - merged_all.bounds[0]).round(4).tolist()
        parts = {
            "main": {
                "obj": "mesh.obj",
                "diff": f"textures/{diff}" if diff else None,
                "arm": f"textures/{arm}" if arm else None,
                "nor": f"textures/{nor}" if nor else None,
            }
        }

    meta = {
        "id": mid,
        "source": f"https://polyhaven.com/a/{mid}",
        "license": "CC0 1.0",
        "size_m": size_m,
        "parts": parts,
    }
    (out_dir / "meta_v3.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _ensure_model(cache_dir: Path, mid: str, offline: bool) -> bool:
    d = cache_dir / "models" / mid
    meta_path = d / "meta_v3.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if all((d / p["obj"]).is_file() for p in meta["parts"].values()):
            return True
    gltf_existing = list(d.glob("*.gltf")) if d.is_dir() else []
    if gltf_existing:
        _export_trimesh_zup(gltf_existing[0], d, mid)
        return True
    if offline:
        return False
    d.mkdir(parents=True, exist_ok=True)
    files = _get_json(f"https://api.polyhaven.com/files/{mid}")
    if "gltf" not in files:
        return False
    res = "1k" if "1k" in files["gltf"] else next(iter(files["gltf"]))
    ginfo = files["gltf"][res]["gltf"]
    gltf_path = d / f"{mid}_{res}.gltf"
    _download(ginfo["url"], gltf_path)
    for rel, info in ginfo.get("include", {}).items():
        _download(info["url"], d / rel)
    _export_trimesh_zup(gltf_path, d, mid)
    return True


def ensure_cc0_cache(cache_dir: Path | None = None, *, offline: bool = False) -> Path | None:
    """Ensure all CC0 Poly Haven textures and models exist in ``cache_dir``."""
    cdir = Path(cache_dir).resolve() if cache_dir is not None else default_cache_dir()
    if (cdir / DERIVED_VERSION / ".done").is_file() and (cdir / f"{DERIVED_VERSION}_atlases" / ".done").is_file():
        return cdir
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            tex_ok = list(ex.map(lambda t: _ensure_texture(cdir, t, offline), POLYHAVEN_TEXTURES))
            mod_ok = list(ex.map(lambda m: _ensure_model(cdir, m, offline), POLYHAVEN_MODELS))
        if all(tex_ok) and all(mod_ok):
            return cdir
    except Exception:
        return None
    return None


def _fbm_2d(h: int, w: int, seed: int, octaves: int = 5, base_grid: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for oct_i in range(octaves):
        g = base_grid * (2 ** oct_i)
        grid = rng.random((g, g), dtype=np.float32)
        gy = yy * (g / h)
        gx = xx * (g / w)
        y0 = np.floor(gy).astype(np.int32) % g
        x0 = np.floor(gx).astype(np.int32) % g
        y1 = (y0 + 1) % g
        x1 = (x0 + 1) % g
        fy = gy - np.floor(gy)
        fx = gx - np.floor(gx)
        fy = fy * fy * (3.0 - 2.0 * fy)
        fx = fx * fx * (3.0 - 2.0 * fx)
        v0 = grid[y0, x0] * (1.0 - fx) + grid[y0, x1] * fx
        v1 = grid[y1, x0] * (1.0 - fx) + grid[y1, x1] * fx
        acc += amp * (v0 * (1.0 - fy) + v1 * fy)
        total += amp
        amp *= 0.5
    return acc / total


def _load_rgb(path: Path, max_dim: int = 1024) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_dim:
        im = im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def _save_jpg(path: Path, arr: np.ndarray, quality: int = 90) -> None:
    u8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, quality=quality, optimize=True)


def _copy_resized(src: Path, dst: Path, max_dim: int = 1024, quality: int = 90) -> None:
    im = Image.open(src).convert("RGB")
    if max(im.size) > max_dim:
        im = im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
    im.save(dst, quality=quality, optimize=True)


def _build_derived_textures(cache_dir: Path, dst_dir: Path) -> None:
    """Compute all worn workshop textures once into ``dst_dir``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    troot = cache_dir / "textures"

    # 1. Brick wall: factory_brick warm-graded to match small_workshop dusty tan/clay brick
    brick = _load_rgb(troot / "factory_brick" / "diffuse.jpg", 1024)
    brick_g = np.power(np.clip(brick, 0.0, 1.0), 0.85)
    brick_g[..., 0] = np.clip(brick_g[..., 0] * 1.08 + 0.01, 0.0, 1.0)
    brick_g[..., 1] = np.clip(brick_g[..., 1] * 0.94 + 0.01, 0.0, 1.0)
    brick_g[..., 2] = np.clip(brick_g[..., 2] * 0.74, 0.0, 1.0)
    _save_jpg(dst_dir / "brick_albedo.jpg", brick_g, 90)
    _copy_resized(troot / "factory_brick" / "nor_gl.jpg", dst_dir / "brick_normal.jpg", 1024, 90)
    _copy_resized(troot / "factory_brick" / "arm.jpg", dst_dir / "brick_orm.jpg", 1024, 90)

    # 2. Concrete floor: bright dusty pale shop concrete + sawdust & grime scuffs
    conc = _load_rgb(troot / "concrete_floor_worn_001" / "diffuse.jpg", 1024)
    h, w, _ = conc.shape
    dust = _fbm_2d(h, w, seed=101, octaves=5, base_grid=5)
    grime = _fbm_2d(h, w, seed=202, octaves=4, base_grid=4)
    conc_l = np.power(np.clip(conc, 0.0, 1.0), 0.70) * 1.32 + 0.09
    conc_l[..., 0] *= 1.02
    conc_l[..., 1] *= 1.01
    conc_l[..., 2] *= 0.94
    sawdust_mask = np.clip((dust - 0.55) * 2.5, 0.0, 0.48)[..., None]
    sawdust_col = np.array([0.85, 0.80, 0.69], dtype=np.float32)
    conc_l = conc_l * (1.0 - sawdust_mask) + sawdust_col * sawdust_mask
    grime_mask = np.clip((grime - 0.60) * 1.6, 0.0, 0.25)[..., None]
    conc_l *= (1.0 - grime_mask * 0.42)
    _save_jpg(dst_dir / "concrete_albedo.jpg", np.clip(conc_l, 0.0, 1.0), 90)
    _copy_resized(troot / "concrete_floor_worn_001" / "nor_gl.jpg", dst_dir / "concrete_normal.jpg", 1024, 90)
    conc_arm = _load_rgb(troot / "concrete_floor_worn_001" / "arm.jpg", 1024)
    conc_arm[..., 1] = np.clip(conc_arm[..., 1] * 0.95 + sawdust_mask[..., 0] * 0.22 - grime_mask[..., 0] * 0.14, 0.45, 0.96)
    _save_jpg(dst_dir / "concrete_orm.jpg", conc_arm, 90)

    # 3. Workbench top: worn plywood + oil stains, tool scratches, sawdust dust, roughness variation
    ply = _load_rgb(troot / "plywood" / "diffuse.jpg", 1024)
    h, w, _ = ply.shape
    wear = _fbm_2d(h, w, seed=303, octaves=5, base_grid=6)
    stains = _fbm_2d(h, w, seed=404, octaves=4, base_grid=5)
    fine = _fbm_2d(h, w, seed=505, octaves=4, base_grid=20)
    wb = np.power(np.clip(ply, 0.0, 1.0), 0.88)
    wb = wb * np.array([1.10, 1.06, 0.97], dtype=np.float32) + 0.04
    oil = np.clip((stains - 0.52) * 2.3, 0.0, 0.54)
    wb *= (1.0 - oil[..., None] * 0.40)
    sd = np.clip((wear - 0.56) * 2.8, 0.0, 0.58)
    wb = wb * (1.0 - sd[..., None] * 0.50) + np.array([0.87, 0.81, 0.68], dtype=np.float32) * (sd[..., None] * 0.50)
    rng = np.random.default_rng(606)
    scratch_img = Image.new("L", (w, h), 0)
    sdraw = ImageDraw.Draw(scratch_img)
    for _ in range(220):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        ang = float(rng.uniform(0, np.pi))
        ln = float(rng.uniform(18, 130))
        x1, y1 = int(x0 + np.cos(ang) * ln), int(y0 + np.sin(ang) * ln)
        sdraw.line([(x0, y0), (x1, y1)], fill=int(rng.integers(80, 220)), width=int(rng.integers(1, 3)))
    scratches = np.asarray(scratch_img, dtype=np.float32) / 255.0
    wb = wb * (1.0 - scratches[..., None] * 0.28) + np.array([0.76, 0.67, 0.52], dtype=np.float32) * (scratches[..., None] * 0.16)
    _save_jpg(dst_dir / "workbench_albedo.jpg", np.clip(wb, 0.0, 1.0), 90)
    _copy_resized(troot / "plywood" / "nor_gl.jpg", dst_dir / "workbench_normal.jpg", 1024, 90)
    ply_arm = _load_rgb(troot / "plywood" / "arm.jpg", 1024)
    ply_arm[..., 1] = np.clip(0.56 + (fine - 0.5) * 0.20 + sd * 0.30 - oil * 0.22 + scratches * 0.18, 0.30, 0.94)
    ply_arm[..., 2] = 0.0
    _save_jpg(dst_dir / "workbench_orm.jpg", ply_arm, 90)

    # 4. Saw-blade plywood board (darker aged honey-ochre plywood)
    sb = np.power(np.clip(ply, 0.0, 1.0), 1.08) * np.array([1.02, 0.88, 0.62], dtype=np.float32)
    sb *= (0.86 + 0.24 * wear[..., None])
    _save_jpg(dst_dir / "sawboard_albedo.jpg", np.clip(sb, 0.0, 1.0), 90)

    # 5. Corrugated galvanized metal roof
    galv = _load_rgb(troot / "corrugated_iron_02" / "diffuse.jpg", 1024)
    _save_jpg(dst_dir / "galv_albedo.jpg", np.clip(galv * 1.22 + 0.05, 0.0, 1.0), 90)
    _copy_resized(troot / "corrugated_iron_02" / "nor_gl.jpg", dst_dir / "galv_normal.jpg", 1024, 90)
    _copy_resized(troot / "corrugated_iron_02" / "arm.jpg", dst_dir / "galv_orm.jpg", 1024, 90)

    # 6. Weathered industrial dark steel (bench legs, beams, rig steel frames)
    mp = _load_rgb(troot / "metal_plate_02" / "diffuse.jpg", 1024)
    _save_jpg(dst_dir / "steel_albedo.jpg", np.clip(mp * 0.98 + 0.03, 0.0, 1.0), 90)
    _copy_resized(troot / "metal_plate_02" / "nor_gl.jpg", dst_dir / "steel_normal.jpg", 1024, 90)
    _copy_resized(troot / "metal_plate_02" / "arm.jpg", dst_dir / "steel_orm.jpg", 1024, 90)

    # 7. Brushed anodised aluminium + scratched blue painted metal
    bmp = _load_rgb(troot / "blue_metal_plate" / "diffuse.jpg", 1024)
    bmp_gray = 0.299 * bmp[..., 0] + 0.587 * bmp[..., 1] + 0.114 * bmp[..., 2]
    al_col = np.clip(bmp_gray * 1.50 + 0.45, 0.0, 0.94)
    al_rgb = np.stack([al_col * 0.98, al_col * 0.99, al_col * 1.01], axis=-1)
    _save_jpg(dst_dir / "anodised_al_albedo.jpg", al_rgb, 90)
    _copy_resized(troot / "blue_metal_plate" / "nor_gl.jpg", dst_dir / "anodised_al_normal.jpg", 1024, 90)
    bmp_arm = _load_rgb(troot / "blue_metal_plate" / "arm.jpg", 1024)
    al_arm = bmp_arm.copy()
    al_arm[..., 1] = np.clip(bmp_arm[..., 1] * 0.62 + 0.14, 0.18, 0.52)
    al_arm[..., 2] = 0.92
    _save_jpg(dst_dir / "anodised_al_orm.jpg", al_arm, 90)
    _save_jpg(dst_dir / "painted_blue_albedo.jpg", np.clip(bmp * 1.25 + 0.02, 0.0, 1.0), 90)
    _save_jpg(dst_dir / "painted_blue_orm.jpg", bmp_arm, 90)
    _copy_resized(troot / "blue_metal_plate" / "nor_gl.jpg", dst_dir / "painted_blue_normal.jpg", 1024, 90)

    # 8. Oiled American walnut hardwood (rig plinths & calibration blocks)
    wal = _load_rgb(troot / "american_walnut_veneer" / "diffuse.jpg", 1024)
    _save_jpg(dst_dir / "walnut_albedo.jpg", np.clip(np.power(np.clip(wal, 0.0, 1.0), 1.15) * np.array([0.82, 0.52, 0.28], dtype=np.float32), 0.0, 1.0), 90)
    _copy_resized(troot / "american_walnut_veneer" / "nor_gl.jpg", dst_dir / "walnut_normal.jpg", 1024, 90)
    _copy_resized(troot / "american_walnut_veneer" / "arm.jpg", dst_dir / "walnut_orm.jpg", 1024, 90)

    # 9. Aged white workshop cabinets (subtle shop pencil notes & hand smudges)
    wp_tex = _load_rgb(troot / "white_plaster_02" / "diffuse.jpg", 1024)
    cab = np.clip(wp_tex * 0.40 + 0.56, 0.0, 0.96)
    cab[..., 2] = np.clip(cab[..., 2] * 0.97, 0.0, 0.95)
    cab_im = Image.fromarray(np.clip(cab * 255, 0, 255).astype(np.uint8), mode="RGB")
    cdraw = ImageDraw.Draw(cab_im)
    rng_c = np.random.default_rng(77)
    for row_i in range(9):
        y = 140 + row_i * 58
        x_start = int(rng_c.integers(90, 220))
        x_end = x_start + int(rng_c.integers(140, 380))
        pts = [(x, y + int(rng_c.integers(-7, 8))) for x in range(x_start, x_end, 14)]
        if len(pts) >= 2:
            cdraw.line(pts, fill=(162, 160, 154), width=3)
    cab_arr = np.asarray(cab_im, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:cab_arr.shape[0], 0:cab_arr.shape[1]].astype(np.float32)
    smudge = np.exp(-(((xx / cab_arr.shape[1] - 0.78) / 0.16) ** 2 + ((yy / cab_arr.shape[0] - 0.78) / 0.18) ** 2))
    cab_arr *= (1.0 - 0.10 * smudge[..., None])
    _save_jpg(dst_dir / "cabinet_albedo.jpg", np.clip(cab_arr, 0.0, 1.0), 90)
    _copy_resized(troot / "white_plaster_02" / "nor_gl.jpg", dst_dir / "cabinet_normal.jpg", 1024, 90)
    wp_arm = _load_rgb(troot / "white_plaster_02" / "arm.jpg", 1024)
    cab_arm = wp_arm.copy()
    cab_arm[..., 1] = np.clip(wp_arm[..., 1] * 0.45 + 0.28 - 0.10 * smudge, 0.25, 0.72)
    cab_arm[..., 2] = 0.0
    _save_jpg(dst_dir / "cabinet_orm.jpg", cab_arm, 90)

    # 10. Right-bay warm cream-ochre painted tool wall
    tw = np.clip(wp_tex * 0.44 + 0.52, 0.0, 0.98)
    tw[..., 0] = np.clip(tw[..., 0] * 1.02, 0.0, 0.96)
    tw[..., 1] = np.clip(tw[..., 1] * 0.96, 0.0, 0.92)
    tw[..., 2] = np.clip(tw[..., 2] * 0.76, 0.0, 0.78)
    _save_jpg(dst_dir / "toolboard_albedo.jpg", tw, 90)

    # 11. Foreground dusty slate-blue poly tarp heavily dusted with white sawdust
    denim = _load_rgb(troot / "denim_fabric_03" / "diffuse.jpg", 1024)
    h, w, _ = denim.shape
    t_dust = _fbm_2d(h, w, seed=808, octaves=6, base_grid=7)
    t_dust2 = _fbm_2d(h, w, seed=909, octaves=5, base_grid=16)
    tarp = np.stack([
        np.clip(denim[..., 0] * 0.42 + 0.05, 0.0, 1.0),
        np.clip(denim[..., 1] * 0.58 + 0.10, 0.0, 1.0),
        np.clip(denim[..., 2] * 0.88 + 0.19, 0.0, 1.0),
    ], axis=-1)
    sd_t = np.clip((t_dust * 0.6 + t_dust2 * 0.4 - 0.43) * 2.6, 0.0, 0.74)[..., None]
    tarp = tarp * (1.0 - sd_t) + np.array([0.80, 0.79, 0.75], dtype=np.float32) * sd_t
    _save_jpg(dst_dir / "tarp_albedo.jpg", np.clip(tarp, 0.0, 1.0), 90)
    _copy_resized(troot / "denim_fabric_03" / "nor_gl.jpg", dst_dir / "tarp_normal.jpg", 1024, 90)
    t_arm = _load_rgb(troot / "denim_fabric_03" / "arm.jpg", 1024)
    t_arm[..., 1] = np.clip(0.45 + sd_t[..., 0] * 0.46, 0.35, 0.94)
    t_arm[..., 2] = 0.0
    _save_jpg(dst_dir / "tarp_orm.jpg", t_arm, 90)

    # 12. Color-graded model textures (red & blue compressors, blue hose, red toolbox, black case, yellow crate)
    mroot = cache_dir / "models"
    comp_diff = _load_rgb(mroot / "old_military_compressor" / "textures" / "old_military_compressor_diff_1k.jpg", 1024)
    lum = 0.299 * comp_diff[..., 0] + 0.587 * comp_diff[..., 1] + 0.114 * comp_diff[..., 2]
    sat = comp_diff.max(axis=-1) - comp_diff.min(axis=-1)
    is_tank = np.clip((lum - 0.34) * 3.2, 0.0, 1.0) * np.clip((0.35 - sat) * 4.0 + 0.5, 0.0, 1.0)
    is_tank3 = is_tank[..., None]
    red_tint = np.stack([lum * 1.15, lum * 0.24, lum * 0.18], axis=-1)
    _save_jpg(dst_dir / "compressor_red_diff.jpg", np.clip(comp_diff * (1.0 - is_tank3 * 0.88) + red_tint * (is_tank3 * 0.88), 0.0, 1.0), 90)
    blue_tint = np.stack([lum * 0.16, lum * 0.44, lum * 0.96], axis=-1)
    _save_jpg(dst_dir / "compressor_blue_diff.jpg", np.clip(comp_diff * (1.0 - is_tank3 * 0.90) + blue_tint * (is_tank3 * 0.90), 0.0, 1.0), 90)

    hose_diff = _load_rgb(mroot / "garden_hose_wall_mounted_01" / "textures" / "garden_hose_wall_mounted_01_diff_1k.jpg", 1024)
    is_green = np.clip((hose_diff[..., 1] - hose_diff[..., 0] * 0.95) * 4.5, 0.0, 1.0)[..., None]
    hlum = 0.299 * hose_diff[..., 0] + 0.587 * hose_diff[..., 1] + 0.114 * hose_diff[..., 2]
    hose_blue = hose_diff * (1.0 - is_green * 0.92) + np.stack([hlum * 0.14, hlum * 0.38, hlum * 1.25], axis=-1) * (is_green * 0.92)
    _save_jpg(dst_dir / "hose_blue_diff.jpg", np.clip(hose_blue, 0.0, 1.0), 90)

    tb_diff = _load_rgb(mroot / "metal_toolbox" / "textures" / "metal_toolbox_diff_1k.jpg", 1024)
    tlum = 0.299 * tb_diff[..., 0] + 0.587 * tb_diff[..., 1] + 0.114 * tb_diff[..., 2]
    is_paint = np.clip((tb_diff[..., 1] - tb_diff[..., 0] * 0.85) * 4.0 + 0.35, 0.0, 1.0)[..., None]
    tb_red = tb_diff * (1.0 - is_paint * 0.85) + np.stack([tlum * 1.35, tlum * 0.20, tlum * 0.15], axis=-1) * (is_paint * 0.85)
    _save_jpg(dst_dir / "toolbox_red_diff.jpg", np.clip(tb_red, 0.0, 1.0), 90)

    # Charcoal-black re-graded plastic_container for stacked power-tool cases under miter saw
    pc_diff = _load_rgb(mroot / "plastic_container" / "textures" / "plastic_container_diff_1k.jpg", 1024)
    pc_lum = 0.299 * pc_diff[..., 0] + 0.587 * pc_diff[..., 1] + 0.114 * pc_diff[..., 2]
    pc_blk = np.stack([pc_lum * 0.22 + 0.03, pc_lum * 0.23 + 0.03, pc_lum * 0.25 + 0.035], axis=-1)
    _save_jpg(dst_dir / "case_black_diff.jpg", np.clip(pc_blk, 0.0, 1.0), 90)

    # Dusty yellow workshop crate (plastic_crate_02) for top-of-cabinet parts bin
    cr_diff = _load_rgb(mroot / "plastic_crate_02" / "textures" / "plastic_crate_02_diff_1k.jpg", 1024)
    cr_lum = 0.299 * cr_diff[..., 0] + 0.587 * cr_diff[..., 1] + 0.114 * cr_diff[..., 2]
    cr_yel = np.stack([cr_lum * 1.25 + 0.10, cr_lum * 0.95 + 0.05, cr_lum * 0.16], axis=-1)
    _save_jpg(dst_dir / "crate_yellow_diff.jpg", np.clip(cr_yel, 0.0, 1.0), 90)

    # 13. Radial-brushed weathered circular saw blade steel texture (matching aged blades in reference.jpg)
    sz = 512
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    dx = (xx - sz * 0.5) / (sz * 0.48)
    dy = (yy - sz * 0.5) / (sz * 0.48)
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    patina = _fbm_2d(sz, sz, seed=717, octaves=5, base_grid=6)
    rings = 0.5 + 0.5 * np.sin(rr * 190.0 + patina * 4.0)
    # Aged steel body with darker oxidized/oiled inner ring and dark carbide outer teeth band
    base_v = 0.34 + 0.12 * rings + 0.08 * np.cos(ang * 2.0) - 0.14 * np.clip((rr - 0.86) * 8.0, 0.0, 1.0)
    base_v *= (0.78 + 0.34 * patina)
    # Subtle warm rust & resin pitch stains near rim and arbor
    rust = np.clip((patina - 0.56) * 2.6, 0.0, 0.65)
    saw_rgb = np.stack([
        base_v * (1.0 - 0.25 * rust) + 0.34 * rust,
        base_v * (1.0 - 0.42 * rust) + 0.21 * rust,
        base_v * (1.0 - 0.58 * rust) + 0.12 * rust,
    ], axis=-1)
    # Stamped expansion-slot ring accent
    ring_band = np.exp(-((rr - 0.58) / 0.015) ** 2)
    saw_rgb *= (1.0 - 0.28 * ring_band[..., None])
    _save_jpg(dst_dir / "sawblade_albedo.jpg", np.clip(saw_rgb, 0.0, 1.0), 90)
    saw_orm = np.stack([
        np.full((sz, sz), 0.90, dtype=np.float32),
        np.clip(0.32 + 0.24 * rust + 0.12 * (1.0 - rings), 0.20, 0.78),
        np.clip(0.92 - 0.45 * rust, 0.30, 0.96),
    ], axis=-1)
    _save_jpg(dst_dir / "sawblade_orm.jpg", saw_orm, 90)
    _copy_resized(troot / "metal_plate_02" / "nor_gl.jpg", dst_dir / "sawblade_normal.jpg", 512, 90)

    # 14. Engraved angle protractor dial for DC vs PID dyno stand (with crisp degree labels)
    dial = Image.new("RGB", (512, 512), (218, 214, 202))
    dd = ImageDraw.Draw(dial)
    cx, cy = 256, 256
    dd.ellipse([14, 14, 498, 498], fill=(226, 222, 210), outline=(42, 45, 49), width=10)
    dd.ellipse([48, 48, 464, 464], outline=(90, 94, 98), width=3)
    dd.ellipse([136, 136, 376, 376], outline=(140, 138, 130), width=2)
    for deg in range(0, 360, 5):
        a = np.radians(deg)
        r_out = 228
        r_in = 190 if deg % 30 == 0 else (204 if deg % 15 == 0 else 214)
        w_line = 5 if deg % 30 == 0 else (3 if deg % 15 == 0 else 2)
        col = (182, 42, 28) if deg in (0, 90, 180, 270) else (42, 45, 50)
        dd.line(
            [(cx + r_in * np.cos(a), cy + r_in * np.sin(a)),
             (cx + r_out * np.cos(a), cy + r_out * np.sin(a))],
            fill=col,
            width=w_line,
        )
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    # Mark 0 deg (bottom), 30, 60, 90 deg (right), 120, 150, 180
    for deg_lbl, img_deg in (("0", 90), ("30", 60), ("60", 30), ("90", 0), ("120", 330), ("-90", 180)):
        a = np.radians(img_deg)
        tx = cx + 158 * np.cos(a) - 12
        ty = cy + 158 * np.sin(a) - 11
        dd.text((tx, ty), deg_lbl, fill=(38, 40, 44), font=font)
    dial.save(dst_dir / "dyno_dial_albedo.jpg", quality=92)

    # 15. Etched stainless machinist steel ruler texture (mm/cm graduations)
    rw, rh = 512, 128
    rule = Image.new("RGB", (rw, rh), (192, 196, 200))
    rd = ImageDraw.Draw(rule)
    for x in range(16, rw - 16, 4):
        idx = (x - 16) // 4
        t_len = 34 if idx % 10 == 0 else (24 if idx % 5 == 0 else 15)
        w_t = 2 if idx % 10 == 0 else 1
        rd.line([(x, 0), (x, t_len)], fill=(28, 30, 34), width=w_t)
        rd.line([(x, rh - 1), (x, rh - 1 - int(t_len * 0.75))], fill=(38, 40, 44), width=w_t)
    rule.save(dst_dir / "machinist_rule_albedo.jpg", quality=92)

    (dst_dir / ".done").write_text("ok\n", encoding="utf-8")


def materialize_cc0_textures(cache_dir: Path, tex_dir: Path) -> None:
    """Copy/hardlink cached derived workshop textures into ``tex_dir`` (builds cache once)."""
    derived_cache = cache_dir / DERIVED_VERSION
    if not (derived_cache / ".done").is_file():
        _build_derived_textures(cache_dir, derived_cache)
    tex_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(derived_cache.glob("*.jpg")):
        _link_or_copy(p, tex_dir / p.name)


# Three compact PBR texture atlases packing all 35 CC0 model slots into just 3 OVRTX materials!
# Format: atlas_name -> (grid, cell_px, [(alias, mid, part, diff_override_in_derived_or_None), ...])
ATLAS_SPECS: dict[str, tuple[int, int, list[tuple[str, str, str, str | None]]]] = {
    "atlas_hero": (4, 512, [
        ("cc0_comp_red", "old_military_compressor", "main", "compressor_red_diff.jpg"),
        ("cc0_comp_blue", "old_military_compressor", "main", "compressor_blue_diff.jpg"),
        ("cc0_bench_vice", "bench_vice_01", "main", None),
        ("cc0_tool_chest", "metal_tool_chest", "main", None),
        ("cc0_toolbox_red", "metal_toolbox", "main", "toolbox_red_diff.jpg"),
        ("cc0_hose_blue", "garden_hose_wall_mounted_01", "main", "hose_blue_diff.jpg"),
        ("cc0_power_box", "power_box_01", "main", None),
        ("cc0_drill", "Drill_01", "main", None),
        ("cc0_hand_plane", "hand_plane_no4", "main", None),
        ("cc0_multimeter", "retro_multimeter", "main", None),
        ("cc0_top_box", "cardboard_box_01", "main", None),
        ("cc0_top_crate", "plastic_crate_01", "main", None),
        ("cc0_broom_handle", "wooden_broom", "handle", None),
        ("cc0_broom_bristles", "wooden_broom", "bristles", None),
        ("cc0_oil_can", "small_oil_can_01", "main", None),
        ("cc0_cleaner_tin", "cleaner_tin_01", "main", None),
    ]),
    "atlas_tools": (4, 512, [
        ("cc0_hammer_1", "wooden_hammer_01", "main", None),
        ("cc0_hammer_2", "cross_pein_hammer", "main", None),
        ("cc0_handsaw", "handsaw_wood", "main", None),
        ("cc0_hacksaw", "rusted_hacksaw", "main", None),
        ("cc0_wrench_adj", "adjustable_wrench", "main", None),
        ("cc0_wrench_bench", "combination_wrench", "main", None),
        ("cc0_pliers_wall", "pliers", "main", None),
        ("cc0_pliers_bench", "pliers", "main", None),
        ("cc0_screwdriver", "flathead_screwdriver", "main", None),
        ("cc0_screwdrivers", "screwdrivers_02", "main", None),
        ("cc0_tape_measure", "measuring_tape_01", "main", None),
        ("cc0_spray_can", "spray_paint_bottles", "main", None),
        ("cc0_lube_can", "lubricant_spray", "main", None),
        ("cc0_fluor_body", "mounted_fluorescent_lights", "body", None),
        ("cc0_elec_plug", "modular_electric_cables", "plug4x", None),
        ("cc0_elec_conduit", "modular_electric_cables", "conduit", None),
    ]),
    "atlas_shop": (2, 512, [
        ("cc0_tool_case", "plastic_container", "main", "case_black_diff.jpg"),
        ("cc0_top_bin_yel", "plastic_crate_02", "main", "crate_yellow_diff.jpg"),
        ("cc0_ratchet", "ratchet_wrench", "main", None),
        ("cc0_oil_tin", "oil_tin", "main", None),
    ]),
}


def _remap_obj_uvs(src_obj: Path, dst_obj: Path, col: int, row: int, grid: int = 4) -> None:
    """Copy OBJ remapping ``vt u v`` into cell ``(col, row)`` of a ``grid x grid`` texture atlas."""
    u0 = col / grid
    v0 = (grid - 1 - row) / grid
    scale = 1.0 / grid
    pad = 0.004
    out_lines = []
    for line in src_obj.read_text(encoding="utf-8").splitlines():
        if line.startswith("vt "):
            parts = line.split()
            u = float(parts[1]) % 1.0
            v = float(parts[2]) % 1.0
            u = pad + u * (1.0 - 2.0 * pad)
            v = pad + v * (1.0 - 2.0 * pad)
            out_lines.append(f"vt {u0 + u * scale:.6f} {v0 + v * scale:.6f}")
        else:
            out_lines.append(line)
    dst_obj.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _ensure_atlases(cache_dir: Path) -> Path:
    """Build (once) the compact PBR texture atlases and UV-remapped OBJs inside cache."""
    atlas_dir = cache_dir / f"{DERIVED_VERSION}_atlases"
    if (atlas_dir / ".done").is_file():
        return atlas_dir
    atlas_dir.mkdir(parents=True, exist_ok=True)
    derived_cache = cache_dir / DERIVED_VERSION
    if not (derived_cache / ".done").is_file():
        _build_derived_textures(cache_dir, derived_cache)

    mroot = cache_dir / "models"
    for atlas_name, (grid, cell, slots) in ATLAS_SPECS.items():
        full = cell * grid
        img_diff = Image.new("RGB", (full, full), (128, 128, 128))
        img_arm = Image.new("RGB", (full, full), (255, 160, 0))
        img_nor = Image.new("RGB", (full, full), (128, 128, 255))
        for idx, (alias, mid, part, diff_ov) in enumerate(slots):
            col, row = idx % grid, idx // grid
            x0, y0 = col * cell, row * cell
            d = mroot / mid
            meta = json.loads((d / "meta_v3.json").read_text(encoding="utf-8"))
            pinfo = meta["parts"][part]
            diff_src = (derived_cache / diff_ov) if diff_ov else (d / pinfo["diff"])
            if diff_src.is_file():
                img_diff.paste(Image.open(diff_src).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0))
            if pinfo.get("arm") and (d / pinfo["arm"]).is_file():
                img_arm.paste(Image.open(d / pinfo["arm"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0))
            if pinfo.get("nor") and (d / pinfo["nor"]).is_file():
                img_nor.paste(Image.open(d / pinfo["nor"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x0, y0))
            src_obj = d / pinfo["obj"]
            _remap_obj_uvs(src_obj, atlas_dir / f"{alias}.obj", col, row, grid)
        img_diff.save(atlas_dir / f"{atlas_name}_diff.jpg", quality=90, optimize=True)
        img_arm.save(atlas_dir / f"{atlas_name}_arm.jpg", quality=90, optimize=True)
        img_nor.save(atlas_dir / f"{atlas_name}_nor.jpg", quality=90, optimize=True)

    # Also copy auxiliary non-atlased parts that share an existing slot's texture or use flat emissive material
    # 1. fluorescent glass tubes (flat emissive material)
    _link_or_copy(mroot / "mounted_fluorescent_lights" / "mesh_tubes.obj", atlas_dir / "cc0_fluor_tubes.obj")
    # 2. modular_electric_cables junction box shares cc0_elec_plug's cell (index 14 in atlas_tools: col=2, row=3)
    _remap_obj_uvs(mroot / "modular_electric_cables" / "mesh_junction.obj", atlas_dir / "cc0_elec_junction.obj", 2, 3, 4)
    # 3. modular_electric_cables clip shares cc0_elec_conduit's cell (index 15 in atlas_tools: col=3, row=3)
    _remap_obj_uvs(mroot / "modular_electric_cables" / "mesh_clip.obj", atlas_dir / "cc0_elec_clip.obj", 3, 3, 4)

    (atlas_dir / ".done").write_text("ok\n", encoding="utf-8")
    return atlas_dir


def stage_model(
    cache_dir: Path,
    mid: str,
    mesh_dir: Path,
    tex_dir: Path,
    *,
    part: str = "main",
    alias: str | None = None,
    diff_override: str | None = None,
    base_color: list[float] | None = None,
) -> tuple[Path, dict]:
    """Stage a UV-remapped CC0 model OBJ referencing its shared PBR texture atlas."""
    atlas_dir = _ensure_atlases(cache_dir)
    tag = alias or (f"{mid}_{part}" if part != "main" else mid)

    if tag == "cc0_fluor_tubes":
        obj_dst = mesh_dir / f"{tag}.obj"
        _link_or_copy(atlas_dir / f"{tag}.obj", obj_dst)
        return obj_dst, {
            "source": "Poly Haven CC0 1.0 mounted_fluorescent_lights emissive tubes (~5600K)",
            "base_color": [0.95, 0.98, 1.0],
            "metallic": 0.0,
            "roughness": 0.14,
            "emission_color": [0.92, 0.96, 1.0],
            "emission_strength": 0.020,
        }

    atlas_name = None
    if tag in ("cc0_elec_junction", "cc0_elec_clip"):
        atlas_name = "atlas_tools"
    else:
        for aname, (_g, _c, slots) in ATLAS_SPECS.items():
            if any(s[0] == tag for s in slots):
                atlas_name = aname
                break
    assert atlas_name is not None, f"Model alias {tag!r} missing from ATLAS_SPECS"

    obj_dst = mesh_dir / f"{tag}.obj"
    _link_or_copy(atlas_dir / f"{tag}.obj", obj_dst)
    for suf in ("diff", "arm", "nor"):
        tname = f"{atlas_name}_{suf}.jpg"
        if not (tex_dir / tname).is_file():
            _link_or_copy(atlas_dir / tname, tex_dir / tname)

    mat: dict = {
        "source": f"Poly Haven CC0 1.0 packed atlas ({atlas_name})",
        "base_color": base_color or [1.0, 1.0, 1.0],
        "metallic": 1.0,
        "roughness": 1.0,
        "base_color_texture": {"path": f"textures/{atlas_name}_diff.jpg", "projection": "mesh"},
        "orm_texture": {"path": f"textures/{atlas_name}_arm.jpg", "projection": "mesh"},
        "normal_texture": {"path": f"textures/{atlas_name}_nor.jpg", "projection": "mesh"},
    }
    return obj_dst, mat
