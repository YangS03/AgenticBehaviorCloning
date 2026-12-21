"""Poly Haven CC0 1.0 factory texture fetcher and derived industrial epoxy floor generator.

All external textures are CC0 1.0 Public Domain from Poly Haven (https://polyhaven.com).
Cache resolution order (zero host-specific paths in code or scene.json):
  1. explicit ``cache_dir`` argument
  2. ``ARS_DEXHAND_CC0_CACHE`` environment variable
  3. ``ARS_CACHE_ROOT/polyhaven-dexhand-factory``
  4. ``~/.cache/ars/polyhaven-dexhand-factory``
When ``offline=True`` (or network is unavailable), callers fall back cleanly to
built-in procedural PBR textures.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HEADERS = {"User-Agent": "ARS-DexHand-Factory/1.0"}
DERIVED_VERSION = "factory_tex_v3"

POLYHAVEN_TEXTURES: tuple[str, ...] = (
    "concrete_floor_worn_001",
    "factory_brick",
    "metal_plate_02",
    "plywood",
    "corrugated_iron_02",
    "white_plaster_02",
)


def default_cache_dir(repo_root: Path | None = None) -> Path:
    env = os.environ.get("ARS_DEXHAND_CC0_CACHE")
    if env:
        return Path(env)
    ars_cache = os.environ.get("ARS_CACHE_ROOT")
    if ars_cache:
        return Path(ars_cache) / "polyhaven-dexhand-factory"
    return Path.home() / ".cache" / "ars" / "polyhaven-dexhand-factory"


def _download_file(url: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 100:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception:
        return False


def _fetch_texture_pack(tex_id: str, raw_dir: Path) -> bool:
    pack_dir = raw_dir / tex_id
    if (pack_dir / "diff.jpg").is_file() and (pack_dir / "arm.jpg").is_file():
        return True
    try:
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{tex_id}", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False

    ok = True
    for key, dst_name in [("Diffuse", "diff.jpg"), ("arm", "arm.jpg"), ("nor_gl", "nor_gl.jpg")]:
        block = info.get(key, {})
        res_block = block.get("1k") or block.get("2k") or {}
        fmt_block = res_block.get("jpg") or res_block.get("png")
        if fmt_block and fmt_block.get("url"):
            if not _download_file(fmt_block["url"], pack_dir / dst_name):
                ok = False
        elif key == "Diffuse":
            ok = False
    return ok


def _derive_epoxy_floor_texture(concrete_diff: Image.Image, concrete_arm: Image.Image, out_dir: Path) -> None:
    """Derive a rich foundry floor matching industrial_workshop_foundry (12.4m x 8.8m UV):
    warm worn concrete work/machinery bays + rich deep green epoxy safety walkways + bold yellow lanes."""
    W, H = 1536, 1088
    tile = concrete_diff.resize((512, 512), Image.Resampling.BILINEAR)
    base = Image.new("RGB", (W, H))
    for x in range(0, W, 512):
        for y in range(0, H, 512):
            base.paste(tile, (x, y))
    arr = np.asarray(base, dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    var = (lum - lum.mean()) * 0.42

    # Rich weathered warm-grey foundry concrete base for work zones & machinery bays
    floor = np.zeros_like(arr)
    floor[..., 0] = np.clip(0.28 + var * 0.90, 0.12, 0.48)
    floor[..., 1] = np.clip(0.26 + var * 0.90, 0.11, 0.45)
    floor[..., 2] = np.clip(0.23 + var * 0.85, 0.09, 0.40)

    # Rich foundry emerald/forest green epoxy walkways (central aisle |y|<=0.72m & cross aisle x in [2.75, 3.65])
    yy = np.linspace(-4.4, 4.4, H, dtype=np.float32)[:, None]
    xx = np.linspace(-6.2, 6.2, W, dtype=np.float32)[None, :]
    in_main_aisle = (np.abs(yy) <= 0.72) & (xx >= -5.9) & (xx <= 5.9)
    in_cross_aisle = (xx >= 2.75) & (xx <= 3.65) & (np.abs(yy) <= 4.1)
    in_west_aisle = (xx >= -4.15) & (xx <= -3.35) & (np.abs(yy) <= 4.1)
    green_mask = in_main_aisle | in_cross_aisle | in_west_aisle

    # Deep glossy forest-emerald foundry epoxy coating matching industrial_workshop_foundry reference!
    g_var = var * 0.45
    floor[..., 0] = np.where(green_mask, np.clip(0.08 + g_var, 0.03, 0.18), floor[..., 0])
    floor[..., 1] = np.where(green_mask, np.clip(0.29 + g_var, 0.15, 0.42), floor[..., 1])
    floor[..., 2] = np.where(green_mask, np.clip(0.11 + g_var, 0.04, 0.20), floor[..., 2])

    img = Image.fromarray((floor * 255.0).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    def _x(xm: float) -> int:
        return int(round((xm + 6.2) / 12.4 * W))

    def _y(ym: float) -> int:
        return int(round((4.4 - ym) / 8.8 * H))

    yellow = (238, 178, 14)
    yellow_dim = (216, 162, 22)
    sw = max(14, int(round(0.14 / 8.8 * H)))

    # Bold safety-yellow walkway borders flanking central green epoxy lane
    for ym in (-0.72, +0.72):
        yc = _y(ym)
        draw.rectangle([_x(-5.9), yc - sw // 2, _x(5.9), yc + sw // 2], fill=yellow)

    # Bold yellow cross-aisle borders (east & west walkways)
    for xm in (2.75, 3.65, -4.15, -3.35):
        xc = _x(xm)
        draw.rectangle([xc - sw // 2, _y(4.1), xc + sw // 2, _y(0.72)], fill=yellow)
        draw.rectangle([xc - sw // 2, _y(-0.72), xc + sw // 2, _y(-4.1)], fill=yellow)

    # Solid deep green walkway (no street-style dashed center stripe, matching reference!)

    # Workstation cell yellow floor boxes (north & south rows) + machinery bay boundary
    for bx in (-1.75, 0.0, 1.75):
        for y0, y1 in ((-2.28, -0.88), (0.88, 2.28)):
            draw.rectangle([_x(bx - 0.82), _y(y1), _x(bx + 0.82), _y(y0)], outline=yellow_dim, width=4)
    # East machinery zone boundary box
    draw.rectangle([_x(3.85), _y(3.85), _x(5.85), _y(-3.85)], outline=yellow_dim, width=5)

    img.save(out_dir / "epoxy_floor_albedo.jpg", quality=92)
    # Epoxy lanes are glossier (roughness ~0.32), concrete work bays rougher (~0.62)
    arm_tile = concrete_arm.resize((512, 512), Image.Resampling.BILINEAR)
    arm_full = Image.new("RGB", (W, H))
    for x in range(0, W, 512):
        for y in range(0, H, 512):
            arm_full.paste(arm_tile, (x, y))
    arm_arr = np.asarray(arm_full, dtype=np.float32) / 255.0
    r_base = np.where(green_mask, 0.23, 0.65)
    orm = np.zeros_like(arm_arr)
    orm[..., 0] = 1.0
    orm[..., 1] = np.clip(r_base + (arm_arr[..., 1] - 0.5) * 0.22, 0.20, 0.82)
    orm[..., 2] = 0.0
    Image.fromarray((orm * 255.0).astype(np.uint8)).save(out_dir / "epoxy_floor_orm.jpg", quality=90)
    Image.new("RGB", (64, 64), (128, 128, 255)).save(out_dir / "epoxy_floor_normal.jpg", quality=90)


def _write_fallback_textures(tex_dir: Path) -> None:
    tex_dir.mkdir(parents=True, exist_ok=True)
    # Procedural epoxy floor with safety stripes
    dummy = Image.new("RGB", (256, 256), (138, 142, 136))
    dummy_arm = Image.new("RGB", (256, 256), (255, 130, 0))
    _derive_epoxy_floor_texture(dummy, dummy_arm, tex_dir)

    specs = {
        "brick": ([142, 92, 74], 0.84, 0.0),
        "concrete_wall": ([188, 192, 190], 0.82, 0.0),
        "steel": ([78, 84, 92], 0.40, 0.88),
        "galv": ([158, 162, 166], 0.45, 0.85),
        "plywood": ([172, 138, 96], 0.68, 0.0),
        "beechwood": ([196, 154, 102], 0.58, 0.0),
    }
    flat_n = Image.new("RGB", (64, 64), (128, 128, 255))
    for stem, (rgb, r, m) in specs.items():
        if not (tex_dir / f"{stem}_albedo.jpg").is_file():
            Image.new("RGB", (128, 128), tuple(rgb)).save(tex_dir / f"{stem}_albedo.jpg", quality=88)
            Image.new("RGB", (128, 128), (255, int(r * 255), int(m * 255))).save(tex_dir / f"{stem}_orm.jpg", quality=88)
            flat_n.save(tex_dir / f"{stem}_normal.jpg", quality=88)


def ensure_factory_textures(cache_dir: Path, tex_dir: Path, *, offline: bool = False) -> bool:
    """Download/cache Poly Haven CC0 factory textures and derive scene textures into `tex_dir`."""
    cache_dir = Path(cache_dir)
    tex_dir = Path(tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_dir / "raw"
    derived_dir = cache_dir / "derived"
    stamp = derived_dir / f".{DERIVED_VERSION}"

    if not stamp.is_file():
        if offline:
            _write_fallback_textures(tex_dir)
            return False
        raw_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda tid: _fetch_texture_pack(tid, raw_dir), POLYHAVEN_TEXTURES))
        if not all(results):
            _write_fallback_textures(tex_dir)
            return False

        derived_dir.mkdir(parents=True, exist_ok=True)
        c_diff = Image.open(raw_dir / "concrete_floor_worn_001" / "diff.jpg").convert("RGB")
        c_arm = Image.open(raw_dir / "concrete_floor_worn_001" / "arm.jpg").convert("RGB")
        _derive_epoxy_floor_texture(c_diff, c_arm, derived_dir)

        mapping = {
            "brick": "factory_brick",
            "concrete_wall": "white_plaster_02",
            "steel": "metal_plate_02",
            "galv": "corrugated_iron_02",
            "plywood": "plywood",
            "beechwood": "plywood",
        }
        flat_n = Image.new("RGB", (64, 64), (128, 128, 255))
        for stem, ph_id in mapping.items():
            p = raw_dir / ph_id
            shutil.copy2(p / "diff.jpg", derived_dir / f"{stem}_albedo.jpg")
            shutil.copy2(p / "arm.jpg", derived_dir / f"{stem}_orm.jpg")
            if (p / "nor_gl.jpg").is_file():
                shutil.copy2(p / "nor_gl.jpg", derived_dir / f"{stem}_normal.jpg")
            else:
                flat_n.save(derived_dir / f"{stem}_normal.jpg", quality=90)
        stamp.write_text("ok\n", encoding="utf-8")

    for f in derived_dir.glob("*.jpg"):
        dst = tex_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
    return True
