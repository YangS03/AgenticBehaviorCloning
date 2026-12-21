#!/usr/bin/env python3
"""Build all packs, PBR look v2 profiles, and scene.json for examples/cleaning/cafe-bar.

All visible furniture and props use real meshes sourced in strict priority order:
  1. Internal asset library (non-NC: SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 (Poly Haven CC0 GLTF models)
  3. Blender 4.5 headless modeling (model_blender.py)
Zero primitive-built props and zero numpy-built visual meshes.
Committed compact OBJs and PBR textures allow a plain GitHub clone to run out of
the box with zero external downloads and under the 1.0 MB showcase folder cap.

Reference: Poly Haven `comfy_cafe` (CC0 1.0, https://polyhaven.com/a/comfy_cafe).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.74

CC0_POLYHAVEN = {
    "whitewashed_brick": ("Diffuse", "nor_gl", "arm"),
    "painted_plaster_wall": ("Diffuse", "nor_gl", "arm"),
    "terlenka": ("Diffuse", "nor_gl", "arm"),
    "velour_velvet": ("Diffuse", "nor_gl", "arm"),
    "poly_wool_herringbone": ("Diffuse", "nor_gl", "arm"),
    "wood_table_worn": ("Diffuse", "nor_gl", "arm"),
    "oak_wood_planks": ("Diffuse", "nor_gl", "arm"),
}
CC0_CMA_PORTRAITS = {
    "cma_lady_146469.jpg": "https://openaccess-cdn.clevelandart.org/1972.121/1972.121_web.jpg",
    "cma_print_115067.jpg": "https://openaccess-cdn.clevelandart.org/1935.233/1935.233_web.jpg",
    "cma_print_150840.jpg": "https://openaccess-cdn.clevelandart.org/1982.246/1982.246_web.jpg",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def srgb_to_linear(rgb: tuple[float, float, float]) -> list[float]:
    return [round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 4) for c in rgb]


def fetch_cc0_sources(cc0_dir: Path) -> None:
    cc0_dir.mkdir(parents=True, exist_ok=True)
    ua = {"User-Agent": "ARS-Examples-Builder/1.0"}
    for name, maps in CC0_POLYHAVEN.items():
        adir = cc0_dir / name
        adir.mkdir(exist_ok=True)
        needed = [m for m in maps if not (adir / f"{name}_{m}_1k.jpg").exists()]
        if not needed:
            continue
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{name}", headers=ua)
        files = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
        for m in needed:
            entry = files.get(m, {}).get("1k", {})
            fmt = "jpg" if "jpg" in entry else "png"
            url = entry[fmt]["url"]
            raw_p = adir / f"{name}_{m}_1k.{fmt}"
            urllib.request.urlretrieve(url, raw_p)
            if fmt != "jpg":
                Image.open(raw_p).convert("RGB").save(adir / f"{name}_{m}_1k.jpg", quality=92)
    for fname, url in CC0_CMA_PORTRAITS.items():
        dst = cc0_dir / fname
        if not dst.exists():
            req = urllib.request.Request(url, headers=ua)
            dst.write_bytes(urllib.request.urlopen(req, timeout=25).read())


def _load_src(cc0_dir: Path, pack: str, map_key: str) -> Image.Image:
    for ext in ("jpg", "png"):
        p = cc0_dir / pack / f"{pack}_{map_key}_1k.{ext}"
        if p.exists():
            return Image.open(p).convert("RGB")
    raise FileNotFoundError(f"Missing {pack}/{pack}_{map_key}_1k in {cc0_dir}")


def _scale_normal(im: Image.Image, strength: float, size: tuple[int, int]) -> Image.Image:
    arr = np.asarray(im.resize(size, Image.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    arr[..., 0] *= strength
    arr[..., 1] *= strength
    arr[..., 2] = np.sqrt(np.clip(1.0 - arr[..., 0] ** 2 - arr[..., 1] ** 2, 0.01, 1.0))
    return Image.fromarray(np.clip((arr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8), "RGB")


def _remap_orm(im: Image.Image, r_min: float, r_max: float, size: tuple[int, int],
               ao_floor: float = 0.55) -> Image.Image:
    arr = np.asarray(im.resize(size, Image.LANCZOS), dtype=np.float32) / 255.0
    ao = np.clip(ao_floor + (1.0 - ao_floor) * arr[..., 0], 0.0, 1.0)
    r = arr[..., 1]
    lo, hi = float(np.percentile(r, 2)), float(np.percentile(r, 98))
    rn = np.clip((r - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    rough = np.clip(r_min + (r_max - r_min) * rn, 0.02, 1.0)
    out = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)
    return Image.fromarray((out * 255.0).astype(np.uint8), "RGB")


def build_textures(tex_dir: Path, cc0_dir: Path | None) -> None:
    """Derive compact PBR textures from CC0 sources (or preserve committed textures on plain clone)."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    if cc0_dir is not None and (cc0_dir / "whitewashed_brick").exists():
        # 1. Whitewashed brick
        alb = _load_src(cc0_dir, "whitewashed_brick", "Diffuse").resize((320, 320), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        arr = np.clip(arr * np.array([1.08, 1.01, 0.89]) + np.array([0.04, 0.02, -0.02]), 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8)).save(tex_dir / "brick_alcove.jpg", quality=72, optimize=True)
        _scale_normal(_load_src(cc0_dir, "whitewashed_brick", "nor_gl"), 0.85, (256, 256)).save(
            tex_dir / "brick_alcove_nor.jpg", quality=64, optimize=True)
        _remap_orm(_load_src(cc0_dir, "whitewashed_brick", "arm"), 0.72, 0.95, (192, 192), ao_floor=0.45).save(
            tex_dir / "brick_alcove_orm.jpg", quality=60, optimize=True)

        # 2. Bright pale cool-grey / off-white plaster wall matching comfy_cafe
        alb = _load_src(cc0_dir, "painted_plaster_wall", "Diffuse").resize((256, 256), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        lum = arr.mean(axis=-1, keepdims=True)
        detail = (lum - lum.mean()) * 0.40
        plaster = np.clip(np.array([0.85, 0.86, 0.88]) + detail, 0.70, 0.96)
        Image.fromarray((plaster * 255).astype(np.uint8)).save(tex_dir / "plaster_wall.jpg", quality=72, optimize=True)
        _scale_normal(_load_src(cc0_dir, "painted_plaster_wall", "nor_gl"), 0.35, (192, 192)).save(
            tex_dir / "plaster_wall_nor.jpg", quality=60, optimize=True)
        _remap_orm(_load_src(cc0_dir, "painted_plaster_wall", "arm"), 0.74, 0.90, (128, 128), ao_floor=0.82).save(
            tex_dir / "plaster_wall_orm.jpg", quality=56, optimize=True)

        # 3. Warm walnut table & joinery
        alb = _load_src(cc0_dir, "wood_table_worn", "Diffuse").resize((320, 320), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        arr = np.clip((arr ** 1.10) * np.array([1.06, 0.88, 0.72]), 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8)).save(tex_dir / "walnut_table.jpg", quality=72, optimize=True)
        _scale_normal(_load_src(cc0_dir, "wood_table_worn", "nor_gl"), 0.45, (192, 192)).save(
            tex_dir / "walnut_nor.jpg", quality=60, optimize=True)
        _remap_orm(_load_src(cc0_dir, "wood_table_worn", "arm"), 0.32, 0.56, (192, 192), ao_floor=0.72).save(
            tex_dir / "walnut_orm.jpg", quality=60, optimize=True)

        # 4. Bleached oak plank floor
        alb = _load_src(cc0_dir, "oak_wood_planks", "Diffuse").resize((320, 320), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        arr = np.clip(arr * np.array([1.15, 1.08, 0.96]) + 0.06, 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8)).save(tex_dir / "oak_planks.jpg", quality=70, optimize=True)
        _scale_normal(_load_src(cc0_dir, "oak_wood_planks", "nor_gl"), 0.55, (192, 192)).save(
            tex_dir / "oak_planks_nor.jpg", quality=60, optimize=True)
        _remap_orm(_load_src(cc0_dir, "oak_wood_planks", "arm"), 0.46, 0.68, (160, 160), ao_floor=0.68).save(
            tex_dir / "oak_planks_orm.jpg", quality=58, optimize=True)

        # 5. Olive-green herringbone runner
        alb = _load_src(cc0_dir, "poly_wool_herringbone", "Diffuse").resize((256, 256), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        lum = arr.mean(axis=-1, keepdims=True)
        rn = (lum - lum.mean()) * 1.45
        runner = np.clip(np.array([0.27, 0.43, 0.16]) + rn * np.array([0.55, 0.72, 0.42]), 0.05, 0.85)
        Image.fromarray((runner * 255).astype(np.uint8)).save(tex_dir / "green_runner.jpg", quality=74, optimize=True)
        _scale_normal(_load_src(cc0_dir, "poly_wool_herringbone", "nor_gl"), 0.90, (192, 192)).save(
            tex_dir / "green_runner_nor.jpg", quality=64, optimize=True)
        _remap_orm(_load_src(cc0_dir, "poly_wool_herringbone", "arm"), 0.82, 0.96, (128, 128), ao_floor=0.65).save(
            tex_dir / "green_runner_orm.jpg", quality=56, optimize=True)

        # 6. Taupe upholstery fabric + velvet cushion maps
        alb = _load_src(cc0_dir, "terlenka", "Diffuse").resize((256, 256), Image.LANCZOS)
        arr = np.asarray(alb, dtype=np.float32) / 255.0
        lum = arr.mean(axis=-1, keepdims=True)
        fab = np.clip(0.84 + (lum - lum.mean()) * 1.1, 0.55, 0.98)
        Image.fromarray((np.repeat(fab, 3, axis=-1) * 255).astype(np.uint8)).save(
            tex_dir / "booth_fabric.jpg", quality=68, optimize=True)
        _scale_normal(_load_src(cc0_dir, "terlenka", "nor_gl"), 0.70, (192, 192)).save(
            tex_dir / "booth_fabric_nor.jpg", quality=60, optimize=True)
        _remap_orm(_load_src(cc0_dir, "terlenka", "arm"), 0.84, 0.97, (128, 128), ao_floor=0.70).save(
            tex_dir / "booth_fabric_orm.jpg", quality=56, optimize=True)

        vel = _load_src(cc0_dir, "velour_velvet", "Diffuse").resize((192, 192), Image.LANCZOS)
        varr = np.asarray(vel, dtype=np.float32) / 255.0
        vl = varr.mean(axis=-1, keepdims=True)
        vn = np.clip(0.85 + (vl - vl.mean()) * 1.6, 0.45, 1.0)
        Image.fromarray((np.repeat(vn, 3, axis=-1) * 255).astype(np.uint8)).save(
            tex_dir / "velvet_albedo.jpg", quality=68, optimize=True)
        _scale_normal(_load_src(cc0_dir, "velour_velvet", "nor_gl"), 0.65, (160, 160)).save(
            tex_dir / "velvet_nor.jpg", quality=58, optimize=True)

        # 7. CMA CC0 paintings
        for src_name, dst_name, sz in (
            ("cma_lady_146469.jpg", "painting_vintage.jpg", (220, 290)),
            ("cma_print_115067.jpg", "print_floral_1.jpg", (180, 224)),
            ("cma_print_150840.jpg", "print_floral_2.jpg", (180, 224)),
        ):
            sp = cc0_dir / src_name
            if sp.exists():
                im = Image.open(sp).convert("RGB").resize(sz, Image.LANCZOS)
                im = ImageEnhance.Contrast(im).enhance(1.06)
                im.save(tex_dir / dst_name, quality=76, optimize=True)

    # Porous cellulose sponge texture + printed tabletop menu card
    if not (tex_dir / "sponge_yellow.jpg").exists():
        rng = np.random.default_rng(7)
        s = np.tile(np.array([232, 196, 52], dtype=np.float32), (128, 128, 1))
        s += rng.normal(0, 7, (128, 128, 1))
        for _ in range(340):
            cy, cx = int(rng.integers(0, 128)), int(rng.integers(0, 128))
            rad = int(rng.integers(1, 3))
            yy, xx = np.ogrid[:128, :128]
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2
            s[m] *= 0.62
        Image.fromarray(np.clip(s, 0, 255).astype(np.uint8)).save(tex_dir / "sponge_yellow.jpg", quality=76)

    if not (tex_dir / "menu_card.jpg").exists():
        m = Image.new("RGB", (192, 272), (242, 236, 222))
        d = ImageDraw.Draw(m)
        d.rectangle([10, 10, 181, 261], outline=(112, 86, 62), width=2)
        d.rectangle([16, 16, 175, 255], outline=(168, 146, 120), width=1)
        d.rectangle([48, 30, 144, 42], fill=(56, 40, 28))
        d.line([36, 54, 156, 54], fill=(132, 102, 74), width=1)
        for row in range(8):
            y = 72 + row * 21
            d.rectangle([28, y, 120 + (row % 3) * 10, y + 6], fill=(82, 66, 54))
            d.rectangle([144, y, 164, y + 6], fill=(108, 86, 68))
        m.filter(ImageFilter.SMOOTH).save(tex_dir / "menu_card.jpg", quality=76, optimize=True)


def build_packs(root: Path) -> dict[str, str]:
    shas: dict[str, str] = {}

    def write_pack(name: str, xml_text: str) -> str:
        pdir = root / "packs" / name
        pdir.mkdir(parents=True, exist_ok=True)
        xdir = root / name
        xdir.mkdir(parents=True, exist_ok=True)
        (xdir / f"{name}.xml").write_text(xml_text, encoding="utf-8")
        sem_p = pdir / "semantics.json"
        sem_p.write_text("{}\n", encoding="utf-8")
        man = {
            "schema_version": 2,
            "id": name,
            "source": "agent",
            "entry": f"{name}/{name}.xml",
            "semantics": "semantics.json",
            "semantics_sha256": sha256_file(sem_p),
        }
        mp = pdir / "manifest.json"
        mp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        return sha256_file(mp)

    room_xml = """<mujoco model="cafe_room">
  <compiler angle="degree" meshdir="meshes" />
  <asset>
    <mesh name="throw_pillow" file="throw_pillow.obj" />
    <mesh name="throw_pillow_b" file="throw_pillow_b.obj" />
    <mesh name="booth_base" file="booth_base.obj" />
    <mesh name="booth_bg_base" file="booth_bg_base.obj" />
    <mesh name="booth_cushion" file="booth_cushion.obj" />
    <mesh name="booth_back" file="booth_back.obj" />
    <mesh name="booth_bg_cushion" file="booth_bg_cushion.obj" />
    <mesh name="booth_bg_back" file="booth_bg_back.obj" />
    <mesh name="birdcage_sconce" file="birdcage_sconce.obj" />
    <mesh name="sconce_hardware" file="sconce_hardware.obj" />
    <mesh name="sconce_shade" file="sconce_shade.obj" />
    <mesh name="arch_spandrel" file="arch_spandrel.obj" />
    <mesh name="arch_trim" file="arch_trim.obj" />
    <mesh name="mezz_beam" file="mezz_beam.obj" />
    <mesh name="mezz_rail" file="mezz_rail.obj" />
    <mesh name="mezz_post" file="mezz_post.obj" />
    <mesh name="plant_shelf" file="plant_shelf.obj" />
    <mesh name="painting_frame" file="painting_frame.obj" />
    <mesh name="print_frame" file="print_frame.obj" />
    <mesh name="plant_foliage" file="plant_foliage.obj" />
    <mesh name="planter_pot" file="planter_pot.obj" />
    <mesh name="herb_pot" file="planter_pot.obj" scale="0.39 0.39 0.40" />
    <mesh name="herb_foliage" file="plant_foliage.obj" scale="0.42 0.42 0.42" />
    <mesh name="herb_soil" file="herb_soil.obj" />
    <mesh name="espresso_cup" file="espresso_cup.obj" />
    <mesh name="saucer" file="saucer.obj" />
    <mesh name="espresso_crema" file="espresso_crema.obj" />
    <mesh name="espresso_spoon" file="espresso_spoon.obj" />
    <mesh name="caddy_wood" file="caddy_wood.obj" />
    <mesh name="caddy_handle" file="caddy_handle.obj" />
    <mesh name="napkin_standing" file="napkin_standing.obj" />
    <mesh name="napkin_flat" file="napkin_flat.obj" />
    <mesh name="sugar_packet" file="sugar_packet.obj" />
    <mesh name="shaker_glass" file="shaker_glass.obj" />
    <mesh name="shaker_cap" file="shaker_cap.obj" />
    <mesh name="menu_base" file="menu_base.obj" />
    <mesh name="menu_card" file="menu_card.obj" />
    <mesh name="table_runner" file="table_runner.obj" />
    <mesh name="table2_runner" file="table2_runner.obj" />
    <mesh name="table_apron" file="table_apron.obj" />
    <mesh name="table2_top" file="table2_top.obj" />
    <mesh name="sponge_dish" file="sponge_dish.obj" />
    <mesh name="tnum_base" file="tnum_base.obj" />
    <mesh name="table_num_2" file="table_num_2.obj" />
    <mesh name="cafe_chair" file="cafe_chair.obj" />
    <mesh name="coat_rack" file="coat_rack.obj" />
    <mesh name="pedestal" file="pedestal.obj" />
    <mesh name="table_leg" file="table_leg.obj" />
    <mesh name="booth_leg" file="booth_leg.obj" />
  </asset>
  <worldbody>
    <!-- Architectural room shell: bleached oak plank floor, off-white plaster ceiling & walls -->
    <geom name="floor_oak" type="box" pos="0.05 0.14 -0.02" size="2.20 2.05 0.02" contype="0" conaffinity="0" group="1" />
    <geom name="ceiling_plaster" type="box" pos="0.05 0.14 2.92" size="2.20 2.05 0.03" contype="0" conaffinity="0" group="1" />

    <!-- Back wall (front plaster face y = 1.965, arched brick alcove face y = 2.100) -->
    <geom name="brick_back_alcove" type="box" pos="0.15 2.130 1.445" size="0.75 0.030 1.445" contype="0" conaffinity="0" group="1" />
    <geom name="wall_grey_back_l" type="box" pos="-1.32 2.0325 1.445" size="0.72 0.0675 1.445" contype="0" conaffinity="0" group="1" />
    <geom name="wall_grey_back_r" type="box" pos="1.52 2.0325 1.445" size="0.62 0.0675 1.445" contype="0" conaffinity="0" group="1" />
    <geom name="wall_grey_arch_spandrel" type="mesh" mesh="arch_spandrel" pos="0.15 2.0325 1.94" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_arch_trim" type="mesh" mesh="arch_trim" pos="0.15 1.965 1.94" contype="0" conaffinity="0" group="1" />

    <!-- Panelled wainscoting, pilasters, crown cornice & baseboard mounted flush at y = 1.965 -->
    <geom name="moulding_v1" type="box" pos="-1.70 1.947 1.445" size="0.028 0.018 1.245" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_v2" type="box" pos="-0.60 1.947 1.070" size="0.032 0.018 0.870" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_v3" type="box" pos="0.90 1.947 1.070" size="0.032 0.018 0.870" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_v4" type="box" pos="1.78 1.947 1.445" size="0.028 0.018 1.245" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_l_top" type="box" pos="-1.15 1.953 2.52" size="0.46 0.012 0.018" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_l_mid" type="box" pos="-1.15 1.953 0.98" size="0.46 0.012 0.018" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_l_l" type="box" pos="-1.592 1.953 1.75" size="0.018 0.012 0.752" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_l_r" type="box" pos="-0.708 1.953 1.75" size="0.018 0.012 0.752" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_r_top" type="box" pos="1.34 1.953 2.52" size="0.36 0.012 0.018" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_r_mid" type="box" pos="1.34 1.953 0.98" size="0.36 0.012 0.018" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_r_l" type="box" pos="0.998 1.953 1.75" size="0.018 0.012 0.752" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_panel_r_r" type="box" pos="1.682 1.953 1.75" size="0.018 0.012 0.752" contype="0" conaffinity="0" group="1" />
    <geom name="moulding_crown_back" type="box" pos="0.05 1.930 2.835" size="2.09 0.035 0.055" contype="0" conaffinity="0" group="1" />
    <geom name="baseboard_back" type="box" pos="0.05 1.943 0.090" size="2.09 0.022 0.090" contype="0" conaffinity="0" group="1" />
    <geom name="baseboard_cap" type="box" pos="0.05 1.937 0.190" size="2.09 0.028 0.010" contype="0" conaffinity="0" group="1" />

    <!-- Side & front enclosure walls -->
    <geom name="wall_grey_left" type="box" pos="-2.08 0.14 1.445" size="0.04 2.00 1.445" contype="0" conaffinity="0" group="1" />
    <geom name="brick_right_wall" type="box" pos="2.18 0.14 1.445" size="0.04 2.00 1.445" contype="0" conaffinity="0" group="1" />
    <geom name="wall_grey_front" type="box" pos="0.05 -1.85 1.445" size="2.09 0.04 1.445" contype="0" conaffinity="0" group="1" />

    <!-- Warm walnut mezzanine beam, balustrade & mitered floral prints on right brick wall (x = 2.14) -->
    <geom name="woodyz_mezz_beam" type="mesh" mesh="mezz_beam" pos="1.94 0.599 2.02" contype="0" conaffinity="0" group="1" />
    <geom name="woodyz_mezz_rail" type="mesh" mesh="mezz_rail" pos="1.80 0.6125 2.68" contype="0" conaffinity="0" group="1" />
    <geom name="woodyz_mezz_post1" type="mesh" mesh="mezz_post" pos="1.80 0.10 2.4025" contype="0" conaffinity="0" group="1" />
    <geom name="woodyz_mezz_post2" type="mesh" mesh="mezz_post" pos="1.80 0.70 2.4025" contype="0" conaffinity="0" group="1" />
    <geom name="woodyz_mezz_post3" type="mesh" mesh="mezz_post" pos="1.80 1.30 2.4025" contype="0" conaffinity="0" group="1" />

    <geom name="woodyz_print1_frame" type="mesh" mesh="print_frame" pos="2.140 1.05 1.46" euler="0 0 -90" contype="0" conaffinity="0" group="1" />
    <geom name="print1_canvas" type="box" pos="2.132 1.05 1.46" size="0.004 0.160 0.200" contype="0" conaffinity="0" group="1" />
    <geom name="woodyz_print2_frame" type="mesh" mesh="print_frame" pos="2.140 0.42 1.46" euler="0 0 -90" contype="0" conaffinity="0" group="1" />
    <geom name="print2_canvas" type="box" pos="2.132 0.42 1.46" size="0.004 0.160 0.200" contype="0" conaffinity="0" group="1" />

    <!-- Bracketed walnut plant shelf + Poly Haven CC0 potted_plant_04 stoneware planters -->
    <geom name="woodyz_plant_shelf" type="mesh" mesh="plant_shelf" pos="2.140 0.75 0.838" contype="0" conaffinity="0" group="1" />
    <geom name="stoneware_pot_1" type="mesh" mesh="planter_pot" pos="1.99 1.16 0.897" contype="0" conaffinity="0" group="1" />
    <geom name="stoneware_pot_2" type="mesh" mesh="planter_pot" pos="1.99 0.66 0.897" contype="0" conaffinity="0" group="1" />
    <geom name="stoneware_pot_3" type="mesh" mesh="planter_pot" pos="1.99 0.18 0.897" contype="0" conaffinity="0" group="1" />
    <geom name="foliage_shelf_1" type="mesh" mesh="plant_foliage" pos="1.99 1.16 0.897" euler="0 0 15" contype="0" conaffinity="0" group="1" />
    <geom name="foliage_shelf_2" type="mesh" mesh="plant_foliage" pos="1.99 0.66 0.897" euler="0 0 85" contype="0" conaffinity="0" group="1" />
    <geom name="foliage_shelf_3" type="mesh" mesh="plant_foliage" pos="1.99 0.18 0.897" euler="0 0 150" contype="0" conaffinity="0" group="1" />

    <!-- Vintage framed portrait inside arched brick alcove (y = 2.100) -->
    <geom name="painting_frame" type="mesh" mesh="painting_frame" pos="0.15 2.100 1.80" contype="0" conaffinity="0" group="1" />
    <geom name="painting_canvas" type="box" pos="0.15 2.092 1.80" size="0.218 0.004 0.298" contype="0" conaffinity="0" group="1" />

    <!-- Twin iron birdcage wall sconces mounted flush on back wall (y = 1.965) -->
    <geom name="iron_sconce_l" type="mesh" mesh="birdcage_sconce" pos="-1.15 1.960 1.56" contype="0" conaffinity="0" group="1" />
    <geom name="candle_hw_l" type="mesh" mesh="sconce_hardware" pos="-1.15 1.965 1.56" contype="0" conaffinity="0" group="1" />
    <geom name="sconce_shade_l1" type="mesh" mesh="sconce_shade" pos="-1.225 1.883 1.705" contype="0" conaffinity="0" group="1" />
    <geom name="sconce_shade_l2" type="mesh" mesh="sconce_shade" pos="-1.075 1.883 1.705" contype="0" conaffinity="0" group="1" />

    <geom name="iron_sconce_r" type="mesh" mesh="birdcage_sconce" pos="1.34 1.960 1.56" contype="0" conaffinity="0" group="1" />
    <geom name="candle_hw_r" type="mesh" mesh="sconce_hardware" pos="1.34 1.965 1.56" contype="0" conaffinity="0" group="1" />
    <geom name="sconce_shade_r1" type="mesh" mesh="sconce_shade" pos="1.265 1.883 1.705" contype="0" conaffinity="0" group="1" />
    <geom name="sconce_shade_r2" type="mesh" mesh="sconce_shade" pos="1.415 1.883 1.705" contype="0" conaffinity="0" group="1" />

    <!-- Foreground upholstered taupe banquette booth + Poly Haven CC0 sculpted velvet throw cushions -->
    <geom name="wood_booth_leg1" type="mesh" mesh="booth_leg" pos="-0.56 0.74 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_leg2" type="mesh" mesh="booth_leg" pos="0.98 0.74 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_leg3" type="mesh" mesh="booth_leg" pos="-0.56 1.32 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_leg4" type="mesh" mesh="booth_leg" pos="0.98 1.32 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="booth_base" type="mesh" mesh="booth_base" pos="0.21 1.04 0.160" contype="0" conaffinity="0" group="1" />
    <geom name="booth_seat_xy" type="mesh" mesh="booth_cushion" pos="0.21 0.915 0.375" contype="0" conaffinity="0" group="1" />
    <geom name="booth_back" type="mesh" mesh="booth_back" pos="0.21 1.295 0.375" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_mustard_1" type="mesh" mesh="throw_pillow" pos="-0.32 1.072 0.535" euler="0 0 10" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_crimson_1" type="mesh" mesh="throw_pillow_b" pos="0.08 1.088 0.535" euler="0 0 -8" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_mustard_2" type="mesh" mesh="throw_pillow" pos="0.72 1.072 0.535" euler="0 0 -10" contype="0" conaffinity="0" group="1" />

    <!-- Second café banquette & dining table on right (bounded strictly inside x in [1.10, 2.136], clears baseboard) -->
    <geom name="wood_booth_bg_leg1" type="mesh" mesh="booth_leg" pos="1.16 1.34 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_bg_leg2" type="mesh" mesh="booth_leg" pos="2.08 1.34 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_bg_leg3" type="mesh" mesh="booth_leg" pos="1.16 1.84 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_booth_bg_leg4" type="mesh" mesh="booth_leg" pos="2.08 1.84 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="booth_bg_base" type="mesh" mesh="booth_bg_base" pos="1.618 1.600 0.160" contype="0" conaffinity="0" group="1" />
    <geom name="booth_bg_seat_xy" type="mesh" mesh="booth_bg_cushion" pos="1.618 1.475 0.375" contype="0" conaffinity="0" group="1" />
    <geom name="booth_bg_back" type="mesh" mesh="booth_bg_back" pos="1.618 1.812 0.375" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_crimson_2" type="mesh" mesh="throw_pillow_b" pos="1.285 1.608 0.535" euler="0 0 8" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_mustard_3" type="mesh" mesh="throw_pillow" pos="1.675 1.592 0.535" euler="0 0 -8" contype="0" conaffinity="0" group="1" />
    <geom name="woodxy_table2_top" type="mesh" mesh="table2_top" pos="1.44 0.82 0.704" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table2_leg1" type="mesh" mesh="table_leg" pos="1.16 0.58 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table2_leg2" type="mesh" mesh="table_leg" pos="1.72 0.58 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table2_leg3" type="mesh" mesh="table_leg" pos="1.16 1.06 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table2_leg4" type="mesh" mesh="table_leg" pos="1.72 1.06 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="runner_t2_a" type="mesh" mesh="table2_runner" pos="1.29 0.82 0.740" contype="0" conaffinity="0" group="1" />
    <geom name="runner_t2_b" type="mesh" mesh="table2_runner" pos="1.59 0.82 0.740" contype="0" conaffinity="0" group="1" />
    <geom name="wood_caddy2" type="mesh" mesh="caddy_wood" pos="1.60 0.98 0.7425" euler="0 0 -12" contype="0" conaffinity="0" group="1" />
    <geom name="iron_caddy2_h" type="mesh" mesh="caddy_handle" pos="1.60 0.98 0.7425" euler="0 0 -12" contype="0" conaffinity="0" group="1" />
    <geom name="napkin_stack2" type="mesh" mesh="napkin_standing" pos="1.568 0.956 0.7505" euler="0 0 -12" contype="0" conaffinity="0" group="1" />
    <geom name="ceramic_saucer2" type="mesh" mesh="saucer" pos="1.28 0.72 0.7425" contype="0" conaffinity="0" group="1" />
    <geom name="ceramic_cup2" type="mesh" mesh="espresso_cup" pos="1.28 0.72 0.7425" euler="0 0 35" contype="0" conaffinity="0" group="1" />

    <!-- Poly Haven CC0 dining chair & USDCraft Apache-2.0 coat rack on left -->
    <geom name="chair_left_wood" type="mesh" mesh="cafe_chair" pos="-1.32 0.92 0.0" euler="0 0 22" contype="0" conaffinity="0" group="1" />
    <geom name="iron_coat_rack" type="mesh" mesh="coat_rack" pos="-1.68 1.56 0.0" contype="0" conaffinity="0" group="1" />

    <!-- Main foreground walnut café table under-frame (top is static box cafe_table for wiping) -->
    <geom name="wood_table_apron_f" type="mesh" mesh="table_apron" pos="0.08 0.00 0.654" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table_leg1" type="mesh" mesh="table_leg" pos="-0.34 -0.29 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table_leg2" type="mesh" mesh="table_leg" pos="0.50 -0.29 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table_leg3" type="mesh" mesh="table_leg" pos="-0.34 0.29 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wood_table_leg4" type="mesh" mesh="table_leg" pos="0.50 0.29 0.0" contype="0" conaffinity="0" group="1" />

    <!-- Draped olive-green herringbone table runner -->
    <geom name="runner_draped" type="mesh" mesh="table_runner" pos="0.40 0.00 0.740" contype="0" conaffinity="0" group="1" />

    <!-- Tabletop condiment caddy, SimReady shakers/sugar/napkin/spoon/dish, USDCraft cup/saucer/menu, Blender '2' -->
    <geom name="wood_caddy_main" type="mesh" mesh="caddy_wood" pos="0.42 0.21 0.7425" contype="0" conaffinity="0" group="1" />
    <geom name="iron_caddy_handle" type="mesh" mesh="caddy_handle" pos="0.42 0.21 0.7425" contype="0" conaffinity="0" group="1" />
    <geom name="napkin_caddy" type="mesh" mesh="napkin_standing" pos="0.390 0.184 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="kraft_sugar_1" type="mesh" mesh="sugar_packet" pos="0.464 0.190 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="napkin_sugar_2" type="mesh" mesh="sugar_packet" pos="0.464 0.176 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="shaker_salt_body" type="mesh" mesh="shaker_glass" pos="0.382 0.238 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_salt_cap" type="mesh" mesh="shaker_cap" pos="0.382 0.238 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="shaker_pep_body" type="mesh" mesh="shaker_glass" pos="0.426 0.238 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_pep_cap" type="mesh" mesh="shaker_cap" pos="0.426 0.238 0.7505" contype="0" conaffinity="0" group="1" />
    <geom name="wood_menu_base" type="mesh" mesh="menu_base" pos="0.47 0.04 0.7425" euler="0 0 -48" contype="0" conaffinity="0" group="1" />
    <geom name="menu_card_mesh" type="mesh" mesh="menu_card" pos="0.47 0.04 0.7425" euler="0 0 -48" contype="0" conaffinity="0" group="1" />
    <geom name="wood_tnum_base" type="mesh" mesh="tnum_base" pos="0.305 0.265 0.7425" euler="0 0 10" contype="0" conaffinity="0" group="1" />
    <geom name="iron_tnum_2" type="mesh" mesh="table_num_2" pos="0.305 0.265 0.7565" euler="0 0 10" contype="0" conaffinity="0" group="1" />

    <geom name="ceramic_saucer" type="mesh" mesh="saucer" pos="0.365 -0.125 0.7425" contype="0" conaffinity="0" group="1" />
    <geom name="ceramic_cup" type="mesh" mesh="espresso_cup" pos="0.365 -0.125 0.7425" euler="0 0 -35" contype="0" conaffinity="0" group="1" />
    <geom name="espresso_crema" type="mesh" mesh="espresso_crema" pos="0.365 -0.125 0.793" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_spoon" type="mesh" mesh="espresso_spoon" pos="0.472 -0.172 0.7425" euler="0 0 58" contype="0" conaffinity="0" group="1" />
    <geom name="napkin_folded_flat" type="mesh" mesh="napkin_flat" pos="0.335 -0.265 0.7425" euler="0 0 12" contype="0" conaffinity="0" group="1" />
    <geom name="stoneware_herb_pot" type="mesh" mesh="herb_pot" pos="0.468 -0.265 0.7485" contype="0" conaffinity="0" group="1" />
    <geom name="herb_soil_mound" type="mesh" mesh="herb_soil" pos="0.468 -0.265 0.803" contype="0" conaffinity="0" group="1" />
    <geom name="foliage_table_herb" type="mesh" mesh="herb_foliage" pos="0.468 -0.265 0.7485" contype="0" conaffinity="0" group="1" />
    <geom name="ceramic_sponge_dish" type="mesh" mesh="sponge_dish" pos="-0.22 0.22 0.7400" contype="0" conaffinity="0" group="1" />

    <!-- Matte charcoal café service pedestal mounting Flexiv Rizon 4 (clears table legs by 32 mm) -->
    <geom name="pedestal_body" type="mesh" mesh="pedestal" pos="-0.56 -0.02 0.0" contype="0" conaffinity="0" group="1" />
  </worldbody>
</mujoco>
"""
    shas["cafe_room"] = write_pack("cafe_room", room_xml)

    sponge_xml = """<mujoco model="cafe_sponge">
  <compiler angle="degree" meshdir="meshes" />
  <asset>
    <mesh name="sponge_foam" file="sponge_foam.obj" />
    <mesh name="sponge_scourer" file="sponge_scourer.obj" />
  </asset>
  <worldbody>
    <body name="pad">
      <freejoint name="sponge_free" />
      <geom name="foam" type="mesh" mesh="sponge_foam" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="scourer" type="mesh" mesh="sponge_scourer" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="pad_col" type="box" pos="0 0 0.0" size="0.022 0.034 0.024" mass="0.10" priority="1" solref="0.03 1" solimp="0.75 0.95 0.004" friction="1.0 0.005 0.0001" condim="4" group="3" />
    </body>
  </worldbody>
</mujoco>
"""
    shas["cafe_sponge"] = write_pack("cafe_sponge", sponge_xml)

    bottle_xml = """<mujoco model="syrup_bottle">
  <compiler angle="degree" meshdir="meshes" />
  <asset>
    <mesh name="bottle_glass" file="bottle_glass.obj" />
    <mesh name="bottle_cap" file="bottle_cap.obj" />
    <mesh name="bottle_label" file="bottle_label.obj" />
  </asset>
  <worldbody>
    <body name="bottle">
      <freejoint name="bottle_free" />
      <geom name="glass_body" type="mesh" mesh="bottle_glass" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="label_band" type="mesh" mesh="bottle_label" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="cap_black" type="mesh" mesh="bottle_cap" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="col_cyl" type="cylinder" pos="0 0 0.0" size="0.033 0.095" group="3" density="420" friction="0.85 0.01 0.002" condim="4" />
    </body>
  </worldbody>
</mujoco>
"""
    shas["syrup_bottle"] = write_pack("syrup_bottle", bottle_xml)
    return shas


def _pbr_slots(projection: str, size: list[float] | None = None,
               albedo: str = "", normal: str | None = None, orm: str | None = None) -> dict:
    slot: dict = {}

    def _t(path: str) -> dict:
        d = {"path": f"evidence/look/tex/{path}", "projection": projection}
        if size is not None:
            d["size"] = size
        return d

    if albedo:
        slot["base_color_texture"] = _t(albedo)
    if normal:
        slot["normal_texture"] = _t(normal)
    if orm:
        slot["orm_texture"] = _t(orm)
    return slot


def build_look_files(root: Path) -> None:
    look_dir = root / "evidence" / "look"
    look_dir.mkdir(parents=True, exist_ok=True)

    room_look = {
        "schema": "scene-recon.look.v2",
        "object": "cafe_room",
        "materials": {
            "floor_oak": {
                "base_color": [0.92, 0.90, 0.88],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xy", [1.5, 1.5], "oak_planks.jpg", "oak_planks_nor.jpg", "oak_planks_orm.jpg"),
                "source": "Poly Haven oak_wood_planks (CC0 1.0), bleached oak café floor",
            },
            "wall_grey_xz": {
                "base_color": srgb_to_linear((0.86, 0.87, 0.89)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [1.8, 1.8], "plaster_wall.jpg", "plaster_wall_nor.jpg", "plaster_wall_orm.jpg"),
                "source": "Poly Haven painted_plaster_wall (CC0 1.0), pale cool-grey plaster wall",
            },
            "wall_grey_yz": {
                "base_color": srgb_to_linear((0.86, 0.87, 0.89)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_yz", [1.8, 1.8], "plaster_wall.jpg", "plaster_wall_nor.jpg", "plaster_wall_orm.jpg"),
                "source": "Poly Haven painted_plaster_wall (CC0 1.0), pale cool-grey side wall",
            },
            "moulding_grey": {
                "base_color": srgb_to_linear((0.91, 0.92, 0.94)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [1.6, 1.6], "plaster_wall.jpg", "plaster_wall_nor.jpg", "plaster_wall_orm.jpg"),
                "source": "Poly Haven painted_plaster_wall (CC0 1.0), crisp off-white wainscoting trim & arch",
            },
            "ceiling": {
                "base_color": srgb_to_linear((0.90, 0.90, 0.89)),
                "roughness": 0.92,
                "metallic": 0.0,
                "source": "Off-white matte plaster café ceiling",
            },
            "brick_xz": {
                "base_color": [0.96, 0.95, 0.93],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [1.22, 1.22], "brick_alcove.jpg", "brick_alcove_nor.jpg", "brick_alcove_orm.jpg"),
                "source": "Poly Haven whitewashed_brick (CC0 1.0), pale sandstone alcove brick",
            },
            "brick_yz": {
                "base_color": [0.96, 0.95, 0.93],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_yz", [1.22, 1.22], "brick_alcove.jpg", "brick_alcove_nor.jpg", "brick_alcove_orm.jpg"),
                "source": "Poly Haven whitewashed_brick (CC0 1.0), pale brick right wall",
            },
            "dark_wood_xz": {
                "base_color": [0.80, 0.76, 0.72],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [0.90, 0.90], "walnut_table.jpg", "walnut_nor.jpg", "walnut_orm.jpg"),
                "source": "Poly Haven wood_table_worn (CC0 1.0), warm walnut joinery",
            },
            "dark_wood_yz": {
                "base_color": [0.80, 0.76, 0.72],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_yz", [0.90, 0.90], "walnut_table.jpg", "walnut_nor.jpg", "walnut_orm.jpg"),
                "source": "Poly Haven wood_table_worn (CC0 1.0), mezzanine timber & frames",
            },
            "dark_wood_xy": {
                "base_color": [0.82, 0.78, 0.74],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xy", [0.85, 0.85], "walnut_table.jpg", "walnut_nor.jpg", "walnut_orm.jpg"),
                "source": "Poly Haven wood_table_worn (CC0 1.0), tabletops",
            },
            "green_runner": {
                "base_color": [0.94, 0.94, 0.92],
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xy", [0.36, 0.36], "green_runner.jpg", "green_runner_nor.jpg", "green_runner_orm.jpg"),
                "source": "Poly Haven poly_wool_herringbone (CC0 1.0), olive herringbone draped runner",
            },
            "booth_taupe_xz": {
                "base_color": srgb_to_linear((0.55, 0.48, 0.41)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [0.52, 0.52], "booth_fabric.jpg", "booth_fabric_nor.jpg", "booth_fabric_orm.jpg"),
                "source": "Poly Haven terlenka (CC0 1.0), warm taupe booth upholstery",
            },
            "booth_taupe_xy": {
                "base_color": srgb_to_linear((0.55, 0.48, 0.41)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xy", [0.52, 0.52], "booth_fabric.jpg", "booth_fabric_nor.jpg", "booth_fabric_orm.jpg"),
                "source": "Poly Haven terlenka (CC0 1.0), warm taupe booth seat",
            },
            "chair_wood": {
                "base_color": srgb_to_linear((0.30, 0.22, 0.16)),
                "roughness": 0.46,
                "metallic": 0.0,
                "source": "Poly Haven dining_chair_02 (CC0 1.0), espresso-walnut café chair",
            },
            "pillow_mustard": {
                "base_color": srgb_to_linear((0.66, 0.51, 0.06)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [0.38, 0.38], "velvet_albedo.jpg", "velvet_nor.jpg", "booth_fabric_orm.jpg"),
                "source": "Poly Haven velour_velvet + throw_pillows_01 (CC0 1.0), mustard velvet cushion",
            },
            "pillow_crimson": {
                "base_color": srgb_to_linear((0.42, 0.06, 0.07)),
                "roughness": 1.0,
                "metallic": 0.0,
                **_pbr_slots("planar_xz", [0.38, 0.38], "velvet_albedo.jpg", "velvet_nor.jpg", "booth_fabric_orm.jpg"),
                "source": "Poly Haven velour_velvet + throw_pillows_01 (CC0 1.0), crimson velvet cushion",
            },
            "wrought_iron": {
                "base_color": srgb_to_linear((0.07, 0.07, 0.08)),
                "roughness": 0.36,
                "metallic": 0.86,
                "source": "Black wrought-iron birdcage sconces, table numeral, coat rack & caddy handle",
            },
            "candle_cream": {
                "base_color": srgb_to_linear((0.86, 0.82, 0.74)),
                "roughness": 0.42,
                "metallic": 0.0,
                "source": "Antique-cream sconce candle arms & wallplate",
            },
            "sconce_glow": {
                "base_color": [1.0, 0.92, 0.76],
                "roughness": 0.72,
                "metallic": 0.0,
                "double_sided": True,
                "emission_color": [1.0, 0.84, 0.56],
                "emission_strength": 0.06,
                "source": "Warm 2700K glowing frosted-linen birdcage sconce shades",
            },
            "painting": {
                "base_color": [0.94, 0.93, 0.91],
                "roughness": 0.48,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/painting_vintage.jpg", "projection": "planar_xz", "size": [0.44, 0.60]},
                "source": "Agnolo Bronzino, Portrait of a Woman (c.1550), Cleveland Museum of Art (CC0 1.0)",
            },
            "print_1": {
                "base_color": [0.94, 0.93, 0.91],
                "roughness": 0.42,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/print_floral_1.jpg", "projection": "planar_yz", "size": [0.32, 0.40]},
                "source": "Odilon Redon, Vase of Flowers (c.1905), Cleveland Museum of Art (CC0 1.0)",
            },
            "print_2": {
                "base_color": [0.94, 0.93, 0.91],
                "roughness": 0.42,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/print_floral_2.jpg", "projection": "planar_yz", "size": [0.32, 0.40]},
                "source": "Simon Verelst, Flowers in a Vase (1669), Cleveland Museum of Art (CC0 1.0)",
            },
            "menu_card": {
                "base_color": [0.95, 0.94, 0.92],
                "roughness": 0.78,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/menu_card.jpg", "projection": "mesh"},
                "source": "USDCraft ds_R353_02 (Apache-2.0) printed café menu card",
            },
            "paper_napkin": {
                "base_color": srgb_to_linear((0.91, 0.89, 0.85)),
                "roughness": 0.92,
                "metallic": 0.0,
                "source": "SimReady cleaning_napkin_a01 (CC-BY-4.0) & fanned paper napkins",
            },
            "kraft_paper": {
                "base_color": srgb_to_linear((0.68, 0.54, 0.37)),
                "roughness": 0.86,
                "metallic": 0.0,
                "source": "SimReady consumable_sugarPacket_a01 (CC-BY-4.0), kraft raw-sugar packets",
            },
            "ceramic_cream": {
                "base_color": srgb_to_linear((0.91, 0.89, 0.85)),
                "roughness": 0.16,
                "metallic": 0.0,
                "double_sided": True,
                "source": "USDCraft ds_R086_03 (Apache-2.0) porcelain cup/saucer & SimReady dishware_plate_a04 (CC-BY-4.0) dish",
            },
            "stoneware_dark": {
                "base_color": srgb_to_linear((0.36, 0.33, 0.30)),
                "roughness": 0.56,
                "metallic": 0.0,
                "source": "Poly Haven potted_plant_04 & ceramic_pot (CC0 1.0) stoneware planters",
            },
            "potting_soil": {
                "base_color": srgb_to_linear((0.20, 0.15, 0.11)),
                "roughness": 0.96,
                "metallic": 0.0,
                "source": "Dark café herb potting soil",
            },
            "shaker_salt": {
                "base_color": srgb_to_linear((0.90, 0.89, 0.86)),
                "roughness": 0.16,
                "metallic": 0.0,
                "source": "SimReady grocery_condiment_saltShaker_a01 (CC-BY-4.0) fluted glass shaker",
            },
            "shaker_pep": {
                "base_color": srgb_to_linear((0.24, 0.18, 0.14)),
                "roughness": 0.18,
                "metallic": 0.0,
                "source": "SimReady grocery_condiment_pepperShaker_a01 (CC-BY-4.0) fluted glass shaker",
            },
            "chrome_metal": {
                "base_color": [0.88, 0.88, 0.90],
                "roughness": 0.24,
                "metallic": 0.82,
                "double_sided": True,
                "source": "SimReady dishware_cutlery_teaspoon_a01 (CC-BY-4.0) & shaker caps",
            },
            "plant_green": {
                "base_color": srgb_to_linear((0.21, 0.41, 0.16)),
                "roughness": 0.44,
                "metallic": 0.0,
                "double_sided": True,
                "source": "Poly Haven potted_plant_02 & potted_plant_04 (CC0 1.0) foliage",
            },
            "espresso_dark": {
                "base_color": srgb_to_linear((0.18, 0.09, 0.04)),
                "roughness": 0.10,
                "metallic": 0.0,
                "source": "Dark espresso crema meniscus",
            },
            "pedestal_charcoal": {
                "base_color": srgb_to_linear((0.16, 0.17, 0.18)),
                "roughness": 0.46,
                "metallic": 0.35,
                "source": "Matte charcoal café service pedestal",
            },
        },
        "assign": [
            {"geoms": "floor_oak", "material": "floor_oak"},
            {"geoms": "ceiling_plaster", "material": "ceiling"},
            {"geoms": "wall_grey_back_*", "material": "wall_grey_xz"},
            {"geoms": "wall_grey_arch_spandrel", "material": "wall_grey_xz"},
            {"geoms": "wall_grey_front", "material": "wall_grey_xz"},
            {"geoms": "wall_grey_left", "material": "wall_grey_yz"},
            {"geoms": "moulding_*", "material": "moulding_grey"},
            {"geoms": "baseboard_*", "material": "moulding_grey"},
            {"geoms": "brick_back_alcove", "material": "brick_xz"},
            {"geoms": "brick_right_wall", "material": "brick_yz"},
            {"geoms": "wood_*", "material": "dark_wood_xz"},
            {"geoms": "woodyz_*", "material": "dark_wood_yz"},
            {"geoms": "woodxy_*", "material": "dark_wood_xy"},
            {"geoms": "painting_frame*", "material": "dark_wood_xz"},
            {"geoms": "painting_canvas", "material": "painting"},
            {"geoms": "print1_canvas", "material": "print_1"},
            {"geoms": "print2_canvas", "material": "print_2"},
            {"geoms": "iron_*", "material": "wrought_iron"},
            {"geoms": "candle_*", "material": "candle_cream"},
            {"geoms": "sconce_shade_*", "material": "sconce_glow"},
            {"geoms": "booth_base", "material": "booth_taupe_xz"},
            {"geoms": "booth_back", "material": "booth_taupe_xz"},
            {"geoms": "booth_bg_base", "material": "booth_taupe_xz"},
            {"geoms": "booth_bg_back", "material": "booth_taupe_xz"},
            {"geoms": "*_seat_xy", "material": "booth_taupe_xy"},
            {"geoms": "chair_left_wood", "material": "chair_wood"},
            {"geoms": "pillow_mustard_*", "material": "pillow_mustard"},
            {"geoms": "pillow_crimson_*", "material": "pillow_crimson"},
            {"geoms": "runner_*", "material": "green_runner"},
            {"geoms": "menu_card_mesh", "material": "menu_card"},
            {"geoms": "napkin_*", "material": "paper_napkin"},
            {"geoms": "kraft_*", "material": "kraft_paper"},
            {"geoms": "shaker_salt_*", "material": "shaker_salt"},
            {"geoms": "shaker_pep_*", "material": "shaker_pep"},
            {"geoms": "chrome_*", "material": "chrome_metal"},
            {"geoms": "ceramic_*", "material": "ceramic_cream"},
            {"geoms": "stoneware_*", "material": "stoneware_dark"},
            {"geoms": "herb_soil_*", "material": "potting_soil"},
            {"geoms": "foliage_*", "material": "plant_green"},
            {"geoms": "espresso_*", "material": "espresso_dark"},
            {"geoms": "pedestal_*", "material": "pedestal_charcoal"},
        ],
    }
    (look_dir / "cafe_room.json").write_text(json.dumps(room_look, separators=(",", ":")) + "\n", encoding="utf-8")

    sponge_look = {
        "schema": "scene-recon.look.v2",
        "object": "sponge",
        "materials": {
            "yellow_foam": {
                "base_color": [0.95, 0.93, 0.88],
                "roughness": 0.90,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/sponge_yellow.jpg", "projection": "planar_xy", "size": [0.06, 0.08]},
                "source": "SimReady cleaning_sponge_e01 (CC-BY-4.0), porous yellow cellulose sponge",
            },
            "green_scourer": {
                "base_color": srgb_to_linear((0.14, 0.32, 0.16)),
                "roughness": 0.96,
                "metallic": 0.0,
                "source": "SimReady cleaning_sponge_e01 (CC-BY-4.0), green abrasive scourer",
            },
        },
        "assign": [
            {"geoms": "foam", "material": "yellow_foam"},
            {"geoms": "scourer", "material": "green_scourer"},
        ],
    }
    (look_dir / "sponge.json").write_text(json.dumps(sponge_look, indent=2) + "\n", encoding="utf-8")

    bottle_look = {
        "schema": "scene-recon.look.v2",
        "object": "bottle",
        "materials": {
            "amber_glass": {
                "base_color": srgb_to_linear((0.55, 0.28, 0.09)),
                "roughness": 0.06,
                "metallic": 0.0,
                "transmission": 0.82,
                "ior": 1.52,
                "source": "SimReady food_beverage_beerBottle_a01 (CC-BY-4.0), amber glass café syrup bottle",
            },
            "kraft_label": {
                "base_color": srgb_to_linear((0.86, 0.80, 0.68)),
                "roughness": 0.78,
                "metallic": 0.0,
                "source": "SimReady food_beverage_beerBottle_a01 (CC-BY-4.0), cream-kraft bottle label",
            },
            "cap_matte": {
                "base_color": srgb_to_linear((0.08, 0.08, 0.09)),
                "roughness": 0.34,
                "metallic": 0.12,
                "source": "SimReady food_beverage_beerBottle_a01 (CC-BY-4.0), black bottle cap",
            },
        },
        "assign": [
            {"geoms": "glass_body", "material": "amber_glass"},
            {"geoms": "label_band", "material": "kraft_label"},
            {"geoms": "cap_black", "material": "cap_matte"},
        ],
    }
    (look_dir / "bottle.json").write_text(json.dumps(bottle_look, indent=2) + "\n", encoding="utf-8")


def look_at_quat_xyzw(eye: list[float], target: list[float], up=(0.0, 0.0, 1.0)) -> list[float]:
    from scipy.spatial.transform import Rotation
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.column_stack([right, down, fwd])
    return [round(float(x), 6) for x in Rotation.from_matrix(R).as_quat()]


def area_emit_quat_xyzw(emit_dir: tuple[float, float, float]) -> list[float]:
    from scipy.spatial.transform import Rotation
    z = -np.array(emit_dir, dtype=np.float64)
    z /= np.linalg.norm(z)
    ref = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return [round(float(v), 6) for v in Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()]


def build_scene(root: Path, shas: dict[str, str]) -> None:

    appearance = {
        "schema": "ars.render-appearance.v2",
        "materials": [
            {
                "shapes": "cafe_table",
                "base_color": [0.90, 0.88, 0.86],
                "roughness": 0.44,
                "metallic": 0.0,
                "base_color_texture": {
                    "path": "evidence/look/tex/walnut_table.jpg",
                    "projection": "planar_xy",
                    "size": [0.96, 0.70],
                },
            }
        ],
    }
    (root / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n", encoding="utf-8")

    lighting = {
        "key_light": False,
        "lights": [
            {
                "type": "area",
                "shape": "rectangle",
                "position": [0.10, 0.30, 2.86],
                "size": 1.70,
                "size_y": 1.35,
                "quaternion": area_emit_quat_xyzw((0.0, 0.0, -1.0)),
                "color": [1.0, 0.92, 0.82],
                "intensity_lm": 340.0,
            },
            {
                "type": "area",
                "shape": "rectangle",
                "position": [-2.00, -0.35, 1.65],
                "size": 1.50,
                "size_y": 1.40,
                "quaternion": area_emit_quat_xyzw((0.92, 0.36, -0.16)),
                "color": [0.88, 0.94, 1.0],
                "intensity_lm": 320.0,
            },
        ],
        "environment": {
            "hdr": "../../../content/environments/lebombo_2k.hdr",
            "multiplier": 0.22,
            "rotation_deg": 45.0,
        },
        "view": {
            "tone_mapper": "ACES_1_3",
            "exposure_ev": -0.98,
        },
    }

    cameras = [
        {
            "id": "hero_view",
            "model": "pinhole",
            "width": 1280,
            "height": 720,
            "intrinsics": {"fx": 880.0, "fy": 880.0, "cx": 640.0, "cy": 360.0},
            "mount": {
                "kind": "world",
                "position": [-0.36, -1.26, 1.38],
                "quaternion": look_at_quat_xyzw([-0.36, -1.26, 1.38], [0.10, 0.35, 0.86]),
            },
        },
        {
            "id": "room_ref_view",
            "model": "pinhole",
            "width": 1280,
            "height": 720,
            "intrinsics": {"fx": 820.0, "fy": 820.0, "cx": 640.0, "cy": 360.0},
            "mount": {
                "kind": "world",
                "position": [-0.88, -1.28, 1.46],
                "quaternion": look_at_quat_xyzw([-0.88, -1.28, 1.46], [0.35, 1.15, 1.12]),
            },
        },
        {
            "id": "table_closeup",
            "model": "pinhole",
            "width": 960,
            "height": 540,
            "intrinsics": {"fx": 820.0, "fy": 820.0, "cx": 480.0, "cy": 270.0},
            "mount": {
                "kind": "world",
                "position": [0.12, -0.68, 1.12],
                "quaternion": look_at_quat_xyzw([0.12, -0.68, 1.12], [0.36, 0.02, 0.77]),
            },
        },
    ]

    stain_mask = {
        "projection": "surface",
        "side": "+",
        "plane": "xy",
        "anchor": [-0.07, -0.02],
        "shapes": [
            {"kind": "ring", "center": [-0.11, -0.05], "radius": 0.043, "width": 0.011},
            {"kind": "ring", "center": [-0.01, 0.03], "radius": 0.036, "width": 0.010},
            {"kind": "blob", "center": [-0.06, 0.00], "radius": 0.034, "roughness": 0.38, "seed": 7},
            {"kind": "scatter", "bounds": [[-0.14, -0.09], [0.03, 0.06]], "count": 9, "radius": 0.009, "seed": 11},
        ],
    }

    from scipy.spatial.transform import Rotation
    tipped_quat = [round(float(x), 6) for x in Rotation.from_euler("y", 90.0, degrees=True).as_quat()]

    scene = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 60,
        "substeps": 8,
        "solver_iterations": 100,
        "contact_gap": 0.0,
        "ground_height": 0.0,
        "bodies": [],
        "robots": [
            {
                "name": "arm",
                "pack": "../../../content/robots/assemblies/flexiv-rizon4-robotiq-2f85/manifest.json",
                "source_root": "../../../content/robots/assemblies/flexiv-rizon4-robotiq-2f85",
                "position": [-0.56, -0.02, 0.425],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        "objects": [
            {
                "name": "cafe_room",
                "pack": "packs/cafe_room/manifest.json",
                "pack_sha256": shas["cafe_room"],
                "source_root": ".",
                "position": [0.0, 0.0, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "name": "sponge",
                "pack": "packs/cafe_sponge/manifest.json",
                "pack_sha256": shas["cafe_sponge"],
                "source_root": ".",
                "position": [-0.14, -0.20, TABLE_TOP + 0.0245],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "name": "bottle",
                "pack": "packs/syrup_bottle/manifest.json",
                "pack_sha256": shas["syrup_bottle"],
                "source_root": ".",
                "position": [0.12, 0.185, TABLE_TOP + 0.0335],
                "quaternion": tipped_quat,
            },
        ],
        "statics": [
            {
                "name": "cafe_table",
                "kind": "box",
                "position": [0.08, 0.0, TABLE_TOP - 0.018],
                "half_extents": [0.48, 0.35, 0.018],
                "friction": 0.55,
            }
        ],
        "contaminated_surfaces": [
            {
                "name": "espresso_rings",
                "shape": "cafe_table",
                "mask": stain_mask,
                "color": [0.045, 0.016, 0.006],
                "tools": [
                    {
                        "body": "sponge/pad",
                        "class": "sponge",
                        "source": "assumed",
                    }
                ],
            }
        ],
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
        "camera_renderer": "ovrtx_reference",
        "lighting": lighting,
    }
    (root / "scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--cc0-dir", type=Path, default=None,
                        help="Directory holding raw 1K CC0 Poly Haven & CMA source textures.")
    parser.add_argument("--fetch-cc0", type=Path, default=None,
                        help="Download CC0 textures into this directory before building.")
    parser.add_argument("--blender", type=Path, default=None,
                        help="Optional Blender 4.5 binary to regenerate OBJ meshes via model_blender.py.")
    parser.add_argument("--asset-lib", type=Path, default=None,
                        help="Asset library root (required with --blender).")
    parser.add_argument("--cc0-models", type=Path, default=None,
                        help="CC0 Poly Haven GLTF models root (required with --blender).")
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cc0_dir = args.cc0_dir or (Path(os.environ["ARS_CC0_TEX_DIR"]) if os.environ.get("ARS_CC0_TEX_DIR") else None)
    if args.fetch_cc0 is not None:
        cc0_dir = args.fetch_cc0.resolve()
        fetch_cc0_sources(cc0_dir)
    if args.blender is not None:
        assert args.asset_lib and args.cc0_models, "--blender requires --asset-lib and --cc0-models"
        subprocess.check_call([
            str(args.blender), "-b", "--factory-startup",
            "--python", str(HERE / "model_blender.py"), "--",
            "--out", str(out), "--asset-lib", str(args.asset_lib), "--cc0-models", str(args.cc0_models),
        ])
    build_textures(out / "evidence" / "look" / "tex", cc0_dir)
    shas = build_packs(out)
    build_look_files(out)
    build_scene(out, shas)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    print(f"Built cafe-bar showcase at {out} ({total / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
