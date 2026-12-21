"""Build the 1:1 Poly Haven 'blinds' sunlit kitchen showcase with CC0 PBR textures.

Recreates the Poly Haven 'blinds' kitchen (CC0 1.0) with 28 physical backlit Venetian blind
slats casting real morning sunlight stripes across a varnished butcher-block oak countertop,
portrait cream glazed ceramic wall tiles, warm honey/cream cabinets with wood handles,
rich everyday kitchen clutter (table salt canister, spice jars, warming tray with coiled
power cord & plug, hanging black utensils, red woven placemat, stockpot, slow cooker,
food processor, electric kettle), composed KUKA iiwa 14 + Wonik Allegro Right,
and both scene.json (PBF 120 mL water pour) and scene_mpm.json (MPM rice pour + dough press).

Derived CC0 PBR textures (from ambientCG / Poly Haven raw 1K packs stored in
examples-showcase-media/raw/cc0-textures-wp2/) are committed under ./tex/ so a plain
GitHub clone runs out-of-the-box with zero external paths; pass --cc0-dir to re-derive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from ars.world.render.cameras import look_at_matrix, xform_from_matrix
from ars.world.robots.parts.compose import compose_tree

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
COMMITTED_TEX = HERE / "tex"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_rgb(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0


def _load_gray(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0


def _save_jpg(path: Path, arr: np.ndarray, quality: int = 84) -> None:
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(path, quality=quality, optimize=True)


def _make_orm(ao: np.ndarray, rough: np.ndarray, metal: np.ndarray) -> np.ndarray:
    return np.stack((ao, rough, metal), axis=-1)


def derive_textures_from_cc0(cc0_dir: Path, dst_dir: Path) -> None:
    """Derive compact CC0 PBR textures from raw 1K ambientCG / Poly Haven packs."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    cc0_dir = cc0_dir.resolve()

    # 1. Varnished butcher-block oak countertop (ambientCG WoodFloor051, CC0 1.0)
    # Graded to natural warm honey-amber oak strips (realistic varnished wood, zero cartoon saturation)
    bc_diff = _load_rgb(cc0_dir / "WoodFloor051/WoodFloor051_1K-JPG_Color.jpg", 512)
    bc_diff = np.power(np.clip(bc_diff, 1e-4, 1.0), 1.18) * np.array([0.74, 0.56, 0.38], dtype=np.float32)
    bc_ao = _load_gray(cc0_dir / "WoodFloor051/WoodFloor051_1K-JPG_AmbientOcclusion.jpg", 384)
    bc_rgh = np.clip(_load_gray(cc0_dir / "WoodFloor051/WoodFloor051_1K-JPG_Roughness.jpg", 384) * 0.36 + 0.08, 0.11, 0.38)
    bc_nrm = 0.5 + (_load_rgb(cc0_dir / "WoodFloor051/WoodFloor051_1K-JPG_NormalGL.jpg", 384) - 0.5) * 0.48
    _save_jpg(dst_dir / "counter_wood_diff.jpg", bc_diff, 84)
    _save_jpg(dst_dir / "counter_wood_orm.jpg", _make_orm(bc_ao, bc_rgh, np.zeros_like(bc_rgh)), 80)
    _save_jpg(dst_dir / "counter_wood_nrm.jpg", bc_nrm, 82)

    # 2. Glazed cream ceramic kitchen wall tiles (ambientCG Tiles107, CC0 1.0)
    # Subtle natural per-tile kiln glaze tone variation on top of scanned Tiles107 bevel & grout
    t_diff = _load_rgb(cc0_dir / "Tiles107/Tiles107_1K-JPG_Color.jpg", 512)
    t_ao = _load_gray(cc0_dir / "Tiles107/Tiles107_1K-JPG_AmbientOcclusion.jpg", 384)
    t_rgh = np.clip(_load_gray(cc0_dir / "Tiles107/Tiles107_1K-JPG_Roughness.jpg", 384) * 0.55 + 0.14, 0.14, 0.88)
    t_nrm = _load_rgb(cc0_dir / "Tiles107/Tiles107_1K-JPG_NormalGL.jpg", 384)
    yy, xx = np.mgrid[0:512, 0:512]
    tid = (yy // 128) * 4 + (xx // 128)
    rng = np.random.default_rng(20261217)
    tvar = rng.uniform(-0.045, 0.045, size=16)[tid][..., None]
    twarm = rng.uniform(-0.020, 0.020, size=(16, 3))[tid]
    grout = (t_diff.mean(axis=-1, keepdims=True) < 0.72).astype(np.float32)
    # Slightly darker warm aged grout + subtle per-tile warm cream/beige ceramic variation
    t_graded = np.clip(
        t_diff * np.array([0.84, 0.76, 0.62], dtype=np.float32) * (1.0 - 0.16 * grout)
        + (1.0 - grout) * (tvar + twarm),
        0.14,
        0.94,
    )
    _save_jpg(dst_dir / "wall_tile_diff.jpg", t_graded, 84)
    _save_jpg(dst_dir / "wall_tile_orm.jpg", _make_orm(t_ao, t_rgh, np.zeros_like(t_rgh)), 80)
    _save_jpg(dst_dir / "wall_tile_nrm.jpg", t_nrm, 82)

    # 3. Ceramic kitchen floor tiles (ambientCG Tiles142, CC0 1.0)
    fl_diff = _load_rgb(cc0_dir / "Tiles142/Tiles142_1K-JPG_Color.jpg", 384) * np.array([0.80, 0.72, 0.62], dtype=np.float32)
    fl_rgh = np.clip(_load_gray(cc0_dir / "Tiles142/Tiles142_1K-JPG_Roughness.jpg", 384) * 0.55 + 0.24, 0.24, 0.84)
    fl_nrm = _load_rgb(cc0_dir / "Tiles142/Tiles142_1K-JPG_NormalGL.jpg", 384)
    _save_jpg(dst_dir / "floor_tile_diff.jpg", fl_diff, 82)
    _save_jpg(dst_dir / "floor_tile_orm.jpg", _make_orm(np.ones_like(fl_rgh), fl_rgh, np.zeros_like(fl_rgh)), 78)
    _save_jpg(dst_dir / "floor_tile_nrm.jpg", fl_nrm, 80)

    # 4. Warm beech/maple cabinet wood (ambientCG Wood092, CC0 1.0) + dark trim (ambientCG Wood066)
    cab_diff = _load_rgb(cc0_dir / "Wood092/Wood092_1K-JPG_Color.jpg", 384)
    cab_diff = np.power(np.clip(cab_diff, 1e-4, 1.0), 1.08) * np.array([0.86, 0.74, 0.56], dtype=np.float32)
    _save_jpg(dst_dir / "cab_wood_diff.jpg", cab_diff, 82)
    wt_diff = _load_rgb(cc0_dir / "Wood066/Wood066_1K-JPG_Color.jpg", 384) * np.array([0.82, 0.70, 0.56], dtype=np.float32)
    _save_jpg(dst_dir / "wood_trim_diff.jpg", wt_diff, 82)

    # 5. Oak cutting board (Poly Haven oak_veneer_01, CC0 1.0)
    ob_diff = _load_rgb(cc0_dir / "oak_veneer_01/oak_veneer_01_diff_1k.jpg", 384)
    ob_nrm = _load_rgb(cc0_dir / "oak_veneer_01/oak_veneer_01_nor_gl_1k.jpg", 384)
    _save_jpg(dst_dir / "prep_board_diff.jpg", ob_diff, 82)
    _save_jpg(dst_dir / "prep_board_nrm.jpg", ob_nrm, 80)

    # 6. Crimson woven kitchen placemat (ambientCG Fabric036, CC0 1.0)
    fb_diff = _load_rgb(cc0_dir / "Fabric036/Fabric036_1K-JPG_Color.jpg", 384)
    fb_nrm = _load_rgb(cc0_dir / "Fabric036/Fabric036_1K-JPG_NormalGL.jpg", 384)
    fb_lum = fb_diff.mean(axis=-1, keepdims=True)
    pm = fb_lum * np.array([0.74, 0.06, 0.05], dtype=np.float32)
    yy2, xx2 = np.mgrid[0:384, 0:384].astype(np.float32) / 384.0
    border = ((np.abs(xx2 - 0.5) > 0.43) & (np.abs(xx2 - 0.5) < 0.455)) | ((np.abs(yy2 - 0.5) > 0.41) & (np.abs(yy2 - 0.5) < 0.44))
    motif = (np.sin(xx2 * 18.0) * np.sin(yy2 * 14.0) > 0.72) & (np.abs(xx2 - 0.5) < 0.38) & (np.abs(yy2 - 0.5) < 0.36)
    pm = np.where(border[..., None], pm * 0.65 + np.array([0.24, 0.12, 0.05], dtype=np.float32), pm)
    pm = np.where(motif[..., None], pm * 0.72 + np.array([0.20, 0.09, 0.04], dtype=np.float32), pm)
    _save_jpg(dst_dir / "placemat_diff.jpg", pm, 82)
    _save_jpg(dst_dir / "placemat_nrm.jpg", fb_nrm, 78)

    # 7. Brushed stainless steel for stockpot, slow cooker & kettle (ambientCG Metal009, CC0 1.0)
    s_diff = _load_rgb(cc0_dir / "Metal009/Metal009_1K-JPG_Color.jpg", 384)
    s_lum = 0.299 * s_diff[..., 0] + 0.587 * s_diff[..., 1] + 0.114 * s_diff[..., 2]
    s_diff = np.clip(np.stack((s_lum * 1.22, s_lum * 1.23, s_lum * 1.25), axis=-1), 0.58, 0.92)
    s_rgh = np.clip(_load_gray(cc0_dir / "Metal009/Metal009_1K-JPG_Roughness.jpg", 384) * 0.45 + 0.12, 0.14, 0.34)
    s_met = np.clip(_load_gray(cc0_dir / "Metal009/Metal009_1K-JPG_Metalness.jpg", 384) * 0.12 + 0.88, 0.86, 0.98)
    _save_jpg(dst_dir / "steel_diff.jpg", s_diff, 82)
    _save_jpg(dst_dir / "steel_orm.jpg", _make_orm(np.ones_like(s_rgh), s_rgh, s_met), 78)


def prepare_textures(tex_dir: Path, cc0_dir: Path | None = None) -> None:
    """Populate out_dir/tex from --cc0-dir or committed derived CC0 textures."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    if cc0_dir is not None:
        derive_textures_from_cc0(cc0_dir, tex_dir)
    elif COMMITTED_TEX.is_dir():
        for src in COMMITTED_TEX.glob("*.jpg"):
            shutil.copy2(src, tex_dir / src.name)
    else:
        raise FileNotFoundError(f"Missing committed CC0 textures in {COMMITTED_TEX}; pass --cc0-dir.")


def _write_pack(pack_dir: Path, pack_id: str, xml_text: str, *, active: bool = False) -> tuple[Path, str]:
    model_dir = pack_dir / pack_id
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.xml").write_text(xml_text, encoding="utf-8")
    sem = pack_dir / "semantics.json"
    if active:
        sem.write_text(json.dumps({"home": "home"}, indent=2) + "\n", encoding="utf-8")
    else:
        sem.write_text("{}\n", encoding="utf-8")
    manifest = pack_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "id": pack_id,
                "source": "agent",
                "entry": f"{pack_id}/model.xml",
                "semantics": "semantics.json",
                "semantics_sha256": _sha256(sem),
                "overrides": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest, _sha256(manifest)


def _octagonal_vessel_geoms(prefix: str, inner_r: float, wall: float, height: float, floor_t: float, mat: str) -> list[str]:
    """Watertight 8-sided thick-walled vessel with flush cylinder base + overlapping box staves."""
    lines = []
    outer_r = inner_r + wall
    lines.append(
        f'      <geom name="{prefix}_floor" type="cylinder" pos="0 0 {floor_t/2:.5f}" '
        f'size="{outer_r:.5f} {floor_t/2:.5f}" material="{mat}"/>'
    )
    mid_r = inner_r + wall * 0.5
    side_half = outer_r * math.tan(math.pi / 8.0) + wall * 0.42
    z_mid = floor_t + height * 0.5
    for k in range(8):
        ang = k * math.pi / 4.0
        cx, cy = mid_r * math.cos(ang), mid_r * math.sin(ang)
        lines.append(
            f'      <geom name="{prefix}_wall_{k}" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {z_mid:.5f}" euler="0 0 {ang:.5f}" '
            f'size="{wall*0.5:.5f} {side_half:.5f} {height*0.5:.5f}" material="{mat}"/>'
        )
    return lines


def _cable_segments(prefix: str, pts: list[tuple[float, float, float]], radius: float = 0.0038, mat: str = "cable_black") -> list[str]:
    """Build a realistic resting appliance power cord from 3D control points."""
    lines = []
    for i in range(len(pts) - 1):
        x0, y0, z0 = pts[i]
        x1, y1, z1 = pts[i + 1]
        xc, yc, zc = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-5:
            continue
        yaw = math.atan2(dy, dx)
        horiz = math.hypot(dx, dy)
        pitch = math.atan2(horiz, dz)
        # Cylinder axis is local +Z -> rotate by pitch around Y then yaw around Z
        lines.append(
            f'      <geom name="{prefix}_{i:02d}" type="capsule" fromto="{x0:.4f} {y0:.4f} {z0:.4f} '
            f'{x1:.4f} {y1:.4f} {z1:.4f}" size="{radius:.4f}" contype="0" conaffinity="0" material="{mat}"/>'
        )
    return lines


def build_room_xml() -> str:
    """1:1 recreation of the Poly Haven 'blinds' sunlit kitchen room (Z-up, floor Z=0, counter top Z=0.88)."""
    geoms: list[str] = []
    geoms.append('      <geom name="floor_main" type="box" pos="0.15 -0.60 -0.02" size="2.10 1.60 0.02" material="floor_tile"/>')
    geoms.append('      <geom name="ceiling_main" type="box" pos="0.15 -0.60 2.57" size="2.10 1.60 0.02" material="ceiling"/>')

    # Back wall at Y = +0.66 with REAL OPEN WINDOW X in [-0.96, +0.40], Z in [1.13, 2.24]
    # (NO opaque blocker box behind window so directional morning sun shoots right through the 28 blind slats!)
    geoms.append('      <geom name="wall_back_low" type="box" pos="0.15 0.69 0.565" size="1.75 0.03 0.565" material="wall_tile"/>')
    geoms.append('      <geom name="wall_back_top" type="box" pos="0.15 0.69 2.405" size="1.75 0.03 0.165" material="wall_tile"/>')
    geoms.append('      <geom name="wall_back_left" type="box" pos="-1.28 0.69 1.685" size="0.32 0.03 0.555" material="wall_tile"/>')
    geoms.append('      <geom name="wall_back_right" type="box" pos="1.14 0.69 1.685" size="0.74 0.03 0.555" material="wall_tile"/>')

    # Left & right tiled walls + rear wall behind camera (for realistic dark-room indoor reflections)
    geoms.append('      <geom name="wall_left_rear" type="box" pos="-1.58 0.20 1.28" size="0.03 0.50 1.28" material="wall_tile"/>')
    geoms.append('      <geom name="wall_right" type="box" pos="1.88 -0.60 1.28" size="0.03 1.30 1.28" material="wall_tile"/>')
    geoms.append('      <geom name="wall_behind_cam" type="box" pos="0.15 -2.20 1.28" size="2.10 0.03 1.28" material="wall_shade"/>')

    # Terracotta/red-brown timber window casing & mullions (matching Poly Haven blinds!)
    geoms.append('      <geom name="win_sill" type="box" pos="-0.28 0.662 1.128" size="0.70 0.055 0.015" material="win_frame"/>')
    geoms.append('      <geom name="win_head" type="box" pos="-0.28 0.662 2.248" size="0.70 0.055 0.018" material="win_frame"/>')
    geoms.append('      <geom name="win_jamb_l" type="box" pos="-0.965 0.662 1.688" size="0.022 0.055 0.56" material="win_frame"/>')
    geoms.append('      <geom name="win_jamb_r" type="box" pos="0.405 0.662 1.688" size="0.022 0.055 0.56" material="win_frame"/>')
    geoms.append('      <geom name="win_mullion_l" type="box" pos="-0.52 0.700 1.688" size="0.022 0.024 0.55" material="win_frame"/>')
    geoms.append('      <geom name="win_mullion_r" type="box" pos="-0.04 0.700 1.688" size="0.022 0.024 0.55" material="win_frame"/>')
    # 28 physical angled Venetian blind slats casting crisp alternating morning sun stripes!
    for i in range(28):
        z = 1.168 + i * 0.038
        geoms.append(
            f'      <geom name="blind_slat_{i:02d}" type="box" pos="-0.28 0.664 {z:.4f}" '
            f'euler="0.12 0 0" size="0.678 0.0165 0.0014" contype="0" conaffinity="0" material="blind_slat"/>'
        )
    # Vertical blind ladder tapes & pull cords
    for cx in (-0.78, -0.32, 0.16):
        geoms.append(
            f'      <geom name="blind_cord_{int((cx+1)*100)}" type="box" pos="{cx:.2f} 0.648 1.688" '
            f'size="0.004 0.002 0.535" contype="0" conaffinity="0" material="win_frame"/>'
        )
    geoms.append('      <geom name="blind_bottom_rail" type="box" pos="-0.28 0.662 1.150" size="0.678 0.015 0.008" material="win_frame"/>')

    # Glossy varnished butcher-block oak L-shaped countertop (top surface Z = 0.880)
    geoms.append('      <geom name="counter_main" type="box" pos="0.325 0.34 0.860" size="1.525 0.32 0.020" material="wood_counter"/>')
    geoms.append('      <geom name="counter_peninsula" type="box" pos="-0.775 -0.40 0.860" size="0.425 0.42 0.020" material="wood_counter"/>')
    geoms.append('      <geom name="counter_right_ret" type="box" pos="1.55 -0.45 0.860" size="0.30 0.47 0.020" material="wood_counter"/>')

    # Lower cream cabinets with warm wood edge trim & curved arched wooden handles (matching photo!)
    geoms.append('      <geom name="cab_low_body" type="box" pos="0.35 0.37 0.46" size="1.48 0.28 0.38" material="cream_cab"/>')
    geoms.append('      <geom name="cab_low_kick" type="box" pos="0.35 0.42 0.04" size="1.48 0.23 0.04" material="wood_trim"/>')
    geoms.append('      <geom name="cab_low_peninsula" type="box" pos="-0.775 -0.40 0.42" size="0.39 0.38 0.42" material="cream_cab"/>')
    geoms.append('      <geom name="cab_low_right" type="box" pos="1.56 -0.45 0.46" size="0.28 0.45 0.38" material="cream_cab"/>')
    for i, dx in enumerate((-0.10, 0.34, 0.78, 1.22)):
        geoms.append(f'      <geom name="low_door_{i}" type="box" pos="{dx:.2f} 0.084 0.45" size="0.205 0.010 0.35" material="cream_cab"/>')
        geoms.append(f'      <geom name="low_door_trim_{i}" type="box" pos="{dx:.2f} 0.082 0.805" size="0.205 0.012 0.008" material="wood_trim"/>')
        geoms.append(f'      <geom name="low_handle_{i}" type="box" pos="{dx:.2f} 0.062 0.72" size="0.045 0.007 0.008" material="wood_trim"/>')
        geoms.append(f'      <geom name="low_hdl_l_{i}" type="box" pos="{dx-0.038:.3f} 0.072 0.72" size="0.007 0.010 0.008" material="wood_trim"/>')
        geoms.append(f'      <geom name="low_hdl_r_{i}" type="box" pos="{dx+0.038:.3f} 0.072 0.72" size="0.007 0.010 0.008" material="wood_trim"/>')
    # Right return lower cabinet door & curved wood handle
    geoms.append('      <geom name="low_r_door" type="box" pos="1.275 -0.35 0.45" size="0.010 0.28 0.35" material="cream_cab"/>')
    geoms.append('      <geom name="low_r_hdl" type="box" pos="1.255 -0.22 0.72" size="0.008 0.045 0.008" material="wood_trim"/>')

    # Upper warm honey-wood/cream cabinets right of window + matte black sloped range hood (matching blinds ref!)
    geoms.append('      <geom name="up_cab_1" type="box" pos="0.64 0.48 1.87" size="0.195 0.175 0.39" material="cab_wood"/>')
    geoms.append('      <geom name="up_cab_1_trim" type="box" pos="0.448 0.48 1.87" size="0.008 0.178 0.394" material="wood_trim"/>')
    geoms.append('      <geom name="up_cab_1_hdl" type="box" pos="0.60 0.296 1.54" size="0.044 0.008 0.008" material="wood_trim"/>')
    geoms.append('      <geom name="hood_upper" type="box" pos="1.14 0.50 2.07" size="0.295 0.165 0.19" material="cab_wood"/>')
    geoms.append('      <geom name="hood_box" type="box" pos="1.14 0.44 1.76" size="0.295 0.225 0.11" material="metal_dark"/>')
    geoms.append('      <geom name="hood_visor" type="box" pos="1.14 0.24 1.66" euler="0.44 0 0" size="0.295 0.095 0.014" material="metal_dark"/>')
    geoms.append('      <geom name="up_cab_2" type="box" pos="1.64 0.48 1.87" size="0.205 0.175 0.39" material="cab_wood"/>')
    geoms.append('      <geom name="up_cab_3" type="box" pos="1.68 0.05 1.87" size="0.175 0.25 0.39" material="cab_wood"/>')
    geoms.append('      <geom name="up_cab_4" type="box" pos="1.68 -0.48 1.87" size="0.175 0.25 0.39" material="cab_wood"/>')
    for i, cy in enumerate((0.05, -0.48)):
        geoms.append(f'      <geom name="up_r_hdl_{i}" type="box" pos="1.498 {cy:.2f} 1.54" size="0.008 0.045 0.008" material="wood_trim"/>')

    # Black 4-burner gas/glass cooktop with cast-iron burner grids & right-side knobs
    geoms.append('      <geom name="cooktop_glass" type="box" pos="1.10 0.33 0.885" size="0.275 0.24 0.005" material="glass_dark"/>')
    geoms.append('      <geom name="cooktop_trim" type="box" pos="1.10 0.33 0.882" size="0.285 0.25 0.003" material="metal_dark"/>')
    for bi, (bx, by, br) in enumerate(((0.98, 0.22, 0.068), (1.20, 0.22, 0.058), (0.98, 0.43, 0.058), (1.20, 0.43, 0.072))):
        geoms.append(f'      <geom name="burner_{bi}" type="cylinder" pos="{bx:.2f} {by:.2f} 0.893" size="{br:.3f} 0.004" material="metal_dark"/>')
        geoms.append(f'      <geom name="burner_gx_{bi}" type="box" pos="{bx:.2f} {by:.2f} 0.900" size="{br*1.3:.3f} 0.005 0.005" material="metal_dark"/>')
        geoms.append(f'      <geom name="burner_gy_{bi}" type="box" pos="{bx:.2f} {by:.2f} 0.900" size="0.005 {br*1.3:.3f} 0.005" material="metal_dark"/>')
    for ki, ky in enumerate((0.18, 0.26, 0.34, 0.42)):
        geoms.append(f'      <geom name="hob_knob_{ki}" type="cylinder" pos="1.34 {ky:.2f} 0.896" size="0.013 0.008" material="metal_dark"/>')

    # Backsplash twin electrical outlet (with sockets & switches) + red wall clip + hanging black kitchen utensils!
    geoms.append('      <geom name="wall_outlet" type="box" pos="0.59 0.655 1.18" size="0.068 0.006 0.042" material="plastic_white"/>')
    geoms.append('      <geom name="wall_out_s1" type="box" pos="0.555 0.648 1.18" size="0.014 0.002 0.014" material="metal_dark"/>')
    geoms.append('      <geom name="wall_out_s2" type="box" pos="0.625 0.648 1.18" size="0.014 0.002 0.014" material="metal_dark"/>')
    geoms.append('      <geom name="wall_red_clip" type="box" pos="0.49 0.650 1.29" size="0.016 0.011 0.056" material="accent_red"/>')
    # Hanging black utensils with distinct silhouettes (turner, oval spoon, round ladle, fork)
    geoms.append('      <geom name="utensil_rail" type="cylinder" pos="0.88 0.642 1.44" euler="0 1.5708 0" size="0.004 0.115" material="steel_brushed"/>')
    geoms.append('      <geom name="utensil_h_0" type="cylinder" pos="0.80 0.640 1.355" size="0.0045 0.082" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_b_0" type="box" pos="0.80 0.640 1.245" size="0.020 0.003 0.034" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_h_1" type="cylinder" pos="0.855 0.640 1.350" size="0.0045 0.085" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_b_1" type="ellipsoid" pos="0.855 0.640 1.242" size="0.016 0.006 0.028" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_h_2" type="cylinder" pos="0.910 0.640 1.355" size="0.0045 0.082" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_b_2" type="sphere" pos="0.910 0.634 1.255" size="0.022" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_h_3" type="cylinder" pos="0.960 0.640 1.360" size="0.0045 0.078" material="metal_dark"/>')
    geoms.append('      <geom name="utensil_b_3" type="ellipsoid" pos="0.960 0.640 1.255" size="0.012 0.005 0.026" material="metal_dark"/>')

    # Red woven kitchen placemat + black warming tray with copper rim + coiled power cord & molded 3-pin plug!
    geoms.append('      <geom name="placemat" type="box" pos="0.67 0.21 0.8815" size="0.175 0.125 0.0012" material="placemat"/>')
    geoms.append('      <geom name="warming_tray_rim" type="box" pos="0.65 0.45 0.892" size="0.185 0.100 0.012" material="copper_trim"/>')
    geoms.append('      <geom name="warming_tray" type="box" pos="0.65 0.45 0.900" size="0.172 0.088 0.006" material="glass_dark"/>')
    geoms.append('      <geom name="warming_hdl_l" type="box" pos="0.455 0.45 0.892" size="0.012 0.055 0.007" material="metal_dark"/>')
    geoms.append('      <geom name="warming_hdl_r" type="box" pos="0.845 0.45 0.892" size="0.012 0.055 0.007" material="metal_dark"/>')
    # Coiled black power cord & dark-top 3-pin plug beside the warming tray (signature detail from Poly Haven blinds!)
    geoms.extend(_cable_segments("warm_cord", [
        (0.46, 0.48, 0.886), (0.42, 0.50, 0.885), (0.39, 0.44, 0.885), (0.42, 0.37, 0.885),
        (0.46, 0.34, 0.885), (0.49, 0.29, 0.885), (0.46, 0.24, 0.885), (0.48, 0.21, 0.885),
    ]))
    geoms.append('      <geom name="warm_plug_body" type="box" pos="0.492 0.205 0.889" euler="0 0 0.55" size="0.017 0.014 0.009" material="metal_dark"/>')
    geoms.append('      <geom name="warm_plug_pin1" type="box" pos="0.508 0.215 0.889" euler="0 0 0.55" size="0.006 0.002 0.002" material="copper_trim"/>')
    geoms.append('      <geom name="warm_plug_pin2" type="box" pos="0.503 0.202 0.889" euler="0 0 0.55" size="0.006 0.002 0.002" material="copper_trim"/>')

    # RICH FOREGROUND-LEFT SPICE, SALT & CONDIMENT CLUSTER (matching Poly Haven blinds left counter!)
    # 1. Foreground-left dark burgundy/amber canister (bottom-left framing like photo!)
    geoms.append('      <geom name="fg_jug_body" type="cylinder" pos="-0.88 -0.08 0.955" size="0.048 0.075" material="burgundy_glass"/>')
    geoms.append('      <geom name="fg_jug_rim" type="cylinder" pos="-0.88 -0.08 1.036" size="0.040 0.010" material="metal_dark"/>')
    # 2. Iconic tall blue-capped Table Salt cylinder with paper label band!
    geoms.append('      <geom name="salt_can" type="cylinder" pos="-0.74 0.36 0.952" size="0.032 0.072" material="salt_body"/>')
    geoms.append('      <geom name="salt_label" type="cylinder" pos="-0.74 0.36 0.942" size="0.0325 0.038" material="salt_label"/>')
    geoms.append('      <geom name="salt_cap" type="cylinder" pos="-0.74 0.36 1.030" size="0.031 0.010" material="accent_blue"/>')
    # 3. Tall dark wooden pepper mill + 8 assorted spice jars, bottles & spice carton
    geoms.append('      <geom name="pepper_mill_b" type="cylinder" pos="-0.82 0.50 0.968" size="0.022 0.088" material="wood_dark"/>')
    geoms.append('      <geom name="pepper_mill_t" type="sphere" pos="-0.82 0.50 1.068" size="0.024" material="wood_dark"/>')
    spice_items = [
        ("spice_1", -0.66, 0.48, 0.022, 0.052, "amber_glass", "accent_orange"),
        ("spice_2", -0.60, 0.54, 0.020, 0.046, "spice_red_jar", "accent_red"),
        ("spice_3", -0.68, 0.28, 0.023, 0.044, "metal_dark", "accent_orange"),
        ("spice_4", -0.62, 0.38, 0.019, 0.040, "amber_glass", "metal_dark"),
        ("spice_5", -0.78, 0.24, 0.021, 0.048, "spice_herb", "accent_red"),
        ("spice_6", -0.54, 0.50, 0.024, 0.056, "burgundy_glass", "plastic_white"),
        ("spice_7", -0.84, 0.34, 0.026, 0.062, "amber_glass", "wood_dark"),
        ("spice_8", -0.58, 0.44, 0.018, 0.038, "plastic_white", "accent_blue"),
    ]
    for nm, sx, sy, sr, sh, bmat, cmat in spice_items:
        geoms.append(f'      <geom name="{nm}_b" type="cylinder" pos="{sx:.3f} {sy:.3f} {0.880+sh:.4f}" size="{sr:.3f} {sh:.3f}" material="{bmat}"/>')
        geoms.append(f'      <geom name="{nm}_c" type="cylinder" pos="{sx:.3f} {sy:.3f} {0.880+2*sh+0.008:.4f}" size="{sr*0.88:.3f} 0.008" material="{cmat}"/>')
    # Small orange/cream spice box & oil bottle
    geoms.append('      <geom name="spice_box" type="box" pos="-0.86 0.44 0.935" euler="0 0 0.22" size="0.026 0.018 0.055" material="accent_orange"/>')
    geoms.append('      <geom name="oil_bottle_b" type="cylinder" pos="-0.46 0.56 0.960" size="0.026 0.080" material="olive_glass"/>')
    geoms.append('      <geom name="oil_bottle_n" type="cylinder" pos="-0.46 0.56 1.062" size="0.011 0.025" material="olive_glass"/>')
    geoms.append('      <geom name="oil_bottle_c" type="cylinder" pos="-0.46 0.56 1.092" size="0.012 0.008" material="metal_dark"/>')

    # BACK-RIGHT APPLIANCES (matching Poly Haven blinds right corner: stockpot, slow cooker, food processor, kettle + cables!)
    # 1. Stainless steel stockpot with side handles & lid
    geoms.append('      <geom name="pot_body" type="cylinder" pos="1.36 0.48 0.942" size="0.086 0.062" material="steel_brushed"/>')
    geoms.append('      <geom name="pot_lid" type="cylinder" pos="1.36 0.48 1.008" size="0.088 0.005" material="steel_brushed"/>')
    geoms.append('      <geom name="pot_knob" type="sphere" pos="1.36 0.48 1.022" size="0.013" material="metal_dark"/>')
    geoms.append('      <geom name="pot_hdl_l" type="box" pos="1.266 0.48 0.975" size="0.012 0.022 0.006" material="metal_dark"/>')
    geoms.append('      <geom name="pot_hdl_r" type="box" pos="1.454 0.48 0.975" size="0.012 0.022 0.006" material="metal_dark"/>')
    # 2. Stainless & black round slow cooker / crockpot (visible right next to stockpot in reference!)
    geoms.append('      <geom name="slow_base" type="cylinder" pos="1.56 0.46 0.900" size="0.102 0.020" material="metal_dark"/>')
    geoms.append('      <geom name="slow_body" type="cylinder" pos="1.56 0.46 0.978" size="0.100 0.062" material="steel_brushed"/>')
    geoms.append('      <geom name="slow_rim" type="cylinder" pos="1.56 0.46 1.044" size="0.102 0.006" material="metal_dark"/>')
    geoms.append('      <geom name="slow_lid" type="ellipsoid" pos="1.56 0.46 1.052" size="0.095 0.095 0.024" material="glass_dark"/>')
    geoms.append('      <geom name="slow_knob" type="cylinder" pos="1.56 0.46 1.080" size="0.016 0.010" material="metal_dark"/>')
    geoms.append('      <geom name="slow_hdl_l" type="box" pos="1.452 0.46 1.005" size="0.014 0.024 0.008" material="metal_dark"/>')
    geoms.append('      <geom name="slow_hdl_r" type="box" pos="1.668 0.46 1.005" size="0.014 0.024 0.008" material="metal_dark"/>')
    geoms.append('      <geom name="slow_dial" type="cylinder" pos="1.56 0.358 0.955" euler="1.5708 0 0" size="0.016 0.008" material="metal_dark"/>')
    # 3. Sculpted cream/white countertop food processor in far-right corner (signature silhouette in Poly Haven blinds!)
    geoms.append('      <geom name="fproc_base" type="cylinder" pos="1.67 0.16 0.935" size="0.082 0.055" material="cream_appli"/>')
    geoms.append('      <geom name="fproc_foot" type="box" pos="1.63 0.16 0.906" size="0.070 0.068 0.026" material="cream_appli"/>')
    geoms.append('      <geom name="fproc_dial" type="cylinder" pos="1.560 0.16 0.908" euler="0 1.5708 0" size="0.015 0.006" material="metal_dark"/>')
    geoms.append('      <geom name="fproc_bowl" type="cylinder" pos="1.67 0.16 1.045" size="0.072 0.056" material="cream_appli"/>')
    geoms.append('      <geom name="fproc_hdl" type="box" pos="1.592 0.16 1.045" size="0.014 0.012 0.044" material="plastic_white"/>')
    geoms.append('      <geom name="fproc_lid" type="cylinder" pos="1.67 0.16 1.106" size="0.074 0.009" material="plastic_white"/>')
    geoms.append('      <geom name="fproc_chute" type="cylinder" pos="1.66 0.13 1.142" size="0.024 0.030" material="plastic_white"/>')
    # 4. Brushed steel & black electric kettle on right return counter + trailing power cord
    geoms.append('      <geom name="kettle_base" type="cylinder" pos="1.60 -0.24 0.892" size="0.074 0.012" material="metal_dark"/>')
    geoms.append('      <geom name="kettle_body" type="cylinder" pos="1.60 -0.24 0.985" size="0.068 0.082" material="steel_brushed"/>')
    geoms.append('      <geom name="kettle_lid" type="cylinder" pos="1.60 -0.24 1.072" size="0.064 0.008" material="metal_dark"/>')
    geoms.append('      <geom name="kettle_hdl" type="box" pos="1.678 -0.24 0.990" size="0.014 0.012 0.064" material="metal_dark"/>')
    geoms.append('      <geom name="kettle_spout" type="box" pos="1.525 -0.24 1.040" euler="0 -0.45 0" size="0.018 0.012 0.020" material="steel_brushed"/>')
    geoms.extend(_cable_segments("kettle_cord", [
        (1.66, -0.20, 0.886), (1.74, -0.10, 0.885), (1.76, 0.05, 0.885), (1.78, 0.28, 0.885), (1.75, 0.45, 0.885),
    ]))
    geoms.extend(_cable_segments("slow_cord", [
        (1.62, 0.56, 0.886), (1.50, 0.62, 0.885), (1.35, 0.63, 0.885),
    ]))

    # White tissue box on left peninsula + wooden chair back
    geoms.append('      <geom name="tissue_box" type="box" pos="-0.74 -0.22 0.925" size="0.11 0.062 0.045" material="plastic_white"/>')
    geoms.append('      <geom name="chair_post_l" type="cylinder" pos="-1.16 0.16 0.92" size="0.020 0.16" material="wood_dark"/>')
    geoms.append('      <geom name="chair_post_r" type="cylinder" pos="-0.92 0.36 0.92" size="0.020 0.16" material="wood_dark"/>')
    geoms.append('      <geom name="chair_rail" type="box" pos="-1.04 0.26 0.98" euler="0 0 0.68" size="0.155 0.014 0.030" material="wood_dark"/>')

    # End-grain oak prep board (Z top = 0.896) + brushed steel robot base plate
    geoms.append('      <geom name="prep_board" type="box" pos="0.16 0.28 0.888" size="0.28 0.18 0.008" material="cutting_board"/>')
    geoms.append('      <geom name="robot_pedestal" type="cylinder" pos="-0.48 0.12 0.886" size="0.125 0.006" material="steel_brushed"/>')

    # Decorative room architecture & clutter are visual-only (contype=0 conaffinity=0)
    # so PBF/MPM particle collision only checks the active countertop, prep board, vessels & robot!
    collide_keep = {"counter_main", "prep_board", "robot_pedestal"}
    final_geoms = []
    for line in geoms:
        if 'contype="0"' not in line and not any(f'name="{k}"' in line for k in collide_keep):
            line = line.replace(" material=", ' contype="0" conaffinity="0" material=')
        final_geoms.append(line)

    return (
        '<mujoco model="blinds_kitchen">\n'
        '  <compiler angle="radian" fusestatic="false"/>\n'
        '  <asset>\n'
        '    <material name="floor_tile" rgba="0.56 0.44 0.33 1"/>\n'
        '    <material name="wall_tile" rgba="0.78 0.70 0.56 1"/>\n'
        '    <material name="wall_shade" rgba="0.32 0.26 0.20 1"/>\n'
        '    <material name="ceiling" rgba="0.82 0.79 0.74 1"/>\n'
        '    <material name="wood_counter" rgba="0.46 0.24 0.10 1"/>\n'
        '    <material name="cab_wood" rgba="0.72 0.56 0.34 1"/>\n'
        '    <material name="wood_trim" rgba="0.44 0.24 0.10 1"/>\n'
        '    <material name="wood_dark" rgba="0.24 0.11 0.05 1"/>\n'
        '    <material name="win_frame" rgba="0.52 0.12 0.06 1"/>\n'
        '    <material name="blind_slat" rgba="0.88 0.72 0.52 1"/>\n'
        '    <material name="cream_cab" rgba="0.78 0.71 0.56 1"/>\n'
        '    <material name="cream_appli" rgba="0.84 0.80 0.72 1"/>\n'
        '    <material name="metal_dark" rgba="0.06 0.06 0.07 1"/>\n'
        '    <material name="cable_black" rgba="0.04 0.04 0.045 1"/>\n'
        '    <material name="copper_trim" rgba="0.52 0.28 0.14 1"/>\n'
        '    <material name="glass_dark" rgba="0.03 0.03 0.035 1"/>\n'
        '    <material name="steel_brushed" rgba="0.74 0.75 0.77 1"/>\n'
        '    <material name="plastic_white" rgba="0.88 0.86 0.82 1"/>\n'
        '    <material name="salt_body" rgba="0.88 0.84 0.76 1"/>\n'
        '    <material name="salt_label" rgba="0.74 0.68 0.56 1"/>\n'
        '    <material name="accent_red" rgba="0.68 0.08 0.06 1"/>\n'
        '    <material name="accent_orange" rgba="0.80 0.30 0.08 1"/>\n'
        '    <material name="accent_blue" rgba="0.32 0.54 0.80 1"/>\n'
        '    <material name="amber_glass" rgba="0.28 0.11 0.03 1"/>\n'
        '    <material name="burgundy_glass" rgba="0.32 0.05 0.06 1"/>\n'
        '    <material name="olive_glass" rgba="0.16 0.24 0.08 1"/>\n'
        '    <material name="spice_red_jar" rgba="0.54 0.12 0.05 1"/>\n'
        '    <material name="spice_herb" rgba="0.24 0.28 0.12 1"/>\n'
        '    <material name="placemat" rgba="0.64 0.07 0.06 1"/>\n'
        '    <material name="cutting_board" rgba="0.64 0.46 0.26 1"/>\n'
        '  </asset>\n'
        '  <worldbody>\n'
        '    <body name="room">\n'
        + "\n".join(final_geoms)
        + "\n    </body>\n  </worldbody>\n</mujoco>\n"
    )


def build_pour_rig_xml(with_dough_prop: bool = True) -> str:
    """Artisanal octagonal stoneware pitcher (hinged on oak pour-over stand) + ceramic bowl."""
    cup_geoms = _octagonal_vessel_geoms("cup", inner_r=0.034, wall=0.008, height=0.088, floor_t=0.008, mat="terracotta")
    cup_geoms.extend([
        '      <geom name="cup_hdl_top" type="box" pos="-0.056 0 0.072" size="0.016 0.007 0.006" contype="0" conaffinity="0" material="terracotta"/>',
        '      <geom name="cup_hdl_bot" type="box" pos="-0.056 0 0.024" size="0.016 0.007 0.006" contype="0" conaffinity="0" material="terracotta"/>',
        '      <geom name="cup_hdl_bar" type="box" pos="-0.068 0 0.048" size="0.006 0.007 0.030" contype="0" conaffinity="0" material="terracotta"/>',
    ])
    rcv_geoms = _octagonal_vessel_geoms("bowl", inner_r=0.056, wall=0.008, height=0.044, floor_t=0.008, mat="stoneware")

    extra_prop = ""
    if with_dough_prop:
        extra_prop = (
            '    <body name="dough_prop" pos="0.21 -0.02 0.020">\n'
            '      <geom name="dough_ball" type="ellipsoid" size="0.040 0.036 0.020" contype="0" conaffinity="0" material="dough_vis"/>\n'
            '    </body>\n'
        )

    return (
        '<mujoco model="kitchen_pour_rig">\n'
        '  <compiler angle="radian" fusestatic="false"/>\n'
        '  <default><geom density="1800"/></default>\n'
        '  <asset>\n'
        '    <material name="terracotta" rgba="0.68 0.34 0.18 1"/>\n'
        '    <material name="stoneware" rgba="0.86 0.82 0.74 1"/>\n'
        '    <material name="walnut" rgba="0.22 0.12 0.06 1"/>\n'
        '    <material name="brass" rgba="0.76 0.58 0.24 1"/>\n'
        '    <material name="dough_vis" rgba="0.90 0.78 0.58 1"/>\n'
        '  </asset>\n'
        '  <worldbody>\n'
        '    <body name="stand">\n'
        '      <geom name="stand_base" type="box" pos="-0.085 0 0.006" size="0.048 0.062 0.006" contype="0" conaffinity="0" material="walnut"/>\n'
        '      <geom name="stand_post_f" type="cylinder" pos="-0.044 -0.054 0.095" size="0.006 0.090" contype="0" conaffinity="0" material="brass"/>\n'
        '      <geom name="stand_post_b" type="cylinder" pos="-0.044 0.054 0.095" size="0.006 0.090" contype="0" conaffinity="0" material="brass"/>\n'
        '      <geom name="stand_axle" type="cylinder" pos="-0.044 0 0.180" euler="1.5708 0 0" size="0.004 0.056" contype="0" conaffinity="0" material="brass"/>\n'
        '    </body>\n'
        '    <body name="cup" pos="-0.086 0 0.090">\n'
        '      <joint name="pivot" type="hinge" pos="0.042 0 0.090" axis="0 1 0" damping="0.04"/>\n'
        + "\n".join(cup_geoms)
        + '\n    </body>\n'
        '    <body name="receiver" pos="0.020 0 0.000">\n'
        + "\n".join(rcv_geoms)
        + '\n    </body>\n'
        + extra_prop
        + '  </worldbody>\n'
        '  <actuator><position name="tilt" joint="pivot" kp="12" kv="0.25" ctrlrange="0 1.90"/></actuator>\n'
        '  <keyframe><key name="home"/></keyframe>\n'
        '</mujoco>\n'
    )


def build_dough_stamp_xml() -> str:
    """Turned beechwood dough press stamp over the MPM dough mound."""
    return (
        '<mujoco model="dough_stamp">\n'
        '  <compiler angle="radian" fusestatic="false"/>\n'
        '  <default><geom density="900"/></default>\n'
        '  <asset>\n'
        '    <material name="beech" rgba="0.72 0.54 0.32 1"/>\n'
        '    <material name="steel" rgba="0.72 0.73 0.75 1"/>\n'
        '  </asset>\n'
        '  <worldbody>\n'
        '    <body name="plate" pos="0 0 0.042">\n'
        '      <joint name="slide" type="slide" axis="0 0 1" range="-0.032 0.025" damping="0.6"/>\n'
        '      <geom name="stamp_face" type="box" pos="0 0 0" size="0.014 0.014 0.005" material="steel"/>\n'
        '      <geom name="stamp_handle" type="cylinder" pos="0 0 0.032" size="0.011 0.028" material="beech"/>\n'
        '    </body>\n'
        '  </worldbody>\n'
        '  <actuator><position name="press" joint="slide" kp="400" kv="8" ctrlrange="-0.032 0.025"/></actuator>\n'
        '  <keyframe><key name="home"/></keyframe>\n'
        '</mujoco>\n'
    )


def _camera_entry(cam_id: str, eye: list[float], target: list[float], fx: float, width: int = 1280, height: int = 720) -> dict:
    xf = xform_from_matrix(look_at_matrix(eye, target))
    return {
        "id": cam_id,
        "model": "pinhole",
        "width": width,
        "height": height,
        "intrinsics": {"fx": fx, "fy": fx, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0},
        "mount": {"kind": "world", "position": [float(v) for v in xf[:3]], "quaternion": [float(v) for v in xf[3:]]},
    }


def build_appearance(out_dir: Path) -> Path:
    hdr_path = (REPO_ROOT / "content/environments/blinds_2k.hdr").resolve()
    # Align blinds_2k.hdr peak (46.4 deg) directly behind the +Y/+X-left window (azimuth ~105 deg):
    # rotation_deg = peak_azimuth_deg - A = 46.4 - 105.0 = -58.6 deg -> blazing morning sky shines through open blinds!
    appearance = {
        "schema": "ars.render-appearance.v2",
        "environment": {"hdr": str(hdr_path), "multiplier": 0.90, "rotation_deg": -72.0},
        "key_light": False,
        "lights": [
            # Strong golden morning sun streaming directly through the 28 Venetian blind slats -> crisp backlit sun stripes!
            {
                "type": "directional",
                "direction": [0.36, -0.84, -0.40],
                "color": [1.0, 0.60, 0.24],
                "intensity_lux": 14.5,
            },
            # Warm sunlit golden bounce inside the window (pulled clear of blinds/sill for Nyx 0.1.12 indirect radiance limit)
            {
                "type": "point",
                "position": [0.20, -0.15, 1.72],
                "range": 5.0,
                "color": [1.0, 0.64, 0.28],
                "intensity_cd": 5.5,
            },
            # Subtle dim warm room fill so right side under cabinets stays moody amber-shaded like reference!
            {
                "type": "point",
                "position": [0.55, -0.75, 2.25],
                "range": 6.5,
                "color": [1.0, 0.80, 0.56],
                "intensity_cd": 1.8,
            },
        ],
        "view": {"tone_mapper": "Neutral", "exposure_ev": -0.18},
        "materials": [
            # Varnished butcher-block oak countertop (ambientCG WoodFloor051) -> reflects bright blind stripes!
            {
                "shapes": "kitchen_room/*/counter_*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.13,
                "base_color_texture": {"path": "tex/counter_wood_diff.jpg", "projection": "planar_xy", "size": [1.05, 0.72]},
                "orm_texture": {"path": "tex/counter_wood_orm.jpg", "projection": "planar_xy", "size": [1.05, 0.72]},
                "normal_texture": {"path": "tex/counter_wood_nrm.jpg", "projection": "planar_xy", "size": [1.05, 0.72]},
            },
            # Portrait 15x20 cm cream glazed ceramic wall tiles (ambientCG Tiles107)
            {
                "shapes": "kitchen_room/*/wall_back_*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.26,
                "base_color_texture": {"path": "tex/wall_tile_diff.jpg", "projection": "planar_xz", "size": [0.60, 0.80]},
                "orm_texture": {"path": "tex/wall_tile_orm.jpg", "projection": "planar_xz", "size": [0.60, 0.80]},
                "normal_texture": {"path": "tex/wall_tile_nrm.jpg", "projection": "planar_xz", "size": [0.60, 0.80]},
            },
            {
                "shapes": "kitchen_room/*/wall_left_*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.26,
                "base_color_texture": {"path": "tex/wall_tile_diff.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
                "orm_texture": {"path": "tex/wall_tile_orm.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
                "normal_texture": {"path": "tex/wall_tile_nrm.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
            },
            {
                "shapes": "kitchen_room/*/wall_right",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.26,
                "base_color_texture": {"path": "tex/wall_tile_diff.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
                "orm_texture": {"path": "tex/wall_tile_orm.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
                "normal_texture": {"path": "tex/wall_tile_nrm.jpg", "projection": "planar_yz", "size": [0.60, 0.80]},
            },
            # Warm aged ceramic floor tiles (ambientCG Tiles142)
            {
                "shapes": "kitchen_room/*/floor_main",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.42,
                "base_color_texture": {"path": "tex/floor_tile_diff.jpg", "projection": "planar_xy", "size": [0.65, 0.65]},
                "orm_texture": {"path": "tex/floor_tile_orm.jpg", "projection": "planar_xy", "size": [0.65, 0.65]},
                "normal_texture": {"path": "tex/floor_tile_nrm.jpg", "projection": "planar_xy", "size": [0.65, 0.65]},
            },
            # Warm honey-wood upper cabinets (ambientCG Wood092) + dark wood trim/handles (Wood066)
            {
                "shapes": "kitchen_room/*/up_cab_*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.42,
                "base_color_texture": {"path": "tex/cab_wood_diff.jpg", "projection": "planar_xz", "size": [0.55, 0.70]},
            },
            {
                "shapes": "kitchen_room/*/hood_upper",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.42,
                "base_color_texture": {"path": "tex/cab_wood_diff.jpg", "projection": "planar_xz", "size": [0.55, 0.70]},
            },
            {
                "shapes": "kitchen_room/*/*_trim*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.36,
                "base_color_texture": {"path": "tex/wood_trim_diff.jpg", "projection": "planar_xz", "size": [0.40, 0.40]},
            },
            {
                "shapes": "kitchen_room/*/*_hdl*",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.36,
                "base_color_texture": {"path": "tex/wood_trim_diff.jpg", "projection": "planar_xz", "size": [0.30, 0.30]},
            },
            # Oak prep board (Poly Haven oak_veneer_01)
            {
                "shapes": "kitchen_room/*/prep_board",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.50,
                "base_color_texture": {"path": "tex/prep_board_diff.jpg", "projection": "planar_xy", "size": [0.56, 0.36]},
                "normal_texture": {"path": "tex/prep_board_nrm.jpg", "projection": "planar_xy", "size": [0.56, 0.36]},
            },
            # Crimson woven placemat (ambientCG Fabric036)
            {
                "shapes": "kitchen_room/*/placemat",
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.86,
                "base_color_texture": {"path": "tex/placemat_diff.jpg", "projection": "planar_xy", "size": [0.35, 0.25]},
                "normal_texture": {"path": "tex/placemat_nrm.jpg", "projection": "planar_xy", "size": [0.35, 0.25]},
            },
            # Brushed stainless appliances: stockpot, slow cooker, kettle (ambientCG Metal009)
            {
                "shapes": "kitchen_room/*/pot_*",
                "base_color": [0.90, 0.91, 0.93],
                "metallic": 0.94,
                "roughness": 0.22,
                "base_color_texture": {"path": "tex/steel_diff.jpg", "projection": "planar_xz", "size": [0.30, 0.30]},
                "orm_texture": {"path": "tex/steel_orm.jpg", "projection": "planar_xz", "size": [0.30, 0.30]},
            },
            {
                "shapes": "kitchen_room/*/slow_body",
                "base_color": [0.90, 0.91, 0.93],
                "metallic": 0.92,
                "roughness": 0.24,
                "base_color_texture": {"path": "tex/steel_diff.jpg", "projection": "planar_xz", "size": [0.35, 0.35]},
                "orm_texture": {"path": "tex/steel_orm.jpg", "projection": "planar_xz", "size": [0.35, 0.35]},
            },
            {
                "shapes": "kitchen_room/*/kettle_body",
                "base_color": [0.90, 0.91, 0.93],
                "metallic": 0.94,
                "roughness": 0.20,
                "base_color_texture": {"path": "tex/steel_diff.jpg", "projection": "planar_yz", "size": [0.30, 0.30]},
                "orm_texture": {"path": "tex/steel_orm.jpg", "projection": "planar_yz", "size": [0.30, 0.30]},
            },
            {"shapes": "kitchen_room/*/robot_pedestal", "base_color": [0.52, 0.54, 0.56], "metallic": 0.92, "roughness": 0.32},
            {"shapes": "kitchen_room/*/cooktop_glass", "base_color": [0.015, 0.015, 0.02], "roughness": 0.08},
            {"shapes": "kitchen_room/*/warming_tray", "base_color": [0.02, 0.02, 0.024], "roughness": 0.09},
            {"shapes": "kitchen_room/*/warming_tray_rim", "base_color": [0.58, 0.30, 0.14], "metallic": 0.75, "roughness": 0.28},
            {"shapes": "kitchen_room/*/hood_box", "base_color": [0.035, 0.035, 0.04], "metallic": 0.4, "roughness": 0.42},
            {"shapes": "kitchen_room/*/hood_visor", "base_color": [0.035, 0.035, 0.04], "metallic": 0.4, "roughness": 0.42},
            # Backlit Venetian blind slats: warm cream-amber with subtle backlit sheen
            {"shapes": "kitchen_room/*/blind_slat_*", "base_color": [0.88, 0.64, 0.42], "roughness": 0.32},
            # Glossy glass spice jars & bottles
            {"shapes": "kitchen_room/*/fg_jug_body", "base_color": [0.22, 0.03, 0.04], "roughness": 0.14},
            {"shapes": "kitchen_room/*/oil_bottle_b", "base_color": [0.12, 0.18, 0.05], "roughness": 0.12},
            {"shapes": "kitchen_room/*/oil_bottle_n", "base_color": [0.12, 0.18, 0.05], "roughness": 0.12},
            # Pour rig brass stand + glazed terracotta pitcher + stoneware ceramic bowl
            {"shapes": "pour_rig/*/stand_post_*", "base_color": [0.80, 0.62, 0.24], "metallic": 1.0, "roughness": 0.24},
            {"shapes": "pour_rig/*/stand_axle", "base_color": [0.80, 0.62, 0.24], "metallic": 1.0, "roughness": 0.24},
            {"shapes": "pour_rig/*/cup_*", "base_color": [0.64, 0.24, 0.12], "roughness": 0.22},
            {"shapes": "pour_rig/*/bowl_*", "base_color": [0.84, 0.80, 0.72], "roughness": 0.18},
            {"shapes": "dough_rig/*/stamp_face", "base_color": [0.74, 0.75, 0.78], "metallic": 1.0, "roughness": 0.22},
        ],
    }
    ap = out_dir / "appearance.json"
    ap.write_text(json.dumps(appearance, indent=2) + "\n", encoding="utf-8")
    return ap


def ensure_composed_robot(out_dir: Path, robot_cache: Path | None = None) -> tuple[Path, str]:
    comp_dir = (robot_cache or (out_dir / "packs")) / "kuka_allegro"
    manifest = comp_dir / "manifest.json"
    if not manifest.is_file():
        if comp_dir.exists():
            shutil.rmtree(comp_dir)
        spec = json.loads((HERE / "composition.json").read_text(encoding="utf-8"))
        menagerie = REPO_ROOT / "third_party/mujoco_menagerie"
        res = compose_tree(
            spec,
            comp_dir,
            repo=REPO_ROOT,
            source_root=menagerie,
            cache_root=out_dir / "compose_cache",
        )
        manifest = Path(res["manifest"])
    return manifest, _sha256(manifest)


def build_all(out_dir: Path, robot_cache: Path | None = None, cc0_dir: Path | None = None) -> dict[str, Path]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_textures(out_dir / "tex", cc0_dir=cc0_dir)

    room_manifest, room_sha = _write_pack(out_dir / "packs/kitchen_room", "kitchen_room", build_room_xml(), active=False)
    pour_w_manifest, pour_w_sha = _write_pack(out_dir / "packs/pour_rig_water", "pour_rig_water", build_pour_rig_xml(with_dough_prop=True), active=True)
    pour_m_manifest, pour_m_sha = _write_pack(out_dir / "packs/pour_rig_mpm", "pour_rig_mpm", build_pour_rig_xml(with_dough_prop=False), active=True)
    dough_manifest, dough_sha = _write_pack(out_dir / "packs/dough_stamp", "dough_stamp", build_dough_stamp_xml(), active=True)
    robot_manifest, robot_sha = ensure_composed_robot(out_dir, robot_cache)
    appearance = build_appearance(out_dir)

    kuka_init = {
        "joint1": 0.36,
        "joint2": 0.46,
        "joint3": 0.08,
        "joint4": -1.55,
        "joint5": -0.10,
        "joint6": 0.88,
        "joint7": 0.25,
        "hand__ffj1": 0.45, "hand__ffj2": 0.55, "hand__ffj3": 0.35,
        "hand__mfj1": 0.45, "hand__mfj2": 0.55, "hand__mfj3": 0.35,
        "hand__rfj1": 0.45, "hand__rfj2": 0.55, "hand__rfj3": 0.35,
        "hand__thj0": 0.70, "hand__thj1": 0.30, "hand__thj2": 0.35,
    }

    camera_rig = {
        "schema": "ars.camera-rig.v1",
        "cameras": [
            _camera_entry("hero", [-0.66, -0.88, 1.42], [0.22, 0.38, 1.12], fx=730.0),
            _camera_entry("closeup", [0.06, -0.24, 1.22], [0.10, 0.28, 0.98], fx=920.0),
        ],
    }

    common_robots = [
        {
            "name": "arm_hand",
            "pack": str(robot_manifest),
            "pack_sha256": robot_sha,
            "source_root": str(robot_manifest.parent),
            "position": [-0.48, 0.12, 0.892],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "initial_joints": kuka_init,
        }
    ]
    common_objects = [
        {
            "name": "kitchen_room",
            "pack": str(room_manifest),
            "pack_sha256": room_sha,
            "source_root": str(room_manifest.parent),
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
        }
    ]

    scene_water = {
        "schema_version": 1,
        "solver": "mujoco",
        "implicit_ground": False,
        "bodies": [],
        "control_hz": 60,
        "substeps": 2,
        "contact_gap": 0.0,
        "model_robots": common_robots + [
            {
                "name": "pour_rig",
                "pack": str(pour_w_manifest),
                "pack_sha256": pour_w_sha,
                "source_root": str(pour_w_manifest.parent),
                "position": [0.08, 0.28, 0.896],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        "objects": common_objects,
        "particles": [
            {
                "name": "water",
                "material": "water",
                "color": [0.14, 0.50, 0.88],
                "fill": {"container": "pour_rig/cup", "volume_ml": 120},
            }
        ],
        "particle_options": {"containers": ["pour_rig/receiver"], "min_rtf": 0.1},
        "camera_rig": camera_rig,
    }
    sw_path = out_dir / "scene.json"
    sw_path.write_text(json.dumps(scene_water, indent=2) + "\n", encoding="utf-8")

    scene_mpm = {
        "schema_version": 1,
        "solver": "mujoco",
        "implicit_ground": False,
        "bodies": [],
        "control_hz": 60,
        "substeps": 4,
        "contact_gap": 0.0,
        "model_robots": common_robots + [
            {
                "name": "pour_rig",
                "pack": str(pour_m_manifest),
                "pack_sha256": pour_m_sha,
                "source_root": str(pour_m_manifest.parent),
                "position": [0.08, 0.28, 0.896],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "name": "dough_rig",
                "pack": str(dough_manifest),
                "pack_sha256": dough_sha,
                "source_root": str(dough_manifest.parent),
                "position": [0.30, 0.25, 0.896],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
        ],
        "objects": common_objects,
        "particles": [
            {
                "name": "rice",
                "material": "rice",
                "fill": {"container": "pour_rig/cup", "volume_ml": 100},
            },
            {
                "name": "dough",
                "material": "dough",
                "color": [0.91, 0.76, 0.52],
                "fill": {"region": [[0.275, 0.225, 0.896], [0.325, 0.275, 0.928]], "volume_ml": 48},
            },
        ],
        "particle_options": {"containers": ["pour_rig/receiver"], "max_speed_mps": 1.2, "min_rtf": 0.02},
        "camera_rig": camera_rig,
    }
    sm_path = out_dir / "scene_mpm.json"
    sm_path.write_text(json.dumps(scene_mpm, indent=2) + "\n", encoding="utf-8")
    return {"scene_water": sw_path, "scene_mpm": sm_path, "appearance": appearance}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--robot-cache", type=Path, default=None)
    p.add_argument("--cc0-dir", type=Path, default=None, help="Raw 1K CC0 texture pack directory (optional)")
    p.add_argument("--update-repo-tex", action="store_true", help="Write derived compact CC0 textures into ./tex/")
    args = p.parse_args()
    if args.update_repo_tex:
        if args.cc0_dir is None:
            raise SystemExit("--update-repo-tex requires --cc0-dir")
        derive_textures_from_cc0(args.cc0_dir, COMMITTED_TEX)
    out = build_all(args.out, args.robot_cache, cc0_dir=args.cc0_dir)
    print(json.dumps({k: str(v) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
