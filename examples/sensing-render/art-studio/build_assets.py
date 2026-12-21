"""Deterministically build the Poly Haven 'art_studio' showcase packs & look v2 files.

Visual props follow the binding asset source order (see ``blender_build.py``):
  1. Local ARS asset library (simready CC-BY-4.0, usdcraft Apache-2.0; zero NC assets)
  2. External CC0 models (Poly Haven CC0: horse_statue_01, marble_bust_01, cassette_player,
     dartboard, modern_ceiling_lamp_01)
  3. Bespoke 1:1 studio Hi-Fi gear, gallery plinths, radiators & cables modelled in Blender 4.5

Committed meshes and textures stay self-contained (<= 1.0 MB raw) so a plain GitHub clone runs
with zero host-specific paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Pedestal & dynamic vessel geometry constants (shared with run.py and audit_scene.py)
PEDESTAL_A_XY = (-0.15, 1.35)
PEDESTAL_B_XY = (0.85, 0.35)
PEDESTAL_B_TOP_Z = 0.660
PEDESTAL_C_XY = (0.85, -1.05)
PEDESTAL_C_TOP_Z = 0.640
VESSEL_HALF_H = 0.0540
VESSEL_START_POS = (0.675, 0.350, PEDESTAL_B_TOP_Z + VESSEL_HALF_H)
VESSEL_PLACE_XY = (0.675, -1.050)


def _write_pack(root: Path, pack_id: str, xml_text: str) -> tuple[Path, str]:
    pack_dir = root / "packs" / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)
    xml_path = pack_dir / f"{pack_id}.xml"
    xml_path.write_text(xml_text, encoding="utf-8")
    sem_path = pack_dir / "semantics.json"
    sem_bytes = b"{}\n"
    sem_path.write_bytes(sem_bytes)
    manifest = {
        "schema_version": 2,
        "id": pack_id,
        "source": "agent",
        "entry": f"{pack_id}/{pack_id}.xml",
        "semantics": "semantics.json",
        "semantics_sha256": hashlib.sha256(sem_bytes).hexdigest(),
    }
    mpath = pack_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mpath, hashlib.sha256(mpath.read_bytes()).hexdigest()


def _box(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    collide: bool = False,
) -> str:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    hx, hy, hz = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0), 0.5 * abs(z1 - z0)
    col = 'group="3" friction="0.85 0.005 0.0001"' if collide else 'contype="0" conaffinity="0" group="1"'
    return f'      <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" size="{hx:.4f} {hy:.4f} {hz:.4f}" {col}/>'


def build_studio_xml() -> str:
    g: list[str] = []

    # Ceiling + cork acoustic panel + Poly Haven CC0 modern_ceiling_lamp_01 (flush to z=2.98)
    g.append(_box("ceiling_slab", -3.25, 3.25, -2.85, 2.85, 3.05, 3.18))
    g.append(_box("ceiling_cork_1", -2.20, 2.20, -1.60, 1.40, 2.98, 3.05))
    g.append(_box("ceiling_trim_1", -2.25, 2.25, -1.64, -1.58, 2.96, 3.00))
    g.append(_box("ceiling_trim_2", -2.25, 2.25, 1.38, 1.44, 2.96, 3.00))
    g.append('      <geom name="ceiling_lamp" type="mesh" mesh="ceiling_lamp" pos="-0.5500 -0.7500 2.9800" contype="0" conaffinity="0" group="1"/>')

    # North wall + windows + Blender 4.5 wall-mounted radiators + SimReady sill props
    g.append(_box("wall_n_left", -3.20, -2.10, 2.70, 2.86, 0.00, 3.05))
    g.append(_box("wall_n_pier", -0.85, -0.25, 2.70, 2.86, 0.00, 3.05))
    g.append(_box("wall_n_right", 1.05, 3.25, 2.70, 2.86, 0.00, 3.05))
    g.append(_box("wall_n_below_w1", -2.10, -0.85, 2.70, 2.86, 0.00, 0.86))
    g.append(_box("wall_n_below_w2", -0.25, 1.05, 2.70, 2.86, 0.00, 0.86))
    g.append(_box("wall_n_above_w", -2.10, 1.05, 2.70, 2.86, 2.66, 3.05))
    g.append(_box("concrete_lintel_n", -3.10, 3.10, 2.58, 2.74, 2.72, 3.04))
    g.append(_box("concrete_sill_1", -2.16, -0.80, 2.52, 2.74, 0.78, 0.88))
    g.append(_box("concrete_sill_2", -0.30, 1.10, 2.52, 2.74, 0.78, 0.88))
    g.append('      <geom name="stone_col_ne" type="mesh" mesh="stone_pillar" pos="2.8800 2.4800 0.0000" contype="0" conaffinity="0" group="1"/>')

    for wi, (x0, x1) in enumerate([(-2.10, -0.85), (-0.25, 1.05)]):
        xm = (x0 + x1) * 0.5
        g.append(_box(f"win_{wi}_b", x0, x1, 2.73, 2.81, 0.86, 0.92))
        g.append(_box(f"win_{wi}_t", x0, x1, 2.73, 2.81, 2.60, 2.66))
        g.append(_box(f"win_{wi}_l", x0, x0 + 0.06, 2.73, 2.81, 0.86, 2.66))
        g.append(_box(f"win_{wi}_r", x1 - 0.06, x1, 2.73, 2.81, 0.86, 2.66))
        g.append(_box(f"win_{wi}_m", xm - 0.035, xm + 0.035, 2.73, 2.81, 0.90, 2.62))
        g.append(_box(f"win_{wi}_tr", xm, x1 - 0.04, 2.74, 2.80, 2.15, 2.20))
        # Mounted flush to North wall (y=2.700), brackets bolted to wall, clear of floor & sill!
        g.append(f'      <geom name="radiator_{wi}" type="mesh" mesh="radiator" pos="{xm:.4f} 2.7000 0.1200" contype="0" conaffinity="0" group="1"/>')

    g.append('      <geom name="sill_spray_0" type="mesh" mesh="spray_can" pos="-1.7500 2.5900 0.8800" euler="0 0 0.4" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sill_paint_0" type="mesh" mesh="paint_can" pos="-1.4200 2.6000 0.8800" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sill_paint_1" type="mesh" mesh="paint_can" pos="-0.0600 2.5900 0.8800" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sill_jar_1" type="mesh" mesh="mason_jar" pos="0.2200 2.5900 0.8800" contype="0" conaffinity="0" group="1"/>')

    # East wall: sunset mural + Blender 4.5 conduit/cables/outlet + Hi-Fi gear + SimReady clutter
    g.append(_box("wall_e_main", 3.10, 3.26, -2.80, 2.80, 0.00, 3.05))
    g.append(_box("concrete_lintel_e", 2.96, 3.12, -2.70, 2.70, 2.76, 3.05))
    g.append(_box("mural_wood_cleat", 3.06, 3.10, -1.96, 1.96, 0.64, 0.76))
    g.append(_box("mural_seascape", 3.055, 3.095, -1.95, 1.95, 0.76, 2.70))

    g.append('      <geom name="yellow_conduit" type="mesh" mesh="yellow_conduit" pos="0.0000 0.0000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="floor_cables" type="mesh" mesh="floor_cables" pos="0.0000 0.0000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="wall_outlet_e" type="mesh" mesh="wall_outlet" pos="3.1000 2.3800 0.9000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="power_strip" type="mesh" mesh="power_strip" pos="2.8000 1.7200 0.0000" euler="0 0 -0.18" contype="0" conaffinity="0" group="1"/>')

    g.append('      <geom name="clutter_spray_0" type="mesh" mesh="spray_can" pos="2.5200 -1.3500 0.0000" euler="0 0 -0.6" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="clutter_paint_e" type="mesh" mesh="paint_can" pos="2.5600 -1.6000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="clutter_jar_e" type="mesh" mesh="mason_jar" pos="2.4500 1.8800 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="fg_easel" type="mesh" mesh="fg_easel" pos="2.1800 2.1800 0.0000" contype="0" conaffinity="0" group="1"/>')

    for si, sy in enumerate([2.10, -2.02]):
        g.append(f'      <geom name="hifi_cab_{si}" type="mesh" mesh="hifi_tower_cab" pos="2.7600 {sy:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
        g.append(f'      <geom name="hifi_drv_{si}" type="mesh" mesh="hifi_tower_drivers" pos="2.7600 {sy:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
        g.append(f'      <geom name="hifi_trim_{si}" type="mesh" mesh="hifi_tower_trim" pos="2.7600 {sy:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')

    g.append('      <geom name="birch_spk_lo" type="mesh" mesh="birch_spk_cab" pos="2.6700 1.2200 0.0000" euler="0 0 -0.06" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="birch_drv_lo" type="mesh" mesh="birch_spk_drivers" pos="2.6700 1.2200 0.0000" euler="0 0 -0.06" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="birch_spk_hi" type="mesh" mesh="birch_spk_cab" pos="2.6700 1.2200 0.4100" euler="0 0 0.08" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="birch_drv_hi" type="mesh" mesh="birch_spk_drivers" pos="2.6700 1.2200 0.4100" euler="0 0 0.08" contype="0" conaffinity="0" group="1"/>')

    g.append('      <geom name="hifi_bench" type="mesh" mesh="hifi_bench" pos="2.7800 -0.5500 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="amp_silver" type="mesh" mesh="amp_chassis" pos="2.7800 -0.1400 0.2000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="amp_detail" type="mesh" mesh="amp_detail" pos="2.7800 -0.1400 0.2000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="deck_black" type="mesh" mesh="deck_black" pos="2.7800 -0.8400 0.2000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="cassette_player" type="mesh" mesh="cassette_player" pos="2.7800 -0.4900 0.2000" contype="0" conaffinity="0" group="1"/>')

    # West wall + USDcraft studio easel
    g.append(_box("wall_w_main", -3.26, -3.10, -2.80, 2.80, 0.00, 3.05))
    g.append(_box("concrete_lintel_w", -3.12, -2.96, -2.70, 2.70, 2.72, 3.05))
    g.append('      <geom name="easel_wood" type="mesh" mesh="easel_wood" pos="-2.4800 1.4500 0.0000" contype="0" conaffinity="0" group="1"/>')

    # South wall + charcoal accent + Poly Haven CC0 dartboard (back flush to y=-2.660)
    g.append(_box("wall_s_left", -3.20, -1.55, -2.86, -2.70, 0.00, 3.05))
    g.append(_box("wall_s_mid", -1.55, 3.25, -2.86, -2.70, 0.00, 3.05))
    g.append(_box("concrete_lintel_s", -3.10, 3.10, -2.74, -2.56, 2.30, 3.05))
    g.append(_box("charcoal_accent", -2.68, -1.62, -2.70, -2.66, 0.00, 2.45))
    g.append('      <geom name="dartboard" type="mesh" mesh="dartboard" pos="-2.1200 -2.6400 1.4800" contype="0" conaffinity="0" group="1"/>')

    mesh_tags = "\n".join(
        f'    <mesh name="{n}" file="{n}.obj" inertia="shell" />'
        for n in (
            "ceiling_lamp",
            "stone_pillar",
            "radiator",
            "spray_can",
            "paint_can",
            "mason_jar",
            "yellow_conduit",
            "floor_cables",
            "wall_outlet",
            "power_strip",
            "fg_easel",
            "hifi_tower_cab",
            "hifi_tower_drivers",
            "hifi_tower_trim",
            "birch_spk_cab",
            "birch_spk_drivers",
            "hifi_bench",
            "amp_chassis",
            "amp_detail",
            "deck_black",
            "cassette_player",
            "easel_wood",
            "dartboard",
        )
    )
    geoms = "\n".join(g)
    return f"""<mujoco model="art_studio_shell">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
{mesh_tags}
  </asset>
  <worldbody>
    <body name="art_studio_shell">
{geoms}
    </body>
  </worldbody>
</mujoco>
"""


def build_pedestals_xml() -> str:
    """3 gallery plinths + CC0/SimReady sculptures + Blender 4.5 studio spot lamp + group=3 colliders."""
    g: list[str] = []
    ax, ay = PEDESTAL_A_XY
    bx, by = PEDESTAL_B_XY
    cx, cy = PEDESTAL_C_XY

    # Pedestal A (height 0.76 + 0.022 cap = 0.782 m) + Poly Haven CC0 brass horse statue
    g.append(f'      <geom name="pedestal_a_body" type="mesh" mesh="plinth_a" pos="{ax:.4f} {ay:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(_box("pedestal_a_col", ax - 0.21, ax + 0.21, ay - 0.21, ay + 0.21, 0.00, 0.782, collide=True))
    g.append(f'      <geom name="pedestal_a_cap" type="mesh" mesh="plinth_a_cap" pos="{ax:.4f} {ay:.4f} 0.7600" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="sculpt_base" type="mesh" mesh="sculpt_base" pos="{ax:.4f} {ay:.4f} 0.7820" euler="0 0 0.30" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="brass_sculpture" type="mesh" mesh="brass_sculpture" pos="{ax:.4f} {ay:.4f} 0.8140" contype="0" conaffinity="0" group="1"/>')

    # Pedestal B (PICK source, top = 0.660 m): glass_vessel & orb_stand at back, open pick zone at front (0.73, 0.35)!
    g.append(f'      <geom name="pedestal_b_body" type="mesh" mesh="plinth_b" pos="{bx:.4f} {by:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(_box("pedestal_b_col", bx - 0.21, bx + 0.21, by - 0.21, by + 0.21, 0.00, PEDESTAL_B_TOP_Z, collide=True))
    g.append(f'      <geom name="glass_vessel" type="mesh" mesh="glass_vessel" pos="{bx + 0.11:.4f} {by + 0.10:.4f} {PEDESTAL_B_TOP_Z:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="orb_stand" type="mesh" mesh="orb_stand" pos="{bx + 0.11:.4f} {by - 0.10:.4f} {PEDESTAL_B_TOP_Z:.4f}" contype="0" conaffinity="0" group="1"/>')

    # Pedestal C (PLACE target, top = 0.640 m): marble_bust at back, clean open placement pad at front (0.73, -1.05)!
    g.append(f'      <geom name="pedestal_c_body" type="mesh" mesh="plinth_c" pos="{cx:.4f} {cy:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(_box("pedestal_c_col", cx - 0.21, cx + 0.21, cy - 0.21, cy + 0.21, 0.00, PEDESTAL_C_TOP_Z, collide=True))
    g.append(f'      <geom name="marble_bust" type="mesh" mesh="marble_bust" pos="{cx + 0.10:.4f} {cy - 0.10:.4f} {PEDESTAL_C_TOP_Z:.4f}" contype="0" conaffinity="0" group="1"/>')

    # Studio articulated floor spotlight (outside ANYmal walking corridor, illuminating Pedestals A & B)
    lx, ly = 0.36, 1.56
    g.append(f'      <geom name="lamp_metal" type="mesh" mesh="lamp_metal" pos="{lx:.4f} {ly:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="lamp_chrome" type="mesh" mesh="lamp_chrome" pos="{lx:.4f} {ly:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="lamp_bulb" type="mesh" mesh="lamp_bulb" pos="{lx:.4f} {ly:.4f} 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="lamp_base_col" type="cylinder" pos="{lx:.4f} {ly:.4f} 0.8000" size="0.145 0.800" group="3" friction="0.7 0.005 0.0001"/>')

    mesh_tags = "\n".join(
        f'    <mesh name="{n}" file="{n}.obj" inertia="shell" />'
        for n in (
            "plinth_a",
            "plinth_a_cap",
            "sculpt_base",
            "brass_sculpture",
            "plinth_b",
            "glass_vessel",
            "orb_stand",
            "plinth_c",
            "marble_bust",
            "lamp_metal",
            "lamp_chrome",
            "lamp_bulb",
        )
    )
    geoms = "\n".join(g)
    return f"""<mujoco model="pedestals">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
{mesh_tags}
  </asset>
  <worldbody>
    <body name="pedestals">
{geoms}
    </body>
  </worldbody>
</mujoco>
"""


def build_vessel_xml() -> str:
    """Dynamic graspable SimReady terracotta ceramic studio vessel (decor_vase_c01, Ø 46 mm x H 108 mm)."""
    return f"""<mujoco model="vessel">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
    <mesh name="vessel" file="vessel.obj" inertia="shell" />
  </asset>
  <worldbody>
    <body name="vessel">
      <freejoint name="vessel_free" />
      <geom name="vessel_body" type="mesh" mesh="vessel" pos="0 0 -{VESSEL_HALF_H:.4f}" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="vessel_col" type="cylinder" pos="0 0 0" size="0.0230 {VESSEL_HALF_H:.4f}" density="290" condim="4" friction="1.8 0.02 0.002" group="3" />
    </body>
  </worldbody>
</mujoco>
"""


def build_looks(look_dir: Path) -> None:
    look_dir.mkdir(parents=True, exist_ok=True)
    tex = "textures"

    ground_look = {
        "schema": "scene-recon.look.v2",
        "object": "ground",
        "materials": {
            "studio_tile": {
                "source": "Poly Haven CC0 large_floor_tiles_02 calibrated to art_studio overcast grey floor tiles",
                "base_color": [0.76, 0.77, 0.77],
                "metallic": 0.0,
                "roughness": 1.0,
                "base_color_texture": {"path": f"{tex}/studio_tile_color.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "orm_texture": {"path": f"{tex}/studio_tile_orm.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_texture": {"path": f"{tex}/studio_tile_normal.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_scale": 0.65,
            }
        },
        "assign": [{"geoms": "*", "material": "studio_tile"}],
    }
    (look_dir / "ground.json").write_text(json.dumps(ground_look, indent=2) + "\n", encoding="utf-8")

    studio_look = {
        "schema": "scene-recon.look.v2",
        "object": "studio",
        "materials": {
            "plaster_xz": {
                "source": "Poly Haven CC0 grey_plaster_02 North/South studio walls",
                "base_color": [0.88, 0.88, 0.86],
                "metallic": 0.0,
                "roughness": 1.0,
                "base_color_texture": {"path": f"{tex}/studio_plaster_color.jpg", "projection": "planar_xz", "size": [2.2, 2.2]},
                "orm_texture": {"path": f"{tex}/studio_plaster_orm.jpg", "projection": "planar_xz", "size": [2.2, 2.2]},
                "normal_texture": {"path": f"{tex}/studio_plaster_normal.jpg", "projection": "planar_xz", "size": [2.2, 2.2]},
                "normal_scale": 0.45,
            },
            "plaster_yz": {
                "source": "Poly Haven CC0 grey_plaster_02 East/West studio walls",
                "base_color": [0.88, 0.88, 0.86],
                "metallic": 0.0,
                "roughness": 1.0,
                "base_color_texture": {"path": f"{tex}/studio_plaster_color.jpg", "projection": "planar_yz", "size": [2.2, 2.2]},
                "orm_texture": {"path": f"{tex}/studio_plaster_orm.jpg", "projection": "planar_yz", "size": [2.2, 2.2]},
                "normal_texture": {"path": f"{tex}/studio_plaster_normal.jpg", "projection": "planar_yz", "size": [2.2, 2.2]},
                "normal_scale": 0.45,
            },
            "concrete": {
                "source": "Poly Haven CC0 dirty_concrete beams and window sills",
                "base_color": [0.80, 0.80, 0.78],
                "metallic": 0.0,
                "roughness": 1.0,
                "base_color_texture": {"path": f"{tex}/rough_concrete_color.jpg", "projection": "planar_xz", "size": [1.8, 1.8]},
                "orm_texture": {"path": f"{tex}/rough_concrete_orm.jpg", "projection": "planar_xz", "size": [1.8, 1.8]},
                "normal_texture": {"path": f"{tex}/rough_concrete_normal.jpg", "projection": "planar_xz", "size": [1.8, 1.8]},
                "normal_scale": 0.6,
            },
            "rough_stone": {
                "source": "Poly Haven CC0 rough_plaster_03 sculpted corner stone pillar (Blender 4.5)",
                "base_color": [0.76, 0.77, 0.74],
                "metallic": 0.0,
                "roughness": 0.92,
                "base_color_texture": {"path": f"{tex}/rough_stone_color.jpg"},
                "normal_texture": {"path": f"{tex}/rough_stone_normal.jpg"},
                "normal_scale": 0.75,
            },
            "cork_ceiling": {
                "source": "Poly Haven art_studio cork acoustic ceiling panel",
                "base_color": [0.76, 0.62, 0.44],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/cork_ceiling_color.jpg", "projection": "planar_xy", "size": [1.6, 1.6]},
            },
            "window_white": {"source": "white studio window frames", "base_color": [0.88, 0.89, 0.90], "metallic": 0.0, "roughness": 0.40},
            "radiator_white": {"source": "Blender 4.5 enamelled cast-iron studio radiator", "base_color": [0.84, 0.85, 0.84], "metallic": 0.15, "roughness": 0.34},
            "mural_art": {
                "source": "Poly Haven art_studio sunset seascape mural (CC0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.78,
                "base_color_texture": {"path": f"{tex}/seascape_mural.jpg", "projection": "planar_yz", "size": [3.90, 1.94], "offset": [0.5, 0.6082]},
            },
            "birch_ply": {
                "source": "Poly Haven CC0 plywood wavy birch speaker cabinets & bench (Blender 4.5)",
                "base_color": [0.92, 0.84, 0.73],
                "metallic": 0.0,
                "roughness": 0.56,
                "base_color_texture": {"path": f"{tex}/birch_ply_color.jpg"},
                "normal_texture": {"path": f"{tex}/birch_ply_normal.jpg"},
                "normal_scale": 0.35,
            },
            "hifi_black": {"source": "Blender 4.5 matte black DALI-style floorstanding speaker & deck", "base_color": [0.06, 0.062, 0.068], "metallic": 0.08, "roughness": 0.44},
            "woofer_terracotta": {"source": "DALI wood-fibre terracotta speaker woofer cones", "base_color": [0.34, 0.14, 0.10], "metallic": 0.0, "roughness": 0.58},
            "speaker_trim": {"source": "brushed aluminium woofer trim rings & tweeter plate", "base_color": [0.76, 0.77, 0.79], "metallic": 0.88, "roughness": 0.28},
            "amp_silver": {
                "source": "Blender 4.5 vintage brushed champagne-silver stereo amplifier",
                "base_color": [0.74, 0.72, 0.68],
                "metallic": 0.82,
                "roughness": 0.34,
                "base_color_texture": {"path": f"{tex}/amp_grille_color.jpg"},
            },
            "amp_dark": {"source": "amplifier knobs, display bezel & ventilation louver", "base_color": [0.14, 0.14, 0.15], "metallic": 0.45, "roughness": 0.38},
            "cassette_tex": {
                "source": "Poly Haven CC0 cassette_player",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.12,
                "roughness": 0.45,
                "base_color_texture": {"path": f"{tex}/cassette_color.jpg"},
            },
            "dartboard_tex": {
                "source": "Poly Haven CC0 dartboard",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.82,
                "base_color_texture": {"path": f"{tex}/dartboard_color.jpg"},
            },
            "spray_can": {
                "source": "ARS asset library simready paint_container_spraycan_a01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.25,
                "roughness": 0.36,
                "base_color_texture": {"path": f"{tex}/spray_can_color.jpg"},
            },
            "paint_can": {
                "source": "ARS asset library simready cleaning_bucket_painted_a01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.35,
                "roughness": 0.42,
                "base_color_texture": {"path": f"{tex}/paint_can_color.jpg"},
            },
            "mason_jar": {
                "source": "ARS asset library simready paint_container_jar_green_a01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.30,
                "base_color_texture": {"path": f"{tex}/mason_jar_color.jpg"},
            },
            "yellow_conduit": {"source": "signature corrugated yellow flexible studio conduit (Blender 4.5)", "base_color": [0.84, 0.68, 0.08], "metallic": 0.0, "roughness": 0.48},
            "cable_black": {"source": "black audio cables & USDcraft ds_R199_04 power strip", "base_color": [0.09, 0.09, 0.10], "metallic": 0.0, "roughness": 0.55},
            "outlet_white": {"source": "Blender 4.5 wall electrical outlet", "base_color": [0.86, 0.86, 0.84], "metallic": 0.0, "roughness": 0.45},
            "easel_timber": {"source": "USDcraft ds_R303_10 & Blender 4.5 raw studio timber easel", "base_color": [0.76, 0.61, 0.42], "metallic": 0.0, "roughness": 0.62},
            "charcoal": {"source": "matte charcoal south wall accent", "base_color": [0.16, 0.17, 0.18], "metallic": 0.0, "roughness": 0.86},
            "ceiling_lamp_mat": {"source": "Poly Haven CC0 modern_ceiling_lamp_01 brushed metal pendant", "base_color": [0.22, 0.23, 0.25], "metallic": 0.78, "roughness": 0.32},
        },
        "assign": [
            {"geoms": "ceiling_slab", "material": "concrete"},
            {"geoms": "ceiling_cork_*", "material": "cork_ceiling"},
            {"geoms": "ceiling_trim_*", "material": "hifi_black"},
            {"geoms": "ceiling_lamp", "material": "ceiling_lamp_mat"},
            {"geoms": "wall_n_*", "material": "plaster_xz"},
            {"geoms": "wall_s_*", "material": "plaster_xz"},
            {"geoms": "wall_e_*", "material": "plaster_yz"},
            {"geoms": "wall_w_*", "material": "plaster_yz"},
            {"geoms": "concrete_*", "material": "concrete"},
            {"geoms": "stone_col_ne", "material": "rough_stone"},
            {"geoms": "win_*", "material": "window_white"},
            {"geoms": "radiator_*", "material": "radiator_white"},
            {"geoms": "mural_wood_cleat", "material": "birch_ply"},
            {"geoms": "mural_seascape", "material": "mural_art"},
            {"geoms": "yellow_conduit", "material": "yellow_conduit"},
            {"geoms": "floor_cables", "material": "cable_black"},
            {"geoms": "power_strip", "material": "cable_black"},
            {"geoms": "wall_outlet_e", "material": "outlet_white"},
            {"geoms": "hifi_cab_*", "material": "hifi_black"},
            {"geoms": "hifi_drv_*", "material": "woofer_terracotta"},
            {"geoms": "hifi_trim_*", "material": "speaker_trim"},
            {"geoms": "birch_spk_*", "material": "birch_ply"},
            {"geoms": "birch_drv_*", "material": "hifi_black"},
            {"geoms": "hifi_bench", "material": "birch_ply"},
            {"geoms": "amp_silver", "material": "amp_silver"},
            {"geoms": "amp_detail", "material": "amp_dark"},
            {"geoms": "deck_black", "material": "hifi_black"},
            {"geoms": "cassette_player", "material": "cassette_tex"},
            {"geoms": "sill_spray_*", "material": "spray_can"},
            {"geoms": "clutter_spray_*", "material": "spray_can"},
            {"geoms": "sill_paint_*", "material": "paint_can"},
            {"geoms": "clutter_paint_*", "material": "paint_can"},
            {"geoms": "sill_jar_*", "material": "mason_jar"},
            {"geoms": "clutter_jar_*", "material": "mason_jar"},
            {"geoms": "easel_wood", "material": "easel_timber"},
            {"geoms": "fg_easel", "material": "easel_timber"},
            {"geoms": "charcoal_accent", "material": "charcoal"},
            {"geoms": "dartboard", "material": "dartboard_tex"},
        ],
    }
    (look_dir / "studio.json").write_text(json.dumps(studio_look, indent=2) + "\n", encoding="utf-8")

    ped_look = {
        "schema": "scene-recon.look.v2",
        "object": "pedestals",
        "materials": {
            "plinth_concrete": {
                "source": "Blender 4.5 architectural concrete gallery plinth A",
                "base_color": [0.78, 0.77, 0.75],
                "metallic": 0.0,
                "roughness": 0.84,
                "base_color_texture": {"path": f"{tex}/rough_concrete_color.jpg"},
                "normal_texture": {"path": f"{tex}/rough_concrete_normal.jpg"},
                "normal_scale": 0.45,
            },
            "plinth_white": {
                "source": "Blender 4.5 satin off-white painted gallery plinths B & C",
                "base_color": [0.84, 0.83, 0.80],
                "metallic": 0.0,
                "roughness": 0.62,
                "base_color_texture": {"path": f"{tex}/plinth_painted_color.jpg"},
                "normal_texture": {"path": f"{tex}/plinth_painted_normal.jpg"},
                "normal_scale": 0.25,
            },
            "dark_granite": {"source": "bevelled honed slate plinth cap & sculpture base (Blender 4.5)", "base_color": [0.22, 0.23, 0.25], "metallic": 0.0, "roughness": 0.36},
            "polished_brass": {"source": "Poly Haven CC0 horse_statue_01 & orb stand cast bronze/brass", "base_color": [0.82, 0.64, 0.28], "metallic": 1.0, "roughness": 0.22},
            "clear_glass": {
                "source": "ARS asset library simready misc_glass_vase_a01 (CC-BY-4.0) OpenPBR clear glass",
                "base_color": [0.95, 0.98, 0.97],
                "metallic": 0.0,
                "roughness": 0.05,
                "transmission": 0.92,
                "ior": 1.50,
            },
            "sculpt_marble": {"source": "Poly Haven CC0 marble_bust_01 patinated dark bronze/basalt bust", "base_color": [0.16, 0.16, 0.17], "metallic": 0.18, "roughness": 0.38},
            "lamp_charcoal": {"source": "Blender 4.5 powder-coated charcoal spotlight shade & base", "base_color": [0.12, 0.13, 0.14], "metallic": 0.35, "roughness": 0.38},
            "lamp_chrome": {"source": "Blender 4.5 polished chrome telescopic lamp stand", "base_color": [0.86, 0.87, 0.89], "metallic": 1.0, "roughness": 0.14},
            "lamp_bulb_glow": {
                "source": "warm studio tungsten bulb inside spotlight reflector",
                "base_color": [1.0, 0.92, 0.78],
                "metallic": 0.0,
                "roughness": 0.2,
                "emission_color": [1.0, 0.88, 0.64],
                "emission_strength": 1.8,
            },
        },
        "assign": [
            {"geoms": "pedestal_a_body", "material": "plinth_concrete"},
            {"geoms": "pedestal_a_cap", "material": "dark_granite"},
            {"geoms": "sculpt_base", "material": "dark_granite"},
            {"geoms": "brass_sculpture", "material": "polished_brass"},
            {"geoms": "pedestal_b_body", "material": "plinth_white"},
            {"geoms": "glass_vessel", "material": "clear_glass"},
            {"geoms": "orb_stand", "material": "polished_brass"},
            {"geoms": "pedestal_c_body", "material": "plinth_white"},
            {"geoms": "marble_bust", "material": "sculpt_marble"},
            {"geoms": "lamp_metal", "material": "lamp_charcoal"},
            {"geoms": "lamp_chrome", "material": "lamp_chrome"},
            {"geoms": "lamp_bulb", "material": "lamp_bulb_glow"},
        ],
    }
    (look_dir / "pedestals.json").write_text(json.dumps(ped_look, indent=2) + "\n", encoding="utf-8")

    vessel_look = {
        "schema": "scene-recon.look.v2",
        "object": "vessel",
        "materials": {
            "terracotta_vessel": {
                "source": "ARS asset library simready decor_vase_c01 (CC-BY-4.0) glazed studio terracotta",
                "base_color": [0.74, 0.34, 0.22],
                "metallic": 0.0,
                "roughness": 0.26,
                "clearcoat": 0.65,
            }
        },
        "assign": [{"geoms": "vessel_body", "material": "terracotta_vessel"}],
    }
    (look_dir / "vessel.json").write_text(json.dumps(vessel_look, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blender", type=Path, default=None)
    ap.add_argument("--library-index", type=Path, default=None)
    ap.add_argument("--cc0-models", type=Path, default=None)
    args = ap.parse_args()

    if args.blender and args.library_index and args.cc0_models:
        subprocess.run(
            [
                str(args.blender),
                "-b",
                "--python",
                str(HERE / "blender_build.py"),
                "--",
                "--library-index",
                str(args.library_index),
                "--cc0-models",
                str(args.cc0_models),
            ],
            check=True,
        )

    digests = {}
    for pid, xml in (
        ("studio", build_studio_xml()),
        ("pedestals", build_pedestals_xml()),
        ("vessel", build_vessel_xml()),
    ):
        _, sha = _write_pack(HERE, pid, xml)
        digests[pid] = sha
    (HERE / "packs/digests.json").write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    build_looks(HERE / "evidence/look")

    # Remove stale unused textures if present
    for stale in ("abstract_canvas_1.jpg", "dartboard_normal.jpg", "terracotta_clay_color.jpg", "terracotta_clay_normal.jpg"):
        (HERE / "textures" / stale).unlink(missing_ok=True)

    files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    total = sum(p.stat().st_size for p in files)
    print(f"Built art-studio packs & looks in {HERE} ({len(files)} files, {total / 1024:.1f} KB raw)")


if __name__ == "__main__":
    main()
