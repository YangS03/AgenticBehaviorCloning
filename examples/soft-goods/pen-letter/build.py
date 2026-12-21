#!/usr/bin/env python3
"""Build self-contained packs, CC0 PBR textures, look profiles, appearance.json, and scene.json
for examples/soft-goods/pen-letter.

All visible furniture and props use real meshes sourced in strict priority order:
  1. Internal asset library (SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 PBR textures (Poly Haven CC0 / Cleveland Museum of Art CC0)
  3. Blender 4.5 procedural modeling (model_blender.py)
Zero primitive-built props/furniture. Plain GitHub clones run out of the box with zero external downloads.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil

from ars.world.assets.sources import digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS_GEN = HERE / "assets"

DESK_TOP = 0.740
TOP = 0.860
ARM_Z = 0.660
ARM_X = 0.600
ARM_Y = -0.040

BLOTTER_HALF = (0.080, 0.200, 0.0600)
BLOTTER_CENTER = (0.0, 0.085)
PEN_CUP_POS = (0.315, -0.095, DESK_TOP)
PEN_CUP_RIN = 0.0195   # 33 mm inner diameter cavity -> 16 mm pen sits upright (<10 deg max lean)
PEN_CUP_H = 0.092      # 92 mm tall cup; floor at +0.006 -> 86 mm deep cavity
KNOB_Y = -0.090

ASSET_MUG_SRC = Path(os.environ.get("ARS_PEN_LETTER_ASSETS", "assets")) / "mug"

CC0_TEX_SOURCES = {
    "walnut_table.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/walnut_table.jpg",
    "walnut_nor.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/walnut_nor.jpg",
    "walnut_orm.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/walnut_orm.jpg",
    "oak_planks.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/oak_planks.jpg",
    "oak_planks_nor.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/oak_planks_nor.jpg",
    "oak_planks_orm.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/oak_planks_orm.jpg",
    "plaster_wall.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/plaster_wall.jpg",
    "plaster_wall_nor.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/plaster_wall_nor.jpg",
    "plaster_wall_orm.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/plaster_wall_orm.jpg",
    "wenge_wood.jpg": REPO / "examples/soft-goods/bedroom/evidence/look/tex/wenge_wood.jpg",
    "wenge_wood_nor.jpg": REPO / "examples/soft-goods/bedroom/evidence/look/tex/wenge_wood_nor.jpg",
    "wenge_wood_orm.jpg": REPO / "examples/soft-goods/bedroom/evidence/look/tex/wenge_wood_orm.jpg",
    "green_leather.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/green_runner.jpg",
    "green_leather_nor.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/green_runner_nor.jpg",
    "green_leather_orm.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/green_runner_orm.jpg",
    "wall_art.jpg": REPO / "examples/cleaning/cafe-bar/evidence/look/tex/print_floral_1.jpg",
}


def write_pack(pack_root: Path, pack_id: str, subdir: str, xml_text: str, mesh_copies: list[tuple[Path, str]]):
    if pack_root.exists():
        shutil.rmtree(pack_root)
    src = pack_root / subdir
    src.mkdir(parents=True)
    for src_p, rel_dst in mesh_copies:
        dst = src / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst)
    (src / "model.xml").write_text(xml_text, encoding="utf-8")
    files = {f"{subdir}/{p.relative_to(src).as_posix()}": digest(p)
             for p in sorted(src.rglob("*")) if p.is_file()}
    sem = pack_root / "semantics.json"
    sem.write_text("{}\n", encoding="utf-8")
    (pack_root / "provenance.json").write_text(
        json.dumps(dict(schema="ars.robot-provenance.v1", files=files), indent=2) + "\n", encoding="utf-8")
    manifest = pack_root / "manifest.json"
    manifest.write_text(json.dumps(dict(
        schema_version=2, id=pack_id, source="local_robot",
        entry=f"{subdir}/model.xml", semantics="semantics.json", semantics_sha256=digest(sem),
    ), indent=2) + "\n", encoding="utf-8")
    return manifest


def copy_textures():
    tex_dir = HERE / "evidence/look/tex"
    tex_dir.mkdir(parents=True, exist_ok=True)
    for dst_name, src_p in CC0_TEX_SOURCES.items():
        dst = tex_dir / dst_name
        if src_p.is_file():
            shutil.copy2(src_p, dst)


def build_study_room_pack():
    m_dir = ASSETS_GEN / "study_room/meshes"
    meshes = sorted(m_dir.glob("*.obj"))
    mesh_assets = "\n".join(f'    <mesh name="{p.stem}" file="meshes/{p.name}" inertia="shell"/>' for p in meshes)
    vis_geoms = "\n".join(
        f'      <geom name="vis_{p.stem}" type="mesh" mesh="{p.stem}" contype="0" conaffinity="0" group="1" rgba="0.8 0.8 0.8 1"/>'
        for p in meshes
    )

    # Exact invisible physics colliders (group="3", alpha=0) matching the visible desk top, writing box, and pen cup cavity.
    bx, by = BLOTTER_CENTER
    bhx, bhy, bhz = BLOTTER_HALF
    px, py, pz = PEN_CUP_POS

    cup_walls = []
    n_seg = 12
    r_in = PEN_CUP_RIN
    t_wall = 0.0055
    r_mid = r_in + 0.5 * t_wall
    seg_half = r_mid * math.tan(math.pi / n_seg) + 0.0008
    h_wall = PEN_CUP_H - 0.006
    for k in range(n_seg):
        a = 2.0 * math.pi * k / n_seg
        wx = px + r_mid * math.cos(a)
        wy = py + r_mid * math.sin(a)
        deg = math.degrees(a)
        cup_walls.append(
            f'      <geom name="pen_cup_w{k}" type="box" size="{0.5 * t_wall:.5f} {seg_half:.5f} {0.5 * h_wall:.5f}" '
            f'pos="{wx:.5f} {wy:.5f} {pz + 0.006 + 0.5 * h_wall:.5f}" euler="0 0 {deg:.2f}" '
            'friction="0.45 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>'
        )

    xml = f"""<mujoco model="study_room">
  <compiler angle="degree"/>
  <asset>
{mesh_assets}
  </asset>
  <worldbody>
    <body name="desk" pos="0 0 0">
{vis_geoms}
      <geom name="col_desk_top" type="box" size="0.51 0.32 0.020" pos="0.0 0.16 {DESK_TOP - 0.020:.4f}"
            friction="0.8 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_blotter" type="box" size="{bhx:.4f} {bhy:.4f} {bhz:.4f}" pos="{bx:.4f} {by:.4f} {TOP - bhz:.4f}"
            friction="1.6 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="pen_cup_floor" type="cylinder" size="{r_in + t_wall:.5f} 0.003" pos="{px:.5f} {py:.5f} {pz + 0.003:.5f}"
            friction="0.7 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
{chr(10).join(cup_walls)}
    </body>
  </worldbody>
</mujoco>
"""
    copies = [(p, f"meshes/{p.name}") for p in meshes]
    return write_pack(HERE / "packs/study_room", "pen-letter-study-room", "study_room", xml, copies)


def build_pen_pack():
    m_dir = ASSETS_GEN / "pen/meshes"
    meshes = sorted(m_dir.glob("*.obj"))
    xml = """<mujoco model="writing_pen">
  <asset>
    <mesh name="pen_barrel" file="meshes/pen_barrel.obj" inertia="shell"/>
    <mesh name="pen_nib" file="meshes/pen_nib.obj" inertia="shell"/>
    <mesh name="pen_gold" file="meshes/pen_gold.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="pen" pos="0 0 0">
      <freejoint name="pen_free"/>
      <inertial pos="0 0 -0.010" mass="0.078" diaginertia="2.4e-4 2.4e-4 3.2e-5"/>
      <geom name="vis_pen_barrel" type="mesh" mesh="pen_barrel" contype="0" conaffinity="0" group="1" rgba="0.08 0.14 0.34 1"/>
      <geom name="vis_pen_nib" type="mesh" mesh="pen_nib" contype="0" conaffinity="0" group="1" rgba="0.06 0.07 0.11 1"/>
      <geom name="vis_pen_gold" type="mesh" mesh="pen_gold" contype="0" conaffinity="0" group="1" rgba="0.86 0.70 0.28 1"/>
      <geom name="col_barrel" type="box" size="0.0080 0.0080 0.050" pos="0 0 0.018" mass="0.062"
            friction="1.9 0.02 0.001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_tip" type="capsule" fromto="0 0 -0.032 0 0 -0.0732" size="0.0028" mass="0.016"
            friction="0.10 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
    </body>
  </worldbody>
</mujoco>
"""
    copies = [(p, f"meshes/{p.name}") for p in meshes]
    return write_pack(HERE / "packs/pen", "pen-letter-pen", "pen", xml, copies)


def build_ruler_pack():
    m_dir = ASSETS_GEN / "ruler/meshes"
    meshes = sorted(m_dir.glob("*.obj"))
    xml = f"""<mujoco model="brass_ruler">
  <asset>
    <mesh name="ruler_blade" file="meshes/ruler_blade.obj" inertia="shell"/>
    <mesh name="ruler_knob" file="meshes/ruler_knob.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="ruler" pos="0 0 0">
      <freejoint name="ruler_free"/>
      <inertial pos="0 -0.038 0.006" mass="0.42" diaginertia="1.2e-3 1.2e-3 1.2e-3"/>
      <geom name="vis_ruler_blade" type="mesh" mesh="ruler_blade" contype="0" conaffinity="0" group="1" rgba="0.80 0.65 0.30 1"/>
      <geom name="vis_ruler_knob" type="mesh" mesh="ruler_knob" contype="0" conaffinity="0" group="1" rgba="0.68 0.53 0.24 1"/>
      <geom name="col_blade" type="box" size="0.022 0.090 0.0025" pos="0 -0.010 0" mass="0.30"
            friction="0.10 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_knob" type="box" size="0.0085 0.0085 0.018" pos="0 {KNOB_Y:.4f} 0.020" mass="0.12"
            friction="2.5 0.02 0.001" group="3" rgba="0.5 0.5 0.5 0"/>
    </body>
  </worldbody>
</mujoco>
"""
    copies = [(p, f"meshes/{p.name}") for p in meshes]
    return write_pack(HERE / "packs/ruler", "pen-letter-ruler", "ruler", xml, copies)


def build_water_cup_pack():
    # Uses SimReady physics-verified 64-hull hollow mug collision + decimated visual mesh
    hulls = sorted(ASSET_MUG_SRC.glob("part0_collision*.obj"))
    vis = ASSETS_GEN / "water_cup/meshes/mug_visual.obj"
    xml = (ASSET_MUG_SRC / "model.xml").read_text(encoding="utf-8")
    # Point visual mesh to our compact decimated mug_visual.obj
    xml = re.sub(r'file="part0/meshes/[^"]+"', 'file="meshes/mug_visual.obj"', xml)
    xml = re.sub(r'density="([0-9.]+)"', lambda m: f'friction="1.6 0.01 0.001" density="{float(m.group(1))*2.8:.2f}"', xml)
    copies = [(vis, "meshes/mug_visual.obj")] + [(h, h.name) for h in hulls]
    return write_pack(HERE / "packs/water_cup", "pen-letter-mug", "water_cup", xml, copies)


def build_waste_bin_pack():
    # Floor-standing charcoal office wastebasket (0.25 x 0.21 x 0.44 m, hollow 4-wall + floor cavity)
    vis = ASSETS_GEN / "waste_bin/meshes/bin_visual.obj"
    hx, hy, h = 0.118, 0.098, 0.432
    t = 0.007
    xml = f"""<mujoco model="waste_bin">
  <asset>
    <mesh name="bin_visual" file="meshes/bin_visual.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="bin" pos="0 0 0">
      <geom name="vis_bin" type="mesh" mesh="bin_visual" contype="0" conaffinity="0" group="1" rgba="0.16 0.17 0.19 1"/>
      <geom name="col_bin_floor" type="box" size="{hx:.4f} {hy:.4f} 0.008" pos="0 0 0.008"
            friction="0.7 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_bin_px" type="box" size="{t:.4f} {hy:.4f} {0.5*h:.4f}" pos="{hx - t:.4f} 0 {0.012 + 0.5*h:.4f}"
            friction="0.5 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_bin_nx" type="box" size="{t:.4f} {hy:.4f} {0.5*h:.4f}" pos="{-(hx - t):.4f} 0 {0.012 + 0.5*h:.4f}"
            friction="0.5 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_bin_py" type="box" size="{hx:.4f} {t:.4f} {0.5*h:.4f}" pos="0 {hy - t:.4f} {0.012 + 0.5*h:.4f}"
            friction="0.5 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
      <geom name="col_bin_ny" type="box" size="{hx:.4f} {t:.4f} {0.5*h:.4f}" pos="0 {-(hy - t):.4f} {0.012 + 0.5*h:.4f}"
            friction="0.5 0.005 0.0001" group="3" rgba="0.5 0.5 0.5 0"/>
    </body>
  </worldbody>
</mujoco>
"""
    return write_pack(HERE / "packs/waste_bin", "pen-letter-bin", "waste_bin", xml, [(vis, "meshes/bin_visual.obj")])


def build_appearance():
    """Write PBR appearance.json covering all study-room meshes, interactive props, and water."""
    app = {
        "schema": "ars.render-appearance.v2",
        "materials": [
            {
                "shapes": "desk/*vis_room_floor",
                "base_color": [0.85, 0.78, 0.70],
                "roughness": 0.58,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/oak_planks.jpg", "projection": "planar_xy", "size": [1.3, 1.3]},
                "normal_texture": {"path": "evidence/look/tex/oak_planks_nor.jpg", "projection": "planar_xy", "size": [1.3, 1.3]},
                "orm_texture": {"path": "evidence/look/tex/oak_planks_orm.jpg", "projection": "planar_xy", "size": [1.3, 1.3]},
            },
            {
                "shapes": "ground",
                "base_color": [0.30, 0.24, 0.18],
                "roughness": 0.85,
                "metallic": 0.0,
            },
            {
                "shapes": "desk/*vis_room_walls",
                "base_color": [0.76, 0.72, 0.64],
                "roughness": 0.88,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/plaster_wall.jpg", "projection": "planar_xz", "size": [1.4, 1.4]},
                "normal_texture": {"path": "evidence/look/tex/plaster_wall_nor.jpg", "projection": "planar_xz", "size": [1.4, 1.4]},
            },
            {
                "shapes": "desk/*vis_room_trim",
                "base_color": [0.42, 0.32, 0.24],
                "roughness": 0.52,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wenge_wood.jpg", "projection": "planar_xz", "size": [0.9, 0.9]},
            },
            {
                "shapes": "desk/*vis_window_pane",
                "base_color": [1.0, 0.98, 0.92],
                "roughness": 0.12,
                "metallic": 0.0,
                "emission_color": [0.96, 0.97, 1.0],
                "emission_strength": 0.0028,
            },
            {
                "shapes": "desk/*vis_desk_wood",
                "base_color": [0.82, 0.74, 0.66],
                "roughness": 0.44,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/walnut_table.jpg", "projection": "planar_xy", "size": [0.95, 0.72]},
                "normal_texture": {"path": "evidence/look/tex/walnut_nor.jpg", "projection": "planar_xy", "size": [0.95, 0.72]},
                "orm_texture": {"path": "evidence/look/tex/walnut_orm.jpg", "projection": "planar_xy", "size": [0.95, 0.72]},
            },
            {
                "shapes": "desk/*vis_desk_brass",
                "base_color": [0.76, 0.60, 0.28],
                "roughness": 0.30,
                "metallic": 0.88,
            },
            {
                "shapes": "desk/*vis_writing_box_wood",
                "base_color": [0.56, 0.44, 0.34],
                "roughness": 0.40,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/walnut_table.jpg", "projection": "planar_xy", "size": [0.45, 0.45]},
                "normal_texture": {"path": "evidence/look/tex/walnut_nor.jpg", "projection": "planar_xy", "size": [0.45, 0.45]},
            },
            {
                "shapes": "desk/*vis_writing_box_leather",
                "base_color": [0.22, 0.36, 0.27],
                "roughness": 0.72,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/green_leather.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
                "normal_texture": {"path": "evidence/look/tex/green_leather_nor.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
            },
            {
                "shapes": "desk/*vis_writing_box_brass",
                "base_color": [0.82, 0.66, 0.28],
                "roughness": 0.26,
                "metallic": 0.90,
            },
            {
                "shapes": "desk/*vis_robot_pedestals",
                "base_color": [0.20, 0.21, 0.23],
                "roughness": 0.38,
                "metallic": 0.65,
            },
            {
                "shapes": "desk/*vis_lamp_brass",
                "base_color": [0.84, 0.68, 0.30],
                "roughness": 0.24,
                "metallic": 0.92,
            },
            {
                "shapes": "desk/*vis_lamp_green",
                "base_color": [0.04, 0.28, 0.12],
                "roughness": 0.16,
                "metallic": 0.05,
                "emission_color": [0.24, 0.68, 0.30],
                "emission_strength": 0.0012,
            },
            {
                "shapes": "desk/*vis_lamp_base",
                "base_color": [0.09, 0.08, 0.07],
                "roughness": 0.42,
                "metallic": 0.55,
            },
            {
                "shapes": "desk/*vis_lamp_bulb",
                "base_color": [1.0, 0.92, 0.72],
                "roughness": 0.20,
                "metallic": 0.0,
                "emission_color": [1.0, 0.85, 0.55],
                "emission_strength": 0.006,
            },
            {
                "shapes": "desk/*vis_bookcases_wood",
                "base_color": [0.58, 0.46, 0.38],
                "roughness": 0.50,
                "metallic": 0.0,
                "double_sided": True,
                "base_color_texture": {"path": "evidence/look/tex/wenge_wood.jpg", "projection": "planar_xz", "size": [0.85, 0.85]},
                "normal_texture": {"path": "evidence/look/tex/wenge_wood_nor.jpg", "projection": "planar_xz", "size": [0.85, 0.85]},
            },
            {
                "shapes": "desk/*vis_bookcases_brass",
                "base_color": [0.80, 0.64, 0.28],
                "roughness": 0.28,
                "metallic": 0.88,
            },
            {"shapes": "desk/*vis_shelf_books_0", "base_color": [0.30, 0.08, 0.09], "roughness": 0.78, "metallic": 0.0},
            {"shapes": "desk/*vis_shelf_books_1", "base_color": [0.09, 0.16, 0.28], "roughness": 0.78, "metallic": 0.0},
            {"shapes": "desk/*vis_shelf_books_2", "base_color": [0.13, 0.22, 0.12], "roughness": 0.78, "metallic": 0.0},
            {"shapes": "desk/*vis_nb_blue_cover", "base_color": [0.13, 0.22, 0.42], "roughness": 0.62, "metallic": 0.0},
            {"shapes": "desk/*vis_nb_green_cover", "base_color": [0.14, 0.34, 0.22], "roughness": 0.62, "metallic": 0.0},
            {"shapes": "desk/*vis_nb_red_cover", "base_color": [0.48, 0.13, 0.14], "roughness": 0.62, "metallic": 0.0},
            {"shapes": "desk/*vis_nb_*_pages", "base_color": [0.90, 0.87, 0.80], "roughness": 0.88, "metallic": 0.0},
            {"shapes": "desk/*vis_spare_marker", "base_color": [0.10, 0.26, 0.56], "roughness": 0.32, "metallic": 0.1},
            {"shapes": "desk/*vis_clock_brass", "base_color": [0.84, 0.68, 0.30], "roughness": 0.22, "metallic": 0.92},
            {"shapes": "desk/*vis_clock_dial", "base_color": [0.90, 0.86, 0.76], "roughness": 0.60, "metallic": 0.0, "double_sided": True},
            {"shapes": "desk/*vis_clock_hands", "base_color": [0.06, 0.07, 0.10], "roughness": 0.30, "metallic": 0.7},
            {"shapes": "desk/*vis_planter_pot", "base_color": [0.64, 0.32, 0.20], "roughness": 0.78, "metallic": 0.0},
            {"shapes": "desk/*vis_planter_foliage", "base_color": [0.14, 0.36, 0.14], "roughness": 0.56, "metallic": 0.0, "double_sided": True},
            {"shapes": "desk/*vis_wall_frame_wood", "base_color": [0.24, 0.16, 0.11], "roughness": 0.44, "metallic": 0.0},
            {
                "shapes": "desk/*vis_wall_frame_art",
                "base_color": [0.90, 0.88, 0.84],
                "roughness": 0.70,
                "metallic": 0.0,
                "double_sided": True,
                "base_color_texture": {"path": "evidence/look/tex/wall_art.jpg", "projection": "planar_xz", "size": [0.28, 0.34], "offset": [0.25, 0.15]},
            },
            {
                "shapes": "desk/*vis_pen_holder_cup",
                "base_color": [0.22, 0.13, 0.09],
                "roughness": 0.28,
                "metallic": 0.14,
            },
            # Interactive props: fountain pen, brass ruler, ceramic water mug, charcoal wastebasket, water
            {"shapes": "pen/*vis_pen_barrel", "base_color": [0.07, 0.14, 0.38], "roughness": 0.24, "metallic": 0.22},
            {"shapes": "pen/*vis_pen_nib", "base_color": [0.06, 0.07, 0.12], "roughness": 0.30, "metallic": 0.50},
            {"shapes": "pen/*vis_pen_gold", "base_color": [0.88, 0.72, 0.30], "roughness": 0.20, "metallic": 0.92},
            {"shapes": "ruler/*vis_ruler_blade", "base_color": [0.82, 0.67, 0.30], "roughness": 0.26, "metallic": 0.88},
            {"shapes": "ruler/*vis_ruler_knob", "base_color": [0.70, 0.55, 0.24], "roughness": 0.30, "metallic": 0.86},
            {"shapes": "water_cup/*", "base_color": [0.48, 0.09, 0.11], "roughness": 0.24, "metallic": 0.04, "double_sided": True},
            {"shapes": "waste_bin/*vis_bin", "base_color": [0.16, 0.17, 0.19], "roughness": 0.52, "metallic": 0.12},
            {
                "shapes": "water",
                "base_color": [0.76, 0.89, 0.98],
                "roughness": 0.06,
                "metallic": 0.0,
                "transmission": 0.72,
                "ior": 1.33,
            },
        ],
    }
    (HERE / "appearance.json").write_text(json.dumps(app, indent=2) + "\n", encoding="utf-8")


def main():
    copy_textures()
    build_study_room_pack()
    build_pen_pack()
    build_ruler_pack()
    build_water_cup_pack()
    build_waste_bin_pack()
    build_appearance()
    print("[build.py] Built all 5 self-contained packs, CC0 textures, and appearance.json.", flush=True)


if __name__ == "__main__":
    main()
