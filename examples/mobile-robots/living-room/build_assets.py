"""Deterministically build the Poly Haven 'lebombo' living-room showcase packs & looks.

Visual props are imported/modelled via Blender 4.5 (see ``blender_build.py``) following the binding
asset source order:
  1. Local ARS asset library (simready CC-BY-4.0, usdcraft Apache-2.0; zero NC assets)
  2. External CC0 models (Poly Haven CC0: potted_plant_02, WoodenTable_02)
  3. Bespoke architectural/room fixtures modelled in Blender 4.5 (bevels, subdivision, UVs)

Committed meshes and textures stay self-contained (<= 1.0 MB total) so a plain GitHub clone runs
with zero host-specific paths.

    python examples/mobile-robots/living-room/build_assets.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
    collide: bool = False,
    extra: str = "",
) -> str:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    hx, hy, hz = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0), 0.5 * abs(z1 - z0)
    col = 'group="3" friction="0.8 0.005 0.0001"' if collide else 'contype="0" conaffinity="0" group="1"'
    return f'      <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" size="{hx:.4f} {hy:.4f} {hz:.4f}" {col} {extra}/>'


def build_room_xml() -> str:
    """1:1 architectural shell of Poly Haven 'lebombo' living room + Blender 4.5 fixtures."""
    g: list[str] = []
    # Ceiling (Z = 2.75..2.85) & cornice molding
    g.append(_box("ceiling_main", -2.70, 3.55, -2.60, 2.66, 2.75, 2.85))
    g.append(_box("ceiling_mezz", -2.70, 2.50, -4.25, -2.50, 2.75, 2.85))
    g.append(_box("cornice_n", -2.60, 3.40, 2.46, 2.50, 2.70, 2.75))
    g.append(_box("cornice_e", 3.36, 3.40, -2.50, 2.50, 2.70, 2.75))
    g.append(_box("cornice_s", -2.60, 3.40, -2.50, -2.46, 2.70, 2.75))
    g.append(_box("cornice_w", -2.60, -2.56, -2.50, 2.50, 2.70, 2.75))

    # North wall (Y = 2.50..2.66): Door + Sconce + Huge Panoramic Window
    g.append(_box("wall_n_left", -2.60, -2.15, 2.50, 2.66, 0.00, 2.75))
    g.append(_box("wall_n_over_door", -2.15, -1.23, 2.50, 2.66, 2.08, 2.75))
    g.append(_box("wall_n_mid", -1.23, -0.35, 2.50, 2.66, 0.00, 2.75))
    g.append(_box("wall_n_sill", -0.35, 2.75, 2.50, 2.66, 0.00, 0.16))
    g.append(_box("wall_n_header", -0.35, 2.75, 2.50, 2.66, 2.18, 2.75))
    g.append(_box("wall_n_right", 2.75, 3.55, 2.50, 2.66, 0.00, 2.75))

    # Blender 4.5 4-panel mahogany door & brass lever handle (flush at y=2.50, resting on floor z=0)
    g.append('      <geom name="door_wood" type="mesh" mesh="door_wood" pos="-1.6900 2.5000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="door_hardware" type="mesh" mesh="door_hardware" pos="-1.6900 2.5000 0.0000" contype="0" conaffinity="0" group="1"/>')

    # White aluminium panoramic window frame + mullions + burglar-bar grid
    g.append(_box("win_frame_b", -0.35, 2.75, 2.52, 2.60, 0.16, 0.21))
    g.append(_box("win_frame_t", -0.35, 2.75, 2.52, 2.60, 2.13, 2.18))
    g.append(_box("win_frame_l", -0.35, -0.30, 2.52, 2.60, 0.16, 2.18))
    g.append(_box("win_frame_r", 2.70, 2.75, 2.52, 2.60, 0.16, 2.18))
    g.append(_box("win_mullion_1", 0.66, 0.71, 2.53, 2.59, 0.18, 2.16))
    g.append(_box("win_mullion_2", 1.70, 1.75, 2.53, 2.59, 0.18, 2.16))
    g.append(_box("win_transom", -0.32, 2.72, 2.53, 2.59, 0.78, 0.82))
    g.append(_box("win_grid_v", 2.21, 2.24, 2.54, 2.58, 0.20, 2.14))
    for bi, zb in enumerate([0.46, 1.08, 1.36, 1.64, 1.90]):
        g.append(_box(f"win_bar_{bi}", 1.72, 2.72, 2.545, 2.575, zb, zb + 0.022))

    # Blender 4.5 curtain rod + finials + 3 wall-mount brackets (flush to y=2.500) + rings + pleated curtains hung on rod
    g.append('      <geom name="curtain_hardware" type="mesh" mesh="curtain_hardware" pos="1.2000 2.5000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="curtain_left" type="mesh" mesh="curtain_panel" pos="0.4000 2.5000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="curtain_right" type="mesh" mesh="curtain_panel" pos="2.0000 2.5000 0.0000" contype="0" conaffinity="0" group="1"/>')

    # Blender 4.5 wall outlets & smooth Bezier power cord (mounted flush to walls y=2.500 / x=3.400)
    g.append('      <geom name="outlet_n1" type="mesh" mesh="wall_outlet" pos="-0.7900 2.5000 0.2550" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="outlet_n2" type="mesh" mesh="wall_outlet" pos="-0.5150 2.5000 0.2550" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="jbox_n" type="mesh" mesh="wall_outlet" pos="-1.0850 2.5000 2.0400" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="outlet_e1" type="mesh" mesh="wall_outlet" pos="3.4000 1.7300 0.2550" euler="0 0 -1.5707963" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="power_cord" type="mesh" mesh="power_cord" pos="0.0000 0.0000 0.0000" contype="0" conaffinity="0" group="1"/>')

    # Blender 4.5 vintage dual-globe brass wall sconces (backplate flush at y=2.500 & x=3.400)
    g.append('      <geom name="sconce_n_brass" type="mesh" mesh="sconce_brass" pos="-0.7800 2.5000 1.9800" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sconce_n_glass" type="mesh" mesh="sconce_glass" pos="-0.7800 2.5000 1.9800" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sconce_e_brass" type="mesh" mesh="sconce_brass" pos="3.4000 -0.3500 1.9800" euler="0 0 -1.5707963" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="sconce_e_glass" type="mesh" mesh="sconce_glass" pos="3.4000 -0.3500 1.9800" euler="0 0 -1.5707963" contype="0" conaffinity="0" group="1"/>')

    # East wall (X = 3.40..3.56) + Blender 4.5 mitred oak frame & recessed canvas (flush at x=3.400)
    g.append(_box("wall_e_main", 3.40, 3.56, -2.60, 2.66, 0.00, 2.75))
    g.append('      <geom name="art_frame" type="mesh" mesh="art_frame" pos="3.4000 0.6000 1.6300" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="art_canvas" type="mesh" mesh="art_canvas" pos="3.4000 0.6000 1.6300" contype="0" conaffinity="0" group="1"/>')

    # South wall (Y = -2.50..-2.66): Split-level mezzanine + timber beam + stairs
    g.append(_box("wall_s_left", -2.60, -1.60, -2.66, -2.50, 0.00, 2.75))
    g.append(_box("wall_s_half", -1.60, 1.15, -2.66, -2.50, 0.00, 1.00))
    g.append(_box("wall_s_pillar", 1.15, 1.62, -2.66, -2.35, 0.00, 2.75))
    g.append(_box("wall_s_right", 2.38, 3.56, -2.66, -2.50, 0.00, 2.75))
    g.append(_box("wall_s_over_stairs", 1.62, 2.38, -2.66, -2.50, 2.25, 2.75))
    g.append(_box("mezz_beam", -1.62, 1.17, -2.60, -2.51, 1.14, 1.38))
    g.append(_box("mezz_floor", -2.60, 2.45, -4.20, -2.60, 0.00, 0.60))
    g.append(_box("wall_mezz_back_l", -2.60, -0.75, -4.25, -4.10, 0.60, 2.75))
    g.append(_box("wall_mezz_back_r", 0.55, 2.50, -4.25, -4.10, 0.60, 2.75))
    g.append(_box("wall_mezz_back_b", -0.75, 0.55, -4.25, -4.10, 0.60, 1.45))
    g.append(_box("wall_mezz_back_t", -0.75, 0.55, -4.25, -4.10, 2.32, 2.75))
    g.append(_box("wall_mezz_side_w", -2.66, -2.50, -4.25, -2.50, 0.60, 2.75))
    g.append(_box("wall_mezz_side_e", 2.38, 2.54, -4.25, -2.50, 0.00, 2.75))
    g.append(_box("stair_step_0", 1.62, 2.38, -2.55, -2.25, 0.00, 0.20))
    g.append(_box("stair_step_1", 1.62, 2.38, -2.85, -2.55, 0.00, 0.40))
    g.append(_box("stair_step_2", 1.62, 2.38, -3.15, -2.85, 0.00, 0.60))

    # West wall + hallway doorway
    g.append(_box("wall_w_north", -2.76, -2.60, -0.42, 2.66, 0.00, 2.75))
    g.append(_box("wall_w_south", -2.76, -2.60, -2.66, -1.36, 0.00, 2.75))
    g.append(_box("wall_w_over_hall", -2.76, -2.60, -1.36, -0.42, 2.08, 2.75))
    g.append(_box("wall_hall_back", -3.65, -3.50, -1.60, -0.20, 0.00, 2.75))
    g.append(_box("wall_hall_n", -3.65, -2.60, -0.42, -0.26, 0.00, 2.75))
    g.append(_box("wall_hall_s", -3.65, -2.60, -1.52, -1.36, 0.00, 2.75))

    # Honey oak skirting / baseboards
    g.append(_box("baseboard_n1", -1.23, 3.40, 2.482, 2.500, 0.00, 0.088))
    g.append(_box("baseboard_n2", -2.60, -2.15, 2.482, 2.500, 0.00, 0.088))
    g.append(_box("baseboard_e", 3.382, 3.400, -2.50, 2.50, 0.00, 0.088))
    g.append(_box("baseboard_s1", -2.60, 1.15, -2.500, -2.482, 0.00, 0.088))
    g.append(_box("baseboard_s2", 1.15, 1.62, -2.350, -2.332, 0.00, 0.088))
    g.append(_box("baseboard_s3", 2.38, 3.40, -2.500, -2.482, 0.00, 0.088))
    g.append(_box("baseboard_w1", -2.600, -2.582, -0.42, 2.50, 0.00, 0.088))
    g.append(_box("baseboard_w2", -2.600, -2.582, -2.50, -1.36, 0.00, 0.088))
    g.append(_box("courtyard_patio", -2.50, 4.50, 2.66, 4.20, -0.02, 0.015))

    mesh_tags = "\n".join(
        f'    <mesh name="{n}" file="{n}.obj" inertia="shell" />'
        for n in (
            "door_wood",
            "door_hardware",
            "curtain_hardware",
            "curtain_panel",
            "wall_outlet",
            "power_cord",
            "sconce_brass",
            "sconce_glass",
            "art_frame",
            "art_canvas",
        )
    )
    geoms = "\n".join(g)
    return f"""<mujoco model="lebombo_room">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
{mesh_tags}
  </asset>
  <worldbody>
    <body name="lebombo_room">
{geoms}
    </body>
  </worldbody>
</mujoco>
"""


def build_furniture_xml(bounds: dict) -> str:
    """Real-mesh furniture & tabletop props (Asset Library -> CC0 -> Blender 4.5; zero primitives)."""
    g: list[str] = []
    # Exact resting heights from Blender raycasts (packs/mesh_bounds.json)
    table_z = 0.7500
    book1_h = float(bounds["book_b02"]["max"][2])
    coaster_h = float(bounds["coaster"]["max"][2])
    tray_floor_z = table_z + float(bounds["serving_tray"].get("ray_center_z", 0.0081))
    bowl_floor_z = tray_floor_z + float(bounds["fruit_bowl"].get("ray_center_z", 0.0070))
    side_top_z = float(bounds["side_table"]["max"][2])
    sofa_seat_z = float(bounds["sofa"].get("seat_z", 0.405))

    # 1. Blender 4.5 bevelled solid American walnut dining table (X in [1.43, 2.23], Y in [-0.62, 0.62], top=0.750)
    g.append('      <geom name="dining_table_wood" type="mesh" mesh="dining_table_wood" pos="1.8300 0.0000 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="dining_table_brass" type="mesh" mesh="dining_table_brass" pos="1.8300 0.0000 0.0000" contype="0" conaffinity="0" group="1"/>')
    # Hidden physics colliders (group="3") matching tabletop & legs
    g.append(_box("table_top_col", 1.43, 2.23, -0.62, 0.62, 0.714, 0.750, collide=True))
    for li, (lx, ly) in enumerate([(1.52, -0.53), (1.52, 0.53), (2.14, -0.53), (2.14, 0.53)]):
        g.append(f'      <geom name="table_leg_col_{li}" type="cylinder" pos="{lx:.3f} {ly:.3f} 0.357" size="0.025 0.357" group="3" friction="0.7 0.005 0.0001"/>')

    # 2. Tabletop props — SimReady CC-BY-4.0 + USDcraft Apache-2.0 + Blender 4.5 coaster
    # Stacked hardcover art books (SimReady decor_book_b02 + decor_book_b05)
    g.append(f'      <geom name="book_b02" type="mesh" mesh="book_b02" pos="1.9400 0.3700 {table_z:.4f}" euler="0 0 0.14" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="book_b05" type="mesh" mesh="book_b05" pos="1.9420 0.3740 {table_z + book1_h:.4f}" euler="0 0 -0.08" contype="0" conaffinity="0" group="1"/>')
    # Blender 4.5 cork coaster + SimReady ceramic mug with handle (dishware_mug_a01)
    g.append(f'      <geom name="coaster" type="mesh" mesh="coaster" pos="1.6200 0.4300 {table_z:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="mug" type="mesh" mesh="mug" pos="1.6200 0.4300 {table_z + coaster_h:.4f}" contype="0" conaffinity="0" group="1"/>')
    # SimReady wooden serving tray (utensil_servingTray_wooden_b01)
    g.append(f'      <geom name="serving_tray" type="mesh" mesh="serving_tray" pos="1.8600 -0.3700 {table_z:.4f}" contype="0" conaffinity="0" group="1"/>')
    # SimReady ceramic fruit bowl (dishware_bowl_large_b01) + real orange/apple/pear placed non-overlapping inside bowl
    g.append(f'      <geom name="fruit_bowl" type="mesh" mesh="fruit_bowl" pos="1.7600 -0.3700 {tray_floor_z:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="fruit_orange" type="mesh" mesh="fruit_orange" pos="1.7160 -0.3340 {tray_floor_z + 0.0263:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="fruit_apple" type="mesh" mesh="fruit_apple" pos="1.8040 -0.3360 {tray_floor_z + 0.0264:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="fruit_pear" type="mesh" mesh="fruit_pear" pos="1.7600 -0.4120 {tray_floor_z + 0.0373:.4f}" euler="0 0 0.45" contype="0" conaffinity="0" group="1"/>')
    # USDcraft glass carafe (ds_R090_07)
    g.append(f'      <geom name="glass_carafe" type="mesh" mesh="glass_carafe" pos="2.0050 -0.3650 {tray_floor_z:.4f}" contype="0" conaffinity="0" group="1"/>')

    # 3. SimReady upholstered sofa (sofa_soft_b02, rotated +90 deg so backrest faces -Y, seat faces +Y) + Blender 4.5 pillows
    g.append('      <geom name="sofa" type="mesh" mesh="sofa" pos="-0.1000 -1.8800 0.0000" euler="0 0 1.5707963" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="pillow_terracotta" type="mesh" mesh="pillow" pos="-0.3600 -1.7300 0.5260" euler="0 0 0.08" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="pillow_sage" type="mesh" mesh="pillow" pos="0.1800 -1.7400 0.5170" euler="0 0 -0.08" contype="0" conaffinity="0" group="1"/>')

    # 4. Poly Haven CC0 WoodenTable_02 side table + Blender 4.5 ceramic table lamp
    g.append('      <geom name="side_table" type="mesh" mesh="side_table" pos="1.2200 -1.8500 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="table_lamp_base" type="mesh" mesh="table_lamp_base" pos="1.2200 -1.8500 {side_top_z:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="table_lamp_brass" type="mesh" mesh="table_lamp_brass" pos="1.2200 -1.8500 {side_top_z:.4f}" contype="0" conaffinity="0" group="1"/>')
    g.append(f'      <geom name="table_lamp_shade" type="mesh" mesh="table_lamp_shade" pos="1.2200 -1.8500 {side_top_z:.4f}" contype="0" conaffinity="0" group="1"/>')

    # 5. Poly Haven CC0 potted_plant_02 (real terracotta pot + lush multi-leaf foliage in window corner)
    g.append('      <geom name="plant_pot" type="mesh" mesh="plant_pot" pos="2.8800 1.9200 0.0000" contype="0" conaffinity="0" group="1"/>')
    g.append('      <geom name="plant_leaves" type="mesh" mesh="plant_leaves" pos="2.8800 1.9200 0.0000" contype="0" conaffinity="0" group="1"/>')

    mesh_tags = "\n".join(
        f'    <mesh name="{n}" file="{n}.obj" inertia="shell" />'
        for n in (
            "dining_table_wood",
            "dining_table_brass",
            "book_b02",
            "book_b05",
            "coaster",
            "mug",
            "serving_tray",
            "fruit_bowl",
            "fruit_orange",
            "fruit_apple",
            "fruit_pear",
            "glass_carafe",
            "sofa",
            "pillow",
            "side_table",
            "table_lamp_base",
            "table_lamp_brass",
            "table_lamp_shade",
            "plant_pot",
            "plant_leaves",
        )
    )
    geoms = "\n".join(g)
    return f"""<mujoco model="living_furniture">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
{mesh_tags}
  </asset>
  <worldbody>
    <body name="living_furniture">
{geoms}
    </body>
  </worldbody>
</mujoco>
"""


def build_canister_xml() -> str:
    """Dynamic graspable SimReady ceramic vessel (decor_vase_c01, Ø 56 mm x H 112 mm)."""
    return """<mujoco model="canister">
  <compiler angle="radian" meshdir="meshes" />
  <asset>
    <mesh name="canister" file="canister.obj" inertia="shell" />
  </asset>
  <worldbody>
    <body name="canister">
      <freejoint name="canister_free" />
      <geom name="canister_body" type="mesh" mesh="canister" pos="0 0 -0.0560" contype="0" conaffinity="0" density="0" group="1" />
      <geom name="canister_col" type="cylinder" pos="0 0 0" size="0.0280 0.0560" density="900" friction="1.1 0.005 0.0001" group="3" />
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
            "oak_floor": {
                "source": "Poly Haven CC0 laminate_floor_02 white-balanced to lebombo pale blonde oak",
                "base_color": [0.98, 0.97, 0.95],
                "metallic": 0.0,
                "roughness": 1.0,
                "base_color_texture": {"path": f"{tex}/oak_floor_color.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "orm_texture": {"path": f"{tex}/oak_floor_orm.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_texture": {"path": f"{tex}/oak_floor_normal.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_scale": 0.7,
            }
        },
        "assign": [{"geoms": "*", "material": "oak_floor"}],
    }
    (look_dir / "ground.json").write_text(json.dumps(ground_look, indent=2) + "\n", encoding="utf-8")

    room_look = {
        "schema": "scene-recon.look.v2",
        "object": "room",
        "materials": {
            "cream_plaster": {
                "source": "Poly Haven CC0 painted_plaster_wall calibrated to lebombo daylight cool-white plaster",
                "base_color": [0.96, 0.958, 0.952],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/cream_plaster_color.jpg", "projection": "planar_xz", "size": [2.2, 2.2]},
                "normal_texture": {"path": f"{tex}/cream_plaster_normal.jpg", "projection": "planar_xz", "size": [2.2, 2.2]},
                "normal_scale": 0.14,
            },
            "cream_plaster_yz": {
                "source": "Poly Haven CC0 painted_plaster_wall east/west daylight plaster",
                "base_color": [0.96, 0.958, 0.952],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/cream_plaster_color.jpg", "projection": "planar_yz", "size": [2.2, 2.2]},
                "normal_texture": {"path": f"{tex}/cream_plaster_normal.jpg", "projection": "planar_yz", "size": [2.2, 2.2]},
                "normal_scale": 0.14,
            },
            "white_ceiling": {
                "source": "Poly Haven lebombo matte daylight white ceiling & cornice",
                "base_color": [0.92, 0.93, 0.945],
                "metallic": 0.0,
                "roughness": 0.92,
            },
            "oak_trim": {
                "source": "Poly Haven CC0 laminate_floor_02 pale oak baseboard & steps",
                "base_color": [0.96, 0.95, 0.92],
                "metallic": 0.0,
                "roughness": 0.50,
                "base_color_texture": {"path": f"{tex}/oak_floor_color.jpg", "projection": "planar_xz", "size": [1.2, 1.2]},
            },
            "mahogany_door": {
                "source": "Poly Haven CC0 dark_wood mahogany door (Blender 4.5 mesh)",
                "base_color": [0.55, 0.48, 0.42],
                "metallic": 0.0,
                "roughness": 0.44,
                "base_color_texture": {"path": f"{tex}/mahogany_wood_color.jpg"},
            },
            "mezz_timber": {
                "source": "Poly Haven lebombo warm cedar mezzanine beam",
                "base_color": [0.88, 0.74, 0.62],
                "metallic": 0.0,
                "roughness": 0.65,
                "base_color_texture": {"path": f"{tex}/walnut_wood_color.jpg", "projection": "planar_xz", "size": [1.4, 0.4]},
            },
            "window_white": {
                "source": "Poly Haven lebombo matte white aluminium window frame & security bars",
                "base_color": [0.92, 0.92, 0.91],
                "metallic": 0.08,
                "roughness": 0.36,
            },
            "sheer_curtain": {
                "source": "Poly Haven lebombo open-weave sheer white lace curtain (Blender 4.5 pleated mesh)",
                "base_color": [0.96, 0.975, 0.99],
                "metallic": 0.0,
                "roughness": 0.84,
                "alpha_mode": "mask",
                "alpha_cutoff": 0.45,
                "double_sided": True,
                "base_color_texture": {"path": f"{tex}/sheer_curtain_color.png", "projection": "mesh"},
                "emission_color": [0.96, 0.985, 1.0],
                "emission_strength": 0.00038,
                "emission_texture": {"path": f"{tex}/sheer_curtain_emit.jpg", "projection": "mesh"},
            },
            "antique_bronze": {
                "source": "Poly Haven lebombo antique bronze wall sconce, curtain hardware & door lever",
                "base_color": [0.30, 0.23, 0.16],
                "metallic": 0.88,
                "roughness": 0.34,
            },
            "sconce_glass_off": {
                "source": "Poly Haven lebombo daylight frosted opal glass sconce globes (unlit)",
                "base_color": [0.92, 0.91, 0.88],
                "metallic": 0.0,
                "roughness": 0.18,
                "clearcoat": 0.6,
            },
            "outlet_white": {
                "source": "South African white wall outlet plate & power cord (Blender 4.5)",
                "base_color": [0.88, 0.87, 0.84],
                "metallic": 0.0,
                "roughness": 0.46,
            },
            "courtyard_paver": {
                "source": "Poly Haven CC0 brick_4 sunlit terracotta courtyard patio",
                "base_color": [0.94, 0.86, 0.78],
                "metallic": 0.0,
                "roughness": 0.86,
                "base_color_texture": {"path": f"{tex}/courtyard_brick.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_texture": {"path": f"{tex}/courtyard_brick_normal.jpg", "projection": "planar_xy", "size": [1.8, 1.8]},
                "normal_scale": 0.55,
            },
            "gallery_frame": {
                "source": "Blender 4.5 mitred pale oak gallery frame",
                "base_color": [0.86, 0.78, 0.65],
                "metallic": 0.0,
                "roughness": 0.46,
                "base_color_texture": {"path": f"{tex}/oak_floor_color.jpg"},
            },
            "gallery_canvas": {
                "source": "mid-century geometric print on linen canvas (Blender 4.5)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.86,
                "base_color_texture": {"path": f"{tex}/wall_art_color.jpg"},
            },
        },
        "assign": [
            {"geoms": "ceiling_*", "material": "white_ceiling"},
            {"geoms": "cornice_*", "material": "white_ceiling"},
            {"geoms": "wall_n_*", "material": "cream_plaster"},
            {"geoms": "wall_s_*", "material": "cream_plaster"},
            {"geoms": "wall_mezz_back_*", "material": "cream_plaster"},
            {"geoms": "wall_e_*", "material": "cream_plaster_yz"},
            {"geoms": "wall_w_*", "material": "cream_plaster_yz"},
            {"geoms": "wall_mezz_side_*", "material": "cream_plaster_yz"},
            {"geoms": "wall_hall_*", "material": "cream_plaster_yz"},
            {"geoms": "mezz_floor", "material": "oak_trim"},
            {"geoms": "stair_step_*", "material": "oak_trim"},
            {"geoms": "baseboard_*", "material": "oak_trim"},
            {"geoms": "mezz_beam", "material": "mezz_timber"},
            {"geoms": "door_wood", "material": "mahogany_door"},
            {"geoms": "door_hardware", "material": "antique_bronze"},
            {"geoms": "win_*", "material": "window_white"},
            {"geoms": "curtain_hardware", "material": "antique_bronze"},
            {"geoms": "curtain_left", "material": "sheer_curtain"},
            {"geoms": "curtain_right", "material": "sheer_curtain"},
            {"geoms": "outlet_*", "material": "outlet_white"},
            {"geoms": "jbox_n", "material": "outlet_white"},
            {"geoms": "power_cord", "material": "outlet_white"},
            {"geoms": "sconce_*_brass", "material": "antique_bronze"},
            {"geoms": "sconce_*_glass", "material": "sconce_glass_off"},
            {"geoms": "art_frame", "material": "gallery_frame"},
            {"geoms": "art_canvas", "material": "gallery_canvas"},
            {"geoms": "courtyard_patio", "material": "courtyard_paver"},
        ],
    }
    (look_dir / "room.json").write_text(json.dumps(room_look, indent=2) + "\n", encoding="utf-8")

    furn_look = {
        "schema": "scene-recon.look.v2",
        "object": "furniture",
        "materials": {
            "walnut_table": {
                "source": "Blender 4.5 solid American walnut dining table + Poly Haven CC0 dark_wood",
                "base_color": [0.95, 0.90, 0.85],
                "metallic": 0.0,
                "roughness": 0.42,
                "base_color_texture": {"path": f"{tex}/walnut_wood_color.jpg", "projection": "planar_xy", "size": [1.1, 1.1]},
                "normal_texture": {"path": f"{tex}/walnut_wood_normal.jpg", "projection": "planar_xy", "size": [1.1, 1.1]},
                "normal_scale": 0.6,
            },
            "brushed_brass": {
                "source": "Blender 4.5 brushed brass table ferrules and lamp hardware",
                "base_color": [0.80, 0.62, 0.30],
                "metallic": 1.0,
                "roughness": 0.25,
            },
            "book_b02": {
                "source": "ARS asset library simready decor_book_b02 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.55,
                "base_color_texture": {"path": f"{tex}/book_b02_color.jpg"},
            },
            "book_b05": {
                "source": "ARS asset library simready decor_book_b05 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.55,
                "base_color_texture": {"path": f"{tex}/book_b05_color.jpg"},
            },
            "cork": {
                "source": "Blender 4.5 bevelled natural cork coaster",
                "base_color": [0.58, 0.45, 0.31],
                "metallic": 0.0,
                "roughness": 0.88,
            },
            "mug_ceramic": {
                "source": "ARS asset library simready dishware_mug_a01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.24,
                "clearcoat": 0.65,
                "base_color_texture": {"path": f"{tex}/mug_color.jpg"},
            },
            "serving_tray": {
                "source": "ARS asset library simready utensil_servingTray_wooden_b01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.48,
                "base_color_texture": {"path": f"{tex}/serving_tray_color.jpg"},
            },
            "fruit_bowl": {
                "source": "ARS asset library simready dishware_bowl_large_b01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.28,
                "clearcoat": 0.4,
                "base_color_texture": {"path": f"{tex}/fruit_bowl_color.jpg"},
            },
            "fruit_orange": {
                "source": "ARS asset library simready food_produce_orange_f01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.45,
                "base_color_texture": {"path": f"{tex}/fruit_orange_color.jpg"},
            },
            "fruit_apple": {
                "source": "ARS asset library simready food_produce_apple_j01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.30,
                "clearcoat": 0.35,
                "base_color_texture": {"path": f"{tex}/fruit_apple_color.jpg"},
            },
            "fruit_pear": {
                "source": "ARS asset library simready food_produce_pear_d01 (CC-BY-4.0)",
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.48,
                "base_color_texture": {"path": f"{tex}/fruit_pear_color.jpg"},
            },
            "glass_carafe": {
                "source": "ARS asset library usdcraft ds_R090_07 (Apache-2.0) OpenPBR clear glass",
                "base_color": [0.96, 0.99, 0.98],
                "metallic": 0.0,
                "roughness": 0.05,
                "transmission": 0.92,
                "ior": 1.50,
            },
            "sofa_fabric": {
                "source": "ARS asset library simready sofa_soft_b02 (CC-BY-4.0)",
                "base_color": [0.92, 0.90, 0.87],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/sofa_color.jpg"},
            },
            "pillow_terracotta": {
                "source": "Blender 4.5 sculpted terracotta linen throw pillow",
                "base_color": [0.68, 0.32, 0.22],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/linen_fabric_color.jpg"},
            },
            "pillow_sage": {
                "source": "Blender 4.5 sculpted sage linen throw pillow",
                "base_color": [0.44, 0.52, 0.43],
                "metallic": 0.0,
                "roughness": 0.88,
                "base_color_texture": {"path": f"{tex}/linen_fabric_color.jpg"},
            },
            "side_table_wood": {
                "source": "Poly Haven CC0 WoodenTable_02 natural oak side table",
                "base_color": [0.92, 0.84, 0.74],
                "metallic": 0.0,
                "roughness": 0.44,
                "base_color_texture": {"path": f"{tex}/walnut_wood_color.jpg", "projection": "planar_xy", "size": [0.7, 0.7]},
            },
            "lamp_ceramic": {
                "source": "Blender 4.5 turned stoneware table lamp base",
                "base_color": [0.85, 0.81, 0.75],
                "metallic": 0.0,
                "roughness": 0.36,
                "clearcoat": 0.35,
            },
            "lamp_shade": {
                "source": "Blender 4.5 natural woven linen drum lamp shade (unlit daylight)",
                "base_color": [0.94, 0.91, 0.85],
                "metallic": 0.0,
                "roughness": 0.90,
            },
            "terracotta_pot": {
                "source": "Poly Haven CC0 potted_plant_02 unglazed terracotta planter pot",
                "base_color": [0.64, 0.34, 0.22],
                "metallic": 0.0,
                "roughness": 0.84,
            },
            "plant_foliage": {
                "source": "Poly Haven CC0 potted_plant_02 indoor tropical foliage",
                "base_color": [0.92, 0.95, 0.90],
                "metallic": 0.0,
                "roughness": 0.46,
                "base_color_texture": {"path": f"{tex}/plant_leaves_color.jpg"},
            },
        },
        "assign": [
            {"geoms": "dining_table_wood", "material": "walnut_table"},
            {"geoms": "dining_table_brass", "material": "brushed_brass"},
            {"geoms": "book_b02", "material": "book_b02"},
            {"geoms": "book_b05", "material": "book_b05"},
            {"geoms": "coaster", "material": "cork"},
            {"geoms": "mug", "material": "mug_ceramic"},
            {"geoms": "serving_tray", "material": "serving_tray"},
            {"geoms": "fruit_bowl", "material": "fruit_bowl"},
            {"geoms": "fruit_orange", "material": "fruit_orange"},
            {"geoms": "fruit_apple", "material": "fruit_apple"},
            {"geoms": "fruit_pear", "material": "fruit_pear"},
            {"geoms": "glass_carafe", "material": "glass_carafe"},
            {"geoms": "sofa", "material": "sofa_fabric"},
            {"geoms": "pillow_terracotta", "material": "pillow_terracotta"},
            {"geoms": "pillow_sage", "material": "pillow_sage"},
            {"geoms": "side_table", "material": "side_table_wood"},
            {"geoms": "table_lamp_base", "material": "lamp_ceramic"},
            {"geoms": "table_lamp_brass", "material": "brushed_brass"},
            {"geoms": "table_lamp_shade", "material": "lamp_shade"},
            {"geoms": "plant_pot", "material": "terracotta_pot"},
            {"geoms": "plant_leaves", "material": "plant_foliage"},
        ],
    }
    (look_dir / "furniture.json").write_text(json.dumps(furn_look, indent=2) + "\n", encoding="utf-8")

    canister_look = {
        "schema": "scene-recon.look.v2",
        "object": "canister",
        "materials": {
            "glazed_terracotta": {
                "source": "ARS asset library simready decor_vase_c01 (CC-BY-4.0) glazed terracotta ceramic",
                "base_color": [0.68, 0.30, 0.18],
                "metallic": 0.0,
                "roughness": 0.24,
                "clearcoat": 0.72,
            }
        },
        "assign": [{"geoms": "canister_body", "material": "glazed_terracotta"}],
    }
    (look_dir / "canister.json").write_text(json.dumps(canister_look, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blender", type=Path, default=None, help="Optional Blender 4.5 binary to re-export meshes")
    ap.add_argument("--library-index", type=Path, default=None, help="Asset library index.json (with --blender)")
    ap.add_argument("--cc0-models", type=Path, default=None, help="Poly Haven CC0 models dir (with --blender)")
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

    bounds_path = HERE / "packs/mesh_bounds.json"
    bounds = json.loads(bounds_path.read_text(encoding="utf-8")) if bounds_path.is_file() else {}
    digests = {}
    for pid, xml in (
        ("room", build_room_xml()),
        ("furniture", build_furniture_xml(bounds)),
        ("canister", build_canister_xml()),
    ):
        _, sha = _write_pack(HERE, pid, xml)
        digests[pid] = sha
    (HERE / "packs/digests.json").write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")
    build_looks(HERE / "evidence/look")

    files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    total = sum(p.stat().st_size for p in files)
    print(f"Built living-room packs & looks in {HERE} ({len(files)} files, {total / 1024:.1f} KB raw)")


if __name__ == "__main__":
    main()
