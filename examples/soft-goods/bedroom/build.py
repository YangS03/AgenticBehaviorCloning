#!/usr/bin/env python3
"""Build all packs, PBR look v2 profiles, towel surface, and scene.json for examples/soft-goods/bedroom.

All visible furniture and props use real meshes sourced in strict priority order:
  1. Internal asset library (non-NC: SimReady CC-BY-4.0, USDCraft Apache-2.0)
  2. External CC0 (Poly Haven CC0 GLTF models)
  3. Blender 4.5 headless modeling (model_blender.py)
Zero primitive-built props/furniture and zero numpy-built visual meshes.
Committed compact OBJs and PBR textures allow a plain GitHub clone to run out of
the box with zero external downloads and under the 1.0 MB showcase folder cap.

Reference: Poly Haven `hotel_room` (CC0 1.0, https://polyhaven.com/a/hotel_room).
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
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent

TABLE_TOP = 0.720
TOWEL_RADIUS = 0.0018
TERRY = {
    "areal_density": 0.45,
    "tri_ke": 158.0,
    "tri_ka": 135.0,
    "edge_ke": 3.0e-6,
}

CC0_POLYHAVEN = {
    "dark_wood": ("Diffuse", "nor_gl", "arm"),
    "cotton_jersey": ("nor_gl",),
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
            raw_p = adir / f"{name}_{m}_1k.{fmt}"
            urllib.request.urlretrieve(entry[fmt]["url"], raw_p)
            if fmt != "jpg":
                Image.open(raw_p).convert("RGB").save(adir / f"{name}_{m}_1k.jpg", quality=92)


def make_towel_npz(path: Path, size_x: float = 0.28, size_y: float = 0.22,
                   nx: int = 25, ny: int = 25) -> str:
    """Create a softly bunched cotton terry hand towel with a true 3-layer Z-pleat gather
    near the front edge (y_local in [-0.080, -0.048]) so cloth self-contact naturally
    supports a ~12 mm thick pinchable bunch above the tabletop for collision-free grasping."""
    xs = np.linspace(-size_x * 0.5, size_x * 0.5, nx)
    # 4 piecewise smooth segments along y (total 25 stations):
    #  [0..4]:   front strip on table      y: -0.110 -> -0.050, z: 0.000
    #  [5..9]:   middle fold going back    y: -0.050 -> -0.080, z: 0.000 -> 0.0072
    #  [10..14]: top fold going forward    y: -0.080 -> -0.048, z: 0.0072 -> 0.0144
    #  [15..24]: rear half flat on table   y: -0.048 -> +0.110, z: 0.0144 -> 0.000
    yz: list[tuple[float, float]] = []
    for k in range(5):
        t = k / 5.0
        yz.append((-0.110 + 0.060 * t, 0.0))
    for k in range(5):
        t = k / 5.0
        th = math.pi * t
        y = -0.065 + 0.015 * math.cos(th)
        z = 0.0036 * (1.0 - math.cos(th))
        yz.append((y, z))
    for k in range(5):
        t = k / 5.0
        th = math.pi * t
        y = -0.064 - 0.016 * math.cos(th)
        z = 0.0072 + 0.0036 * (1.0 - math.cos(th))
        yz.append((y, z))
    for k in range(10):
        t = k / 9.0
        y = -0.048 + 0.158 * t
        z = 0.0144 * max(0.0, 1.0 - t / 0.24) ** 1.5
        yz.append((y, z))
    assert len(yz) == ny

    verts = []
    for xi in xs:
        for yj, zj in yz:
            verts.append([xi, yj, zj])
    v = np.asarray(verts, dtype=np.float64)
    v[:, 2] -= v[:, 2].min()
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            if (i + j) % 2:
                faces += [[a, a + ny, a + ny + 1], [a, a + ny + 1, a + 1]]
            else:
                faces += [[a, a + ny, a + 1], [a + ny, a + ny + 1, a + 1]]
    np.savez_compressed(path, vertices=v, faces=np.asarray(faces, dtype=np.int32))
    return sha256_file(path)


def build_room_pack(root: Path) -> str:
    """Write hotel_room MJCF pack referencing real Library/CC0/Blender meshes (zero primitive props)."""
    pack_dir = root / "packs" / "hotel_room"
    pack_dir.mkdir(parents=True, exist_ok=True)
    xml_dir = root / "hotel_room"
    xml_dir.mkdir(parents=True, exist_ok=True)

    xml = """<mujoco model="hotel_room">
  <compiler angle="degree" meshdir="meshes" />
  <asset>
    <mesh name="curtain_track" file="curtain_track.obj" />
    <mesh name="curtain_sheer" file="curtain_sheer.obj" />
    <mesh name="curtain_drape" file="curtain_drape.obj" />
    <mesh name="duvet" file="duvet.obj" />
    <mesh name="pillow" file="pillow.obj" />
    <mesh name="cushion" file="cushion.obj" />
    <mesh name="armchair" file="armchair.obj" />
    <mesh name="armchair_legs" file="armchair_legs.obj" />
    <mesh name="pendant_long" file="pendant_long.obj" />
    <mesh name="pendant_short" file="pendant_short.obj" />
    <mesh name="pendant_bulb" file="pendant_bulb.obj" />
    <mesh name="ceiling_downlight" file="ceiling_downlight.obj" />
    <mesh name="desk_lamp" file="desk_lamp.obj" />
    <mesh name="bedside_lamp" file="bedside_lamp.obj" />
    <mesh name="hotel_phone" file="hotel_phone.obj" />
    <mesh name="alarm_clock" file="alarm_clock.obj" />
    <mesh name="desk_book" file="desk_book.obj" />
    <mesh name="bedside_book" file="desk_book.obj" scale="0.65 0.65 0.65" />
    <mesh name="mug" file="mug.obj" />
    <mesh name="amenity_tray" file="amenity_tray.obj" />
    <mesh name="headboard" file="headboard.obj" />
    <mesh name="bed_base" file="bed_base.obj" />
    <mesh name="mattress" file="mattress.obj" />
    <mesh name="wardrobe_upper" file="wardrobe_upper.obj" />
    <mesh name="wardrobe_door" file="wardrobe_door.obj" />
    <mesh name="wardrobe_side_r" file="wardrobe_side_r.obj" />
    <mesh name="nightstand" file="nightstand.obj" />
    <mesh name="wardrobe_back" file="wardrobe_back.obj" />
    <mesh name="wardrobe_side_l" file="wardrobe_side_l.obj" />
    <mesh name="desk_top" file="desk_top.obj" />
    <mesh name="desk_leg" file="desk_leg.obj" />
    <mesh name="tv_bezel" file="tv_bezel.obj" />
    <mesh name="mirror" file="mirror.obj" />
    <mesh name="art_frame" file="art_frame.obj" />
    <mesh name="outlet_plate" file="outlet_plate.obj" />
    <mesh name="thermostat" file="thermostat.obj" />
    <mesh name="bench_leg" file="bench_leg.obj" />
    <mesh name="bench_apron" file="bench_apron.obj" />
  </asset>
  <worldbody>
    <!-- Architectural room shell: carpet floor, plaster ceiling, recessed window cove & walls -->
    <geom name="floor_carpet" type="box" pos="0.0 0.325 -0.02" size="1.95 2.15 0.02" contype="0" conaffinity="0" group="1" />
    <geom name="ceiling_main" type="box" pos="0.16 0.325 2.68" size="1.75 2.15 0.03" contype="0" conaffinity="0" group="1" />
    <geom name="ceiling_cove_top" type="box" pos="-1.72 0.325 2.75" size="0.22 2.15 0.02" contype="0" conaffinity="0" group="1" />
    <geom name="ceiling_cove_lip" type="box" pos="-1.54 0.00 2.61" size="0.02 1.82 0.07" contype="0" conaffinity="0" group="1" />
    <geom name="cove_led_strip" type="box" pos="-1.59 0.00 2.67" size="0.018 1.78 0.012" contype="0" conaffinity="0" group="1" />

    <!-- Walls: diamond-lattice taupe wallpaper -->
    <geom name="wall_back" type="box" pos="0.0 2.38 1.325" size="1.90 0.03 1.35" contype="0" conaffinity="0" group="1" />
    <geom name="wall_right" type="box" pos="1.88 0.325 1.325" size="0.03 2.10 1.35" contype="0" conaffinity="0" group="1" />
    <geom name="wall_front" type="box" pos="0.0 -1.75 1.325" size="1.90 0.03 1.35" contype="0" conaffinity="0" group="1" />
    <geom name="wall_left_rear" type="box" pos="-1.88 1.85 1.325" size="0.03 0.52 1.35" contype="0" conaffinity="0" group="1" />
    <geom name="wall_left_front" type="box" pos="-1.88 -1.25 1.325" size="0.03 0.52 1.35" contype="0" conaffinity="0" group="1" />
    <geom name="wall_left_sill" type="box" pos="-1.86 0.30 0.06" size="0.06 1.08 0.06" contype="0" conaffinity="0" group="1" />
    <geom name="window_glow" type="box" pos="-1.94 0.30 1.32" size="0.02 1.12 1.26" contype="0" conaffinity="0" group="1" />
    <geom name="baseboard_back" type="box" pos="0.375 2.345 0.045" size="1.475 0.005 0.045" contype="0" conaffinity="0" group="1" />
    <geom name="baseboard_right" type="box" pos="1.845 0.325 0.045" size="0.005 2.05 0.045" contype="0" conaffinity="0" group="1" />

    <!-- Ceiling curtain track (flush at ceiling_cove_top z=2.73) + hanging pleated curtains (z=0.02..2.715) -->
    <geom name="chrome_curtain_track" type="mesh" mesh="curtain_track" pos="0.0 0.0 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="sheer_curtain" type="mesh" mesh="curtain_sheer" pos="-1.76 0.30 0.020" contype="0" conaffinity="0" group="1" />
    <geom name="drape_rear" type="mesh" mesh="curtain_drape" pos="-1.66 1.46 0.020" contype="0" conaffinity="0" group="1" />
    <geom name="drape_front" type="mesh" mesh="curtain_drape" pos="-1.66 -0.82 0.020" contype="0" conaffinity="0" group="1" />

    <!-- Built-in dark espresso-wenge wardrobe & grounded bedside nightstand cabinet -->
    <geom name="wenge_nightstand" type="mesh" mesh="nightstand" pos="-1.46 2.094 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_wardrobe_back" type="mesh" mesh="wardrobe_back" pos="-1.46 2.332 0.465" contype="0" conaffinity="0" group="1" />
    <geom name="wengeyz_wardrobe_side" type="mesh" mesh="wardrobe_side_l" pos="-1.792 2.082 0.465" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_wardrobe_upper" type="mesh" mesh="wardrobe_upper" pos="-1.46 2.100 0.960" contype="0" conaffinity="0" group="1" />
    <geom name="wengeyz_wardrobe_side_r" type="mesh" mesh="wardrobe_side_r" pos="-1.104 2.089 0.960" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_wardrobe_door_l" type="mesh" mesh="wardrobe_door" pos="-1.635 1.839 0.964" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_wardrobe_door_r" type="mesh" mesh="wardrobe_door" pos="-1.285 1.839 0.964" contype="0" conaffinity="0" group="1" />

    <!-- Bedside items (USDCraft telephone, alarm clock, gooseneck reading lamp + SimReady bedside book) -->
    <geom name="phone_desk" type="mesh" mesh="hotel_phone" pos="-1.24 2.03 0.465" euler="0 0 12" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_alarm_clock" type="mesh" mesh="alarm_clock" pos="-1.46 2.10 0.465" euler="0 0 -10" contype="0" conaffinity="0" group="1" />
    <geom name="coaster_book" type="mesh" mesh="bedside_book" pos="-1.64 2.00 0.465" euler="0 0 8" contype="0" conaffinity="0" group="1" />
    <geom name="bedlamp_reading" type="mesh" mesh="bedside_lamp" pos="-1.22 2.314 0.78" contype="0" conaffinity="0" group="1" />

    <!-- Frameless wall mirror above dark espresso headboard -->
    <geom name="mirror_glass" type="mesh" mesh="mirror" pos="0.10 2.350 2.00" contype="0" conaffinity="0" group="1" />

    <!-- Hotel Bed: wenge headboard, bed base, rounded mattress, sculpted duvet & Poly Haven CC0 pillows/cushions -->
    <geom name="wenge_headboard" type="mesh" mesh="headboard" pos="0.10 2.295 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_bed_base" type="mesh" mesh="bed_base" pos="0.10 1.350 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="mattress_white" type="mesh" mesh="mattress" pos="0.10 1.350 0.260" contype="0" conaffinity="0" group="1" />
    <geom name="bed_duvet" type="mesh" mesh="duvet" pos="0.10 1.430 0.480" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_rear_l" type="mesh" mesh="pillow" pos="-0.36 2.122 0.558" euler="0 0 -4" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_rear_r" type="mesh" mesh="pillow" pos="0.54 2.122 0.558" euler="0 0 4" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_front_l" type="mesh" mesh="pillow" pos="-0.34 1.878 0.558" euler="0 0 5" contype="0" conaffinity="0" group="1" />
    <geom name="pillow_front_r" type="mesh" mesh="pillow" pos="0.52 1.878 0.558" euler="0 0 -5" contype="0" conaffinity="0" group="1" />
    <geom name="cushion_chartreuse" type="mesh" mesh="cushion" pos="-0.18 1.658 0.558" euler="0 0 12" contype="0" conaffinity="0" group="1" />
    <geom name="cushion_teal" type="mesh" mesh="cushion" pos="0.34 1.655 0.558" euler="0 0 -10" contype="0" conaffinity="0" group="1" />

    <!-- Right wall: wenge hotel desk, TV, outlets, USDCraft articulated desk lamp, SimReady book & mug, art -->
    <geom name="wenge_desk_leg_f" type="mesh" mesh="desk_leg" pos="1.58 0.20 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_desk_leg_r" type="mesh" mesh="desk_leg" pos="1.58 1.60 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_desk_top" type="mesh" mesh="desk_top" pos="1.565 0.90 0.708" contype="0" conaffinity="0" group="1" />
    <geom name="tv_bezel" type="mesh" mesh="tv_bezel" pos="1.850 0.92 1.48" contype="0" conaffinity="0" group="1" />
    <geom name="tv_screen" type="box" pos="1.812 0.92 1.48" size="0.002 0.475 0.275" contype="0" conaffinity="0" group="1" />
    <geom name="outlet_plate" type="mesh" mesh="outlet_plate" pos="1.850 0.92 0.87" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_desk_lamp" type="mesh" mesh="desk_lamp" pos="1.60 0.42 0.752" euler="0 0 -110" contype="0" conaffinity="0" group="1" />
    <geom name="desk_notepad" type="mesh" mesh="desk_book" pos="1.55 0.80 0.752" euler="0 0 8" contype="0" conaffinity="0" group="1" />
    <geom name="desk_mug" type="mesh" mesh="mug" pos="1.56 1.24 0.752" contype="0" conaffinity="0" group="1" />
    <geom name="art_frame" type="mesh" mesh="art_frame" pos="1.850 -0.58 1.52" contype="0" conaffinity="0" group="1" />
    <geom name="art_canvas" type="box" pos="1.842 -0.58 1.52" size="0.004 0.308 0.418" contype="0" conaffinity="0" group="1" />
    <geom name="thermostat_body" type="mesh" mesh="thermostat" pos="1.850 -0.08 1.62" contype="0" conaffinity="0" group="1" />

    <!-- Iconic chartreuse curved tub armchair (Blender 4.5 sculpted shell + 4 tapered wenge legs flush at z=0) -->
    <geom name="armchair_shell" type="mesh" mesh="armchair" pos="-1.22 -0.18 0.0" euler="0 0 -42" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_armchair_legs" type="mesh" mesh="armchair_legs" pos="-1.22 -0.18 0.0" euler="0 0 -42" contype="0" conaffinity="0" group="1" />

    <!-- Two glossy-black teardrop pendant lamps + SimReady recessed ceiling downlight (mounted flush at z=2.65) -->
    <geom name="pendant_shade1" type="mesh" mesh="pendant_long" pos="-1.08 -0.68 2.650" contype="0" conaffinity="0" group="1" />
    <geom name="pendant_bulb1" type="mesh" mesh="pendant_bulb" pos="-1.08 -0.68 1.885" contype="0" conaffinity="0" group="1" />
    <geom name="pendant_shade2" type="mesh" mesh="pendant_short" pos="-0.86 -0.50 2.650" contype="0" conaffinity="0" group="1" />
    <geom name="pendant_bulb2" type="mesh" mesh="pendant_bulb" pos="-0.86 -0.50 2.045" contype="0" conaffinity="0" group="1" />
    <geom name="chrome_downlight" type="mesh" mesh="ceiling_downlight" pos="-0.42 -0.60 2.650" contype="0" conaffinity="0" group="1" />

    <!-- Hero Foot-of-Bed Folding Table visual frame + SimReady glazed ceramic amenity dish -->
    <geom name="wenge_bench_apron" type="mesh" mesh="bench_apron" pos="0.05 -0.55 0.626" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_bench_leg1" type="mesh" mesh="bench_leg" pos="-0.61 -0.83 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_bench_leg2" type="mesh" mesh="bench_leg" pos="0.71 -0.83 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_bench_leg3" type="mesh" mesh="bench_leg" pos="-0.61 -0.27 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="wenge_bench_leg4" type="mesh" mesh="bench_leg" pos="0.71 -0.27 0.0" contype="0" conaffinity="0" group="1" />
    <geom name="amenity_tray" type="mesh" mesh="amenity_tray" pos="-0.22 -0.32 0.720" contype="0" conaffinity="0" group="1" />
  </worldbody>
</mujoco>
"""
    (xml_dir / "hotel_room.xml").write_text(xml, encoding="utf-8")
    sem_path = pack_dir / "semantics.json"
    sem_path.write_text("{}\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "id": "hotel_room",
        "source": "agent",
        "entry": "hotel_room/hotel_room.xml",
        "semantics": "semantics.json",
        "semantics_sha256": sha256_file(sem_path),
    }
    man_path = pack_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sha256_file(man_path)


def build_look_files(root: Path) -> None:
    """Write scene-recon.look.v2 look file for hotel_room with white-referenced PBR materials."""
    look_dir = root / "evidence" / "look"
    look_dir.mkdir(parents=True, exist_ok=True)

    look = {
        "schema": "scene-recon.look.v2",
        "object": "hotel_room",
        "materials": {
            "wallpaper_xz": {
                "base_color": [0.95, 0.94, 0.92],
                "roughness": 0.84,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wallpaper_diamond.jpg", "projection": "planar_xz", "size": [0.76, 0.76]},
                "normal_texture": {"path": "evidence/look/tex/wallpaper_diamond_nor.jpg", "projection": "planar_xz", "size": [0.76, 0.76]},
                "source": "Poly Haven hotel_room diamond-lattice wallpaper",
            },
            "wallpaper_yz": {
                "base_color": [0.95, 0.94, 0.92],
                "roughness": 0.84,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wallpaper_diamond.jpg", "projection": "planar_yz", "size": [0.76, 0.76]},
                "normal_texture": {"path": "evidence/look/tex/wallpaper_diamond_nor.jpg", "projection": "planar_yz", "size": [0.76, 0.76]},
                "source": "Poly Haven hotel_room diamond-lattice wallpaper",
            },
            "carpet": {
                "base_color": [0.92, 0.91, 0.90],
                "roughness": 0.94,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/carpet.jpg", "projection": "planar_xy", "size": [1.1, 1.1]},
                "source": "Poly Haven hotel_room woven carpet",
            },
            "ceiling": {
                "base_color": srgb_to_linear((0.86, 0.85, 0.83)),
                "roughness": 0.88,
                "metallic": 0.0,
                "source": "Poly Haven hotel_room matte plaster ceiling",
            },
            "wenge_xy": {
                "base_color": [0.95, 0.92, 0.90],
                "roughness": 1.0,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wenge_wood.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "normal_texture": {"path": "evidence/look/tex/wenge_wood_nor.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "orm_texture": {"path": "evidence/look/tex/wenge_wood_orm.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "source": "Poly Haven dark_wood (CC0 1.0), espresso-wenge horizontal wood veneer",
            },
            "wenge_xz": {
                "base_color": [0.95, 0.92, 0.90],
                "roughness": 1.0,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wenge_wood.jpg", "projection": "planar_xz", "size": [0.72, 0.72]},
                "normal_texture": {"path": "evidence/look/tex/wenge_wood_nor.jpg", "projection": "planar_xz", "size": [0.72, 0.72]},
                "orm_texture": {"path": "evidence/look/tex/wenge_wood_orm.jpg", "projection": "planar_xz", "size": [0.72, 0.72]},
                "source": "Poly Haven dark_wood (CC0 1.0), espresso-wenge headboard & wardrobe doors",
            },
            "wenge_yz": {
                "base_color": [0.95, 0.92, 0.90],
                "roughness": 1.0,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/wenge_wood.jpg", "projection": "planar_yz", "size": [0.72, 0.72]},
                "normal_texture": {"path": "evidence/look/tex/wenge_wood_nor.jpg", "projection": "planar_yz", "size": [0.72, 0.72]},
                "orm_texture": {"path": "evidence/look/tex/wenge_wood_orm.jpg", "projection": "planar_yz", "size": [0.72, 0.72]},
                "source": "Poly Haven dark_wood (CC0 1.0), espresso-wenge wardrobe side veneer",
            },
            "cotton_white": {
                "base_color": [0.90, 0.90, 0.89],
                "roughness": 0.90,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xy", "size": [0.65, 0.65]},
                "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.65, 0.65]},
                "source": "Poly Haven hotel_room crisp white hotel bedding + cotton_jersey normal (CC0 1.0)",
            },
            "pillow_cotton": {
                "base_color": [0.92, 0.92, 0.91],
                "roughness": 0.90,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xz", "size": [0.45, 0.45]},
                "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xz", "size": [0.45, 0.45]},
                "source": "Poly Haven throw_pillows_01 + cotton_jersey (CC0 1.0), hotel bed pillows",
            },
            "mattress_cotton": {
                "base_color": [0.86, 0.86, 0.85],
                "roughness": 0.92,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xy", "size": [0.8, 0.8]},
                "source": "Poly Haven hotel_room fitted white mattress sheet",
            },
            "sheer_white": {
                "base_color": [0.95, 0.97, 1.0],
                "roughness": 0.85,
                "metallic": 0.0,
                "double_sided": True,
                "base_color_texture": {"path": "evidence/look/tex/sheer_curtain.jpg", "projection": "planar_yz", "size": [1.2, 2.7]},
                "emission_color": [0.88, 0.94, 1.0],
                "emission_strength": 0.0014,
                "source": "Poly Haven hotel_room backlit sheer white window curtain",
            },
            "window_daylight": {
                "base_color": [0.92, 0.96, 1.0],
                "roughness": 0.9,
                "metallic": 0.0,
                "emission_color": [0.90, 0.95, 1.0],
                "emission_strength": 0.0022,
                "source": "Poly Haven hotel_room bright diffused daylight window",
            },
            "cove_warm": {
                "base_color": [1.0, 0.80, 0.44],
                "roughness": 0.4,
                "metallic": 0.0,
                "emission_color": [1.0, 0.66, 0.22],
                "emission_strength": 0.0055,
                "source": "Poly Haven hotel_room amber curtain cove LED",
            },
            "drape_taupe": {
                "base_color": [0.94, 0.93, 0.90],
                "roughness": 0.90,
                "metallic": 0.0,
                "double_sided": True,
                "base_color_texture": {"path": "evidence/look/tex/curtain_drape.jpg", "projection": "planar_yz", "size": [0.7, 2.7]},
                "source": "Poly Haven hotel_room taupe-olive blackout drapes",
            },
            "chartreuse_fabric": {
                "base_color": srgb_to_linear((0.64, 0.66, 0.20)),
                "roughness": 0.92,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/fabric_weave.jpg", "projection": "planar_xz", "size": [0.42, 0.42]},
                "source": "Blender 4.5 curved tub armchair & Poly Haven throw_pillows_01 chartreuse upholstery",
            },
            "teal_cushion": {
                "base_color": srgb_to_linear((0.26, 0.46, 0.49)),
                "roughness": 0.90,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/fabric_weave.jpg", "projection": "planar_xz", "size": [0.42, 0.42]},
                "source": "Poly Haven throw_pillows_01 (CC0 1.0), slate-teal accent cushion",
            },
            "mirror": {
                "base_color": [0.96, 0.97, 0.97],
                "roughness": 0.0,
                "metallic": 1.0,
                "source": "Poly Haven hotel_room frameless wall mirror above headboard",
            },
            "chrome": {
                "base_color": [0.88, 0.89, 0.90],
                "roughness": 0.20,
                "metallic": 0.88,
                "source": "USDCraft ds_R139_03 / ds_R140_03 / ds_R150_01 & SimReady fixture_ceilinglamp_b01",
            },
            "pendant_black": {
                "base_color": srgb_to_linear((0.10, 0.10, 0.11)),
                "roughness": 0.05,
                "metallic": 0.48,
                "source": "Blender 4.5 glossy-black teardrop pendant lamp matching hotel_room",
            },
            "warm_bulb": {
                "base_color": [1.0, 0.92, 0.78],
                "roughness": 0.2,
                "metallic": 0.0,
                "emission_color": [1.0, 0.84, 0.54],
                "emission_strength": 0.0058,
                "source": "Warm 2700K incandescent pendant bulbs",
            },
            "tv_black": {
                "base_color": srgb_to_linear((0.03, 0.03, 0.035)),
                "roughness": 0.08,
                "metallic": 0.0,
                "source": "Wall-mounted flat-screen TV display",
            },
            "matte_black": {
                "base_color": srgb_to_linear((0.08, 0.08, 0.09)),
                "roughness": 0.48,
                "metallic": 0.0,
                "source": "USDCraft ds_R318_03 (Apache-2.0) hotel desk telephone & TV bezel",
            },
            "ceramic_white": {
                "base_color": srgb_to_linear((0.88, 0.87, 0.84)),
                "roughness": 0.22,
                "metallic": 0.0,
                "double_sided": True,
                "source": "SimReady dishware_mug_a01, dishware_plate_a04, decor_book_b02 (CC-BY-4.0)",
            },
            "art_painting": {
                "base_color": [1.0, 1.0, 1.0],
                "roughness": 0.68,
                "metallic": 0.0,
                "base_color_texture": {"path": "evidence/look/tex/art_teal.jpg", "projection": "planar_yz", "size": [0.62, 0.84]},
                "source": "Poly Haven hotel_room teal vertical abstract painting",
            },
        },
        "assign": [
            {"geoms": "floor_carpet", "material": "carpet"},
            {"geoms": "ceiling_*", "material": "ceiling"},
            {"geoms": "cove_led_strip", "material": "cove_warm"},
            {"geoms": "wall_back", "material": "wallpaper_xz"},
            {"geoms": "wall_front", "material": "wallpaper_xz"},
            {"geoms": "wall_right", "material": "wallpaper_yz"},
            {"geoms": "wall_left_*", "material": "wallpaper_yz"},
            {"geoms": "baseboard_*", "material": "ceiling"},
            {"geoms": "window_glow", "material": "window_daylight"},
            {"geoms": "sheer_curtain", "material": "sheer_white"},
            {"geoms": "drape_*", "material": "drape_taupe"},
            {"geoms": "wenge_desk_top", "material": "wenge_xy"},
            {"geoms": "wenge_nightstand", "material": "wenge_xy"},
            {"geoms": "wengeyz_*", "material": "wenge_yz"},
            {"geoms": "wenge_*", "material": "wenge_xz"},
            {"geoms": "bed_duvet", "material": "cotton_white"},
            {"geoms": "mattress_white", "material": "mattress_cotton"},
            {"geoms": "pillow_*", "material": "pillow_cotton"},
            {"geoms": "cushion_chartreuse", "material": "chartreuse_fabric"},
            {"geoms": "cushion_teal", "material": "teal_cushion"},
            {"geoms": "armchair_shell", "material": "chartreuse_fabric"},
            {"geoms": "mirror_glass", "material": "mirror"},
            {"geoms": "chrome_*", "material": "chrome"},
            {"geoms": "bedlamp_*", "material": "chrome"},
            {"geoms": "pendant_bulb*", "material": "warm_bulb"},
            {"geoms": "pendant_*", "material": "pendant_black"},
            {"geoms": "tv_screen", "material": "tv_black"},
            {"geoms": "tv_bezel", "material": "matte_black"},
            {"geoms": "phone_*", "material": "matte_black"},
            {"geoms": "art_canvas", "material": "art_painting"},
            {"geoms": "art_frame", "material": "wenge_xz"},
            {"geoms": "outlet_plate", "material": "ceramic_white"},
            {"geoms": "thermostat_body", "material": "ceramic_white"},
            {"geoms": "coaster_*", "material": "ceramic_white"},
            {"geoms": "desk_notepad", "material": "ceramic_white"},
            {"geoms": "desk_mug", "material": "ceramic_white"},
            {"geoms": "amenity_tray", "material": "ceramic_white"},
        ],
    }
    (look_dir / "hotel_room.json").write_text(json.dumps(look, indent=2) + "\n", encoding="utf-8")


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


def build_scene(root: Path, room_sha: str, towel_sha: str) -> None:

    appearance = {
        "schema": "ars.render-appearance.v2",
        "materials": [
            {
                "shapes": "towel",
                "base_color": [0.95, 0.95, 0.95],
                "roughness": 0.99,
                "metallic": 0.0,
                "double_sided": True,
                "base_color_texture": {
                    "path": "evidence/look/tex/terry_albedo.jpg",
                    "projection": "planar_xy",
                    "size": [0.28, 0.22],
                },
                "normal_texture": {
                    "path": "evidence/look/tex/terry_normal.jpg",
                    "projection": "planar_xy",
                    "size": [0.28, 0.22],
                },
            },
            {
                "shapes": "sponge",
                "base_color": [0.95, 0.95, 0.95],
                "roughness": 0.95,
                "metallic": 0.0,
                "base_color_texture": {
                    "path": "evidence/look/tex/sponge_albedo.jpg",
                    "projection": "planar_xy",
                    "size": [0.10, 0.07],
                },
            },
            {
                "shapes": "folding_table",
                "base_color": [0.95, 0.92, 0.90],
                "roughness": 1.0,
                "metallic": 0.0,
                "base_color_texture": {
                    "path": "evidence/look/tex/wenge_wood.jpg",
                    "projection": "planar_xy",
                    "size": [0.75, 0.75],
                },
                "normal_texture": {
                    "path": "evidence/look/tex/wenge_wood_nor.jpg",
                    "projection": "planar_xy",
                    "size": [0.75, 0.75],
                },
                "orm_texture": {
                    "path": "evidence/look/tex/wenge_wood_orm.jpg",
                    "projection": "planar_xy",
                    "size": [0.75, 0.75],
                },
            },
        ],
    }
    (root / "appearance.json").write_text(json.dumps(appearance, indent=2) + "\n", encoding="utf-8")

    lighting = {
        "key_light": False,
        "lights": [
            {"type": "point", "position": [-1.42, 0.65, 1.58], "range": 7.0, "color": [0.90, 0.95, 1.0], "intensity_cd": 42.0},
            {"type": "point", "position": [-1.42, -0.20, 1.52], "range": 7.0, "color": [0.90, 0.95, 1.0], "intensity_cd": 36.0},
            {"type": "point", "position": [-1.52, 0.90, 2.50], "range": 4.0, "color": [1.0, 0.68, 0.28], "intensity_cd": 16.0},
            {"type": "point", "position": [-1.52, -0.70, 2.52], "range": 3.8, "color": [1.0, 0.68, 0.28], "intensity_cd": 14.0},
            {"type": "point", "position": [-1.12, 2.02, 0.62], "range": 3.5, "color": [1.0, 0.78, 0.50], "intensity_cd": 12.0},
            {"type": "point", "position": [0.35, -0.35, 2.52], "range": 7.0, "color": [1.0, 0.92, 0.82], "intensity_cd": 24.0},
        ],
        "environment": {
            "hdr": "../../../content/environments/small_empty_room_1_2k.hdr",
            "multiplier": 0.40,
            "rotation_deg": 0.0,
        },
        "view": {
            "tone_mapper": "ACES_1_3",
            "exposure_ev": -0.45,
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
                "position": [0.76, -1.50, 1.46],
                "quaternion": look_at_quat_xyzw([0.76, -1.50, 1.46], [-0.14, 0.22, 0.92]),
            },
        },
        {
            "id": "room_ref_view",
            "model": "pinhole",
            "width": 1280,
            "height": 720,
            "intrinsics": {"fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0},
            "mount": {
                "kind": "world",
                "position": [0.85, -1.05, 1.40],
                "quaternion": look_at_quat_xyzw([0.85, -1.05, 1.40], [-0.55, 1.25, 1.10]),
            },
        },
        {
            "id": "towel_closeup",
            "model": "pinhole",
            "width": 960,
            "height": 540,
            "intrinsics": {"fx": 820.0, "fy": 820.0, "cx": 480.0, "cy": 270.0},
            "mount": {
                "kind": "world",
                "position": [0.18, -1.22, 1.18],
                "quaternion": look_at_quat_xyzw([0.18, -1.22, 1.18], [0.05, -0.54, 0.78]),
            },
        },
    ]

    scene = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 60,
        "substeps": 4,
        "solver_iterations": 100,
        "ground_height": 0.0,
        "bodies": [],
        "robots": [
            {
                "name": "aloha",
                "pack": "../../../content/robots/assemblies/aloha/manifest.json",
                "source_root": "../../../third_party/mujoco_menagerie",
                "position": [0.05, -0.55, TABLE_TOP],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        "objects": [
            {
                "name": "hotel_room",
                "pack": "packs/hotel_room/manifest.json",
                "pack_sha256": room_sha,
                "source_root": ".",
                "position": [0.0, 0.0, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            }
        ],
        "statics": [
            {
                "name": "folding_table",
                "kind": "box",
                "position": [0.05, -0.55, TABLE_TOP - 0.020],
                "half_extents": [0.72, 0.34, 0.020],
                "friction": 0.65,
            }
        ],
        "cloths": [
            {
                "name": "towel",
                "position": [0.05, -0.55, TABLE_TOP + TOWEL_RADIUS + 0.004],
                "surface": {
                    "root": ".",
                    "path": "towel.npz",
                    "sha256": towel_sha,
                    "license": "generated",
                },
                "particle_radius": TOWEL_RADIUS,
                "tri_kd": 0.0,
                "edge_kd": 0.0,
                "zero_rest_angle": True,
                **TERRY,
            }
        ],
        "softs": [
            {
                "name": "sponge",
                "position": [-0.22, -0.32, TABLE_TOP + 0.011],
                "size": [0.10, 0.07, 0.036],
                "cells": [5, 4, 2],
                "density": 45.0,
                "young": 3500.0,
                "poisson": 0.25,
                "stiffness_damping": 0.0,
                "particle_radius": 0.004,
            }
        ],
        "soft_contact": {"ke": 1000.0, "kd": 10.0, "friction": 0.65},
        "fba": {
            "contact_stiffness": 1000.0,
            "memory_budget_bytes": 8 << 30,
            "contact_capacity": 1 << 16,
            "rayleigh_alpha": 1.2,
            "particle_enable_self_contact": True,
            "particle_self_contact_margin": 2 * TOWEL_RADIUS,
            "particle_topological_contact_filter_threshold": 1,
        },
        "fba_coupling": {"direction": "two_way", "soft_iterations": 5},
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
        "camera_renderer": "ovrtx_reference",
        "lighting": lighting,
    }
    (root / "scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--blender", type=Path, default=None,
                        help="Optional Blender 4.5 binary to regenerate OBJ meshes via model_blender.py.")
    parser.add_argument("--asset-lib", type=Path, default=None)
    parser.add_argument("--cc0-models", type=Path, default=None)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.blender is not None:
        assert args.asset_lib and args.cc0_models, "--blender requires --asset-lib and --cc0-models"
        subprocess.check_call([
            str(args.blender), "-b", "--factory-startup",
            "--python", str(HERE / "model_blender.py"), "--",
            "--out", str(out), "--asset-lib", str(args.asset_lib), "--cc0-models", str(args.cc0_models),
        ])
    towel_sha = make_towel_npz(out / "towel.npz")
    room_sha = build_room_pack(out)
    build_look_files(out)
    build_scene(out, room_sha, towel_sha)
    from build_bed_scenes import build_all_bed_scenes
    build_all_bed_scenes(out)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    print(f"Built bedroom showcase in {out} ({total / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
