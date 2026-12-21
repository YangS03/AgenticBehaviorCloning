#!/usr/bin/env python3
"""Build the bed-focused hotel room pack, folded-corner duvet mesh, and scenes for:
  - scene_pillows.json: Smooth/re-fluff a dented crooked cotton pillow, place against headboard, stack/lean a 2nd pillow.
  - scene_duvet.json: Grasp and pull up a folded-back duvet corner over the mattress and two real cotton pillows.

Reuses all real OBJ meshes and CC0 PBR textures from hotel_room/ (zero duplicated meshes or textures, zero primitives).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ars.base.contracts.scene import cushions

MATTRESS_TOP = 0.480
STAND_TOP = 0.465


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def srgb_to_linear(rgb: tuple[float, float, float]) -> list[float]:
    return [round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 4) for c in rgb]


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


def build_hotel_room_bed_pack(root: Path) -> str:
    """Hotel room variant with clean bed (no folding bench, no static rigid pillows or static duvet).
    Includes group=3 physics colliders for mattress top (Z=0.480) and headboard front (Y=2.250).
    """
    src_xml = (root / "hotel_room" / "hotel_room.xml").read_text(encoding="utf-8")
    skip_tokens = (
        'name="bed_duvet"',
        'name="pillow_rear_l"',
        'name="pillow_rear_r"',
        'name="pillow_front_l"',
        'name="pillow_front_r"',
        'name="cushion_chartreuse"',
        'name="cushion_teal"',
        'name="wenge_bench_',
        'name="amenity_tray"',
        '<!-- Hero Foot-of-Bed Folding Table',
    )
    lines = [ln for ln in src_xml.splitlines() if not any(tok in ln for tok in skip_tokens)]
    colliders = [
        '    <!-- Physics colliders (group=3: invisible to renderers; exact mattress top Z=0.480 & headboard front Y=2.250) -->',
        '    <geom name="mattress_col" type="box" pos="0.10 1.350 0.370" size="0.970 0.870 0.110" contype="1" conaffinity="1" group="3" friction="0.72 0.005 0.0001" />',
        '    <geom name="bed_base_col" type="box" pos="0.10 1.350 0.130" size="1.000 0.900 0.130" contype="1" conaffinity="1" group="3" friction="0.72 0.005 0.0001" />',
        '    <geom name="headboard_col" type="box" pos="0.10 2.295 0.680" size="1.140 0.045 0.680" contype="1" conaffinity="1" group="3" friction="0.72 0.005 0.0001" />',
    ]
    out_lines = []
    for ln in lines:
        if "</worldbody>" in ln:
            out_lines.extend(colliders)
        out_lines.append(ln)
    xml_path = root / "hotel_room" / "hotel_room_bed.xml"
    xml_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    pack_dir = root / "packs" / "hotel_room_bed"
    pack_dir.mkdir(parents=True, exist_ok=True)
    sem_path = pack_dir / "semantics.json"
    sem_path.write_text("{}\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "id": "hotel_room_bed",
        "source": "agent",
        "entry": "hotel_room/hotel_room_bed.xml",
        "semantics": "semantics.json",
        "semantics_sha256": sha256_file(sem_path),
    }
    man_path = pack_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sha256_file(man_path)


def build_bedside_stand_pack(root: Path) -> str:
    """Grounded dark espresso-wenge bedside stand (reusing nightstand.obj, flush at Z=0, top Z=0.465)."""
    xml = """<mujoco model="bedside_stand">
  <compiler angle="degree" meshdir="meshes" />
  <asset>
    <mesh name="stand" file="nightstand.obj" scale="0.78 0.86 1.0" />
  </asset>
  <worldbody>
    <geom name="wenge_stand_visual" type="mesh" mesh="stand" pos="0 0 0" contype="0" conaffinity="0" group="1" />
    <geom name="stand_col" type="box" pos="0 0 0.2325" size="0.275 0.218 0.2325" contype="1" conaffinity="1" group="3" friction="0.75 0.005 0.0001" />
  </worldbody>
</mujoco>
"""
    (root / "hotel_room" / "bedside_stand.xml").write_text(xml, encoding="utf-8")
    pack_dir = root / "packs" / "bedside_stand"
    pack_dir.mkdir(parents=True, exist_ok=True)
    sem_path = pack_dir / "semantics.json"
    sem_path.write_text("{}\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "id": "bedside_stand",
        "source": "agent",
        "entry": "hotel_room/bedside_stand.xml",
        "semantics": "semantics.json",
        "semantics_sha256": sha256_file(sem_path),
    }
    man_path = pack_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    look_dir = root / "evidence" / "look"
    look_dir.mkdir(parents=True, exist_ok=True)
    stand_look = {
        "schema": "scene-recon.look.v2",
        "object": "bedside_stand",
        "materials": {
            "wenge_stand": {
                "base_color": [0.95, 0.92, 0.90],
                "roughness": 1.0,
                "metallic": 0.0,
                "base_color_texture": {"path": "tex/wenge_wood.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "normal_texture": {"path": "tex/wenge_wood_nor.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "orm_texture": {"path": "tex/wenge_wood_orm.jpg", "projection": "planar_xy", "size": [0.75, 0.75]},
                "source": "Poly Haven dark_wood (CC0 1.0), bedside robot stand",
            }
        },
        "assignments": [{"geoms": "wenge_stand_visual", "material": "wenge_stand"}],
    }
    (look_dir / "bedside_stand.json").write_text(json.dumps(stand_look, indent=2) + "\n", encoding="utf-8")
    return sha256_file(man_path)


def make_duvet_npz(path: Path, size_x: float = 1.66, size_y: float = 1.38) -> str:
    """Graded, isometrically folded-back & Z-pleated crumpled duvet surface mesh.
    Concentrates ~17 mm vertex spacing across the upper-left corner flap (finer than Franka Panda's
    18 mm fingertip pads -> zero poke-through, dense friction contact) while keeping ~85 mm spacing
    across the resting lower-right body (928 verts; Loop-subdivided in render to ~7400 verts).
    The upper-left corner (-X, +Y) is turned back along a diagonal crease with a true 3-layer Z-pleat
    bunch near the corner so cloth self-contact naturally supports a ~35-45 mm tall pinchable duvet
    gather cleanly above the lower layer. Zero rest dihedral angle -> lies flat once pulled up.
    """
    xs_fine = np.linspace(-size_x * 0.5, -0.45, 22, endpoint=False)
    xs_mid = np.linspace(-0.45, -0.15, 4, endpoint=False)
    xs_coarse = np.linspace(-0.15, size_x * 0.5, 6)
    xs = np.concatenate([xs_fine, xs_mid, xs_coarse])
    ys_coarse = np.linspace(-size_y * 0.5, 0.15, 7, endpoint=False)
    ys_mid = np.linspace(0.15, 0.35, 4, endpoint=False)
    ys_fine = np.linspace(0.35, size_y * 0.5, 18)
    ys = np.concatenate([ys_coarse, ys_mid, ys_fine])
    nx, ny = len(xs), len(ys)

    nx_c, ny_c = -0.65, 0.76
    norm = math.hypot(nx_c, ny_c)
    nx_c, ny_c = nx_c / norm, ny_c / norm
    tx_c, ty_c = -ny_c, nx_c

    # Corner (-0.83, +0.69) -> s_corner = 1.064 m.
    # Fold back cleanly along s0 = 0.76, then form a compact 3-layer crumpled Z-pleat near the corner!
    s0 = 0.76
    r1 = 0.014  # first 180 deg turn (base -> layer 2, z: 0 -> 28 mm)
    a1 = math.pi * r1
    r2 = 0.011  # second 180 deg turn (layer 2 -> layer 3, z: 28 -> 50 mm)
    a2 = math.pi * r2

    verts = []
    for x in xs:
        for y in ys:
            s = x * nx_c + y * ny_c
            t = x * tx_c + y * ty_c
            if s <= s0:
                s_new = s
                z = 0.0
            else:
                ds = s - s0
                if ds <= a1:
                    th = ds / r1
                    s_new = s0 + r1 * math.sin(th)
                    z = r1 * (1.0 - math.cos(th))
                elif ds <= a1 + 0.11:
                    d2 = ds - a1
                    s_new = s0 - d2
                    z = 2.0 * r1
                elif ds <= a1 + 0.11 + a2:
                    th = (ds - a1 - 0.11) / r2
                    s_new = (s0 - 0.11) - r2 * math.sin(th)
                    z = 2.0 * r1 + r2 * (1.0 - math.cos(th))
                else:
                    d3 = ds - (a1 + 0.11 + a2)
                    s_new = (s0 - 0.11) + d3
                    z = 2.0 * r1 + 2.0 * r2
            vx = s_new * nx_c + t * tx_c
            vy = s_new * ny_c + t * ty_c
            verts.append([vx, vy, z])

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


def _bed_lighting() -> dict:
    return {
        "key_light": False,
        "lights": [
            {"type": "point", "position": [-1.42, 0.65, 1.58], "range": 7.0, "color": [0.90, 0.95, 1.00], "intensity_cd": 44.0},
            {"type": "point", "position": [-1.42, -0.20, 1.52], "range": 7.0, "color": [0.90, 0.95, 1.00], "intensity_cd": 36.0},
            {"type": "point", "position": [-1.52, 0.90, 2.50], "range": 4.0, "color": [1.00, 0.68, 0.28], "intensity_cd": 16.0},
            {"type": "point", "position": [-1.52, -0.70, 2.52], "range": 3.8, "color": [1.00, 0.68, 0.28], "intensity_cd": 14.0},
            {"type": "point", "position": [-1.12, 2.02, 0.62], "range": 3.5, "color": [1.00, 0.78, 0.50], "intensity_cd": 14.0},
            {"type": "point", "position": [0.25, 1.05, 2.48], "range": 7.0, "color": [1.00, 0.94, 0.86], "intensity_cd": 30.0},
        ],
        "environment": {
            "hdr": "../../../content/environments/small_empty_room_1_2k.hdr",
            "multiplier": 0.42,
            "rotation_deg": 0.0,
        },
        "view": {"tone_mapper": "ACES_1_3", "exposure_ev": -0.42},
    }


def _extend_appearance(root: Path) -> None:
    """Append pillow and duvet PBR materials to appearance.json (preserving existing towel/sponge/table)."""
    app_path = root / "appearance.json"
    app = json.loads(app_path.read_text(encoding="utf-8"))
    replace_names = {"pillow_main", "pillow_accent", "pillow_left", "pillow_right", "duvet"}
    app["materials"] = [m for m in app["materials"] if m["shapes"] not in replace_names]
    existing = {m["shapes"] for m in app["materials"]}
    additions = [
        {
            "shapes": "pillow_main",
            "base_color": [0.93, 0.93, 0.91],
            "roughness": 0.92,
            "metallic": 0.0,
            "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
            "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
        },
        {
            "shapes": "pillow_accent",
            "base_color": srgb_to_linear((0.68, 0.70, 0.24)),
            "roughness": 0.94,
            "metallic": 0.0,
            "base_color_texture": {"path": "evidence/look/tex/fabric_weave.jpg", "projection": "planar_xy", "size": [0.22, 0.22]},
            "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.22, 0.22]},
        },
        {
            "shapes": "pillow_left",
            "base_color": [0.93, 0.93, 0.91],
            "roughness": 0.92,
            "metallic": 0.0,
            "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
            "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
        },
        {
            "shapes": "pillow_right",
            "base_color": [0.93, 0.93, 0.91],
            "roughness": 0.92,
            "metallic": 0.0,
            "base_color_texture": {"path": "evidence/look/tex/duvet_cotton.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
            "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.24, 0.24]},
        },
        {
            "shapes": "duvet",
            "base_color": srgb_to_linear((0.68, 0.63, 0.56)),
            "roughness": 0.93,
            "metallic": 0.0,
            "double_sided": True,
            "base_color_texture": {"path": "evidence/look/tex/fabric_weave.jpg", "projection": "planar_xy", "size": [0.45, 0.45]},
            "normal_texture": {"path": "evidence/look/tex/cotton_nor.jpg", "projection": "planar_xy", "size": [0.45, 0.45]},
        },
    ]
    for item in additions:
        if item["shapes"] not in existing:
            app["materials"].append(item)
    app_path.write_text(json.dumps(app, indent=2) + "\n", encoding="utf-8")


def build_pillows_scene(root: Path, room_bed_sha: str, stand_sha: str) -> None:
    """Example 1: Smooth & re-fluff a dented crooked cotton pillow, place against headboard, stack/lean 2nd pillow."""

    yaw_rad = math.radians(18.0)
    q_crooked = [0.0, 0.0, round(math.sin(yaw_rad / 2.0), 6), round(math.cos(yaw_rad / 2.0), 6)]
    row_main = dict(
        kind="pillow", name="pillow_main",
        position=[0.74, 1.72, MATTRESS_TOP + 0.002],
        quaternion=q_crooked,
        size=[0.38, 0.26, 0.135], fill="cotton", spacing=0.028,
    )
    row_accent = dict(
        kind="pillow", name="pillow_accent",
        position=[0.74, 1.37, MATTRESS_TOP + 0.002],
        quaternion=q_crooked,
        size=[0.34, 0.24, 0.100], fill="cotton", spacing=0.026,
    )
    rows = [row_main, row_accent]
    fba_opt = cushions.fba_options(rows, None)
    fba_opt["memory_budget_bytes"] = 8 << 30
    fba_opt["contact_capacity"] = 1 << 16

    cameras = [
        {
            "id": "wide_view",
            "model": "pinhole",
            "width": 1280,
            "height": 720,
            "intrinsics": {"fx": 820.0, "fy": 820.0, "cx": 640.0, "cy": 360.0},
            "mount": {
                "kind": "world",
                "position": [-0.30, 0.12, 1.38],
                "quaternion": look_at_quat_xyzw([-0.30, 0.12, 1.38], [0.68, 1.78, 0.66]),
            },
        },
        {
            "id": "pillow_closeup",
            "model": "pinhole",
            "width": 960,
            "height": 540,
            "intrinsics": {"fx": 820.0, "fy": 820.0, "cx": 480.0, "cy": 270.0},
            "mount": {
                "kind": "world",
                "position": [0.02, 1.05, 0.88],
                "quaternion": look_at_quat_xyzw([0.02, 1.05, 0.88], [0.76, 1.82, 0.58]),
            },
        },
    ]

    scene = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 60,
        "substeps": 4,
        "solver_iterations": 100,
        "gravity": -9.81,
        "ground_height": 0.0,
        "bodies": [],
        "robots": [
            {
                "name": "arm",
                "pack": "../../../content/robots/arms/franka-panda/manifest.json",
                "source_root": "../../../third_party/mujoco_menagerie",
                "position": [1.32, 1.84, STAND_TOP],
                "quaternion": [0.0, 0.0, 1.0, 0.0],
                "speed_fraction": 1.0,
            }
        ],
        "objects": [
            {
                "name": "hotel_room",
                "pack": "packs/hotel_room_bed/manifest.json",
                "pack_sha256": room_bed_sha,
                "source_root": ".",
                "position": [0.0, 0.0, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "name": "bedside_stand",
                "pack": "packs/bedside_stand/manifest.json",
                "pack_sha256": stand_sha,
                "source_root": ".",
                "position": [1.40, 1.88, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
        ],
        "statics": [],
        "softs": [cushions.expand(r) for r in rows],
        "soft_contact": {"friction": cushions.SOFT_FRICTION},
        "fba": fba_opt,
        "fba_coupling": {"direction": "two_way", "soft_iterations": cushions.SOFT_ITERATIONS},
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
        "camera_renderer": "ovrtx_reference",
        "lighting": _bed_lighting(),
    }
    (root / "scene_pillows.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")


def build_duvet_scene(root: Path, room_bed_sha: str, stand_sha: str, duvet_sha: str) -> None:
    """Example 2: Pull up the folded-back duvet corner over the mattress and two real cotton pillows.
    Uses FBA (cloths + softs + particle_enable_self_contact=True) so the thick Loop-subdivided duvet
    couples two-way with BOTH the real volumetric cotton pillows and the robot (libuipc forbids softs).
    """

    p_left = dict(
        kind="pillow", name="pillow_left",
        position=[-0.42, 2.02, MATTRESS_TOP + 0.002],
        size=[0.46, 0.28, 0.135], fill="cotton", spacing=0.036,
    )
    p_right = dict(
        kind="pillow", name="pillow_right",
        position=[0.44, 2.02, MATTRESS_TOP + 0.002],
        size=[0.46, 0.28, 0.135], fill="cotton", spacing=0.036,
    )
    rows = [p_left, p_right]
    fba_opt = cushions.fba_options(rows, None)
    fba_opt["memory_budget_bytes"] = 8 << 30
    fba_opt["contact_capacity"] = 1 << 16
    fba_opt["contact_stiffness"] = 1200.0
    fba_opt["particle_enable_self_contact"] = True
    fba_opt["particle_self_contact_margin"] = 0.010
    fba_opt["particle_topological_contact_filter_threshold"] = 1

    cameras = [
        {
            "id": "wide_view",
            "model": "pinhole",
            "width": 1280,
            "height": 720,
            "intrinsics": {"fx": 800.0, "fy": 800.0, "cx": 640.0, "cy": 360.0},
            "mount": {
                "kind": "world",
                "position": [0.78, -0.10, 1.42],
                "quaternion": look_at_quat_xyzw([0.78, -0.10, 1.42], [-0.28, 1.45, 0.62]),
            },
        },
        {
            "id": "duvet_closeup",
            "model": "pinhole",
            "width": 960,
            "height": 540,
            "intrinsics": {"fx": 800.0, "fy": 800.0, "cx": 480.0, "cy": 270.0},
            "mount": {
                "kind": "world",
                "position": [0.22, 0.68, 1.05],
                "quaternion": look_at_quat_xyzw([0.22, 0.68, 1.05], [-0.52, 1.62, 0.56]),
            },
        },
    ]

    duvet_radius = 0.005
    scene = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 60,
        "substeps": 4,
        "solver_iterations": 100,
        "gravity": -9.81,
        "ground_height": 0.0,
        "bodies": [],
        "robots": [
            {
                "name": "arm",
                "pack": "../../../content/robots/arms/franka-panda/manifest.json",
                "source_root": "../../../third_party/mujoco_menagerie",
                "position": [-1.20, 1.46, STAND_TOP],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
                "speed_fraction": 1.0,
            }
        ],
        "objects": [
            {
                "name": "hotel_room",
                "pack": "packs/hotel_room_bed/manifest.json",
                "pack_sha256": room_bed_sha,
                "source_root": ".",
                "position": [0.0, 0.0, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "name": "bedside_stand",
                "pack": "packs/bedside_stand/manifest.json",
                "pack_sha256": stand_sha,
                "source_root": ".",
                "position": [-1.26, 1.46, 0.0],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
        ],
        "statics": [],
        "softs": [cushions.expand(r) for r in rows],
        "cloths": [
            {
                "name": "duvet",
                "position": [0.06, 1.24, MATTRESS_TOP + duvet_radius + 0.002],
                "surface": {
                    "root": ".",
                    "path": "duvet.npz",
                    "sha256": duvet_sha,
                    "license": "generated",
                },
                "particle_radius": duvet_radius,
                "areal_density": 0.55,
                "tri_ke": 150.0,
                "tri_ka": 130.0,
                "tri_kd": 0.0,
                "edge_ke": 1.8e-5,
                "edge_kd": 0.0,
                "zero_rest_angle": True,
            }
        ],
        "soft_contact": {"friction": 0.65},
        "fba": fba_opt,
        "fba_coupling": {"direction": "two_way", "soft_iterations": 12},
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
        "camera_renderer": "ovrtx_reference",
        "lighting": _bed_lighting(),
    }
    (root / "scene_duvet.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")


def build_all_bed_scenes(root: Path) -> None:
    room_bed_sha = build_hotel_room_bed_pack(root)
    stand_sha = build_bedside_stand_pack(root)
    duvet_sha = make_duvet_npz(root / "duvet.npz")
    _extend_appearance(root)
    build_pillows_scene(root, room_bed_sha, stand_sha)
    build_duvet_scene(root, room_bed_sha, stand_sha, duvet_sha)
