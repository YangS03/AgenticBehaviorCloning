"""Build workshop-bench scene from ARS Asset Library + Poly Haven CC0 + Blender 4.5.

Recreates 1:1 the Poly Haven ``small_workshop`` (CC0 1.0) real room using:
  1. Local ARS Asset Library (`library_assets.py`, 16 Apache-2.0 / CC-BY-4.0 models:
     wall/base cabinets, miter saw, blue air compressor, utility bucket, bar clamp,
     drive belt, speed square, junction boxes, wall outlets, black crate, toolbox,
     vernier caliper, DC/PID dyno motors, winch timing pulley).
  2. External Poly Haven CC0 1.0 (`cc0_assets.py`, 32 models + 9 PBR texture sets:
     fluorescent lights, wall conduit/outlets, bench vise, red compressor, tool chests,
     hose reel, breaker box, hand tools, spray cans, broom, multimeter, top bins).
  3. Headless Blender 4.5 LTS (`blender_models.py`, 51 bevelled/machined OBJs:
     roof I-beams, corrugated deck, circular saw blades, draped tarp, workbench top/frame,
     miter stand, calibration tray/blocks, slip ramp/pucks, wire press, dyno & winch rigs).

Plain GitHub clones without a configured asset library fall back cleanly to Poly Haven
CC0 + Blender / lightweight offline meshes with zero host-specific paths in `scene.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import shutil
import cc0_assets
import library_assets

from ars.base.records.example_assets import example_assets

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS = example_assets("workshop-bench")

# Real-world workbench geometry (meters, Z-up, right-handed world frame)
BENCH_Z = 0.86
BENCH_X0, BENCH_X1 = -1.25, 1.15
BENCH_Y0, BENCH_Y1 = -0.08, 0.68
BENCH_CX = 0.5 * (BENCH_X0 + BENCH_X1)  # -0.05
BENCH_CY = 0.5 * (BENCH_Y0 + BENCH_Y1)  #  0.30
BENCH_HX = 0.5 * (BENCH_X1 - BENCH_X0)  #  1.20
BENCH_HY = 0.5 * (BENCH_Y1 - BENCH_Y0)  #  0.38
BENCH_THICK = 0.044

# Slip ramp geometry (20 deg incline)
RAMP_ANGLE = math.radians(20.0)
RAMP_BASE_X, RAMP_BASE_Y = -0.40, 0.14
RAMP_HALF = np.array([0.19, 0.105, 0.008])
RAMP_CENTRE = np.array([RAMP_BASE_X, RAMP_BASE_Y, BENCH_Z + 0.082])
PUCK_HALF = np.array([0.028, 0.028, 0.012])
PUCKS = {
    "stick": {"y_local": -0.048, "friction": 0.65},
    "slide": {"y_local": +0.048, "friction": 0.14},
}

# Rig anchor and xArm7 base on its own bolted steel mount plate behind calibration blocks
# (60 mm clear of calibration tray, 11 cm clear of slip ramp, 24 cm clear of back brick wall)
RIGS_POS = np.array([0.0, 0.0, BENCH_Z])
ARM_MOUNT_H = 0.014
XARM_POS = np.array([-0.80, 0.48, BENCH_Z + ARM_MOUNT_H])
XARM_QUAT = Rotation.from_euler("z", -math.pi / 2.0).as_quat().tolist()

# Precomputed collision-free ready joint configuration (matches run.py t=0 waypoint)
XARM_READY_Q = (0.10084, -0.57362, 0.13416, 0.64622, 0.07745, 1.21694, 0.16532)

# Sleeping calibration blocks origin on left side of workbench
BLOCK_HALF = np.array([0.023, 0.023, 0.018])
BLOCK_ORIGIN = np.array([-0.86, 0.17, BENCH_Z])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _srgb_u8(linear_rgb: np.ndarray) -> np.ndarray:
    c = np.clip(linear_rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _save_fallback_textures(tex_dir: Path) -> None:
    """Offline procedural fallback textures (used only when --offline and no CC0 cache)."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "brick": ([0.42, 0.22, 0.14], 0.82, 0.0),
        "concrete": ([0.48, 0.47, 0.44], 0.88, 0.0),
        "workbench": ([0.50, 0.40, 0.28], 0.72, 0.0),
        "galv": ([0.60, 0.62, 0.63], 0.48, 0.85),
        "steel": ([0.20, 0.21, 0.23], 0.46, 0.85),
        "anodised_al": ([0.72, 0.74, 0.77], 0.30, 0.90),
        "walnut": ([0.24, 0.14, 0.08], 0.50, 0.0),
        "cabinet": ([0.82, 0.81, 0.77], 0.52, 0.0),
        "toolboard": ([0.78, 0.72, 0.54], 0.74, 0.0),
        "sawboard": ([0.44, 0.30, 0.16], 0.78, 0.0),
        "painted_blue": ([0.14, 0.30, 0.48], 0.44, 0.35),
        "tarp": ([0.12, 0.24, 0.50], 0.58, 0.0),
    }
    flat_n = np.full((64, 64, 3), [128, 128, 255], dtype=np.uint8)
    for stem, (col, rough, met) in specs.items():
        alb = np.broadcast_to(_srgb_u8(np.array(col))[None, None, :], (64, 64, 3)).copy()
        orm = np.broadcast_to(np.array([255, int(rough * 255), int(met * 255)], dtype=np.uint8)[None, None, :], (64, 64, 3)).copy()
        Image.fromarray(alb).save(tex_dir / f"{stem}_albedo.jpg", quality=85)
        Image.fromarray(orm).save(tex_dir / f"{stem}_orm.jpg", quality=85)
        Image.fromarray(flat_n).save(tex_dir / f"{stem}_normal.jpg", quality=85)
    Image.fromarray(np.full((64, 64, 3), 230, dtype=np.uint8)).save(tex_dir / "dyno_dial_albedo.jpg", quality=85)


def _write_pack(
    pack_dir: Path,
    pack_id: str,
    xml_text: str,
    *,
    home_qpos: str | None = None,
    meshes: list[Path] | None = None,
) -> Path:
    rig_dir = pack_dir / "rig"
    rig_dir.mkdir(parents=True, exist_ok=True)
    xml_path = rig_dir / "model.xml"
    xml_path.write_text(xml_text.strip() + "\n", encoding="utf-8")
    files_map = {"rig/model.xml": _sha256(xml_path)}
    for m in meshes or []:
        dst = rig_dir / m.name
        cc0_assets._link_or_copy(m, dst)
        files_map[f"rig/{m.name}"] = _sha256(dst)
    sem = {"home": home_qpos} if home_qpos else {}
    sem_path = pack_dir / "semantics.json"
    sem_path.write_text(json.dumps(sem, indent=2) + "\n", encoding="utf-8")
    prov_path = pack_dir / "provenance.json"
    prov_path.write_text(json.dumps({"schema": "ars.robot-provenance.v1", "files": files_map}, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "id": pack_id,
        "source": "local_robot",
        "entry": "rig/model.xml",
        "semantics": "semantics.json",
        "semantics_sha256": _sha256(sem_path),
    }
    manifest_path = pack_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _write_look(look_dir: Path, obj_name: str, materials: dict, assign: list[dict]) -> None:
    look_dir.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "scene-recon.look.v2", "object": obj_name, "materials": materials, "assign": assign}
    (look_dir / f"{obj_name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _cam_quat(eye: np.ndarray, target: np.ndarray) -> list[float]:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()


def build_scene(
    out_dir: Path,
    *,
    repo_root: Path = REPO,
    width: int = 960,
    height: int = 540,
    cc0_cache: Path | None = None,
    lib_cache: Path | None = None,
    offline: bool = False,
) -> dict:
    """Materialize the workshop-bench scene (Library + CC0 + Blender 4.5) into ``out_dir``."""
    out_dir = Path(out_dir).resolve()
    tex_dir = out_dir / "textures"
    mesh_dir = out_dir / "meshes"
    packs_dir = out_dir / "packs"
    look_dir = out_dir / "evidence" / "look"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Local ARS Asset Library (first priority; Apache-2.0 / CC-BY-4.0)
    lcache = Path(lib_cache) if lib_cache else ASSETS / "library"
    use_lib = (lcache / library_assets.LIB_VERSION / "meta.json").is_file()
    if use_lib:
        library_assets.materialize_library_textures(lcache, tex_dir)

    # 2. Poly Haven CC0 1.0 textures & models (second priority)
    cdir = Path(cc0_cache) if cc0_cache else ASSETS
    use_cc0 = (cdir / cc0_assets.DERIVED_VERSION / ".done").is_file() and (cdir / f"{cc0_assets.DERIVED_VERSION}_atlases" / ".done").is_file()
    if use_cc0:
        cc0_assets.materialize_cc0_textures(cdir, tex_dir)
    else:
        _save_fallback_textures(tex_dir)

    # 3. Blender 4.5 LTS modelled fixtures & mechanics test rigs (third priority)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for mesh in ASSETS.glob("*.obj"):
        shutil.copyfile(mesh, mesh_dir / mesh.name)

    def _pbr(src: str, stem: str, proj: str, size: list[float] | None = None,
             base_color: list[float] | None = None, metallic: float = 0.0, roughness: float = 1.0) -> dict:
        slot = {"projection": proj} if proj == "mesh" else {"projection": proj, "size": size or [1.0, 1.0]}
        return {
            "source": src,
            "base_color": base_color or [1.0, 1.0, 1.0],
            "metallic": metallic,
            "roughness": roughness,
            "base_color_texture": {"path": f"textures/{stem}_albedo.jpg", **slot},
            "orm_texture": {"path": f"textures/{stem}_orm.jpg", **slot},
            "normal_texture": {"path": f"textures/{stem}_normal.jpg", **slot},
        }

    def _stage_cc0(mid: str, *, part: str = "main", alias: str | None = None,
                   diff_override: str | None = None, base_color: list[float] | None = None) -> tuple[Path, dict]:
        return cc0_assets.stage_model(
            cdir, mid, mesh_dir, tex_dir, part=part, alias=alias,
            diff_override=diff_override, base_color=base_color,
        )

    def _stage_lib(alias: str, gname: str, *, base_color: list[float] | None = None) -> tuple[Path, dict]:
        return library_assets.stage_library_model(lcache, alias, mesh_dir, gname, base_color=base_color)

    # ---- Object 1: workshop_walls (architectural brick shell + real library junction/outlets + CC0 conduit) ----
    walls_meshes: list[Path] = []
    walls_mats = {
        "brick_xy": _pbr("Poly Haven CC0 factory_brick (warm clay graded)", "brick", "planar_xz", [1.35, 1.25]),
        "brick_side": _pbr("Poly Haven CC0 factory_brick (return wall)", "brick", "planar_yz", [1.35, 1.25]),
        "tool_wall": {
            "source": "Poly Haven CC0 white_plaster_02 tinted warm cream-ochre tool wall",
            "base_color": [1.0, 1.0, 1.0],
            "metallic": 0.0,
            "roughness": 1.0,
            "base_color_texture": {"path": "textures/toolboard_albedo.jpg", "projection": "planar_xz", "size": [1.4, 1.4]},
            "orm_texture": {"path": "textures/cabinet_orm.jpg", "projection": "planar_xz", "size": [1.4, 1.4]},
            "normal_texture": {"path": "textures/cabinet_normal.jpg", "projection": "planar_xz", "size": [1.4, 1.4]},
        },
        "window_wood": _pbr("Poly Haven CC0 american_walnut_veneer window frame", "walnut", "planar_yz", [0.8, 0.8]),
    }
    walls_assign: list[dict] = []
    walls_assets: list[str] = []
    walls_geoms: list[str] = []

    if use_lib:
        # Real library electrical junction boxes (usdcraft/ds_R461_08) & wall outlets (usdcraft/ds_R222_03)
        jb_obj, jb_mat = _stage_lib("lib_junction_box", "lib_junction_box")
        wo_obj, wo_mat = _stage_lib("lib_wall_outlet", "lib_wall_outlet")
        walls_meshes.extend([jb_obj, wo_obj])
        walls_mats["lib_elec"] = jb_mat
        walls_assign.append({"geoms": "lib_*", "material": "lib_elec"})
        walls_assets.append(f'    <mesh name="lib_jb_m" file="{jb_obj.name}" scale="0.52 0.52 0.52"/>')
        walls_assets.append(f'    <mesh name="lib_wo_m" file="{wo_obj.name}" scale="1.15 1.15 1.15"/>')
        for idx_j, (jx, jz) in enumerate(((-0.28, 1.34), (0.52, 1.34), (1.26, 1.34))):
            walls_geoms.append(f'      <geom name="lib_jbox_{idx_j}" type="mesh" mesh="lib_jb_m" pos="{jx:.3f} 0.720 {jz:.3f}" euler="1.5708 0 0"/>')
        for idx_o, ox in enumerate((-0.02, 0.90)):
            walls_geoms.append(f'      <geom name="lib_outlet_{idx_o}" type="mesh" mesh="lib_wo_m" pos="{ox:.3f} 0.713 1.365" euler="0 0 0"/>')

    if use_cc0:
        # Poly Haven modular_electric_cables: real clamped PVC conduit runs & 4-way plug box
        c_obj, c_mat = _stage_cc0("modular_electric_cables", part="conduit", alias="cc0_elec_conduit")
        p_obj, p_mat = _stage_cc0("modular_electric_cables", part="plug4x", alias="cc0_elec_plug")
        walls_meshes.extend([c_obj, p_obj])
        walls_mats["cc0_elec_conduit"] = c_mat
        walls_mats["cc0_elec_plug"] = p_mat
        walls_assign.append({"geoms": "cc0_conduit_*", "material": "cc0_elec_conduit"})
        walls_assign.append({"geoms": "cc0_plug_*", "material": "cc0_elec_plug"})
        walls_assets.append(f'    <mesh name="cc0_conduit_m" file="{c_obj.name}" scale="1.0 1.0 0.64"/>')
        walls_assets.append(f'    <mesh name="cc0_plug_m" file="{p_obj.name}" scale="0.82 0.82 0.82"/>')
        for idx_c, cx in enumerate((-1.02, -0.54, 0.12, 0.89)):
            walls_geoms.append(f'      <geom name="cc0_conduit_{idx_c}" type="mesh" mesh="cc0_conduit_m" pos="{cx:.3f} 0.720 1.34" euler="0 1.5708 0"/>')
        walls_geoms.append('      <geom name="cc0_plug_0" type="mesh" mesh="cc0_plug_m" pos="-0.28 0.720 1.18" euler="0 0 0"/>')

    walls_assign.extend([
        {"geoms": "brick_back", "material": "brick_xy"},
        {"geoms": "brick_*", "material": "brick_side"},
        {"geoms": "peg_*", "material": "tool_wall"},
        {"geoms": "*", "material": "window_wood"},
    ])
    walls_xml = f"""
<mujoco model="workshop_walls">
  <compiler angle="radian"/>
  <asset>
{chr(10).join(walls_assets)}
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="walls">
      <geom name="brick_back" type="box" pos="0.20 0.80 1.28" size="2.80 0.08 1.28"/>
      <geom name="brick_left_low" type="box" pos="-2.33 -0.55 0.52" size="0.08 1.45 0.52"/>
      <geom name="brick_left_top" type="box" pos="-2.33 -0.55 2.26" size="0.08 1.45 0.28"/>
      <geom name="brick_left_back" type="box" pos="-2.33 0.35 1.50" size="0.08 0.45 0.56"/>
      <geom name="brick_left_front" type="box" pos="-2.33 -1.65 1.50" size="0.08 0.45 0.56"/>
      <geom name="win_frame_b" type="box" pos="-2.24 -0.65 1.06" size="0.05 0.58 0.025"/>
      <geom name="win_frame_t" type="box" pos="-2.24 -0.65 1.96" size="0.05 0.58 0.025"/>
      <geom name="win_frame_l" type="box" pos="-2.24 -1.21 1.51" size="0.05 0.025 0.47"/>
      <geom name="win_frame_r" type="box" pos="-2.24 -0.09 1.51" size="0.05 0.025 0.47"/>
      <geom name="win_mullion_v1" type="box" pos="-2.24 -0.84 1.51" size="0.025 0.018 0.45"/>
      <geom name="win_mullion_v2" type="box" pos="-2.24 -0.46 1.51" size="0.025 0.018 0.45"/>
      <geom name="win_mullion_h1" type="box" pos="-2.24 -0.65 1.36" size="0.020 0.55 0.014"/>
      <geom name="win_mullion_h2" type="box" pos="-2.24 -0.65 1.66" size="0.020 0.55 0.014"/>
      <geom name="peg_board" type="box" pos="2.255 0.708 1.56" size="0.615 0.012 0.72"/>
      <geom name="brick_right" type="box" pos="2.95 -0.60 1.28" size="0.08 1.50 1.28"/>
{chr(10).join(walls_geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    p_walls = _write_pack(packs_dir / "workshop_walls", "workshop_walls", walls_xml, meshes=walls_meshes)
    _write_look(look_dir, "workshop_walls", walls_mats, walls_assign)

    # ---- Object 2: workshop_roof (Blender I-beams/corrugated deck + Poly Haven fluorescent shop lights) ----
    roof_meshes = [
        mesh_dir / "corrugated_roof.obj",
        mesh_dir / "roof_ibeam_l.obj",
        mesh_dir / "roof_ibeam_m.obj",
        mesh_dir / "roof_ibeam_r.obj",
        mesh_dir / "roof_ibeam_cross.obj",
        mesh_dir / "steel_column.obj",
    ]
    roof_mats = {
        "galvanized": _pbr("Poly Haven CC0 corrugated_iron_02 galvanized ceiling", "galv", "mesh", metallic=1.0, roughness=1.0),
        "structural_steel": _pbr("Poly Haven CC0 metal_plate_02 structural steel I-beams", "steel", "mesh", base_color=[0.55, 0.56, 0.58], metallic=1.0, roughness=1.0),
    }
    roof_assign: list[dict] = []
    roof_extra_assets: list[str] = []
    roof_extra_geoms: list[str] = []

    if use_cc0:
        fb_obj, fb_mat = _stage_cc0("mounted_fluorescent_lights", part="body", alias="cc0_fluor_body")
        ft_obj, _ = _stage_cc0("mounted_fluorescent_lights", part="tubes", alias="cc0_fluor_tubes")
        roof_meshes.extend([fb_obj, ft_obj])
        roof_mats["cc0_fluor_body"] = fb_mat
        roof_mats["led_tube"] = {
            "source": "overhead cool-white workshop fluorescent tube (~5600K)",
            "base_color": [0.95, 0.98, 1.0],
            "metallic": 0.0,
            "roughness": 0.15,
            "emission_color": [0.92, 0.96, 1.0],
            "emission_strength": 0.022,
        }
        roof_assign.append({"geoms": "cc0_fluor_body_*", "material": "cc0_fluor_body"})
        roof_assign.append({"geoms": "cc0_fluor_tubes_*", "material": "led_tube"})
        roof_extra_assets.append(f'    <mesh name="fluor_body_m" file="{fb_obj.name}" scale="0.96 0.96 0.96"/>')
        roof_extra_assets.append(f'    <mesh name="fluor_tubes_m" file="{ft_obj.name}" scale="0.96 0.96 0.96"/>')
        for idx_f, (fx, fy) in enumerate(((0.05, -0.10), (2.10, 0.30))):
            roof_extra_geoms.append(f'      <geom name="cc0_fluor_body_{idx_f}" type="mesh" mesh="fluor_body_m" pos="{fx:.2f} {fy:.2f} 2.324" euler="0 0 0"/>')
            roof_extra_geoms.append(f'      <geom name="cc0_fluor_tubes_{idx_f}" type="mesh" mesh="fluor_tubes_m" pos="{fx:.2f} {fy:.2f} 2.324" euler="0 0 0"/>')

    roof_assign.extend([
        {"geoms": "corrugated_*", "material": "galvanized"},
        {"geoms": "*", "material": "structural_steel"},
    ])
    roof_xml = f"""
<mujoco model="workshop_roof">
  <compiler angle="radian"/>
  <asset>
    <mesh name="roof_sheet" file="corrugated_roof.obj"/>
    <mesh name="ibeam_l" file="roof_ibeam_l.obj"/>
    <mesh name="ibeam_m" file="roof_ibeam_m.obj"/>
    <mesh name="ibeam_r" file="roof_ibeam_r.obj"/>
    <mesh name="ibeam_cross" file="roof_ibeam_cross.obj"/>
    <mesh name="col_m" file="steel_column.obj"/>
{chr(10).join(roof_extra_assets)}
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="roof">
      <geom name="corrugated_deck" type="mesh" mesh="roof_sheet" pos="0 0 2.473"/>
      <geom name="beam_left" type="mesh" mesh="ibeam_l" pos="-1.42 -0.596 2.38"/>
      <geom name="beam_mid" type="mesh" mesh="ibeam_m" pos="0.38 -0.596 2.39"/>
      <geom name="beam_right" type="mesh" mesh="ibeam_r" pos="1.95 -0.596 2.39"/>
      <geom name="beam_cross" type="mesh" mesh="ibeam_cross" pos="0.31 0.663 2.385"/>
      <geom name="steel_column" type="mesh" mesh="col_m" pos="-1.52 -0.78 1.1525"/>
{chr(10).join(roof_extra_geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    p_roof = _write_pack(packs_dir / "workshop_roof", "workshop_roof", roof_xml, meshes=roof_meshes)
    _write_look(look_dir, "workshop_roof", roof_mats, roof_assign)

    # ---- Object 3: wall_storage (Library cabinets/bucket/clamp/belt/square + CC0 tools + Blender saw blades) ----
    storage_meshes = [
        mesh_dir / "ply_board.obj",
        mesh_dir / "saw_blade_lg.obj",
        mesh_dir / "saw_blade_md.obj",
        mesh_dir / "saw_blade_sm.obj",
        mesh_dir / "tool_shelf.obj",
        mesh_dir / "tool_shelf_bracket.obj",
        mesh_dir / "tool_rail.obj",
    ]
    storage_mats = {
        "plywood": {
            "source": "Poly Haven CC0 plywood saw-blade board",
            "base_color": [1.0, 1.0, 1.0],
            "metallic": 0.0,
            "roughness": 1.0,
            "base_color_texture": {"path": "textures/sawboard_albedo.jpg", "projection": "planar_xz", "size": [0.70, 0.75]},
            "orm_texture": {"path": "textures/workbench_orm.jpg", "projection": "planar_xz", "size": [0.70, 0.75]},
            "normal_texture": {"path": "textures/workbench_normal.jpg", "projection": "planar_xz", "size": [0.70, 0.75]},
        },
        "saw_steel": _pbr("Poly Haven CC0 metal_plate_02 aged circular saw blades", "anodised_al", "mesh", base_color=[0.74, 0.73, 0.70], metallic=1.0, roughness=1.0),
        "bracket_steel": _pbr("Poly Haven CC0 metal_plate_02 steel shelf L-brackets", "steel", "mesh", base_color=[0.50, 0.52, 0.55], metallic=1.0, roughness=1.0),
        "shelf_wood": _pbr("worn plywood tool shelf & wall rails", "workbench", "mesh"),
    }
    storage_assign: list[dict] = []
    storage_extra_assets: list[str] = []
    storage_extra_geoms: list[str] = []

    if use_lib:
        # 1. Three 2-door white Shaker wall cabinets side-by-side (usdcraft/ds_R021_01) -> 6-door bank
        # 2. Hanging grey utility bucket (simready/bucket_utility_gray_a01)
        # 3. Hanging bar clamp (usdcraft/ds_R827_01)
        # 4. Hanging serpentine drive belt (simready/consumable_belt_serpentine_a01)
        # 5. Speed square on right tool rail (simready/measurement_ruler_speedsquare_a02)
        lib_storage_specs = [
            ("lib_wcab_0", "lib_wall_cabinet", "0.30 0.578 1.50", "0 0 0", "0.60 0.74 0.97"),
            ("lib_wcab_1", "lib_wall_cabinet", "0.78 0.578 1.50", "0 0 0", "0.60 0.74 0.97"),
            ("lib_wcab_2", "lib_wall_cabinet", "1.26 0.578 1.50", "0 0 0", "0.60 0.74 0.97"),
            ("lib_bucket", "lib_utility_bucket", "-0.92 0.674 1.94", "1.18 0.14 -0.22", "0.86 0.86 0.86"),
            ("lib_clamp", "lib_bar_clamp", "-1.38 0.719 2.02", "1.5708 0 0", "1.22 1.22 1.22"),
            ("lib_belt", "lib_drive_belt", "-0.51 0.695 1.66", "1.5708 0 0", "0.44 0.44 0.44"),
            ("lib_square", "lib_speed_square", "2.70 0.670 1.88", "1.5708 0 0", "0.88 0.88 0.88"),
        ]
        added_alias: dict[str, str] = {}
        for gname, alias, pos, euler, sc in lib_storage_specs:
            if alias not in added_alias:
                tint = [0.89, 0.88, 0.84] if alias == "lib_wall_cabinet" else None
                obj_p, mat_d = _stage_lib(alias, alias, base_color=tint)
                storage_meshes.append(obj_p)
                mat_key = "lib_wcab_mat" if alias == "lib_wall_cabinet" else "lib_storage"
                storage_mats[mat_key] = mat_d
                storage_extra_assets.append(f'    <mesh name="{alias}_m" file="{obj_p.name}" scale="{sc}"/>')
                added_alias[alias] = f"{alias}_m"
            storage_extra_geoms.append(f'      <geom name="{gname}" type="mesh" mesh="{added_alias[alias]}" pos="{pos}" euler="{euler}"/>')
        storage_assign.append({"geoms": "lib_wcab_*", "material": "lib_wcab_mat"})
        storage_assign.append({"geoms": "lib_*", "material": "lib_storage"})

    if use_cc0:
        cc0_storage_specs = [
            ("cc0_power_box", "power_box_01", "main", "-0.80 0.619 1.42", "0 0 0.0", 0.50, None),
            ("cc0_hose_blue", "garden_hose_wall_mounted_01", "main", "1.70 0.607 1.02", "0 0 0.0", 0.70, "hose_blue_diff.jpg"),
            ("cc0_top_box", "cardboard_box_01", "main", "0.62 0.472 2.180", "0 0 0.06", 0.52, None),
            ("cc0_top_crate", "plastic_crate_01", "main", "1.00 0.472 2.180", "0 0 -0.05", 0.60, None),
            ("cc0_top_bin_yel", "plastic_crate_02", "main", "1.34 0.54 2.180", "0 0 0.04", 0.46, "crate_yellow_diff.jpg"),
            ("cc0_hammer_1", "wooden_hammer_01", "main", "1.90 0.660 1.76", "0 0 0", 1.05, None),
            ("cc0_hammer_2", "cross_pein_hammer", "main", "2.06 0.6595 1.74", "0 0 0", 1.05, None),
            ("cc0_handsaw", "handsaw_wood", "main", "2.57 0.654 1.53", "0 0 1.5708", 0.78, None),
            ("cc0_hacksaw", "rusted_hacksaw", "main", "2.34 0.666 1.90", "0 0 0", 0.90, None),
            ("cc0_wrench_adj", "adjustable_wrench", "main", "1.88 0.656 1.43", "0 0 0", 1.05, None),
            ("cc0_pliers_wall", "pliers", "main", "2.04 0.662 1.49", "0 0 0", 1.15, None),
            ("cc0_screwdrivers", "screwdrivers_02", "main", "2.20 0.670 1.56", "1.5708 0 0", 0.95, None),
            ("cc0_spray_can", "spray_paint_bottles", "main", "2.00 0.618 1.245", "0 0 0.3", 1.0, None),
            ("cc0_lube_can", "lubricant_spray", "main", "2.12 0.618 1.245", "0 0 -0.4", 1.05, None),
            ("cc0_cleaner_tin", "cleaner_tin_01", "main", "2.24 0.618 1.245", "0 0 0.2", 1.05, None),
            ("cc0_oil_tin", "oil_tin", "main", "2.38 0.618 1.245", "0 0 -0.15", 0.85, None),
        ]
        for gname, mid, part, pos, euler, sc, diff_ov in cc0_storage_specs:
            obj_p, mat_d = _stage_cc0(mid, part=part, alias=gname, diff_override=diff_ov)
            storage_meshes.append(obj_p)
            storage_mats[gname] = mat_d
            storage_assign.append({"geoms": gname, "material": gname})
            storage_extra_assets.append(f'    <mesh name="{gname}_m" file="{obj_p.name}" scale="{sc:.4f} {sc:.4f} {sc:.4f}"/>')
            storage_extra_geoms.append(f'      <geom name="{gname}" type="mesh" mesh="{gname}_m" pos="{pos}" euler="{euler}"/>')

    storage_assign.extend([
        {"geoms": "ply_*", "material": "plywood"},
        {"geoms": "blade_*", "material": "saw_steel"},
        {"geoms": "tool_shelf_br_*", "material": "bracket_steel"},
        {"geoms": "*", "material": "shelf_wood"},
    ])
    storage_xml = f"""
<mujoco model="wall_storage">
  <compiler angle="radian"/>
  <asset>
    <mesh name="ply_m" file="ply_board.obj"/>
    <mesh name="blade_lg" file="saw_blade_lg.obj"/>
    <mesh name="blade_md" file="saw_blade_md.obj"/>
    <mesh name="blade_sm" file="saw_blade_sm.obj"/>
    <mesh name="shelf_m" file="tool_shelf.obj"/>
    <mesh name="bracket_m" file="tool_shelf_bracket.obj"/>
    <mesh name="rail_m" file="tool_rail.obj"/>
{chr(10).join(storage_extra_assets)}
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="storage">
      <geom name="ply_board" type="mesh" mesh="ply_m" pos="-0.30 0.708 1.83"/>
      <geom name="blade_1" type="mesh" mesh="blade_lg" pos="-0.49 0.689 2.04" euler="0 0 0"/>
      <geom name="blade_2" type="mesh" mesh="blade_md" pos="-0.26 0.689 2.05" euler="0 0.3 0"/>
      <geom name="blade_3" type="mesh" mesh="blade_sm" pos="-0.07 0.689 2.06" euler="0 0.7 0"/>
      <geom name="blade_4" type="mesh" mesh="blade_sm" pos="-0.31 0.689 1.82" euler="0 0.2 0"/>
      <geom name="blade_5" type="mesh" mesh="blade_lg" pos="-0.10 0.689 1.78" euler="0 0.5 0"/>
      <geom name="blade_6" type="mesh" mesh="blade_md" pos="-0.31 0.689 1.60" euler="0 0.1 0"/>
      <geom name="tool_shelf" type="mesh" mesh="shelf_m" pos="2.18 0.620 1.232"/>
      <geom name="tool_shelf_br_l" type="mesh" mesh="bracket_m" pos="1.96 0.650 1.180"/>
      <geom name="tool_shelf_br_r" type="mesh" mesh="bracket_m" pos="2.40 0.650 1.180"/>
      <geom name="tool_rail_hi" type="mesh" mesh="rail_m" pos="2.30 0.683 1.96"/>
      <geom name="tool_rail_mid" type="mesh" mesh="rail_m" pos="2.30 0.683 1.62"/>
{chr(10).join(storage_extra_geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    p_storage = _write_pack(packs_dir / "wall_storage", "wall_storage", storage_xml, meshes=storage_meshes)
    _write_look(look_dir, "wall_storage", storage_mats, storage_assign)

    # ---- Object 4: workbench (Blender bevelled top/frame/tray + Library caliper + CC0 vise & clutter) ----
    top_cz = BENCH_Z - BENCH_THICK / 2.0
    wb_meshes = [
        mesh_dir / "bench_top.obj",
        mesh_dir / "bench_frame.obj",
        mesh_dir / "cal_tray_wood.obj",
        mesh_dir / "cal_tray_plate.obj",
        mesh_dir / "cal_tray_bolts.obj",
        mesh_dir / "arm_mount_plate.obj",
        mesh_dir / "arm_mount_bolts.obj",
        mesh_dir / "offcut_wood.obj",
        mesh_dir / "cable_bench_rear.obj",
    ]
    wb_mats = {
        "bench_wood": _pbr("Poly Haven CC0 plywood w/ heavy workshop wear, oil, scratches, sawdust", "workbench", "planar_xy", [1.55, 0.85]),
        "frame_steel": _pbr("Poly Haven CC0 metal_plate_02 weathered tubular steel frame", "steel", "mesh", base_color=[0.52, 0.54, 0.56], metallic=1.0, roughness=1.0),
        "walnut_tray": _pbr("Poly Haven CC0 american_walnut_veneer calibration tray trim", "walnut", "mesh"),
        "tray_plate": _pbr("brushed dark steel calibration surface plate", "steel", "mesh", base_color=[0.65, 0.67, 0.70], metallic=1.0, roughness=0.92),
        "brass_hardware": {
            "source": "machined brass calibration tray bolts",
            "base_color": [0.82, 0.64, 0.24],
            "metallic": 0.94,
            "roughness": 0.28,
        },
        "cord_black": {
            "source": "black rubber workshop power cord",
            "base_color": [0.06, 0.06, 0.065],
            "metallic": 0.0,
            "roughness": 0.68,
        },
    }
    wb_assign: list[dict] = []
    wb_extra_assets: list[str] = []
    wb_extra_geoms: list[str] = []

    if use_lib:
        # Real library vernier caliper (usdcraft/ds_R814_01) next to calibration tray (clear of xArm7 at [-0.80, 0.44])
        cal_obj, cal_mat = _stage_lib("lib_vernier_caliper", "lib_vernier_caliper")
        wb_meshes.append(cal_obj)
        wb_mats["lib_caliper"] = cal_mat
        wb_assign.append({"geoms": "lib_caliper", "material": "lib_caliper"})
        wb_extra_assets.append(f'    <mesh name="lib_caliper_m" file="{cal_obj.name}" scale="1.05 1.05 1.05"/>')
        wb_extra_geoms.append(f'      <geom name="lib_caliper" type="mesh" mesh="lib_caliper_m" pos="-1.08 0.48 {BENCH_Z:.4f}" euler="0 0 0.15" contype="0" conaffinity="0"/>')

    if use_cc0:
        # Positioned well clear of xArm7 mount at [-0.80, 0.48] and sweep zone [-0.96..-0.70, 0.17]
        # Bench vise base plate sits +60 mm above its hanging crank handle -> z = BENCH_Z - 0.060 seats base flush on BENCH_Z
        cc0_wb_specs = [
            ("cc0_bench_vice", "bench_vice_01", "main", f"-1.13 0.015 {BENCH_Z - 0.0616:.4f}", "0 0 0.0", 0.72),
            ("cc0_tape_measure", "measuring_tape_01", "main", f"-0.64 -0.01 {BENCH_Z:.4f}", "0 0 0.65", 0.85),
            ("cc0_screwdriver", "flathead_screwdriver", "main", f"-0.02 0.01 {BENCH_Z + 0.017:.4f}", "0 1.5708 0.42", 0.95),
            ("cc0_multimeter", "retro_multimeter", "main", f"0.23 0.56 {BENCH_Z:.4f}", "0 0 -0.25", 0.68),
            ("cc0_wrench_bench", "combination_wrench", "main", f"0.92 0.52 {BENCH_Z:.4f}", "0 0 1.15", 0.85),
            ("cc0_pliers_bench", "pliers", "main", f"-0.16 0.52 {BENCH_Z + 0.020:.4f}", "1.5708 0 0.60", 0.92),
            ("cc0_ratchet", "ratchet_wrench", "main", f"-0.46 0.52 {BENCH_Z + 0.019:.4f}", "1.5708 0 -0.35", 0.92),
        ]
        for gname, mid, part, pos, euler, sc in cc0_wb_specs:
            obj_p, mat_d = _stage_cc0(mid, part=part, alias=gname)
            wb_meshes.append(obj_p)
            wb_mats[gname] = mat_d
            wb_assign.append({"geoms": gname, "material": gname})
            wb_extra_assets.append(f'    <mesh name="{gname}_m" file="{obj_p.name}" scale="{sc:.4f} {sc:.4f} {sc:.4f}"/>')
            wb_extra_geoms.append(f'      <geom name="{gname}" type="mesh" mesh="{gname}_m" pos="{pos}" euler="{euler}" contype="0" conaffinity="0"/>')

    wb_assign.extend([
        {"geoms": "wood_top*", "material": "bench_wood"},
        {"geoms": "offcut_*", "material": "bench_wood"},
        {"geoms": "tray_wood", "material": "walnut_tray"},
        {"geoms": "tray_plate", "material": "tray_plate"},
        {"geoms": "arm_mount_plate", "material": "tray_plate"},
        {"geoms": "tray_bolts", "material": "brass_hardware"},
        {"geoms": "arm_mount_bolts", "material": "brass_hardware"},
        {"geoms": "bench_cord", "material": "cord_black"},
        {"geoms": "*", "material": "frame_steel"},
    ])
    wb_xml = f"""
<mujoco model="workbench">
  <compiler angle="radian"/>
  <asset>
    <mesh name="bench_top_m" file="bench_top.obj"/>
    <mesh name="bench_frame_m" file="bench_frame.obj"/>
    <mesh name="tray_wood_m" file="cal_tray_wood.obj"/>
    <mesh name="tray_plate_m" file="cal_tray_plate.obj"/>
    <mesh name="tray_bolts_m" file="cal_tray_bolts.obj"/>
    <mesh name="arm_mount_plate_m" file="arm_mount_plate.obj"/>
    <mesh name="arm_mount_bolts_m" file="arm_mount_bolts.obj"/>
    <mesh name="offcut_m" file="offcut_wood.obj"/>
    <mesh name="cable_bench_rear" file="cable_bench_rear.obj"/>
{chr(10).join(wb_extra_assets)}
  </asset>
  <worldbody>
    <body name="bench">
      <geom name="wood_top_col" type="box" group="3" pos="{BENCH_CX:.4f} {BENCH_CY:.4f} {top_cz:.4f}"
            size="{BENCH_HX:.4f} {BENCH_HY:.4f} {BENCH_THICK/2:.4f}"
            contype="1" conaffinity="1" friction="0.55 0.005 0.0001"/>
      <geom name="wood_top_vis" type="mesh" mesh="bench_top_m" pos="0 0 0" contype="0" conaffinity="0"/>
      <geom name="bench_frame" type="mesh" mesh="bench_frame_m" pos="0 0 0" contype="0" conaffinity="0"/>
      <geom name="tray_wood" type="mesh" mesh="tray_wood_m" pos="{BLOCK_ORIGIN[0]:.4f} {BLOCK_ORIGIN[1]:.4f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>
      <geom name="tray_plate" type="mesh" mesh="tray_plate_m" pos="{BLOCK_ORIGIN[0]:.4f} {BLOCK_ORIGIN[1]:.4f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>
      <geom name="tray_bolts" type="mesh" mesh="tray_bolts_m" pos="{BLOCK_ORIGIN[0]:.4f} {BLOCK_ORIGIN[1]:.4f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>
      <geom name="arm_mount_plate" type="mesh" mesh="arm_mount_plate_m" pos="{XARM_POS[0]:.4f} {XARM_POS[1]:.4f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>
      <geom name="arm_mount_bolts" type="mesh" mesh="arm_mount_bolts_m" pos="{XARM_POS[0]:.4f} {XARM_POS[1]:.4f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>
      <geom name="offcut_1" type="mesh" mesh="offcut_m" pos="-1.14 0.25 {BENCH_Z + 0.012:.4f}" euler="0 0 -0.18" contype="0" conaffinity="0"/>
      <geom name="bench_cord" type="mesh" mesh="cable_bench_rear" pos="0 0 0" contype="0" conaffinity="0"/>
{chr(10).join(wb_extra_geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    p_wb = _write_pack(packs_dir / "workbench", "workbench", wb_xml, meshes=wb_meshes)
    _write_look(look_dir, "workbench", wb_mats, wb_assign)

    # ---- Object 5: underbench_gear (Library miter saw/compressor/cabinets/cases + CC0 gear + Blender stand/tarp) ----
    gear_meshes = [
        mesh_dir / "tarp_draped.obj",
        mesh_dir / "comp_cord.obj",
        mesh_dir / "miter_stand_frame.obj",
        mesh_dir / "miter_stand_legs.obj",
        mesh_dir / "offcut_wood.obj",
    ]
    gear_mats = {
        "stand_blue": _pbr("Poly Haven CC0 blue_metal_plate scratched miter-saw stand", "painted_blue", "mesh", metallic=0.35, roughness=1.0),
        "stand_steel": _pbr("Poly Haven CC0 metal_plate_02 folding miter-saw legs", "steel", "mesh", base_color=[0.65, 0.67, 0.69], metallic=1.0, roughness=1.0),
        "wood_top": _pbr("Poly Haven CC0 plywood workshop offcuts", "workbench", "mesh"),
        "tarp_blue": _pbr("Poly Haven CC0 denim_fabric_03 blue poly tarp dusted w/ sawdust", "tarp", "mesh", metallic=0.0, roughness=1.0),
        "cord_black": {
            "source": "compressor power cord on concrete floor",
            "base_color": [0.06, 0.06, 0.065],
            "metallic": 0.0,
            "roughness": 0.68,
        },
    }
    gear_assign: list[dict] = []
    gear_extra_assets: list[str] = []
    gear_extra_geoms: list[str] = []

    if use_lib:
        # 1. Compound miter saw (usdcraft/ds_R281_10) sitting on Blender stand
        # 2. Blue portable air compressor (usdcraft/ds_R826_03)
        # 3. Right white base cabinet w/ countertop (usdcraft/ds_R020_01)
        # 4. Stacked black perforated crate (simready/crate_black_a02) + black plastic toolbox (usdcraft/ds_R282_08)
        lib_gear_specs = [
            ("lib_miter_saw", "lib_miter_saw", "1.62 0.36 0.763", "0 0 0", "1.70 1.70 1.70"),
            ("lib_comp_blue", "lib_blue_compressor", "2.10 -0.23 0.0", "0 0 -0.32", "0.86 0.86 0.86"),
            ("lib_right_cab", "lib_base_cabinet", "2.44 0.36 0.0", "0 0 0", "1.05 1.08 0.99"),
            ("lib_crate_blk", "lib_black_crate", "1.62 0.16 0.0", "0 0 0.04", "0.56 0.56 0.56"),
            ("lib_tbox_blk", "lib_plastic_toolbox", "1.62 0.16 0.135", "0 0 0.02", "1.12 1.12 1.12"),
        ]
        for gname, alias, pos, euler, sc in lib_gear_specs:
            tint = [0.34, 0.35, 0.37] if gname == "lib_tbox_blk" else None
            obj_p, mat_d = _stage_lib(alias, gname, base_color=tint)
            gear_meshes.append(obj_p)
            mat_key = "lib_tbox_mat" if gname == "lib_tbox_blk" else "lib_gear"
            gear_mats[mat_key] = mat_d
            gear_extra_assets.append(f'    <mesh name="{gname}_m" file="{obj_p.name}" scale="{sc}"/>')
            gear_extra_geoms.append(f'      <geom name="{gname}" type="mesh" mesh="{gname}_m" pos="{pos}" euler="{euler}"/>')
        gear_assign.append({"geoms": "lib_tbox_blk", "material": "lib_tbox_mat"})
        gear_assign.append({"geoms": "lib_*", "material": "lib_gear"})

    if use_cc0:
        cc0_gear_specs = [
            ("cc0_comp_red", "old_military_compressor", "main", "0.44 0.34 0.0", "0 0 1.48", 0.52, "compressor_red_diff.jpg"),
            ("cc0_tool_chest", "metal_tool_chest", "main", "1.24 0.38 0.0", "0 0 -0.06", 0.48, None),
            ("cc0_toolbox_red", "metal_toolbox", "main", "1.22 -0.18 0.0", "0 0 -0.24", 0.74, "toolbox_red_diff.jpg"),
            ("cc0_drill", "Drill_01", "main", "2.28 0.22 0.861", "0 0 -0.65", 1.05, None),
            ("cc0_hand_plane", "hand_plane_no4", "main", "2.52 0.38 0.861", "0 0 0.42", 0.95, None),
            ("cc0_oil_can", "small_oil_can_01", "main", "2.64 0.16 0.861", "0 0 -0.30", 0.95, None),
            ("cc0_broom_handle", "wooden_broom", "handle", "-1.16 -0.64 0.015", "0.14 -0.04 0.20", 0.84, None),
            ("cc0_broom_bristles", "wooden_broom", "bristles", "-1.16 -0.64 0.015", "0.14 -0.04 0.20", 0.84, None),
        ]
        for gname, mid, part, pos, euler, sc, diff_ov in cc0_gear_specs:
            obj_p, mat_d = _stage_cc0(mid, part=part, alias=gname, diff_override=diff_ov)
            gear_meshes.append(obj_p)
            gear_mats[gname] = mat_d
            gear_assign.append({"geoms": gname, "material": gname})
            gear_extra_assets.append(f'    <mesh name="{gname}_m" file="{obj_p.name}" scale="{sc:.4f} {sc:.4f} {sc:.4f}"/>')
            gear_extra_geoms.append(f'      <geom name="{gname}" type="mesh" mesh="{gname}_m" pos="{pos}" euler="{euler}"/>')

    gear_assign.extend([
        {"geoms": "tarp_fg", "material": "tarp_blue"},
        {"geoms": "saw_stand_frame", "material": "stand_blue"},
        {"geoms": "saw_stand_legs", "material": "stand_steel"},
        {"geoms": "right_offcut_*", "material": "wood_top"},
        {"geoms": "*", "material": "cord_black"},
    ])
    gear_xml = f"""
<mujoco model="underbench_gear">
  <compiler angle="radian"/>
  <asset>
    <mesh name="tarp_m" file="tarp_draped.obj" scale="1.04 1.00 1.28"/>
    <mesh name="comp_cord_obj" file="comp_cord.obj"/>
    <mesh name="stand_frame_m" file="miter_stand_frame.obj"/>
    <mesh name="stand_legs_m" file="miter_stand_legs.obj"/>
    <mesh name="offcut_m" file="offcut_wood.obj"/>
{chr(10).join(gear_extra_assets)}
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="gear">
      <geom name="tarp_fg" type="mesh" mesh="tarp_m" pos="-0.74 -1.42 0.0" euler="0 0 0.22"/>
      <geom name="comp_cord" type="mesh" mesh="comp_cord_obj" pos="0 0 0"/>
      <geom name="saw_stand_frame" type="mesh" mesh="stand_frame_m" pos="0 0 0"/>
      <geom name="saw_stand_legs" type="mesh" mesh="stand_legs_m" pos="0 0 0"/>
      <geom name="right_offcut_1" type="mesh" mesh="offcut_m" pos="2.18 0.46 0.873" euler="0 0 0.12"/>
      <geom name="right_offcut_2" type="mesh" mesh="offcut_m" pos="2.20 0.46 0.897" euler="0 0 -0.18"/>
{chr(10).join(gear_extra_geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    p_gear = _write_pack(packs_dir / "underbench_gear", "underbench_gear", gear_xml, meshes=gear_meshes)
    _write_look(look_dir, "underbench_gear", gear_mats, gear_assign)

    # ---- Object 6: slip_ramp (Blender bevelled/machined incline stand + exact fast box colliders) ----
    ramp_deg = math.degrees(RAMP_ANGLE)
    rz_local = RAMP_CENTRE[2] - BENCH_Z
    ramp_meshes = [
        mesh_dir / "slip_ramp_wood.obj",
        mesh_dir / "slip_ramp_steel.obj",
        mesh_dir / "slip_ramp_al.obj",
        mesh_dir / "slip_ramp_rubber.obj",
        mesh_dir / "slip_ramp_brass.obj",
    ]
    ramp_xml = f"""
<mujoco model="slip_ramp">
  <compiler angle="degree"/>
  <asset>
    <mesh name="sr_wood" file="slip_ramp_wood.obj"/>
    <mesh name="sr_steel" file="slip_ramp_steel.obj"/>
    <mesh name="sr_al" file="slip_ramp_al.obj"/>
    <mesh name="sr_rub" file="slip_ramp_rubber.obj"/>
    <mesh name="sr_brass" file="slip_ramp_brass.obj"/>
  </asset>
  <worldbody>
    <body name="ramp_assembly">
      <geom name="plinth_wood" type="mesh" mesh="sr_wood" contype="0" conaffinity="0"/>
      <geom name="frame_steel" type="mesh" mesh="sr_steel" contype="0" conaffinity="0"/>
      <geom name="plaque_brass" type="mesh" mesh="sr_brass" contype="0" conaffinity="0"/>
      <body name="deck_frame" pos="0 0 {rz_local:.4f}" euler="0 {ramp_deg:.4f} 0">
        <geom name="al_deck_col" type="box" group="3" pos="0 0 0" size="{RAMP_HALF[0]:.4f} {RAMP_HALF[1]:.4f} {RAMP_HALF[2]:.4f}"
              contype="1" conaffinity="1" friction="0.05 0.005 0.0001"/>
        <geom name="rail_front_col" type="box" group="3" pos="0 {-RAMP_HALF[1]-0.005:.4f} 0.008" size="{RAMP_HALF[0]:.4f} 0.005 0.014" contype="1" conaffinity="1"/>
        <geom name="rail_rear_col" type="box" group="3" pos="0 {RAMP_HALF[1]+0.005:.4f} 0.008" size="{RAMP_HALF[0]:.4f} 0.005 0.014" contype="1" conaffinity="1"/>
        <geom name="rubber_stop_col" type="box" group="3" pos="{RAMP_HALF[0]-0.008:.4f} 0 0.018" size="0.008 {RAMP_HALF[1]:.4f} 0.014" contype="1" conaffinity="1" friction="0.8"/>
        <geom name="al_deck_vis" type="mesh" mesh="sr_al" contype="0" conaffinity="0"/>
        <geom name="rubber_stop_vis" type="mesh" mesh="sr_rub" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    p_ramp = _write_pack(packs_dir / "slip_ramp", "slip_ramp", ramp_xml, meshes=ramp_meshes)
    _write_look(
        look_dir,
        "slip_ramp",
        {
            "brushed_al": _pbr("machined 6061-T6 brushed anodised aluminium slip ramp deck", "anodised_al", "mesh", metallic=1.0, roughness=0.92),
            "walnut_plinth": _pbr("Poly Haven CC0 american_walnut_veneer rig plinth", "walnut", "mesh"),
            "machined_steel": _pbr("Poly Haven CC0 metal_plate_02 machined dark steel plate & gussets", "steel", "mesh", base_color=[0.55, 0.58, 0.62], metallic=1.0, roughness=1.0),
            "brass_plaque": {
                "source": "engraved brass fixture nameplate",
                "base_color": [0.82, 0.64, 0.24],
                "metallic": 0.94,
                "roughness": 0.26,
            },
            "rubber_bumper": {
                "source": "textured neoprene stop bumper",
                "base_color": [0.055, 0.055, 0.06],
                "metallic": 0.0,
                "roughness": 0.84,
            },
        },
        [
            {"geoms": "al_deck*", "material": "brushed_al"},
            {"geoms": "plinth_*", "material": "walnut_plinth"},
            {"geoms": "plaque_*", "material": "brass_plaque"},
            {"geoms": "rubber_stop*", "material": "rubber_bumper"},
            {"geoms": "*", "material": "machined_steel"},
        ],
    )

    # ---- Object 7: cal_blocks (24 sleeping gauge blocks: fast box colliders + Blender chamfered visuals) ----
    rng_b = np.random.default_rng(7)
    pitch_x, pitch_y = 2.0 * BLOCK_HALF[0] + 0.012, 2.0 * BLOCK_HALF[1] + 0.012
    blk_bodies_xml = []
    idx = 0
    for layer in range(2):
        for r in range(4):
            for c in range(3):
                bx = BLOCK_ORIGIN[0] + (c - 1.0) * pitch_x + float(rng_b.uniform(-0.002, 0.002))
                by = BLOCK_ORIGIN[1] + (r - 1.5) * pitch_y + float(rng_b.uniform(-0.002, 0.002))
                bz = BENCH_Z + BLOCK_HALF[2] + 0.003 + layer * (2.0 * BLOCK_HALF[2] + 0.004)
                yaw = float(rng_b.uniform(-0.08, 0.08))
                blk_bodies_xml.append(
                    f'    <body name="blk_{idx:02d}" pos="{bx:.5f} {by:.5f} {bz:.5f}" euler="0 0 {yaw:.5f}">\n'
                    f'      <freejoint name="blk_{idx:02d}_free"/>\n'
                    f'      <geom name="blk_{idx:02d}_col" type="box" group="3" size="{BLOCK_HALF[0]:.4f} {BLOCK_HALF[1]:.4f} {BLOCK_HALF[2]:.4f}" '
                    f'density="750" friction="0.55 0.005 0.0001" contype="1" conaffinity="1"/>\n'
                    f'      <geom name="blk_{idx:02d}_vis" type="mesh" mesh="cal_block_m" density="0" contype="0" conaffinity="0"/>\n'
                    f'    </body>'
                )
                idx += 1
    cal_blocks_xml = f"""
<mujoco model="cal_blocks">
  <compiler angle="radian"/>
  <asset>
    <mesh name="cal_block_m" file="cal_block.obj"/>
  </asset>
  <worldbody>
{chr(10).join(blk_bodies_xml)}
  </worldbody>
</mujoco>
"""
    p_blocks = _write_pack(packs_dir / "cal_blocks", "cal_blocks", cal_blocks_xml, meshes=[mesh_dir / "cal_block.obj"])
    _write_look(
        look_dir,
        "cal_blocks",
        {
            "walnut_blk": _pbr("machined walnut calibration gauge block", "walnut", "mesh"),
            "steel_blk": _pbr("machined tool-steel calibration gauge block", "steel", "mesh", base_color=[0.66, 0.68, 0.72], metallic=1.0, roughness=0.88),
            "brass_blk": {
                "source": "machined C360 brass calibration gauge block",
                "base_color": [0.82, 0.64, 0.24],
                "metallic": 0.94,
                "roughness": 0.26,
            },
        },
        [
            {"geoms": f"blk_{i:02d}*", "material": ("walnut_blk", "brass_blk", "steel_blk")[i % 3]}
            for i in range(24)
        ],
    )

    # ---- Object 8: slip_pucks (2 slip test pucks: fast box colliders + Blender chamfered visuals) ----
    tilt = Rotation.from_euler("y", RAMP_ANGLE)
    puck_bodies_xml = []
    for pname, pinfo in PUCKS.items():
        local_pos = np.array([-0.140, pinfo["y_local"], RAMP_HALF[2] + PUCK_HALF[2] + 0.0005])
        wp = RAMP_CENTRE + tilt.apply(local_pos)
        puck_bodies_xml.append(
            f'    <body name="{pname}" pos="{wp[0]:.5f} {wp[1]:.5f} {wp[2]:.5f}" euler="0 {RAMP_ANGLE:.6f} 0">\n'
            f'      <freejoint name="{pname}_free"/>\n'
            f'      <geom name="{pname}_col" type="box" group="3" size="{PUCK_HALF[0]:.4f} {PUCK_HALF[1]:.4f} {PUCK_HALF[2]:.4f}" '
            f'density="900" friction="{pinfo["friction"]:.4f} 0.005 0.0001" contype="1" conaffinity="1"/>\n'
            f'      <geom name="{pname}_vis" type="mesh" mesh="slip_puck_m" density="0" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )
    slip_pucks_xml = f"""
<mujoco model="slip_pucks">
  <compiler angle="radian"/>
  <asset>
    <mesh name="slip_puck_m" file="slip_puck.obj"/>
  </asset>
  <worldbody>
{chr(10).join(puck_bodies_xml)}
  </worldbody>
</mujoco>
"""
    p_pucks = _write_pack(packs_dir / "slip_pucks", "slip_pucks", slip_pucks_xml, meshes=[mesh_dir / "slip_puck.obj"])
    _write_look(
        look_dir,
        "slip_pucks",
        {
            "stick_rubber": {
                "source": "high-friction crimson elastomer test puck (mu=0.65)",
                "base_color": [0.56, 0.07, 0.05],
                "metallic": 0.14,
                "roughness": 0.46,
            },
            "slide_brass": {
                "source": "low-friction PTFE-soled machined brass test puck (mu=0.14)",
                "base_color": [0.84, 0.66, 0.24],
                "metallic": 0.94,
                "roughness": 0.24,
            },
        },
        [
            {"geoms": "stick*", "material": "stick_rubber"},
            {"geoms": "slide*", "material": "slide_brass"},
        ],
    )

    # ---- Active Mechanics Rig Robot Pack (Blender 4.5 rigs + Library DC/PID motors & winch pulley) ----
    rig_meshes = [
        mesh_dir / "wire_rig_wood.obj",
        mesh_dir / "wire_rig_steel.obj",
        mesh_dir / "wire_rig_al.obj",
        mesh_dir / "wire_rig_brass.obj",
        mesh_dir / "wire_press_crossbar.obj",
        mesh_dir / "wire_press_pad.obj",
        mesh_dir / "dyno_rig_wood.obj",
        mesh_dir / "dyno_rig_steel.obj",
        mesh_dir / "dyno_rig_al.obj",
        mesh_dir / "dyno_rig_brass.obj",
        mesh_dir / "dyno_dial.obj",
        mesh_dir / "dyno_arm.obj",
        mesh_dir / "dyno_weight.obj",
        mesh_dir / "winch_rig_wood.obj",
        mesh_dir / "winch_rig_steel.obj",
        mesh_dir / "winch_rig_brass.obj",
        mesh_dir / "winch_rig_pad.obj",
        mesh_dir / "winch_drum_brass.obj",
        mesh_dir / "winch_drum_flange.obj",
        mesh_dir / "winch_weight.obj",
    ]
    rig_lib_assets = []
    rig_lib_dyno_geoms = []
    rig_lib_winch_geom = '        <geom name="winch_fairlead" type="cylinder" pos="0.095 0 0.505" zaxis="0 1 0" size="0.022 0.008" material="alum_frame"/>'
    if use_lib:
        dc_m_obj, _ = _stage_lib("lib_dc_motor", "lib_dc_motor")
        pid_m_obj, _ = _stage_lib("lib_pid_motor", "lib_pid_motor")
        pul_obj, _ = _stage_lib("lib_winch_pulley", "lib_winch_pulley")
        rig_meshes.extend([dc_m_obj, pid_m_obj, pul_obj])
        rig_lib_assets.extend([
            f'    <mesh name="lib_dc_motor_m" file="{dc_m_obj.name}" scale="0.42 0.42 0.42"/>',
            f'    <mesh name="lib_pid_motor_m" file="{pid_m_obj.name}" scale="0.82 0.82 0.82"/>',
            f'    <mesh name="lib_pulley_m" file="{pul_obj.name}" scale="0.68 0.68 0.68"/>',
        ])
        rig_lib_dyno_geoms.extend([
            '        <geom name="lib_dc_motor" type="mesh" mesh="lib_dc_motor_m" pos="-0.11 0.115 0.369" euler="0 0 -1.5708"/>',
            '        <geom name="lib_pid_motor" type="mesh" mesh="lib_pid_motor_m" pos="0.11 0.115 0.390" euler="1.5708 0 0"/>',
        ])
        rig_lib_winch_geom = '        <geom name="lib_winch_fairlead" type="mesh" mesh="lib_pulley_m" pos="0.095 0 0.481" euler="1.5708 0 0"/>'

    rigs_xml = f"""
<mujoco model="workshop_mechanics_rigs">
  <compiler angle="radian" autolimits="true"/>
  <asset>
    <mesh name="wire_wood_m" file="wire_rig_wood.obj"/>
    <mesh name="wire_steel_m" file="wire_rig_steel.obj"/>
    <mesh name="wire_al_m" file="wire_rig_al.obj"/>
    <mesh name="wire_brass_m" file="wire_rig_brass.obj"/>
    <mesh name="press_bar_m" file="wire_press_crossbar.obj"/>
    <mesh name="press_pad_m" file="wire_press_pad.obj"/>
    <mesh name="dyno_wood_m" file="dyno_rig_wood.obj"/>
    <mesh name="dyno_steel_m" file="dyno_rig_steel.obj"/>
    <mesh name="dyno_al_m" file="dyno_rig_al.obj"/>
    <mesh name="dyno_brass_m" file="dyno_rig_brass.obj"/>
    <mesh name="dyno_dial_m" file="dyno_dial.obj"/>
    <mesh name="dyno_arm_m" file="dyno_arm.obj"/>
    <mesh name="dyno_weight_m" file="dyno_weight.obj"/>
    <mesh name="winch_wood_m" file="winch_rig_wood.obj"/>
    <mesh name="winch_steel_m" file="winch_rig_steel.obj"/>
    <mesh name="winch_brass_m" file="winch_rig_brass.obj"/>
    <mesh name="winch_pad_m" file="winch_rig_pad.obj"/>
    <mesh name="drum_brass_m" file="winch_drum_brass.obj"/>
    <mesh name="drum_flange_m" file="winch_drum_flange.obj"/>
    <mesh name="winch_weight_m" file="winch_weight.obj"/>
{chr(10).join(rig_lib_assets)}
    <material name="frame_dark" rgba="0.16 0.17 0.19 1"/>
    <material name="alum_frame" rgba="0.68 0.70 0.73 1"/>
    <material name="motor_blk" rgba="0.10 0.10 0.12 1"/>
    <material name="copper_mat" rgba="0.82 0.40 0.18 1"/>
    <material name="steel_blue" rgba="0.22 0.42 0.72 1"/>
    <material name="emerald_mat" rgba="0.14 0.56 0.32 1"/>
    <material name="brass_mat" rgba="0.78 0.62 0.24 1"/>
    <material name="cast_iron" rgba="0.18 0.19 0.21 1"/>
    <material name="cable_mat" rgba="0.12 0.12 0.14 1"/>
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="wire_contact"><geom type="capsule" size="0.0055" mass="0.01" contype="1" conaffinity="1" friction="0.3"/></default>
    <default class="press_contact"><geom contype="1" conaffinity="1" friction="0.3"/></default>
  </default>
  <worldbody>
    <body name="bench_rigs">
      <body name="wire_rig" pos="0.08 0.15 0">
        <geom name="wire_plinth_wood" type="mesh" mesh="wire_wood_m" material="frame_dark"/>
        <geom name="wire_frame_steel" type="mesh" mesh="wire_steel_m" material="frame_dark"/>
        <geom name="wire_gantry_al" type="mesh" mesh="wire_al_m" material="alum_frame"/>
        <geom name="wire_bush_brass" type="mesh" mesh="wire_brass_m" material="brass_mat"/>

        <body name="plastic_0" pos="0.017 -0.048 0.160">
          <joint name="plastic_j0" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
          <geom name="plastic_g0" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
          <body name="plastic_1" pos="0.042 0 0">
            <joint name="plastic_j1" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
            <geom name="plastic_g1" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
            <body name="plastic_2" pos="0.042 0 0">
              <joint name="plastic_j2" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
              <geom name="plastic_g2" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
              <body name="plastic_3" pos="0.042 0 0">
                <joint name="plastic_j3" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
                <geom name="plastic_g3" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
                <body name="plastic_4" pos="0.042 0 0">
                  <joint name="plastic_j4" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
                  <geom name="plastic_g4" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
                  <body name="plastic_5" pos="0.042 0 0">
                    <joint name="plastic_j5" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02" springyield="0.0872665"/>
                    <geom name="plastic_g5" class="wire_contact" fromto="0 0 0 0.042 0 0" material="copper_mat"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>

        <body name="elastic_0" pos="0.017 0.048 0.160">
          <joint name="elastic_j0" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
          <geom name="elastic_g0" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
          <body name="elastic_1" pos="0.042 0 0">
            <joint name="elastic_j1" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
            <geom name="elastic_g1" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
            <body name="elastic_2" pos="0.042 0 0">
              <joint name="elastic_j2" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
              <geom name="elastic_g2" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
              <body name="elastic_3" pos="0.042 0 0">
                <joint name="elastic_j3" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
                <geom name="elastic_g3" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
                <body name="elastic_4" pos="0.042 0 0">
                  <joint name="elastic_j4" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
                  <geom name="elastic_g4" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
                  <body name="elastic_5" pos="0.042 0 0">
                    <joint name="elastic_j5" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.02"/>
                    <geom name="elastic_g5" class="wire_contact" fromto="0 0 0 0.042 0 0" material="steel_blue"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>

        <body name="wire_presser" pos="0.22 0 0.215">
          <joint name="press_slide" type="slide" axis="0 0 1" range="-0.155 0" damping="6"/>
          <geom name="press_crossbar" type="mesh" mesh="press_bar_m" density="0" material="alum_frame"/>
          <geom name="press_pad_p" type="box" pos="0 -0.048 -0.014" size="0.016 0.016 0.008" class="press_contact" mass="0.25" material="motor_blk"/>
          <geom name="press_pad_e" type="box" pos="0 0.048 -0.014" size="0.016 0.016 0.008" class="press_contact" mass="0.25" material="motor_blk"/>
          <geom name="press_pad_p_vis" type="mesh" mesh="press_pad_m" pos="0 -0.048 -0.014" density="0" material="motor_blk"/>
          <geom name="press_pad_e_vis" type="mesh" mesh="press_pad_m" pos="0 0.048 -0.014" density="0" material="motor_blk"/>
        </body>
      </body>

      <body name="dyno_rig" pos="0.58 0.45 0">
        <geom name="dyno_plinth_wood" type="mesh" mesh="dyno_wood_m" material="frame_dark"/>
        <geom name="dyno_frame_steel" type="mesh" mesh="dyno_steel_m" material="frame_dark"/>
        <geom name="dyno_post_al" type="mesh" mesh="dyno_al_m" material="alum_frame"/>
        <geom name="dyno_bush_brass" type="mesh" mesh="dyno_brass_m" material="brass_mat"/>
        <geom name="dyno_dial_dc" type="mesh" mesh="dyno_dial_m" pos="-0.11 0.034 0.390"/>
        <geom name="dyno_dial_pid" type="mesh" mesh="dyno_dial_m" pos="0.11 0.034 0.390"/>
{chr(10).join(rig_lib_dyno_geoms)}
        <body name="dc_arm" pos="-0.11 0.015 0.390">
          <inertial pos="0 0 -0.23314286" mass="7.0" diaginertia="0.05 0.05 0.01"/>
          <joint name="dc_joint" type="hinge" axis="0 -1 0" damping="2.5"/>
          <geom name="dc_rod" type="mesh" mesh="dyno_arm_m" density="0" material="copper_mat"/>
          <geom name="dc_load" type="mesh" mesh="dyno_weight_m" pos="0 0 -0.24" density="0" material="brass_mat"/>
        </body>
        <body name="pid_arm" pos="0.11 0.015 0.390">
          <inertial pos="0 0 -0.23314286" mass="7.0" diaginertia="0.05 0.05 0.01"/>
          <joint name="pid_joint" type="hinge" axis="0 -1 0" damping="2.5"/>
          <geom name="pid_rod" type="mesh" mesh="dyno_arm_m" density="0" material="emerald_mat"/>
          <geom name="pid_load" type="mesh" mesh="dyno_weight_m" pos="0 0 -0.24" density="0" material="brass_mat"/>
        </body>
      </body>

      <body name="winch_rig" pos="0.96 0.19 0">
        <geom name="winch_plinth_wood" type="mesh" mesh="winch_wood_m" material="frame_dark"/>
        <geom name="winch_frame_steel" type="mesh" mesh="winch_steel_m" material="frame_dark"/>
        <geom name="winch_collar_brass" type="mesh" mesh="winch_brass_m" material="brass_mat"/>
        <geom name="winch_pad" type="mesh" mesh="winch_pad_m" material="motor_blk"/>
        <geom name="winch_rail_1" type="cylinder" fromto="0.095 -0.055 0.016 0.095 -0.055 0.525" size="0.005" material="alum_frame"/>
        <geom name="winch_rail_2" type="cylinder" fromto="0.095 0.055 0.016 0.095 0.055 0.525" size="0.005" material="alum_frame"/>
{rig_lib_winch_geom}
        <geom name="winch_cable_top" type="capsule" fromto="-0.065 0 0.415 0.095 0 0.525" size="0.0022" material="cable_mat"/>
        <body name="winch_drum" pos="-0.065 0 0.385">
          <inertial pos="0 0 0" mass="0.47" diaginertia="0.0004 0.0004 0.0004"/>
          <joint name="drum_j" type="hinge" axis="0 1 0" damping="0.02"/>
          <geom name="drum_core" type="mesh" mesh="drum_brass_m" density="0" material="brass_mat"/>
          <geom name="drum_flange" type="mesh" mesh="drum_flange_m" density="0" material="frame_dark"/>
        </body>
        <body name="winch_load" pos="0.095 0 0.060">
          <inertial pos="0 0 0" mass="2.0" diaginertia="0.002 0.002 0.002"/>
          <joint name="lift_j" type="slide" axis="0 0 1" range="0 0.36"/>
          <geom name="load_weight" type="mesh" mesh="winch_weight_m" density="0" material="cast_iron"/>
          <geom name="load_cable_0" type="capsule" fromto="0 0 0.058 0 0 0.125" size="0.0022" density="0" material="cable_mat"/>
        </body>
        <body name="winch_cab_1" pos="0.095 0 0.130">
          <joint name="cab_j1" type="slide" axis="0 0 1" range="0 0.36" damping="0.1"/>
          <geom name="load_cable_1" type="capsule" fromto="0 0 0 0 0 0.085" size="0.0022" material="cable_mat" mass="0.001"/>
        </body>
        <body name="winch_cab_2" pos="0.095 0 0.205">
          <joint name="cab_j2" type="slide" axis="0 0 1" range="0 0.36" damping="0.1"/>
          <geom name="load_cable_2" type="capsule" fromto="0 0 0 0 0 0.085" size="0.0022" material="cable_mat" mass="0.001"/>
        </body>
        <body name="winch_cab_3" pos="0.095 0 0.280">
          <joint name="cab_j3" type="slide" axis="0 0 1" range="0 0.36" damping="0.1"/>
          <geom name="load_cable_3" type="capsule" fromto="0 0 0 0 0 0.085" size="0.0022" material="cable_mat" mass="0.001"/>
        </body>
        <body name="winch_cab_4" pos="0.095 0 0.355">
          <joint name="cab_j4" type="slide" axis="0 0 1" range="0 0.36" damping="0.1"/>
          <geom name="load_cable_4" type="capsule" fromto="0 0 0 0 0 0.085" size="0.0022" material="cable_mat" mass="0.001"/>
        </body>
        <body name="winch_cab_5" pos="0.095 0 0.430">
          <joint name="cab_j5" type="slide" axis="0 0 1" range="0 0.36" damping="0.1"/>
          <geom name="load_cable_5" type="capsule" fromto="0 0 0 0 0 0.080" size="0.0022" material="cable_mat" mass="0.001"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="cab_j1" joint2="lift_j" polycoef="0 0.8333 0 0 0"/>
    <joint joint1="cab_j2" joint2="lift_j" polycoef="0 0.6667 0 0 0"/>
    <joint joint1="cab_j3" joint2="lift_j" polycoef="0 0.5000 0 0 0"/>
    <joint joint1="cab_j4" joint2="lift_j" polycoef="0 0.3333 0 0 0"/>
    <joint joint1="cab_j5" joint2="lift_j" polycoef="0 0.1667 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="winch_cable" springlength="-10 0" stiffness="25000" damping="25">
      <joint joint="drum_j" coef="0.030"/>
      <joint joint="lift_j" coef="-1.0"/>
    </fixed>
  </tendon>
  <actuator>
    <position name="press" joint="press_slide" kp="400" kv="40" ctrlrange="-0.155 0"/>
    <dcmotor name="dc" joint="dc_joint" gear="43" motorconst="0.0302 0.030124" resistance="0.317"
             saturation="0 10 0" armature="1.42e-5" input="pos" controller=".05 0 .008 0 0 24"
             ctrlrange="-135.1 135.1"/>
    <pid name="pid" joint="pid_joint" kp="400" kv="40" ki="800" imax="25" slewmax="1.2" input="pos"
         ctrlrange="-3.1416 3.1416"/>
    <position name="winch" joint="drum_j" kp="40" kv="2" ctrlrange="-20 20"/>
  </actuator>
  <keyframe>
    <key name="home"/>
  </keyframe>
</mujoco>
"""
    p_rigs = _write_pack(
        packs_dir / "bench_rigs",
        "bench_rigs",
        rigs_xml,
        home_qpos="home",
        meshes=rig_meshes,
    )

    # ---- Ground look v2 (bright dusty worn concrete workshop floor) ----
    _write_look(
        look_dir,
        "ground",
        {
            "concrete_floor": _pbr("Poly Haven CC0 concrete_floor_worn_001 w/ sawdust & workshop scuffs", "concrete", "planar_xy", [3.2, 3.2]),
        },
        [{"geoms": "*", "material": "concrete_floor"}],
    )

    # ---- Appearance profile for active rigs (includes library PBR atlas for dyno motors & winch pulley) ----
    rig_walnut = {
        "base_color": [1.0, 0.94, 0.85], "metallic": 0.0, "roughness": 1.0,
        "base_color_texture": {"path": "textures/walnut_albedo.jpg", "projection": "mesh"},
        "orm_texture": {"path": "textures/walnut_orm.jpg", "projection": "mesh"},
        "normal_texture": {"path": "textures/walnut_normal.jpg", "projection": "mesh"},
    }
    rig_steel = {
        "base_color": [0.54, 0.56, 0.60], "metallic": 1.0, "roughness": 1.0,
        "base_color_texture": {"path": "textures/steel_albedo.jpg", "projection": "mesh"},
        "orm_texture": {"path": "textures/steel_orm.jpg", "projection": "mesh"},
        "normal_texture": {"path": "textures/steel_normal.jpg", "projection": "mesh"},
    }
    rig_al = {
        "base_color": [0.84, 0.86, 0.89], "metallic": 1.0, "roughness": 0.92,
        "base_color_texture": {"path": "textures/anodised_al_albedo.jpg", "projection": "mesh"},
        "orm_texture": {"path": "textures/anodised_al_orm.jpg", "projection": "mesh"},
        "normal_texture": {"path": "textures/anodised_al_normal.jpg", "projection": "mesh"},
    }
    rig_brass = {"base_color": [0.84, 0.66, 0.24], "metallic": 0.94, "roughness": 0.26}

    app_mats = []
    if use_lib:
        app_mats.append({
            "shapes": "rigs/*lib_*",
            "base_color": [1.0, 1.0, 1.0],
            "metallic": 1.0,
            "roughness": 1.0,
            "base_color_texture": {"path": "textures/library_atlas_diff.jpg", "projection": "mesh"},
            "orm_texture": {"path": "textures/library_atlas_orm.jpg", "projection": "mesh"},
        })
    app_mats.extend([
        {"shapes": "rigs/*plastic_g*", "base_color": [0.85, 0.38, 0.16], "metallic": 0.96, "roughness": 0.24},
        {"shapes": "rigs/*elastic_g*", "base_color": [0.16, 0.38, 0.70], "metallic": 0.92, "roughness": 0.26},
        {"shapes": "rigs/*dc_rod*", "base_color": [0.78, 0.28, 0.08], "metallic": 0.85, "roughness": 0.30},
        {"shapes": "rigs/*pid_rod*", "base_color": [0.10, 0.48, 0.24], "metallic": 0.85, "roughness": 0.30},
        {"shapes": "rigs/*load_weight*", **rig_steel, "base_color": [0.35, 0.37, 0.40]},
        {"shapes": "rigs/*cable*", "base_color": [0.10, 0.10, 0.12], "metallic": 0.78, "roughness": 0.40},
        {"shapes": "rigs/*_load*", **rig_brass},
        {"shapes": "rigs/*drum_core*", **rig_brass},
        {"shapes": "rigs/*drum_flange*", **rig_al},
        {"shapes": "rigs/*plinth_wood*", **rig_walnut},
        {"shapes": "rigs/*dyno_dial*", "base_color": [0.92, 0.88, 0.78], "metallic": 0.22, "roughness": 0.32,
         "base_color_texture": {"path": "textures/dyno_dial_albedo.jpg", "projection": "mesh"}},
        {"shapes": "rigs/*brass*", **rig_brass},
        {"shapes": "rigs/*_al*", **rig_al},
        {"shapes": "rigs/*press_crossbar*", **rig_al},
        {"shapes": "rigs/*winch_rail*", "base_color": [0.84, 0.85, 0.87], "metallic": 0.98, "roughness": 0.16},
        {"shapes": "rigs/*press_pad*", "base_color": [0.06, 0.06, 0.065], "metallic": 0.0, "roughness": 0.85},
        {"shapes": "rigs/*winch_pad*", "base_color": [0.06, 0.06, 0.065], "metallic": 0.0, "roughness": 0.85},
        {"shapes": "rigs/*", **rig_steel},
    ])
    appearance_doc = {"schema": "ars.render-appearance.v2", "materials": app_mats}
    appearance_path = out_dir / "appearance.json"
    appearance_path.write_text(json.dumps(appearance_doc, indent=2) + "\n", encoding="utf-8")

    xarm_manifest = (repo_root / "content" / "robots" / "arms" / "ufactory-xarm7" / "manifest.json").resolve()
    menagerie_root = (repo_root / "third_party" / "mujoco_menagerie").resolve()
    hdri_path = (repo_root / "content" / "environments" / "small_workshop_2k.hdr").resolve()

    def _rel_or_abs(target: Path) -> str:
        try:
            return os.path.relpath(target, out_dir).replace("\\", "/")
        except ValueError:
            return target.as_posix()

    def _obj_entry(name: str, manifest: Path, pos: list[float]) -> dict:
        return {
            "name": name,
            "pack": _rel_or_abs(manifest),
            "pack_sha256": _sha256(manifest),
            "source_root": _rel_or_abs(manifest.parent),
            "position": pos,
            "quaternion": [0.0, 0.0, 0.0, 1.0],
        }

    fx_main = round(width * 0.60, 2)
    fx_close = round(width * 0.80, 2)
    cameras = [
        {
            "id": "main",
            "model": "pinhole",
            "width": width,
            "height": height,
            "intrinsics": {"fx": fx_main, "fy": fx_main, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0},
            "mount": {
                "kind": "world",
                "position": [-0.28, -2.38, 1.38],
                "quaternion": _cam_quat(np.array([-0.28, -2.38, 1.38]), np.array([0.22, 0.45, 1.24])),
            },
        },
        {
            "id": "bench_closeup",
            "model": "pinhole",
            "width": width,
            "height": height,
            "intrinsics": {"fx": fx_close, "fy": fx_close, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0},
            "mount": {
                "kind": "world",
                "position": [-0.24, -1.48, 1.38],
                "quaternion": _cam_quat(np.array([-0.24, -1.48, 1.38]), np.array([-0.14, 0.24, 1.02])),
            },
        },
        {
            "id": "rigs_detail",
            "model": "pinhole",
            "width": width,
            "height": height,
            "intrinsics": {"fx": fx_close, "fy": fx_close, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0},
            "mount": {
                "kind": "world",
                "position": [0.22, -0.78, 1.36],
                "quaternion": _cam_quat(np.array([0.22, -0.78, 1.36]), np.array([0.56, 0.26, 1.06])),
            },
        },
    ]

    q_down = [0.0, 0.0, 0.0, 1.0]
    q_from_left_window = Rotation.from_euler("y", -74.0, degrees=True).as_quat().tolist()
    q_from_right_door = Rotation.from_euler("xyz", [62.0, 32.0, 0.0], degrees=True).as_quat().tolist()
    lighting = {
        "key_light": False,
        "lights": [
            {
                "type": "area",
                "position": [-2.05, -0.65, 1.54],
                "quaternion": q_from_left_window,
                "shape": "rectangle",
                "size": 1.10,
                "size_y": 1.00,
                "color": [1.0, 0.86, 0.66],
                "intensity_lm": 165.0,
                "camera_visible": False,
            },
            {
                "type": "area",
                "position": [2.30, -2.10, 1.55],
                "quaternion": q_from_right_door,
                "shape": "rectangle",
                "size": 1.55,
                "size_y": 1.65,
                "color": [1.0, 0.95, 0.86],
                "intensity_lm": 150.0,
                "camera_visible": False,
            },
            {
                "type": "area",
                "position": [0.05, -0.10, 2.24],
                "quaternion": q_down,
                "shape": "rectangle",
                "size": 1.24,
                "size_y": 0.14,
                "color": [0.84, 0.93, 1.0],
                "intensity_lm": 64.0,
                "camera_visible": False,
            },
            {
                "type": "area",
                "position": [2.10, 0.30, 2.24],
                "quaternion": q_down,
                "shape": "rectangle",
                "size": 1.18,
                "size_y": 0.16,
                "color": [0.85, 0.94, 1.0],
                "intensity_lm": 105.0,
                "camera_visible": False,
            },
        ],
        "environment": {
            "hdr": _rel_or_abs(hdri_path),
            "multiplier": 0.54,
            "rotation_deg": 35.0,
        },
        "view": {
            "tone_mapper": "ACES_1_3",
            "exposure_ev": -0.18,
        },
    }

    scene_doc = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 100,
        "substeps": 4,
        "solver_iterations": 20,
        "contact_gap": 0.0,
        "ground_height": 0.0,
        "implicit_ground": True,
        "solver_options": {"sleep": True, "sleep_tolerance": 0.01},
        "bodies": [],
        "objects": [
            _obj_entry("workshop_walls", p_walls, [0.0, 0.0, 0.0]),
            _obj_entry("workshop_roof", p_roof, [0.0, 0.0, 0.0]),
            _obj_entry("wall_storage", p_storage, [0.0, 0.0, 0.0]),
            _obj_entry("workbench", p_wb, [0.0, 0.0, 0.0]),
            _obj_entry("underbench_gear", p_gear, [0.0, 0.0, 0.0]),
            _obj_entry("slip_ramp", p_ramp, [RAMP_BASE_X, RAMP_BASE_Y, BENCH_Z]),
            _obj_entry("cal_blocks", p_blocks, [0.0, 0.0, 0.0]),
            _obj_entry("slip_pucks", p_pucks, [0.0, 0.0, 0.0]),
        ],
        "robots": [
            {
                "name": "arm",
                "pack": _rel_or_abs(xarm_manifest),
                "source_root": _rel_or_abs(menagerie_root),
                "position": XARM_POS.tolist(),
                "quaternion": XARM_QUAT,
                "initial_joints": {f"joint{i + 1}": float(XARM_READY_Q[i]) for i in range(7)},
            },
            {
                "name": "rigs",
                "pack": _rel_or_abs(p_rigs),
                "source_root": _rel_or_abs(p_rigs.parent),
                "position": RIGS_POS.tolist(),
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            },
        ],
        "lighting": lighting,
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
    }

    scene_path = out_dir / "scene.json"
    scene_path.write_text(json.dumps(scene_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "scene": scene_path,
        "appearance": appearance_path,
        "out_dir": out_dir,
        "use_lib": use_lib,
        "use_cc0": use_cc0,
        "use_blender": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build workshop-bench showcase assets and scene.json")
    parser.add_argument("--out", required=True, help="Output directory for scene.json and generated assets")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--cc0-cache", default=None, help="Directory for cached Poly Haven CC0 textures & models")
    parser.add_argument("--lib-cache", default=None, help="Directory for cached ARS library atlas & OBJs")
    parser.add_argument("--offline", action="store_true", help="Skip network/library/Blender builds and use cached or fallback assets")
    args = parser.parse_args()
    res = build_scene(
        Path(args.out),
        width=args.width,
        height=args.height,
        cc0_cache=Path(args.cc0_cache) if args.cc0_cache else None,
        lib_cache=Path(args.lib_cache) if args.lib_cache else None,
        offline=args.offline,
    )
    print(f"Built {res['scene']} (lib={res['use_lib']}, cc0={res['use_cc0']}, blender={res['use_blender']})")


if __name__ == "__main__":
    main()
