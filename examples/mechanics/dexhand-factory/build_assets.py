"""Build the Dexterous-Hand Factory Floor showcase (`examples/mechanics/dexhand-factory`).

Combines:
  1. Local ARS Asset Library (`library_assets.py`, 12 Apache-2.0 / CC-BY-4.0 models:
     industrial workbenches, beveled parts trays, toolboxes, PLC units, stools,
     wall/base cabinets, storage crates, electrical junction boxes).
  2. External Poly Haven CC0 1.0 (`cc0_assets.py`: industrial concrete -> derived
     green epoxy floor with painted yellow safety aisle stripes, factory brick,
     plaster walls, structural steel, galvanized roofing, birch/beech wood).
  3. Headless Blender 4.5 LTS (`blender_models.py`, 19 sculpted/beveled OBJs:
     hall architecture, steel H-columns, roof trusses, high-bay LEDs, CNC risers,
     chamfered hex nuts, electronic relay housings, socket bolts, sorting bins,
     PCB fixture, contoured reagent bottle + knurled screw cap, beveled 3x3
     speedcube + ESD mat, turned beechwood embroidery hoop + cantilevered tabletop
     clamp stand + floss spool).
  4. Eight robots, seven distinct end-effectors, composed via `ars.world.robots.parts.compose`:
     - Bay 1A: ur5e + wonik-allegro-right (16 DoF, 4 fingers)
     - Bay 1B: kuka-iiwa-14 + shadow-hand-e-right (24 DoF / 20 act, 5 fingers)
     - Bay 1C: ufactory-xarm7 (parallel gripper)
     - Station 2: ur10e + sharpa-wave-left and ur10e + sharpa-wave-right (22 DoF, 5 fingers each) —
                  left hand holds a free bottle, right-hand fingers unscrew its cap
     - Station 3: ur5e + wuji-hand-right (20 DoF, 5 fingers) — Rubik's cube bench (gap display)
     - Station 4: franka-panda-nohand + leap-hand-right (16 DoF, 4 fingers) +
                  ur10e + sharpa-wave-left (22 DoF, 5 fingers) — embroidery bench (`cloth_uipc`)

Builds two coherent scenes sharing identical room, benches, props, lighting, and HDRI:
  - `scene.json`: Full 6-bay factory floor (active Stations 1A/1B/1C + Station 2 threads +
                  Station 3 display + Station 4 hoop stand display), CUDA-graph fast.
  - `scene_embroidery.json`: Identical factory floor with live `cloth_uipc` (3.2.1.4) linen
                             hoop, needle, and floss at Station 4.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import station2
from ars.world.assets.build.pack import SOURCE as SCENE_SOURCE
from ars.world.robots.parts.compose import assemble_parts


def _load_sibling(filename: str):
    """Other examples have files of the same name, so this one keeps its own module name."""
    spec = importlib.util.spec_from_file_location("dexhand_factory_" + filename, Path(__file__).with_name(filename + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blender_models, cc0_assets, library_assets = map(_load_sibling, ("blender_models", "cc0_assets", "library_assets"))

REPO = Path(__file__).resolve().parents[3]

BENCH_Z = 0.850
RISER_H = 0.014
TRAY_FLOOR_H = 0.006
BIN_FLOOR_H = 0.008

# Station coordinates across a 10.0m x 7.6m industrial hall with central safety aisle (y in [-0.62, +0.62])
NORTH_Y = -1.45
SOUTH_Y = +1.45

BAYS_S1 = {
    "allegro": {
        "bench_xy": (-1.75, NORTH_Y),
        "base": [-1.75, NORTH_Y - 0.28, BENCH_Z + RISER_H],
        "pick": [-1.87, NORTH_Y + 0.14, BENCH_Z + TRAY_FLOOR_H],
        "place": [-1.57, NORTH_Y + 0.16, BENCH_Z + BIN_FLOOR_H],
        "tray": [-1.87, NORTH_Y + 0.14, BENCH_Z],
        "bin": [-1.57, NORTH_Y + 0.16, BENCH_Z],
    },
    "shadow": {
        "bench_xy": (0.00, NORTH_Y),
        "base": [0.00, NORTH_Y - 0.32, BENCH_Z + RISER_H],
        "pick": [-0.12, NORTH_Y + 0.14, BENCH_Z + TRAY_FLOOR_H],
        "place": [+0.18, NORTH_Y + 0.16, BENCH_Z + BIN_FLOOR_H],
        "tray": [-0.12, NORTH_Y + 0.14, BENCH_Z],
        "bin": [+0.18, NORTH_Y + 0.16, BENCH_Z],
    },
    "xarm": {
        "bench_xy": (+1.75, NORTH_Y),
        "base": [+1.75, NORTH_Y - 0.28, BENCH_Z + RISER_H],
        "pick": [+1.63, NORTH_Y + 0.14, BENCH_Z + TRAY_FLOOR_H],
        "place": [+1.93, NORTH_Y + 0.16, BENCH_Z + BIN_FLOOR_H],
        "tray": [+1.63, NORTH_Y + 0.14, BENCH_Z],
        "bin": [+1.93, NORTH_Y + 0.16, BENCH_Z],
    },
}

STATION_2 = station2.STATION_2

STATION_3 = {
    "bench_xy": (0.00, SOUTH_Y),
    "base": [0.00, SOUTH_Y + 0.28, BENCH_Z + RISER_H],
    "cube": [0.00, SOUTH_Y - 0.12, BENCH_Z + 0.004],
    "mat": [0.00, SOUTH_Y - 0.12, BENCH_Z],
}

STATION_4 = {
    "bench_xy": (+1.75, SOUTH_Y),
    "hoop_xy": (+1.75, SOUTH_Y),
    "hoop_z": BENCH_Z + 0.26,  # 1.11 m -> 26 cm unobstructed clearance below hoop
    "top_base": [+2.33, SOUTH_Y, BENCH_Z + RISER_H],
    "bot_base": [+1.19, SOUTH_Y + 0.16, BENCH_Z + RISER_H],
    "needle_len": 0.056,
    "needle_diam": 0.0011,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cam_quat(eye: np.ndarray, target: np.ndarray) -> list[float]:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()


def _scale_obj(src: Path, dst: Path, scale_xyz: tuple[float, float, float]) -> None:
    """Write a copy of an OBJ with vertex coordinates scaled cleanly in X, Y, Z."""
    sx, sy, sz = scale_xyz
    out_lines = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            x, y, z = float(parts[1]) * sx, float(parts[2]) * sy, float(parts[3]) * sz
            out_lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        else:
            out_lines.append(line)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _ring_boxes(prefix: str, n_seg: int, r_in: float, r_out: float, z_lo: float, z_hi: float,
                mass_total: float, friction: str = "2.6 0.02 0.002") -> str:
    r_mid = 0.5 * (r_in + r_out)
    thick = 0.5 * (r_out - r_in)
    half_len = r_mid * math.tan(math.pi / n_seg) * 0.96
    hz = 0.5 * (z_hi - z_lo)
    cz = 0.5 * (z_hi + z_lo)
    lines = []
    for i in range(n_seg):
        a = 2.0 * math.pi * i / n_seg
        cx, cy = r_mid * math.cos(a), r_mid * math.sin(a)
        qw, qz = math.cos(a * 0.5), math.sin(a * 0.5)
        lines.append(
            f'      <geom name="{prefix}_{i}" type="box" pos="{cx:.5f} {cy:.5f} {cz:.5f}" '
            f'quat="{qw:.6f} 0 0 {qz:.6f}" size="{thick:.5f} {half_len:.5f} {hz:.5f}" '
            f'mass="{mass_total / n_seg:.6f}" group="3" friction="{friction}" condim="4"/>'
        )
    return "\n".join(lines)


def _write_pack(pack_dir: Path, pack_id: str, xml_text: str, meshes: list[Path] | None = None) -> Path:
    rig_dir = pack_dir / "rig"
    rig_dir.mkdir(parents=True, exist_ok=True)
    xml_path = rig_dir / "model.xml"
    xml_path.write_text(xml_text.strip() + "\n", encoding="utf-8")
    files_map = {"rig/model.xml": _sha256(xml_path)}
    for m in meshes or []:
        dst = rig_dir / m.name
        if not dst.exists():
            shutil.copy2(m, dst)
        files_map[f"rig/{m.name}"] = _sha256(dst)
    sem_path = pack_dir / "semantics.json"
    sem_path.write_text("{}\n", encoding="utf-8")
    prov_path = pack_dir / "provenance.json"
    prov_path.write_text(json.dumps({"schema": "ars.robot-provenance.v1", "files": files_map}, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "id": pack_id,
        "source": SCENE_SOURCE,
        "entry": "rig/model.xml",
        "semantics": "semantics.json",
        "semantics_sha256": _sha256(sem_path),
    }
    mf_path = pack_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mf_path


def _write_look(look_dir: Path, obj_name: str, materials: dict, assign: list[dict]) -> None:
    look_dir.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "scene-recon.look.v2", "object": obj_name, "materials": materials, "assign": assign}
    (look_dir / f"{obj_name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _pbr(source: str, stem: str, projection: str = "mesh", size: list[float] | None = None,
         base_color: list[float] | None = None, metallic: float = 1.0, roughness: float = 1.0) -> dict:
    slot = {"projection": projection}
    if size is not None:
        slot["size"] = size
    return {
        "source": source,
        "base_color": base_color if base_color is not None else [1.0, 1.0, 1.0],
        "metallic": metallic,
        "roughness": roughness,
        "base_color_texture": {"path": f"textures/{stem}_albedo.jpg", **slot},
        "orm_texture": {"path": f"textures/{stem}_orm.jpg", **slot},
        "normal_texture": {"path": f"textures/{stem}_normal.jpg", **slot},
    }


def _resolve_part_pack(part_id: str, repo_root: Path) -> Path:
    robots_root = repo_root / "content" / "robots"
    for parent in (
        robots_root / "hands",
        robots_root / "arms",
        robots_root / "grippers",
        robots_root / "assemblies",
        robots_root,
        repo_root / "third_party" / "robot_library",
    ):
        cand = parent / part_id
        if (cand / "manifest.json").is_file():
            return cand
    raise FileNotFoundError(f"Robot part pack not found: {part_id}")


def _ensure_composed_robots(robots_dir: Path, repo_root: Path) -> dict[str, Path]:
    """Compose all 6 arm+hand robot packs via ARS `assemble_parts` (cached in `robots_dir`)."""
    specs = {
        "ur5e-allegro-right": ("ur5e", "wonik-allegro-right"),
        "iiwa14-shadow-e-right": ("kuka-iiwa-14", "shadow-hand-e-right"),
        "ur10e-sharpa-right": ("ur10e", "sharpa-wave-right"),
        "ur5e-wuji-right": ("ur5e", "wuji-hand-right"),
        "panda-leap-right": ("franka-panda-nohand", "leap-hand-right"),
        "ur10e-sharpa-left": ("ur10e", "sharpa-wave-left"),
    }
    out = {}
    robots_dir.mkdir(parents=True, exist_ok=True)
    menagerie_root = repo_root / "third_party" / "mujoco_menagerie"
    for rid, (arm, hand) in specs.items():
        dst = robots_dir / rid
        mf = dst / "manifest.json"
        if not mf.is_file():
            assemble_parts(
                _resolve_part_pack(arm, repo_root),
                _resolve_part_pack(hand, repo_root),
                dst,
                name=rid,
                repo=repo_root,
                source_root=menagerie_root,
                cache_root=robots_dir / "_cache",
                reference_assets=True,
                instance="hand",
            )
        out[rid] = dst
    return out


def build_scene(
    out_dir: Path,
    *,
    repo_root: Path = REPO,
    width: int = 1280,
    height: int = 720,
    cc0_cache: Path | None = None,
    lib_cache: Path | None = None,
    blender_cache: Path | None = None,
    robots_cache: Path | None = None,
    offline: bool = False,
    embroidery_init_joints: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Materialize all assets, composed robots, `scene.json`, and `scene_embroidery.json` into `out_dir`."""
    out_dir = Path(out_dir).resolve()
    repo_root = Path(repo_root).resolve()
    mesh_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    packs_dir = out_dir / "packs"
    look_dir = out_dir / "look"
    for d in (mesh_dir, tex_dir, packs_dir, look_dir):
        d.mkdir(parents=True, exist_ok=True)

    cdir = Path(cc0_cache) if cc0_cache is not None else cc0_assets.default_cache_dir(repo_root)
    lcache = Path(lib_cache) if lib_cache is not None else library_assets.default_lib_cache_dir(repo_root)
    bcache = Path(blender_cache) if blender_cache is not None else blender_models.default_blender_cache()
    rdir = Path(robots_cache) if robots_cache is not None else (out_dir / "robots")

    use_cc0 = cc0_assets.ensure_factory_textures(cdir, tex_dir, offline=offline)
    use_lib = library_assets.ensure_library_assets(lcache, offline=offline)
    if use_lib:
        library_assets.stage_library_textures(lcache, tex_dir)
    lib_meta = library_assets.load_library_meta(lcache) if use_lib else {}
    use_blender = blender_models.ensure_blender_models(mesh_dir, cache_dir=bcache, offline=offline)
    composed = _ensure_composed_robots(rdir, repo_root)

    # Helper: stage a library model scaled to exact desired target (W, D, H) in meters!
    def _stage_lib_scaled(alias: str, out_name: str, target_xyz: tuple[float, float, float] | None = None) -> tuple[Path, dict]:
        src, mat = library_assets.stage_library_model(lcache, alias, mesh_dir)
        dst = mesh_dir / f"{out_name}.obj"
        if target_xyz is not None and alias in lib_meta:
            sz = lib_meta[alias]["size_m"]
            sc = (
                target_xyz[0] / max(sz[0], 1e-4),
                target_xyz[1] / max(sz[1], 1e-4),
                target_xyz[2] / max(sz[2], 1e-4),
            )
            _scale_obj(src, dst, sc)
        elif src != dst and not dst.exists():
            shutil.copy2(src, dst)
        return dst, mat

    # ---- 1. Factory Hall Shell (arched truss roof + skylights + orange bridge cranes + brick dado + corrugated walls) ----
    hall_meshes = [
        mesh_dir / "factory_floor.obj",
        mesh_dir / "factory_dado.obj",
        mesh_dir / "factory_walls.obj",
        mesh_dir / "factory_roof.obj",
        mesh_dir / "roof_skylights.obj",
        mesh_dir / "factory_truss.obj",
        mesh_dir / "steel_column.obj",
        mesh_dir / "crane_rail.obj",
        mesh_dir / "overhead_crane.obj",
        mesh_dir / "highbay_lamp.obj",
    ]
    col_geoms = []
    for idx_c, (cx, cy, qz) in enumerate([
        (-5.90, -4.25, "1 0 0 0"), (-3.00, -4.25, "1 0 0 0"), (0.00, -4.25, "1 0 0 0"),
        (+3.00, -4.25, "1 0 0 0"), (+5.90, -4.25, "1 0 0 0"),
        (-5.90, +4.25, "0 0 0 1"), (-3.00, +4.25, "0 0 0 1"), (0.00, +4.25, "0 0 0 1"),
        (+3.00, +4.25, "0 0 0 1"), (+5.90, +4.25, "0 0 0 1"),
    ]):
        col_geoms.append(f'      <geom name="col_{idx_c}" type="mesh" mesh="steel_column" pos="{cx:.2f} {cy:.2f} 0" quat="{qz}" contype="0" conaffinity="0"/>')
    truss_geoms = [
        f'      <geom name="truss_{i}" type="mesh" mesh="factory_truss" pos="{tx:.2f} 0 0" contype="0" conaffinity="0"/>'
        for i, tx in enumerate((-4.6, -2.75, -0.90, +0.95, +2.80, +4.65))
    ]
    crane_geoms = [
        '      <geom name="rail_n" type="mesh" mesh="crane_rail" pos="0 -3.96 3.33" contype="0" conaffinity="0"/>',
        '      <geom name="rail_s" type="mesh" mesh="crane_rail" pos="0 +3.96 3.33" contype="0" conaffinity="0"/>',
        '      <geom name="crane_1" type="mesh" mesh="overhead_crane" pos="-0.45 0 3.68" contype="0" conaffinity="0"/>',
        '      <geom name="crane_2" type="mesh" mesh="overhead_crane" pos="+3.10 0 3.68" contype="0" conaffinity="0"/>',
    ]
    lamp_geoms = [
        f'      <geom name="lamp_{i}" type="mesh" mesh="highbay_lamp" pos="{lx:.2f} {ly:.2f} 4.25" contype="0" conaffinity="0"/>'
        for i, (lx, ly) in enumerate([(-2.2, -1.65), (0.0, -1.65), (2.2, -1.65), (-2.2, 1.65), (0.0, 1.65), (2.2, 1.65)])
    ]
    hall_xml = f"""<mujoco model="factory_hall">
  <asset>
    <mesh name="factory_floor" file="factory_floor.obj"/>
    <mesh name="factory_dado" file="factory_dado.obj"/>
    <mesh name="factory_walls" file="factory_walls.obj"/>
    <mesh name="factory_roof" file="factory_roof.obj"/>
    <mesh name="roof_skylights" file="roof_skylights.obj"/>
    <mesh name="factory_truss" file="factory_truss.obj"/>
    <mesh name="steel_column" file="steel_column.obj"/>
    <mesh name="crane_rail" file="crane_rail.obj"/>
    <mesh name="overhead_crane" file="overhead_crane.obj"/>
    <mesh name="highbay_lamp" file="highbay_lamp.obj"/>
  </asset>
  <worldbody>
    <body name="hall">
      <geom name="floor_vis" type="mesh" mesh="factory_floor" contype="0" conaffinity="0"/>
      <geom name="dado_vis" type="mesh" mesh="factory_dado" contype="0" conaffinity="0"/>
      <geom name="walls_vis" type="mesh" mesh="factory_walls" contype="0" conaffinity="0"/>
      <geom name="roof_vis" type="mesh" mesh="factory_roof" contype="0" conaffinity="0"/>
      <geom name="skylight_vis" type="mesh" mesh="roof_skylights" contype="0" conaffinity="0"/>
{chr(10).join(col_geoms)}
{chr(10).join(truss_geoms)}
{chr(10).join(crane_geoms)}
{chr(10).join(lamp_geoms)}
    </body>
  </worldbody>
</mujoco>"""
    p_hall = _write_pack(packs_dir / "factory_hall", "factory-hall", hall_xml, hall_meshes)
    _write_look(
        look_dir, "factory_hall",
        {
            "epoxy_floor": _pbr("Derived CC0 concrete_floor_worn_001 foundry concrete + green epoxy walkways + yellow lanes", "epoxy_floor", "mesh", metallic=0.0, roughness=1.0),
            "brick_dado": _pbr("Poly Haven CC0 factory_brick lower industrial wall dado", "brick", "mesh", base_color=[0.78, 0.62, 0.52], metallic=0.0, roughness=0.88),
            "corrugated_wall": _pbr("Poly Haven CC0 corrugated_iron_02 upper hall cladding", "galv", "mesh", base_color=[0.66, 0.64, 0.60], metallic=0.45, roughness=0.58),
            "structural_steel": _pbr("Poly Haven CC0 metal_plate_02 structural steel trusses & columns", "steel", "mesh", base_color=[0.30, 0.33, 0.36], metallic=0.82, roughness=0.46),
            "crane_orange": {"source": "Industrial safety orange overhead bridge crane enamel", "base_color": [0.90, 0.36, 0.06], "metallic": 0.22, "roughness": 0.38},
            "skylight_glow": {"source": "Sunlit frosted industrial roof skylight & clerestory glazing", "base_color": [1.0, 0.98, 0.92], "metallic": 0.0, "roughness": 0.18},
            "lamp_body": {"source": "Brushed aluminum high-bay luminaire", "base_color": [0.78, 0.80, 0.84], "metallic": 0.55, "roughness": 0.35},
        },
        [
            {"geoms": "floor_vis", "material": "epoxy_floor"},
            {"geoms": "dado_vis", "material": "brick_dado"},
            {"geoms": "walls_vis", "material": "corrugated_wall"},
            {"geoms": "roof_vis", "material": "corrugated_wall"},
            {"geoms": "skylight_vis", "material": "skylight_glow"},
            {"geoms": "col_*", "material": "structural_steel"},
            {"geoms": "truss_*", "material": "structural_steel"},
            {"geoms": "rail_*", "material": "structural_steel"},
            {"geoms": "crane_*", "material": "crane_orange"},
            {"geoms": "lamp_*", "material": "lamp_body"},
        ],
    )

    # ---- 2. Workbenches, Risers, Trays, Bins & Factory Floor Props (exact BENCH_Z = 0.850 m!) ----
    bench_meshes: list[Path] = [
        mesh_dir / "robot_riser.obj",
        mesh_dir / "sorting_bin.obj",
        mesh_dir / "pcb_fixture.obj",
        mesh_dir / "esd_mat.obj",
        mesh_dir / "speedcube.obj",
        mesh_dir / "embroidery_hoop.obj",
        mesh_dir / "hoop_stand.obj",
        mesh_dir / "thread_spool.obj",
        mesh_dir / "safety_curtain.obj",
        mesh_dir / "safety_guardrail.obj",
        mesh_dir / "steel_stock_bundle.obj",
        mesh_dir / "workcell_fixture.obj",
    ]
    bench_assets = [
        '    <mesh name="robot_riser" file="robot_riser.obj"/>',
        '    <mesh name="sorting_bin" file="sorting_bin.obj"/>',
        '    <mesh name="pcb_fixture" file="pcb_fixture.obj"/>',
        '    <mesh name="esd_mat" file="esd_mat.obj"/>',
        '    <mesh name="speedcube" file="speedcube.obj"/>',
        '    <mesh name="embroidery_hoop" file="embroidery_hoop.obj"/>',
        '    <mesh name="hoop_stand" file="hoop_stand.obj"/>',
        '    <mesh name="thread_spool" file="thread_spool.obj"/>',
        '    <mesh name="safety_curtain" file="safety_curtain.obj"/>',
        '    <mesh name="safety_guardrail" file="safety_guardrail.obj"/>',
        '    <mesh name="steel_stock_bundle" file="steel_stock_bundle.obj"/>',
        '    <mesh name="workcell_fixture" file="workcell_fixture.obj"/>',
    ]
    bench_mats = {
        "cnc_al": {"source": "Machined anodized aluminum riser/fixture", "base_color": [0.76, 0.78, 0.82], "metallic": 0.88, "roughness": 0.28},
        "bin_blue": {"source": "Anodized industrial blue sorting bin", "base_color": [0.16, 0.34, 0.56], "metallic": 0.45, "roughness": 0.38},
        "esd_rubber": {"source": "Matte ESD blue bench mat", "base_color": [0.14, 0.32, 0.48], "metallic": 0.0, "roughness": 0.78},
        "cube_body": {"source": "Sculpted 3x3 speedcube ABS body", "base_color": [0.14, 0.48, 0.24], "metallic": 0.0, "roughness": 0.32},
        "beechwood": _pbr("Poly Haven CC0 plywood warm beechwood embroidery hoop", "beechwood", "mesh", base_color=[0.88, 0.76, 0.58], metallic=0.0, roughness=0.58),
        "stand_steel": {"source": "Dark anodized steel hoop clamp stand", "base_color": [0.22, 0.24, 0.28], "metallic": 0.80, "roughness": 0.36},
        "floss_red": {"source": "Crimson cotton embroidery floss spool", "base_color": [0.78, 0.14, 0.22], "metallic": 0.0, "roughness": 0.82},
        "fallback_bench": _pbr("Butcher-block steel workbench fallback", "plywood", "mesh", metallic=0.0, roughness=0.65),
        "safety_yellow": {"source": "Industrial safety yellow welding curtain & barrier enamel", "base_color": [0.94, 0.74, 0.08], "metallic": 0.08, "roughness": 0.34},
        "stock_steel": _pbr("Poly Haven CC0 metal_plate_02 brushed steel pipe stock", "steel", "mesh", base_color=[0.66, 0.68, 0.71], metallic=0.88, roughness=0.34),
    }
    bench_assign = [
        {"geoms": "riser_*", "material": "cnc_al"},
        {"geoms": "bin_*", "material": "bin_blue"},
        {"geoms": "pcb_fix_*", "material": "cnc_al"},
        {"geoms": "esd_mat_*", "material": "esd_rubber"},
        {"geoms": "speedcube_*", "material": "cube_body"},
        {"geoms": "hoop_vis", "material": "beechwood"},
        {"geoms": "hoop_stand_vis", "material": "stand_steel"},
        {"geoms": "spool_vis", "material": "floss_red"},
        {"geoms": "curtain_*", "material": "safety_yellow"},
        {"geoms": "guardrail_*", "material": "safety_yellow"},
        {"geoms": "stock_*", "material": "stock_steel"},
        {"geoms": "wc_fix_*", "material": "cnc_al"},
    ]

    if use_lib:
        # Scale all 4 visually inspected Apache-2.0 workbenches to exact height BENCH_Z = 0.850 m!
        bw_obj, lib_mat = _stage_lib_scaled("lib_bench_wood", "bench_wood_std", (1.48, 0.72, BENCH_Z))
        bl_obj, _ = _stage_lib_scaled("lib_bench_lab", "bench_lab_std", (1.48, 0.72, BENCH_Z))
        be_obj, _ = _stage_lib_scaled("lib_bench_esd", "bench_esd_std", (1.48, 0.72, BENCH_Z))
        br_obj, _ = _stage_lib_scaled("lib_bench_red", "bench_red_std", (1.42, 0.70, BENCH_Z))
        bw2_obj, _ = _stage_lib_scaled("lib_bench_wood", "bench_s2_wide", (1.56, 0.72, BENCH_Z))
        be4_obj, _ = _stage_lib_scaled("lib_bench_esd", "bench_s4_wide", (1.62, 0.72, BENCH_Z))
        tray_obj, _ = _stage_lib_scaled("lib_parts_tray", "parts_tray_std", (0.20, 0.16, 0.018))
        extra_lib_objs: list[Path] = []
        for alias, target in [
            ("lib_toolbox", (0.42, 0.22, 0.22)),
            ("lib_caliper", (0.24, 0.09, 0.018)),
            ("lib_shop_stool", (0.42, 0.42, 0.56)),
            ("lib_wall_cabinet", (0.95, 0.36, 0.72)),
            ("lib_base_cabinet", (0.95, 0.52, 0.86)),
            ("lib_black_crate", (0.52, 0.38, 0.30)),
            ("lib_junction_box", (0.34, 0.18, 0.42)),
            ("lib_pallet", (1.20, 0.86, 0.145)),
            ("lib_tool_cart", (0.78, 0.46, 0.88)),
            ("lib_tool_chest", (0.86, 0.50, 1.02)),
            ("lib_cnc", (1.65, 1.35, 2.05)),
            ("lib_lathe", (1.70, 0.85, 1.38)),
            ("lib_drill_press", (0.56, 0.68, 1.72)),
            ("lib_welding_cart", (0.72, 0.52, 1.08)),
            ("lib_steel_drum", (0.58, 0.58, 0.88)),
            ("lib_cable_reel", (0.68, 0.68, 0.52)),
            ("lib_cable_tray", (1.60, 0.26, 0.09)),
            ("lib_parts_bin", (0.16, 0.22, 0.11)),
            ("lib_heavy_shelf", (1.45, 0.55, 2.15)),
            ("lib_bench_vise", (0.24, 0.15, 0.15)),
            ("lib_wrench", (0.24, 0.06, 0.022)),
            ("lib_multimeter", (0.11, 0.18, 0.048)),
            ("lib_screwdriver", (0.22, 0.032, 0.032)),
            ("lib_barrier_fence", (1.50, 0.12, 1.05)),
            ("lib_conveyor", (1.65, 0.68, 0.82)),
        ]:
            obj_i, _ = _stage_lib_scaled(alias, alias, target)
            extra_lib_objs.append(obj_i)
        for obj_p in (bw_obj, bl_obj, be_obj, br_obj, bw2_obj, be4_obj, tray_obj, *extra_lib_objs):
            bench_meshes.append(obj_p)
            bench_assets.append(f'    <mesh name="{obj_p.stem}" file="{obj_p.name}"/>')
        bench_mats["lib_atlas"] = lib_mat
        bench_assign.append({"geoms": "lib_*", "material": "lib_atlas"})
        bmesh_names = {
            "1a": "bench_wood_std", "1b": "bench_esd_std", "1c": "bench_lab_std",
            "2": "bench_s2_wide", "3": "bench_red_std", "4": "bench_s4_wide",
        }
    else:
        bench_meshes.append(mesh_dir / "fallback_bench.obj")
        bench_assets.append('    <mesh name="fallback_bench" file="fallback_bench.obj"/>')
        bench_assign.append({"geoms": "lib_bench_*", "material": "fallback_bench"})
        bmesh_names = {k: "fallback_bench" for k in ("1a", "1b", "1c", "2", "3", "4")}

    bench_geoms: list[str] = []
    # Six workbenches (visual mesh + exact flat group="3" top collider at z = BENCH_Z!)
    bench_placements = [
        ("1a", BAYS_S1["allegro"]["bench_xy"], (0.74, 0.36)),
        ("1b", BAYS_S1["shadow"]["bench_xy"],  (0.74, 0.36)),
        ("1c", BAYS_S1["xarm"]["bench_xy"],    (0.74, 0.36)),
        ("2",  STATION_2["bench_xy"],          (0.78, 0.36)),
        ("3",  STATION_3["bench_xy"],          (0.71, 0.35)),
        ("4",  STATION_4["bench_xy"],          (0.81, 0.36)),
    ]
    for bid, (bx, by), (hx, hy) in bench_placements:
        bench_geoms.append(f'      <geom name="lib_bench_{bid}" type="mesh" mesh="{bmesh_names[bid]}" pos="{bx:.3f} {by:.3f} 0" contype="0" conaffinity="0"/>')
        bench_geoms.append(f'      <geom name="bench_col_{bid}" type="box" pos="{bx:.3f} {by:.3f} {BENCH_Z - 0.025:.4f}" size="{hx:.3f} {hy:.3f} 0.025" group="3" friction="1.0 0.01 0.001"/>')

    # CNC robot risers (flush at z = BENCH_Z .. BENCH_Z + RISER_H)
    for rname, rpos in [
        ("1a", BAYS_S1["allegro"]["base"]),
        ("1b", BAYS_S1["shadow"]["base"]),
        ("1c", BAYS_S1["xarm"]["base"]),
        ("2l", STATION_2["base_left"]),
        ("2r", STATION_2["base_right"]),
        ("3",  STATION_3["base"]),
        ("4t", STATION_4["top_base"]),
        ("4b", STATION_4["bot_base"]),
    ]:
        bench_geoms.append(f'      <geom name="riser_{rname}" type="mesh" mesh="robot_riser" pos="{rpos[0]:.3f} {rpos[1]:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')

    # Station 1 trays & sorting bins / PCB fixture (exact floor colliders matching visual floors!)
    for key, bin_mesh, bin_prefix in [
        ("allegro", "sorting_bin", "bin_1a"),
        ("shadow",  "pcb_fixture", "pcb_fix_1b"),
        ("xarm",    "sorting_bin", "bin_1c"),
    ]:
        tp = BAYS_S1[key]["tray"]
        bp = BAYS_S1[key]["bin"]
        if use_lib:
            bench_geoms.append(f'      <geom name="lib_tray_{key}" type="mesh" mesh="parts_tray_std" pos="{tp[0]:.3f} {tp[1]:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')
        bench_geoms.append(f'      <geom name="tray_col_{key}" type="box" pos="{tp[0]:.3f} {tp[1]:.3f} {BENCH_Z + TRAY_FLOOR_H * 0.5:.4f}" size="0.090 0.072 {TRAY_FLOOR_H * 0.5:.4f}" group="3" friction="1.2 0.01 0.001"/>')
        bench_geoms.append(f'      <geom name="{bin_prefix}" type="mesh" mesh="{bin_mesh}" pos="{bp[0]:.3f} {bp[1]:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')
        bench_geoms.append(f'      <geom name="bin_col_{key}" type="box" pos="{bp[0]:.3f} {bp[1]:.3f} {BENCH_Z + BIN_FLOOR_H * 0.5:.4f}" size="0.075 0.065 {BIN_FLOOR_H * 0.5:.4f}" group="3" friction="1.2 0.01 0.001"/>')

    # Station 3 ESD mat + beveled speedcube (display workstation)
    mp = STATION_3["mat"]
    cp = STATION_3["cube"]
    bench_geoms.append(f'      <geom name="esd_mat_s3" type="mesh" mesh="esd_mat" pos="{mp[0]:.3f} {mp[1]:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')
    bench_geoms.append(f'      <geom name="speedcube_s3" type="mesh" mesh="speedcube" pos="{cp[0]:.3f} {cp[1]:.3f} {cp[2]:.4f}" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>')

    # Station 4 turned beechwood hoop + tabletop clamp stand + crimson spool
    hx, hy = STATION_4["hoop_xy"]
    hz = STATION_4["hoop_z"]
    bench_geoms.append(f'      <geom name="hoop_vis" type="mesh" mesh="embroidery_hoop" pos="{hx:.3f} {hy:.3f} {hz:.4f}" contype="0" conaffinity="0"/>')
    bench_geoms.append(f'      <geom name="hoop_stand_vis" type="mesh" mesh="hoop_stand" pos="{hx:.3f} {hy:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')
    bench_geoms.append(f'      <geom name="spool_vis" type="mesh" mesh="thread_spool" pos="{hx - 0.28:.3f} {hy + 0.16:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>')

    # Dense foundry work-cell fixtures, yellow welding screens, safety guardrails & stacked steel pipe stock!
    bench_geoms.extend([
        # Yellow safety welding curtains framing the foundry machinery & welding bays (matching reference!)
        '      <geom name="curtain_e1" type="mesh" mesh="safety_curtain" pos="4.05 -2.75 0" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',
        '      <geom name="curtain_e2" type="mesh" mesh="safety_curtain" pos="4.05 +2.75 0" quat="0.9659 0 0 -0.2588" contype="0" conaffinity="0"/>',
        '      <geom name="curtain_w1" type="mesh" mesh="safety_curtain" pos="-4.10 -3.25 0" quat="0.9239 0 0 -0.3827" contype="0" conaffinity="0"/>',
        # Yellow safety guardrails framing the central green epoxy aisle & work cells
        '      <geom name="guardrail_nw" type="mesh" mesh="safety_guardrail" pos="-3.15 -0.86 0" contype="0" conaffinity="0"/>',
        '      <geom name="guardrail_sw" type="mesh" mesh="safety_guardrail" pos="-3.15 +0.86 0" contype="0" conaffinity="0"/>',
        '      <geom name="guardrail_ne" type="mesh" mesh="safety_guardrail" pos="3.18 -0.86 0" contype="0" conaffinity="0"/>',
        '      <geom name="guardrail_se" type="mesh" mesh="safety_guardrail" pos="3.18 +0.86 0" contype="0" conaffinity="0"/>',
        # Stacked brushed-steel pipe & bar stock bundles resting FLUSH on wooden pallets (z=0.145m pallet top!)
        '      <geom name="stock_e1" type="mesh" mesh="steel_stock_bundle" pos="3.52 -1.78 0.145" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
        '      <geom name="stock_e2" type="mesh" mesh="steel_stock_bundle" pos="3.52 +1.78 0.145" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
        '      <geom name="stock_w1" type="mesh" mesh="steel_stock_bundle" pos="-3.88 -2.35 0.145" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
        # Side-lane pallets of steel pipe stock visible along north & south walkways (clear of benches & shelves!)
        '      <geom name="stock_ln1" type="mesh" mesh="steel_stock_bundle" pos="-1.75 -2.92 0.145" contype="0" conaffinity="0"/>',
        '      <geom name="stock_ls1" type="mesh" mesh="steel_stock_bundle" pos="+1.75 +2.92 0.145" contype="0" conaffinity="0"/>',
        # Work-cell dark anodized extrusion rear tool/cable rails (strictly behind benches, clear of all robots!)
        f'      <geom name="wc_fix_1a" type="mesh" mesh="workcell_fixture" pos="-1.75 {NORTH_Y - 0.34:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
        f'      <geom name="wc_fix_1b" type="mesh" mesh="workcell_fixture" pos="0.00 {NORTH_Y - 0.34:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
        f'      <geom name="wc_fix_1c" type="mesh" mesh="workcell_fixture" pos="1.75 {NORTH_Y - 0.34:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
        f'      <geom name="wc_fix_s2" type="mesh" mesh="workcell_fixture" pos="-1.75 {SOUTH_Y + 0.34:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
        f'      <geom name="wc_fix_s3" type="mesh" mesh="workcell_fixture" pos="0.00 {SOUTH_Y + 0.34:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
    ])

    # Dense ARS asset library factory props (30 permissive models: machinery, pallets, stocked shelves, tool carts, bins, tools, cable trays!)
    if use_lib:
        _zt1 = 0.2190
        _zt2 = 1.1840
        bench_geoms.extend([
            # ---- Benchtop work-cell dressing (strictly inside benchtops & >=15 cm clear of robot sweeps!) ----
            # Bay 1A (Allegro): bench vise + stackable parts bins + wrench + screwdriver
            f'      <geom name="lib_vise_1a" type="mesh" mesh="lib_bench_vise" pos="-2.30 {NORTH_Y - 0.18:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 0.3827" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_1a1" type="mesh" mesh="lib_parts_bin" pos="-1.20 {NORTH_Y - 0.21:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_1a2" type="mesh" mesh="lib_parts_bin" pos="-1.20 {NORTH_Y + 0.03:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_wr_1a" type="mesh" mesh="lib_wrench" pos="-2.22 {NORTH_Y + 0.18:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sd_1a" type="mesh" mesh="lib_screwdriver" pos="-2.08 {NORTH_Y + 0.22:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 -0.3827" contype="0" conaffinity="0"/>',
            # Bay 1B (Shadow E): digital caliper + multimeter + parts bins + screwdriver + wrench
            f'      <geom name="lib_cal_1b" type="mesh" mesh="lib_caliper" pos="0.54 {NORTH_Y - 0.18:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 0.3827" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_mm_1b" type="mesh" mesh="lib_multimeter" pos="-0.56 {NORTH_Y - 0.18:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 -0.2588" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_1b1" type="mesh" mesh="lib_parts_bin" pos="-0.58 {NORTH_Y + 0.16:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_1b2" type="mesh" mesh="lib_parts_bin" pos="0.56 {NORTH_Y + 0.16:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sd_1b" type="mesh" mesh="lib_screwdriver" pos="0.40 {NORTH_Y + 0.20:.3f} {BENCH_Z:.4f}" quat="0.866 0 0 0.5" contype="0" conaffinity="0"/>',
            # Bay 1C (xArm7): parts bins + toolbox + wrench + caliper
            f'      <geom name="lib_pbin_1c1" type="mesh" mesh="lib_parts_bin" pos="1.18 {NORTH_Y - 0.20:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_1c2" type="mesh" mesh="lib_parts_bin" pos="1.18 {NORTH_Y + 0.04:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_tb_1c" type="mesh" mesh="lib_toolbox" pos="2.24 {NORTH_Y - 0.16:.3f} {BENCH_Z:.4f}" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_wr_1c" type="mesh" mesh="lib_wrench" pos="2.22 {NORTH_Y + 0.18:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 -0.2588" contype="0" conaffinity="0"/>',
            # Station 2 (Bottle cap): flush inside bench corners, well clear of Sharpa sweep!
            f'      <geom name="lib_vise_s2" type="mesh" mesh="lib_bench_vise" pos="-1.97 {SOUTH_Y + 0.27:.3f} {BENCH_Z:.4f}" quat="0.7071 0 0 -0.7071" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_s2" type="mesh" mesh="lib_parts_bin" pos="-1.70 {SOUTH_Y + 0.26:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_mm_s2" type="mesh" mesh="lib_multimeter" pos="-1.30 {SOUTH_Y - 0.25:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_wr_s2" type="mesh" mesh="lib_wrench" pos="-2.42 {SOUTH_Y - 0.24:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 0.3827" contype="0" conaffinity="0"/>',
            # Station 3 (Rubik): toolbox + multimeter + caliper + parts bins
            f'      <geom name="lib_tb_s3" type="mesh" mesh="lib_toolbox" pos="0.48 {SOUTH_Y + 0.16:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 -0.3827" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_mm_s3" type="mesh" mesh="lib_multimeter" pos="-0.52 {SOUTH_Y + 0.16:.3f} {BENCH_Z:.4f}" quat="0.9239 0 0 0.3827" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_cal_s3" type="mesh" mesh="lib_caliper" pos="-0.48 {SOUTH_Y - 0.16:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 -0.2588" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_pbin_s3" type="mesh" mesh="lib_parts_bin" pos="0.54 {SOUTH_Y - 0.18:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            # Station 4 (Embroidery): parts bins & screwdriver on far corners (well clear of both arms!)
            f'      <geom name="lib_pbin_s4" type="mesh" mesh="lib_parts_bin" pos="2.34 {SOUTH_Y - 0.22:.3f} {BENCH_Z:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sd_s4" type="mesh" mesh="lib_screwdriver" pos="1.22 {SOUTH_Y - 0.22:.3f} {BENCH_Z:.4f}" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',

            # ---- Rolling Tool Carts & Mechanic Tool Chests beside work cells ----
            '      <geom name="lib_cart_nw" type="mesh" mesh="lib_tool_cart" pos="-2.88 -1.55 0" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_cart_ne" type="mesh" mesh="lib_tool_cart" pos="2.88 -1.55 0" quat="0.7071 0 0 -0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_chest_sw" type="mesh" mesh="lib_tool_chest" pos="-2.90 +1.55 0" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_chest_s" type="mesh" mesh="lib_tool_chest" pos="-0.88 +2.85 0" quat="0 0 0 1" contype="0" conaffinity="0"/>',
            '      <geom name="lib_cart_se" type="mesh" mesh="lib_tool_cart" pos="2.88 +2.80 0" quat="0.9659 0 0 -0.2588" contype="0" conaffinity="0"/>',

            # ---- East Background Machinery Bay (CNC, lathe, drill press, conveyor, welding cart — ZERO overlap!) ----
            '      <geom name="lib_cnc_e" type="mesh" mesh="lib_cnc" pos="5.10 -2.65 0" quat="0.7071 0 0 -0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_lathe_e" type="mesh" mesh="lib_lathe" pos="5.05 +2.70 0" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_drill_e" type="mesh" mesh="lib_drill_press" pos="5.20 +1.15 0" quat="0.7071 0 0 0.7071" contype="0" conaffinity="0"/>',
            '      <geom name="lib_conv_e" type="mesh" mesh="lib_conveyor" pos="4.95 -0.95 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_weld_e" type="mesh" mesh="lib_welding_cart" pos="4.40 -3.55 0" quat="0.9239 0 0 -0.3827" contype="0" conaffinity="0"/>',

            # ---- Wooden Pallets (carrying steel pipe stock bundles & stacked crates, prominently visible!) ----
            '      <geom name="lib_pal_e1" type="mesh" mesh="lib_pallet" pos="3.52 -1.78 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_pal_e2" type="mesh" mesh="lib_pallet" pos="3.52 +1.78 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_pal_w1" type="mesh" mesh="lib_pallet" pos="-3.88 -2.35 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_pal_w2" type="mesh" mesh="lib_pallet" pos="-3.88 +2.45 0" contype="0" conaffinity="0"/>',
            # Side-lane pallets carrying steel stock & stacked crates + side-lane parts rack (matching reference!)
            '      <geom name="lib_pal_ln1" type="mesh" mesh="lib_pallet" pos="-1.75 -2.92 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_pal_ls1" type="mesh" mesh="lib_pallet" pos="+1.75 +2.92 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_pal_ln2" type="mesh" mesh="lib_pallet" pos="+1.75 -2.95 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_ln1" type="mesh" mesh="lib_black_crate" pos="+1.48 -2.95 0.145" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_ln2" type="mesh" mesh="lib_black_crate" pos="+2.04 -2.95 0.145" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_ln3" type="mesh" mesh="lib_black_crate" pos="+1.76 -2.95 0.445" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',
            # Additional stocked parts rack along the mid-south side wall (x=-0.65, y=+3.95, between s1 & s2!)
            '      <geom name="lib_shelf_s_mid" type="mesh" mesh="lib_heavy_shelf" pos="-0.60 +3.95 0" quat="0 0 0 1" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_sm1" type="mesh" mesh="lib_black_crate" pos="-0.90 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_sm2" type="mesh" mesh="lib_toolbox" pos="-0.30 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_sm3" type="mesh" mesh="lib_parts_bin" pos="-0.85 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_sm4" type="mesh" mesh="lib_parts_bin" pos="-0.60 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_sm5" type="mesh" mesh="lib_parts_bin" pos="-0.35 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_p1" type="mesh" mesh="lib_black_crate" pos="-3.88 +2.22 0.145" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_p2" type="mesh" mesh="lib_black_crate" pos="-3.88 +2.66 0.145" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_p3" type="mesh" mesh="lib_black_crate" pos="-3.88 +2.44 0.445" quat="0.9659 0 0 0.2588" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_e1" type="mesh" mesh="lib_black_crate" pos="4.70 -0.95 0.82" contype="0" conaffinity="0"/>',
            '      <geom name="lib_crate_e2" type="mesh" mesh="lib_black_crate" pos="5.28 -0.95 0.82" contype="0" conaffinity="0"/>',

            # ---- Heavy-Duty Steel Shelving Racks STOCKED with crates, toolboxes & parts bins! ----
            '      <geom name="lib_shelf_n1" type="mesh" mesh="lib_heavy_shelf" pos="-2.35 -3.95 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_shelf_n2" type="mesh" mesh="lib_heavy_shelf" pos="+0.95 -3.95 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_shelf_s1" type="mesh" mesh="lib_heavy_shelf" pos="-2.35 +3.95 0" quat="0 0 0 1" contype="0" conaffinity="0"/>',
            '      <geom name="lib_shelf_s2" type="mesh" mesh="lib_heavy_shelf" pos="+1.15 +3.95 0" quat="0 0 0 1" contype="0" conaffinity="0"/>',
            # Stocking items sitting FLUSH on shelf tier 1 & tier 2 decks!
            f'      <geom name="lib_sh_n1a" type="mesh" mesh="lib_black_crate" pos="-2.65 -3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n1b" type="mesh" mesh="lib_black_crate" pos="-2.05 -3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n1c" type="mesh" mesh="lib_toolbox" pos="-2.60 -3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n1d" type="mesh" mesh="lib_parts_bin" pos="-2.15 -3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n1e" type="mesh" mesh="lib_parts_bin" pos="-1.92 -3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n2a" type="mesh" mesh="lib_black_crate" pos="+0.65 -3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n2b" type="mesh" mesh="lib_toolbox" pos="+1.25 -3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n2c" type="mesh" mesh="lib_black_crate" pos="+0.70 -3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_n2d" type="mesh" mesh="lib_parts_bin" pos="+1.22 -3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s1a" type="mesh" mesh="lib_black_crate" pos="-2.65 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s1b" type="mesh" mesh="lib_toolbox" pos="-2.05 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s1c" type="mesh" mesh="lib_black_crate" pos="-2.60 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s1d" type="mesh" mesh="lib_parts_bin" pos="-2.10 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s1e" type="mesh" mesh="lib_parts_bin" pos="-1.88 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s2a" type="mesh" mesh="lib_black_crate" pos="+0.85 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s2b" type="mesh" mesh="lib_black_crate" pos="+1.45 +3.95 {_zt1:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s2c" type="mesh" mesh="lib_toolbox" pos="+0.90 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',
            f'      <geom name="lib_sh_s2d" type="mesh" mesh="lib_parts_bin" pos="+1.40 +3.95 {_zt2:.4f}" contype="0" conaffinity="0"/>',

            # ---- Drums, Cable Reels & Safety Barrier Fences (clear of conveyor & machinery!) ----
            '      <geom name="lib_drum_1" type="mesh" mesh="lib_steel_drum" pos="5.45 -0.05 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_drum_2" type="mesh" mesh="lib_steel_drum" pos="5.45 +0.62 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_drum_3" type="mesh" mesh="lib_steel_drum" pos="-0.65 -3.75 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_drum_4" type="mesh" mesh="lib_steel_drum" pos="-0.02 -3.75 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_reel_1" type="mesh" mesh="lib_cable_reel" pos="-4.85 +3.55 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_reel_2" type="mesh" mesh="lib_cable_reel" pos="3.95 +3.65 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_fence_1" type="mesh" mesh="lib_barrier_fence" pos="4.45 -1.68 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_fence_2" type="mesh" mesh="lib_barrier_fence" pos="4.45 +1.78 0" contype="0" conaffinity="0"/>',

            # ---- Wall-Mounted Overhead Cable Trays (z=2.58m cleanly ABOVE 2.15m shelves!), Junction Boxes & Stools ----
            '      <geom name="lib_ctray_n1" type="mesh" mesh="lib_cable_tray" pos="-2.2 -4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_ctray_n2" type="mesh" mesh="lib_cable_tray" pos="-0.4 -4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_ctray_n3" type="mesh" mesh="lib_cable_tray" pos="+1.4 -4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_ctray_s1" type="mesh" mesh="lib_cable_tray" pos="-2.2 +4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_ctray_s2" type="mesh" mesh="lib_cable_tray" pos="-0.4 +4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_ctray_s3" type="mesh" mesh="lib_cable_tray" pos="+1.4 +4.22 2.58" contype="0" conaffinity="0"/>',
            '      <geom name="lib_stool_1" type="mesh" mesh="lib_shop_stool" pos="-0.92 -0.96 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_stool_2" type="mesh" mesh="lib_shop_stool" pos="0.92 +0.96 0" contype="0" conaffinity="0"/>',
            '      <geom name="lib_jb_1" type="mesh" mesh="lib_junction_box" pos="-3.45 -4.26 1.55" contype="0" conaffinity="0"/>',
            '      <geom name="lib_jb_2" type="mesh" mesh="lib_junction_box" pos="2.55 -4.26 1.55" contype="0" conaffinity="0"/>',
            '      <geom name="lib_jb_3" type="mesh" mesh="lib_junction_box" pos="-3.45 +4.26 1.55" quat="0 0 0 1" contype="0" conaffinity="0"/>',
            '      <geom name="lib_jb_4" type="mesh" mesh="lib_junction_box" pos="2.55 +4.26 1.55" quat="0 0 0 1" contype="0" conaffinity="0"/>',
        ])

    benches_xml = f"""<mujoco model="factory_benches">
  <asset>
{chr(10).join(bench_assets)}
  </asset>
  <worldbody>
    <body name="benches">
{chr(10).join(bench_geoms)}
    </body>
  </worldbody>
</mujoco>"""
    p_benches = _write_pack(packs_dir / "factory_benches", "factory-benches", benches_xml, bench_meshes)
    _write_look(look_dir, "factory_benches", bench_mats, bench_assign)

    # ---- 3. Active Dynamic Parts (Station 1: nut, relay, bolt; Station 2: bottle + threaded cap) ----
    nut_xml = """<mujoco model="hex_nut">
  <asset><mesh name="hex_nut" file="hex_nut.obj"/></asset>
  <worldbody><body name="base"><freejoint name="root"/>
    <geom name="vis" type="mesh" mesh="hex_nut" contype="0" conaffinity="0"/>
    <geom name="body_c" type="cylinder" pos="0 0 0.015" size="0.018 0.015" mass="0.032" group="3" friction="1.4 0.01 0.001" condim="4"/>
  </body></worldbody>
</mujoco>"""
    p_nut = _write_pack(packs_dir / "part_nut", "part-nut", nut_xml, [mesh_dir / "hex_nut.obj"])
    _write_look(look_dir, "part_nut", {"brass": {"source": "Machined brass hex collar", "base_color": [0.82, 0.64, 0.24], "metallic": 0.92, "roughness": 0.26}}, [{"geoms": "vis", "material": "brass"}])

    relay_xml = """<mujoco model="elec_relay">
  <asset><mesh name="elec_relay" file="elec_relay.obj"/></asset>
  <worldbody><body name="base"><freejoint name="root"/>
    <geom name="vis" type="mesh" mesh="elec_relay" contype="0" conaffinity="0"/>
    <geom name="body_c" type="box" pos="0 0 0.020" size="0.020 0.017 0.020" mass="0.028" group="3" friction="1.8 0.015 0.002" condim="4"/>
  </body></worldbody>
</mujoco>"""
    p_relay = _write_pack(packs_dir / "part_relay", "part-relay", relay_xml, [mesh_dir / "elec_relay.obj"])
    _write_look(look_dir, "part_relay", {"relay_blue": {"source": "Industrial relay housing polycarbonate", "base_color": [0.14, 0.42, 0.78], "metallic": 0.08, "roughness": 0.34}}, [{"geoms": "vis", "material": "relay_blue"}])

    bolt_xml = """<mujoco model="socket_bolt">
  <asset><mesh name="socket_bolt" file="socket_bolt.obj"/></asset>
  <worldbody><body name="base"><freejoint name="root"/>
    <geom name="vis" type="mesh" mesh="socket_bolt" contype="0" conaffinity="0"/>
    <geom name="body_c" type="cylinder" pos="0 0 0.018" size="0.012 0.018" mass="0.025" group="3" friction="1.4 0.01 0.001" condim="4"/>
  </body></worldbody>
</mujoco>"""
    p_bolt = _write_pack(packs_dir / "part_bolt", "part-bolt", bolt_xml, [mesh_dir / "socket_bolt.obj"])
    _write_look(look_dir, "part_bolt", {"stainless": {"source": "Machined stainless socket bolt", "base_color": [0.78, 0.80, 0.84], "metallic": 0.94, "roughness": 0.22}}, [{"geoms": "vis", "material": "stainless"}])

    # Station 2: free round 500 mL reagent bottle standing on the bench + 36 mm knurled cap
    bottle_xml = f"""<mujoco model="reagent_bottle">
  <asset><mesh name="reagent_bottle" file="reagent_bottle.obj"/></asset>
  <worldbody><body name="base"><freejoint name="root"/>
    <geom name="vis" type="mesh" mesh="reagent_bottle" contype="0" conaffinity="0"/>
    <geom name="body_c" type="cylinder" pos="0 0 0.064" size="{STATION_2['bottle_body_r']:.4f} 0.064" mass="0.48" group="3" friction="1.2 0.01 0.001" condim="4"/>
    <geom name="shoulder_c" type="cylinder" pos="0 0 0.142" size="0.024 0.014" mass="0.03" group="3" friction="1.0 0.01 0.001" condim="4"/>
    <geom name="neck_c" type="cylinder" pos="0 0 0.167" size="{STATION_2['bottle_neck_r']:.4f} 0.011" mass="0.01" group="3" priority="1" friction="0.22 0.002 0.0001" condim="3"/>
  </body></worldbody>
</mujoco>"""
    p_bottle = _write_pack(packs_dir / "reagent_bottle", "reagent-bottle", bottle_xml, [mesh_dir / "reagent_bottle.obj"])
    _write_look(look_dir, "reagent_bottle", {"amber_lab": {"source": "Amber borosilicate 500 mL reagent bottle", "base_color": [0.68, 0.40, 0.16], "metallic": 0.05, "roughness": 0.16}}, [{"geoms": "vis", "material": "amber_lab"}])

    cap_xml = f"""<mujoco model="bottle_cap">
  <asset><mesh name="bottle_cap" file="bottle_cap.obj"/></asset>
  <worldbody><body name="body"><freejoint name="root"/>
    <geom name="vis" type="mesh" mesh="bottle_cap" contype="0" conaffinity="0"/>
    <geom name="top_c" type="cylinder" pos="0 0 0.00675" size="0.0176 0.00125" mass="0.0023" group="3" friction="2.0 0.02 0.002" condim="6"/>
{_ring_boxes("skirt", 12, STATION_2["cap_inner_r"], STATION_2["cap_outer_r"], STATION_2["cap_skirt_lo"], STATION_2["cap_skirt_hi"], 0.0042, friction="2.0 0.02 0.002")}
  </body></worldbody>
</mujoco>"""
    p_cap = _write_pack(packs_dir / "bottle_cap", "bottle-cap", cap_xml, [mesh_dir / "bottle_cap.obj"])
    _write_look(look_dir, "bottle_cap", {"crimson_cap": {"source": "Knurled 36 mm crimson polypropylene screw cap", "base_color": [0.76, 0.14, 0.16], "metallic": 0.0, "roughness": 0.36}}, [{"geoms": "vis", "material": "crimson_cap"}])

    # ---- 4. Shared Lighting, HDRI & Cameras ----
    hdri_path = (repo_root / "content" / "environments" / "empty_warehouse_01_2k.hdr").resolve()
    q_light_down = [0.0, 0.0, 0.0, 1.0]
    q_down = Rotation.from_euler("x", math.pi).as_quat().tolist()
    q_west_face = Rotation.from_euler("y", +math.pi / 2.0).as_quat().tolist()
    lighting = {
        "lights": (
            # 6 warm-daylight vaulted roof skylight panels centered cleanly between trusses (gs-nyx 0.1.12 safe: peak_rgb < 64, zero truss embed!)
            [
                {"type": "area", "position": [lx, ly, 5.20], "quaternion": q_light_down, "shape": "rectangle",
                 "size": 1.55, "size_y": 1.15, "color": [1.0, 0.96, 0.89], "intensity_lm": 650.0, "camera_visible": True}
                for lx in (-3.68, 0.02, 3.72) for ly in (-1.35, +1.35)
            ]
            # 6 work-cell overhead task fill lights illuminating the 6 robot benches crisply without blowing out whites
            + [
                {"type": "area", "position": [lx, ly, 2.85], "quaternion": q_light_down, "shape": "rectangle",
                 "size": 1.10, "size_y": 0.30, "color": [1.0, 0.96, 0.88], "intensity_lm": 185.0, "camera_visible": False}
                for lx, ly in [(-1.75, -1.45), (0.0, -1.45), (1.75, -1.45), (-1.75, 1.45), (0.0, 1.45), (1.75, 1.45)]
            ]
            # Warm under-crane soft bounce lights lifting shadows beneath the twin orange bridge cranes
            + [
                {"type": "area", "position": [lx, 0.0, 3.42], "quaternion": q_light_down, "shape": "rectangle",
                 "size": 1.60, "size_y": 3.40, "color": [1.0, 0.91, 0.76], "intensity_lm": 210.0, "camera_visible": False}
                for lx in (-0.45, +3.10)
            ]
            # East gable sunlit foundry window backlight behind steel mullions (x=6.16, mullions at x=6.06!)
            + [
                {"type": "area", "position": [6.16, 0.0, 2.92], "quaternion": q_west_face, "shape": "rectangle",
                 "size": 2.25, "size_y": 5.30, "color": [1.0, 0.94, 0.83], "intensity_lm": 2200.0, "camera_visible": True}
            ]
        ),
        "environment": {
            "hdr": os.path.relpath(hdri_path, out_dir).replace("\\", "/"),
            "multiplier": 0.70,
            "rotation_deg": 20.0,
        },
        "view": {"tone_mapper": "ACES_1_3", "exposure_ev": -0.50},
    }

    def _cam(cid: str, eye: list[float], target: list[float], fx_scale: float) -> dict:
        return {
            "id": cid, "model": "pinhole", "width": width, "height": height,
            "intrinsics": {"fx": fx_scale * height, "fy": fx_scale * height, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0},
            "mount": {"kind": "world", "position": eye, "quaternion": _cam_quat(np.array(eye), np.array(target))},
        }

    cameras = [
        _cam("main", [-4.85, -0.05, 2.12], [1.60, 0.00, 1.85], 0.66),
        _cam("station1_overview", [-0.30, 0.35, 1.75], [0.0, NORTH_Y, 0.98], 1.05),
        _cam("station2_cap", [-1.52, SOUTH_Y - 0.46, BENCH_Z + 0.27], [-1.81, SOUTH_Y - 0.145, BENCH_Z + 0.125], 1.05),
        _cam("station4_embroidery", [1.75, SOUTH_Y - 0.72, BENCH_Z + 0.42], [1.75, SOUTH_Y, STATION_4["hoop_z"] - 0.02], 1.30),
    ]

    def _rel(target: Path) -> str:
        try:
            return os.path.relpath(target, out_dir).replace("\\", "/")
        except ValueError:
            return target.as_posix()

    def _obj(name: str, mf: Path, pos: list[float]) -> dict:
        return {
            "name": name, "pack": _rel(mf), "pack_sha256": _sha256(mf),
            "source_root": _rel(mf.parent), "position": pos, "quaternion": [0.0, 0.0, 0.0, 1.0],
        }

    def _robot(name: str, rpack_dir: Path, pos: list[float], quat: list[float], init_j: dict[str, float] | None = None,
               source_root: Path | None = None) -> dict:
        mf = rpack_dir / "manifest.json"
        rec = {
            "name": name, "pack": _rel(mf), "pack_sha256": _sha256(mf),
            "source_root": _rel(source_root if source_root is not None else rpack_dir),
            "position": pos, "quaternion": quat,
        }
        if init_j:
            rec["initial_joints"] = init_j
        return rec

    xarm_dir = _resolve_part_pack("ufactory-xarm7", repo_root).resolve()
    menagerie_root = (repo_root / "third_party" / "mujoco_menagerie").resolve()

    # Cap initial world Z along bottle thread
    b_pos = STATION_2["bottle"]
    cap_z = b_pos[2] + STATION_2["mouth_z"] - STATION_2["cap_anchor_z"] - STATION_2["lead"] * STATION_2["init_turns"]

    q_north = [0.0, 0.0, 0.70710678, 0.70710678]  # faces +Y toward central aisle
    q_south = [0.0, 0.0, -0.70710678, 0.70710678]  # faces -Y toward central aisle
    q_east = [0.0, 0.0, 1.0, 0.0]  # UR10e +X (elbow-up)

    # ---- 5. Main Factory Scene (`scene.json`) ----
    scene_doc = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 100,
        "substeps": 4,
        "solver_iterations": 40,
        "ground_height": 0.0,
        "gravity": -9.81,
        "implicit_ground": True,
        "bodies": [],
        "objects": [
            _obj("factory_hall", p_hall, [0.0, 0.0, 0.0]),
            _obj("factory_benches", p_benches, [0.0, 0.0, 0.0]),
            _obj("part_nut", p_nut, BAYS_S1["allegro"]["pick"]),
            _obj("part_relay", p_relay, BAYS_S1["shadow"]["pick"]),
            _obj("part_bolt", p_bolt, BAYS_S1["xarm"]["pick"]),
            _obj("reagent_bottle", p_bottle, b_pos),
            _obj("bottle_cap", p_cap, [b_pos[0], b_pos[1], cap_z]),
        ],
        "robots": [
            _robot("bay1a_allegro", composed["ur5e-allegro-right"], BAYS_S1["allegro"]["base"], q_north,
                   {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.3, "elbow_joint": 2.0, "wrist_1_joint": -2.27, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0}),
            _robot("bay1b_shadow", composed["iiwa14-shadow-e-right"], BAYS_S1["shadow"]["base"], q_north,
                   {"joint1": 0.0, "joint2": 0.45, "joint3": 0.0, "joint4": -1.35, "joint5": 0.0, "joint6": 1.35, "joint7": 0.0}),
            _robot("bay1c_xarm", xarm_dir, BAYS_S1["xarm"]["base"], q_north, source_root=menagerie_root),
            _robot(station2.LEFT, composed["ur10e-sharpa-left"], STATION_2["base_left"], [0.0, 0.0, 0.0, 1.0],
                   dict(zip(station2.ARM, station2.SEED_LEFT))),
            _robot(station2.RIGHT, composed["ur10e-sharpa-right"], STATION_2["base_right"], q_east,
                   dict(zip(station2.ARM, station2.SEED_RIGHT))),
            _robot("st3_wuji", composed["ur5e-wuji-right"], STATION_3["base"], q_south,
                   {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.25, "elbow_joint": 1.90, "wrist_1_joint": -2.22, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0}),
            _robot("st4_top_leap", composed["panda-leap-right"], STATION_4["top_base"], q_east,
                   {"joint2": -0.25, "joint4": -1.65, "joint6": 1.60}),
            _robot("st4_bot_sharpa", composed["ur10e-sharpa-left"], STATION_4["bot_base"], [0.0, 0.0, 0.0, 1.0],
                   {"shoulder_pan_joint": 3.14, "shoulder_lift_joint": -1.35, "elbow_joint": 2.10, "wrist_1_joint": -0.75, "wrist_2_joint": 1.57}),
        ],
        "behavior": {
            "schema": "ars.object-behavior.v1",
            "threads": [{
                "id": "bottle_cap",
                "part": {"body": "bottle_cap/body", "anchor": [0.0, 0.0, STATION_2["cap_anchor_z"]], "axis": [0.0, 0.0, -1.0]},
                "counterpart": {"body": "reagent_bottle/base", "anchor": [0.0, 0.0, STATION_2["mouth_z"]], "axis": [0.0, 0.0, -1.0]},
                "lead": STATION_2["lead"],
                "handedness": "right",
                "turns": STATION_2["turns"],
                "self_locking": True,
                "turn_torque": STATION_2["turn_torque"],
                "capture_turn": STATION_2["capture_turn"],
                "initial_turns": STATION_2["init_turns"],
            }],
        },
        "lighting": lighting,
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
    }
    scene_path = out_dir / "scene.json"
    scene_path.write_text(json.dumps(scene_doc, indent=2) + "\n", encoding="utf-8")

    # ---- 6. Station 4 Embroidery Scene (`scene_embroidery.json`, identical hall + live `cloth_uipc`) ----
    top_init = (embroidery_init_joints or {}).get("st4_top_leap", {"joint2": -0.25, "joint4": -1.65, "joint6": 1.60})
    bot_init = (embroidery_init_joints or {}).get("st4_bot_sharpa", {"shoulder_pan_joint": 3.14, "shoulder_lift_joint": -1.35, "elbow_joint": 2.10, "wrist_1_joint": -0.75, "wrist_2_joint": 1.57})
    needle_mid_z = STATION_4["hoop_z"] + 0.036
    needle_eye0 = [STATION_4["hoop_xy"][0], STATION_4["hoop_xy"][1], needle_mid_z + STATION_4["needle_len"] * 0.5]
    emb_doc = {
        "schema_version": 1,
        "solver": "mujoco",
        "control_hz": 100,
        "substeps": 4,
        "solver_iterations": 30,
        "ground_height": 0.0,
        "gravity": -9.81,
        "implicit_ground": True,
        "bodies": [],
        "objects": [
            _obj("factory_hall", p_hall, [0.0, 0.0, 0.0]),
            _obj("factory_benches", p_benches, [0.0, 0.0, 0.0]),
        ],
        "robots": [
            _robot("st4_top_leap", composed["panda-leap-right"], STATION_4["top_base"], q_east, top_init),
            _robot("st4_bot_sharpa", composed["ur10e-sharpa-left"], STATION_4["bot_base"], [0.0, 0.0, 0.0, 1.0], bot_init),
        ],
        "cloth_uipc": {
            "max_dt": 1.0 / 300.0,
            "d_hat": 8e-5,
            "auto_colliders": False,
            "cloths": [{
                "name": "fabric",
                "radius": 0.048,
                "edge": 0.003,
                "position": [STATION_4["hoop_xy"][0], STATION_4["hoop_xy"][1], STATION_4["hoop_z"]],
                "fabric": "linen",
                "hoop": "world",
                "pretension": 0.015,
                "pierce_force": 0.16,
                "pattern": [[-0.012, 0.0], [0.016, 0.0]],
                "color": [0.92, 0.90, 0.85],
                "back_color": [0.90, 0.88, 0.83],
            }],
            "colliders": [
                {"body": "st4_top_leap/hand__th_ds", "friction": 1.3},
                {"body": "st4_top_leap/hand__if_ds", "friction": 1.3},
                {"body": "st4_bot_sharpa/hand__left_thumb_DP", "friction": 1.8},
                {"body": "st4_bot_sharpa/hand__left_index_DP", "friction": 1.8},
                {"body": "st4_bot_sharpa/hand__left_middle_DP", "friction": 1.8},
            ],
            "needles": [{
                "name": "needle",
                "position": needle_eye0,
                "quaternion": q_down,
                "length": STATION_4["needle_len"],
                "diameter": STATION_4["needle_diam"],
            }],
            "threads": [{
                "name": "floss",
                "needle": "needle",
                "length": 0.30,
                "segments": 96,
                "direction": [-0.6, 0.0, 0.8],
                "knot": 0.0025,
                "color": [0.85, 0.16, 0.28],
            }],
        },
        "lighting": lighting,
        "camera_rig": {"schema": "ars.camera-rig.v1", "cameras": cameras},
    }
    emb_path = out_dir / "scene_embroidery.json"
    emb_path.write_text(json.dumps(emb_doc, indent=2) + "\n", encoding="utf-8")

    # ---- 7. Appearance file (`ars.render-appearance.v2` — read by Nyx for ALL textures & PBR materials!) ----
    def _tex_rule(shapes: str, stem: str, *, base_color: list[float] | None = None, metallic: float = 1.0, roughness: float = 1.0) -> dict:
        return {
            "shapes": shapes,
            "base_color": base_color if base_color is not None else [1.0, 1.0, 1.0],
            "metallic": metallic,
            "roughness": roughness,
            "base_color_texture": {"path": f"textures/{stem}_albedo.jpg", "projection": "mesh"},
            "orm_texture": {"path": f"textures/{stem}_orm.jpg", "projection": "mesh"},
            "normal_texture": {"path": f"textures/{stem}_normal.jpg", "projection": "mesh"},
        }

    app_mats: list[dict] = [
        _tex_rule("factory_hall/*floor_vis*", "epoxy_floor", metallic=0.0, roughness=1.0),
        _tex_rule("factory_hall/*dado_vis*", "brick", base_color=[0.74, 0.54, 0.42], metallic=0.0, roughness=0.86),
        _tex_rule("factory_hall/*walls_vis*", "galv", base_color=[0.56, 0.55, 0.50], metallic=0.45, roughness=0.56),
        _tex_rule("factory_hall/*roof_vis*", "galv", base_color=[0.52, 0.50, 0.46], metallic=0.45, roughness=0.60),
        {"shapes": "factory_hall/*skylight_vis*", "base_color": [1.0, 0.98, 0.92], "metallic": 0.0, "roughness": 0.22},
        _tex_rule("factory_hall/*col_*", "steel", base_color=[0.28, 0.31, 0.35], metallic=0.82, roughness=0.46),
        _tex_rule("factory_hall/*truss_*", "steel", base_color=[0.32, 0.34, 0.36], metallic=0.80, roughness=0.48),
        _tex_rule("factory_hall/*rail_*", "steel", base_color=[0.28, 0.30, 0.34], metallic=0.84, roughness=0.42),
        {"shapes": "factory_hall/*crane_*", "base_color": [0.98, 0.32, 0.02], "metallic": 0.20, "roughness": 0.34},
        {"shapes": "factory_hall/*lamp_*", "base_color": [0.80, 0.82, 0.86], "metallic": 0.55, "roughness": 0.34},
    ]
    if use_lib:
        app_mats.append({
            "shapes": "factory_benches/*lib_*",
            "base_color": [1.0, 1.0, 1.0],
            "metallic": 1.0,
            "roughness": 1.0,
            "base_color_texture": {"path": "textures/library_atlas_diff.jpg", "projection": "mesh"},
            "orm_texture": {"path": "textures/library_atlas_orm.jpg", "projection": "mesh"},
        })
    else:
        app_mats.append(_tex_rule("factory_benches/*lib_bench_*", "plywood", metallic=0.0, roughness=0.65))
    app_mats.extend([
        {"shapes": "factory_benches/*riser_*", "base_color": [0.76, 0.78, 0.82], "metallic": 0.88, "roughness": 0.26},
        {"shapes": "factory_benches/*bin_*", "base_color": [0.16, 0.38, 0.64], "metallic": 0.45, "roughness": 0.36},
        {"shapes": "factory_benches/*pcb_fix_*", "base_color": [0.74, 0.77, 0.80], "metallic": 0.85, "roughness": 0.28},
        {"shapes": "factory_benches/*esd_mat_*", "base_color": [0.14, 0.36, 0.56], "metallic": 0.0, "roughness": 0.76},
        {"shapes": "factory_benches/*speedcube_*", "base_color": [0.12, 0.54, 0.26], "metallic": 0.0, "roughness": 0.28},
        _tex_rule("factory_benches/*hoop_vis*", "beechwood", base_color=[0.90, 0.76, 0.56], metallic=0.0, roughness=0.55),
        {"shapes": "factory_benches/*hoop_stand_vis*", "base_color": [0.22, 0.25, 0.30], "metallic": 0.82, "roughness": 0.34},
        {"shapes": "factory_benches/*spool_vis*", "base_color": [0.80, 0.14, 0.22], "metallic": 0.0, "roughness": 0.78},
        {"shapes": "factory_benches/*curtain_*", "base_color": [0.98, 0.78, 0.03], "metallic": 0.05, "roughness": 0.30},
        {"shapes": "factory_benches/*guardrail_*", "base_color": [0.96, 0.76, 0.04], "metallic": 0.18, "roughness": 0.34},
        _tex_rule("factory_benches/*stock_*", "steel", base_color=[0.66, 0.68, 0.71], metallic=0.88, roughness=0.34),
        {"shapes": "factory_benches/*wc_fix_*", "base_color": [0.24, 0.27, 0.31], "metallic": 0.82, "roughness": 0.34},
        {"shapes": "part_nut/*", "base_color": [0.86, 0.66, 0.22], "metallic": 0.92, "roughness": 0.24},
        {"shapes": "part_relay/*", "base_color": [0.14, 0.44, 0.82], "metallic": 0.08, "roughness": 0.32},
        {"shapes": "part_bolt/*", "base_color": [0.82, 0.84, 0.88], "metallic": 0.94, "roughness": 0.20},
        {"shapes": "reagent_bottle/*", "base_color": [0.72, 0.40, 0.14], "metallic": 0.06, "roughness": 0.16},
        {"shapes": "bottle_cap/*", "base_color": [0.82, 0.14, 0.16], "metallic": 0.0, "roughness": 0.34},
    ])
    app_doc = {"schema": "ars.render-appearance.v2", "materials": app_mats}
    app_path = out_dir / "appearance.json"
    app_path.write_text(json.dumps(app_doc, indent=2) + "\n", encoding="utf-8")

    return {
        "scene": scene_path,
        "scene_embroidery": emb_path,
        "appearance": app_path,
        "out_dir": out_dir,
        "use_lib": use_lib,
        "use_cc0": use_cc0,
        "use_blender": use_blender,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dexhand-factory showcase scenes and assets")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cc0-cache", default=None)
    parser.add_argument("--lib-cache", default=None)
    parser.add_argument("--blender-cache", default=None)
    parser.add_argument("--robots-cache", default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    res = build_scene(
        Path(args.out),
        width=args.width, height=args.height,
        cc0_cache=Path(args.cc0_cache) if args.cc0_cache else None,
        lib_cache=Path(args.lib_cache) if args.lib_cache else None,
        blender_cache=Path(args.blender_cache) if args.blender_cache else None,
        robots_cache=Path(args.robots_cache) if args.robots_cache else None,
        offline=args.offline,
    )
    print(f"Built {res['scene']} & {res['scene_embroidery']} (lib={res['use_lib']}, cc0={res['use_cc0']}, blender={res['use_blender']})")


if __name__ == "__main__":
    main()
