"""Regression & R3/R4 quality checks for examples/cleaning/cafe-bar.

Checks:
  1. No primitive-built props/furniture; zero host-specific paths; folder size <= 1.0 MB.
  2. Support audit: every visible static prop/furniture rests on or mounts to a support (gap <= 5 mm).
  3. Interpenetration audit: visual mesh-vs-mesh overlap <= 3 mm for every visible object pair.
  4. Physical honesty, collision-free robot motion, joint smoothness, and uniform video timing.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from showcase_paths import HOST_PATH
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ARCH_SHELL = {
    "floor_oak", "ceiling_plaster",
    "wall_grey_back_l", "wall_grey_back_r", "wall_grey_left", "wall_grey_front",
    "brick_back_alcove", "brick_right_wall", "wall_grey_arch_spandrel",
    "moulding_arch_trim", "moulding_v1", "moulding_v2", "moulding_v3", "moulding_v4",
    "moulding_panel_l_top", "moulding_panel_l_mid", "moulding_panel_l_l", "moulding_panel_l_r",
    "moulding_panel_r_top", "moulding_panel_r_mid", "moulding_panel_r_l", "moulding_panel_r_r",
    "moulding_crown_back", "baseboard_back", "baseboard_cap",
}
CANVAS_BOXES = {"painting_canvas", "print1_canvas", "print2_canvas"}

# Composite multi-material sub-meshes that intentionally form one logical assembly
SAME_ASSEMBLY_PAIRS = {
    frozenset(("iron_sconce_l", "candle_hw_l")),
    frozenset(("iron_sconce_l", "sconce_shade_l1")),
    frozenset(("iron_sconce_l", "sconce_shade_l2")),
    frozenset(("candle_hw_l", "sconce_shade_l1")),
    frozenset(("candle_hw_l", "sconce_shade_l2")),
    frozenset(("iron_sconce_r", "candle_hw_r")),
    frozenset(("iron_sconce_r", "sconce_shade_r1")),
    frozenset(("iron_sconce_r", "sconce_shade_r2")),
    frozenset(("candle_hw_r", "sconce_shade_r1")),
    frozenset(("candle_hw_r", "sconce_shade_r2")),
    frozenset(("wood_menu_base", "menu_card_mesh")),
    frozenset(("shaker_salt_body", "chrome_salt_cap")),
    frozenset(("shaker_pep_body", "chrome_pep_cap")),
    frozenset(("ceramic_saucer", "ceramic_cup")),
    frozenset(("ceramic_cup", "espresso_crema")),
    frozenset(("ceramic_saucer2", "ceramic_cup2")),
    frozenset(("stoneware_pot_1", "foliage_shelf_1")),
    frozenset(("stoneware_pot_2", "foliage_shelf_2")),
    frozenset(("stoneware_pot_3", "foliage_shelf_3")),
    frozenset(("stoneware_herb_pot", "herb_soil_mound")),
    frozenset(("stoneware_herb_pot", "foliage_table_herb")),
    frozenset(("herb_soil_mound", "foliage_table_herb")),
    frozenset(("wood_caddy_main", "iron_caddy_handle")),
    frozenset(("wood_caddy2", "iron_caddy2_h")),
    frozenset(("painting_frame", "painting_canvas")),
    frozenset(("woodyz_print1_frame", "print1_canvas")),
    frozenset(("woodyz_print2_frame", "print2_canvas")),
    frozenset(("bottle/glass_body", "bottle/label_band")),
    frozenset(("bottle/glass_body", "bottle/cap_black")),
    frozenset(("sponge/foam", "sponge/scourer")),
}


def _load_visible_meshes() -> dict[str, tuple[str, trimesh.Trimesh]]:
    scene = json.loads((HERE / "scene.json").read_text(encoding="utf-8"))
    out: dict[str, tuple[str, trimesh.Trimesh]] = {}

    def add_xml(xml_p: Path, base_pos=np.zeros(3), base_rot=np.eye(3), owner: str = "") -> None:
        tree = ET.parse(xml_p)
        mdir = xml_p.parent / "meshes"
        mmap = {}
        for m in tree.findall(".//asset/mesh"):
            sc = np.array([float(x) for x in m.attrib.get("scale", "1 1 1").split()])
            mmap[m.attrib["name"]] = (mdir / m.attrib["file"], sc)
        for g in tree.findall(".//worldbody//geom"):
            if g.attrib.get("group") == "3":
                continue
            name = f"{owner}/{g.attrib['name']}" if owner else g.attrib["name"]
            gt = g.attrib.get("type", "sphere")
            pos = np.array([float(x) for x in g.attrib.get("pos", "0 0 0").split()])
            if "euler" in g.attrib:
                R = Rotation.from_euler("xyz", [float(x) for x in g.attrib["euler"].split()], degrees=True).as_matrix()
            elif "quat" in g.attrib:
                w, x, y, z = [float(v) for v in g.attrib["quat"].split()]
                R = Rotation.from_quat([x, y, z, w]).as_matrix()
            else:
                R = np.eye(3)
            if gt == "box":
                sz = np.array([float(x) for x in g.attrib["size"].split()])
                mesh = trimesh.creation.box(extents=2 * sz)
            elif gt == "mesh":
                mp, sc = mmap[g.attrib["mesh"]]
                mesh = trimesh.load(mp, force="mesh")
                if not np.allclose(sc, 1.0):
                    mesh = mesh.copy()
                    mesh.apply_scale(sc)
            else:
                continue
            T = np.eye(4)
            T[:3, :3] = base_rot @ R
            T[:3, 3] = base_pos + base_rot @ pos
            mesh = mesh.copy()
            mesh.apply_transform(T)
            out[name] = (gt, mesh)

    add_xml(HERE / "cafe_room" / "cafe_room.xml")
    for s in scene["statics"]:
        m = trimesh.creation.box(extents=2 * np.array(s["half_extents"]))
        m.apply_translation(s["position"])
        out[s["name"]] = ("box", m)
    for o in scene["objects"]:
        if o["name"] == "cafe_room":
            continue
        pack_dir = o["pack"].split("/")[1]
        xml_p = HERE / pack_dir / f"{pack_dir}.xml"
        add_xml(xml_p, np.array(o["position"]), Rotation.from_quat(o["quaternion"]).as_matrix(), owner=o["name"])
    return out


class TestCafeBarShowcase(unittest.TestCase):
    def test_no_primitive_props_and_size_cap(self) -> None:
        # 1. No primitive-built furniture or props
        tree = ET.parse(HERE / "cafe_room" / "cafe_room.xml")
        for g in tree.findall(".//worldbody//geom"):
            name = g.attrib["name"]
            gt = g.attrib.get("type", "sphere")
            if name in ARCH_SHELL or name in CANVAS_BOXES:
                continue
            self.assertEqual(gt, "mesh", f"Prop/furniture '{name}' must be a real mesh, got type={gt}")

        # 2. No host-specific paths in committed text files
        for p in HERE.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".jpg", ".png", ".obj"):
                continue
            if p.name in ("model_blender.py", "test_cafe_bar.py", "README.md"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertNotRegex(txt, HOST_PATH)

        # 3. Folder raw size <= 1.0 MB
        raw_bytes = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        self.assertLessEqual(raw_bytes, 1_048_576, f"cafe-bar raw size {raw_bytes} exceeds 1 MB cap")

    def test_support_gaps_within_5mm(self) -> None:
        objs = _load_visible_meshes()
        # Explicit support map: child -> (support_name, axis: 'z' rests on top, '+y' mounted to back wall, '+x' mounted to right wall)
        supports = [
            # Floor-standing legs, chair, coat rack, pedestal
            ("wood_booth_leg1", "floor_oak", "z"), ("wood_booth_leg2", "floor_oak", "z"),
            ("wood_booth_leg3", "floor_oak", "z"), ("wood_booth_leg4", "floor_oak", "z"),
            ("wood_booth_bg_leg1", "floor_oak", "z"), ("wood_booth_bg_leg2", "floor_oak", "z"),
            ("wood_booth_bg_leg3", "floor_oak", "z"), ("wood_booth_bg_leg4", "floor_oak", "z"),
            ("wood_table_leg1", "floor_oak", "z"), ("wood_table_leg2", "floor_oak", "z"),
            ("wood_table_leg3", "floor_oak", "z"), ("wood_table_leg4", "floor_oak", "z"),
            ("wood_table2_leg1", "floor_oak", "z"), ("wood_table2_leg2", "floor_oak", "z"),
            ("wood_table2_leg3", "floor_oak", "z"), ("wood_table2_leg4", "floor_oak", "z"),
            ("chair_left_wood", "floor_oak", "z"), ("iron_coat_rack", "floor_oak", "z"),
            ("pedestal_body", "floor_oak", "z"),
            # Booth assembly stacking
            ("booth_base", "wood_booth_leg1", "z"), ("booth_seat_xy", "booth_base", "z"),
            ("booth_back", "booth_base", "z"),
            ("pillow_mustard_1", "booth_seat_xy", "z"), ("pillow_crimson_1", "booth_seat_xy", "z"),
            ("pillow_mustard_2", "booth_seat_xy", "z"),
            ("booth_bg_base", "wood_booth_bg_leg1", "z"), ("booth_bg_seat_xy", "booth_bg_base", "z"),
            ("booth_bg_back", "booth_bg_base", "z"),
            ("pillow_crimson_2", "booth_bg_seat_xy", "z"), ("pillow_mustard_3", "booth_bg_seat_xy", "z"),
            # Table tops & aprons on legs
            ("cafe_table", "wood_table_leg1", "z"), ("woodxy_table2_top", "wood_table2_leg1", "z"),
            # Main tabletop props
            ("ceramic_sponge_dish", "cafe_table", "z"),
            ("wood_caddy_main", "runner_draped", "z"), ("wood_menu_base", "runner_draped", "z"),
            ("wood_tnum_base", "runner_draped", "z"), ("iron_tnum_2", "wood_tnum_base", "z"),
            ("ceramic_saucer", "runner_draped", "z"), ("chrome_spoon", "runner_draped", "z"),
            ("napkin_folded_flat", "runner_draped", "z"), ("stoneware_herb_pot", "runner_draped", "z"),
            # Table 2 props
            ("wood_caddy2", "runner_t2_b", "z"), ("ceramic_saucer2", "runner_t2_a", "z"),
            # Wall-mounted items & shelf planters
            ("woodyz_mezz_beam", "brick_right_wall", "+x"),
            ("woodyz_mezz_post1", "woodyz_mezz_beam", "z"),
            ("woodyz_mezz_post2", "woodyz_mezz_beam", "z"),
            ("woodyz_mezz_post3", "woodyz_mezz_beam", "z"),
            ("woodyz_mezz_rail", "woodyz_mezz_post1", "z"),
            ("woodyz_plant_shelf", "brick_right_wall", "+x"),
            ("stoneware_pot_1", "woodyz_plant_shelf", "z"),
            ("stoneware_pot_2", "woodyz_plant_shelf", "z"),
            ("stoneware_pot_3", "woodyz_plant_shelf", "z"),
            ("woodyz_print1_frame", "brick_right_wall", "+x"),
            ("woodyz_print2_frame", "brick_right_wall", "+x"),
            ("painting_frame", "brick_back_alcove", "+y"),
            ("iron_sconce_l", "wall_grey_back_l", "+y"),
            ("iron_sconce_r", "wall_grey_back_r", "+y"),
        ]
        bad = []
        for child, parent, axis in supports:
            c0, c1 = objs[child][1].bounds
            p0, p1 = objs[parent][1].bounds
            if axis == "z":
                gap = abs(float(c0[2] - p1[2]))
            elif axis == "+y":
                gap = abs(float(c1[1] - p0[1]))
            elif axis == "+x":
                gap = abs(float(c1[0] - p0[0]))
            else:
                raise ValueError(axis)
            if gap > 0.005:
                bad.append((child, parent, round(gap * 1000.0, 2)))
        self.assertEqual(bad, [], f"Support gaps > 5 mm: {bad}")

    def test_visual_interpenetration_within_3mm(self) -> None:
        objs = _load_visible_meshes()
        names = list(objs.keys())
        violations = []

        def _exact_penetration(m1: trimesh.Trimesh, m2: trimesh.Trimesh, aabb_min_ov: float) -> float:
            # Check exact vertex/sample containment in each mesh's solid components (handles hollow/concave shells)
            # Split multi-component meshes (e.g. caddy walls, table apron rails) into convex/watertight parts!
            def _max_inside(container: trimesh.Trimesh, probe: trimesh.Trimesh) -> float | None:
                pts = np.vstack([probe.vertices, probe.sample(200)])
                b0, b1 = container.bounds
                mask = np.all((pts >= b0) & (pts <= b1), axis=1)
                if not np.any(mask):
                    return 0.0
                pts = pts[mask]
                if container.is_watertight:
                    sd = trimesh.proximity.signed_distance(container, pts)
                    return max(0.0, float(sd.max()))
                parts = container.split(only_watertight=True)
                if parts:
                    best = 0.0
                    for p in parts:
                        pb0, pb1 = p.bounds
                        pm = np.all((pts >= pb0) & (pts <= pb1), axis=1)
                        if np.any(pm):
                            sd = trimesh.proximity.signed_distance(p, pts[pm])
                            best = max(best, float(sd.max()))
                    return best
                return None

            d1 = _max_inside(m1, m2)
            d2 = _max_inside(m2, m1)
            vals = [v for v in (d1, d2) if v is not None]
            return min(aabb_min_ov, max(vals)) if vals else aabb_min_ov

        for i in range(len(names)):
            n1 = names[i]
            m1 = objs[n1][1]
            b10, b11 = m1.bounds
            for j in range(i + 1, len(names)):
                n2 = names[j]
                if n1 in ARCH_SHELL and n2 in ARCH_SHELL:
                    continue
                if frozenset((n1, n2)) in SAME_ASSEMBLY_PAIRS:
                    continue
                m2 = objs[n2][1]
                b20, b21 = m2.bounds
                ov = np.minimum(b11, b21) - np.maximum(b10, b20)
                if not np.all(ov > 0.003):
                    continue
                depth = _exact_penetration(m1, m2, float(ov.min()))
                if depth > 0.003:
                    violations.append((round(depth * 1000.0, 2), n1, n2))
        self.assertEqual(violations, [], f"Visual interpenetration > 3 mm: {violations}")

    def test_physical_honesty_collision_free_and_smooth(self) -> None:
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        import run as cafe_run

        cfg, _ = load_project(HERE / "scene.json")
        cache = Path(os.environ.get("ARS_CACHE_ROOT", tempfile.gettempdir())) / "ars"
        ex = compile_scene(cfg, device="cpu", use_cuda_graph=False, cache=cache)
        try:
            samples = [ex.snapshot()]
            res = cafe_run.run_cafe_cleaning(ex, samples=samples, record_every=2, audit=True)
        finally:
            ex.close()

        self.assertGreaterEqual(res["stain_removed_pct"], 80.0, f"Low wipe pct: {res}")
        self.assertLessEqual(res["bottle_after"]["tilt_deg"], 5.0, f"Bottle not upright: {res['bottle_after']}")

        ph = res["physical_honesty"]
        self.assertGreaterEqual(ph["sponge_contact_pct"], 95.0, f"Sponge moved without robot contact: {ph}")
        self.assertGreater(ph["sponge_robot_force_max_N"], 10.0, f"No sponge grasp force: {ph}")
        self.assertGreater(ph["sponge_table_wipe_force_max_N"], 1.0, f"No sponge wipe force: {ph}")
        self.assertGreaterEqual(ph["bottle_contact_pct"], 95.0, f"Bottle moved without robot contact: {ph}")
        self.assertGreater(ph["bottle_robot_force_max_N"], 10.0, f"No bottle grasp force: {ph}")
        self.assertEqual(ph["robot_self_collision_max_N"], 0.0, f"Robot self-collision: {ph}")
        self.assertEqual(ph["robot_scene_collision_max_N"], 0.0, f"Robot scene collision: {ph}")

        sm = res["motion_smoothness"]
        self.assertLessEqual(sm["arm_vel_max_radps"], 2.5, f"Jerky arm velocity: {sm}")
        vt = res["video_timing"]
        self.assertLess(vt["dt_max_err_s"], 1e-6, f"Non-uniform frame timing: {vt}")


if __name__ == "__main__":
    unittest.main()
