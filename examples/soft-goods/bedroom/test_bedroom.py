"""Regression & R3/R4 quality checks for examples/soft-goods/bedroom.

Checks:
  1. No primitive-built props/furniture; zero host-specific paths; folder size <= 1.0 MB.
  2. Support audit: every visible static prop/furniture rests on, hangs from, or mounts to a support (gap <= 5 mm).
  3. Interpenetration audit: visual mesh-vs-mesh overlap <= 3 mm for every visible object pair.
  4. Physical honesty (FBA soft-rigid contacts), collision-free ALOHA motion (0 N self/scene),
     joint smoothness, uniform sample timing, and real cloth fold.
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
    "floor_carpet", "ceiling_main", "ceiling_cove_top", "ceiling_cove_lip", "cove_led_strip",
    "wall_back", "wall_right", "wall_front", "wall_left_rear", "wall_left_front",
    "wall_left_sill", "window_glow", "baseboard_back", "baseboard_right",
}
CANVAS_BOXES = {"tv_screen", "art_canvas"}

SAME_ASSEMBLY_PAIRS = {
    frozenset(("tv_bezel", "tv_screen")),
    frozenset(("art_frame", "art_canvas")),
    frozenset(("pendant_shade1", "pendant_bulb1")),
    frozenset(("pendant_shade2", "pendant_bulb2")),
    frozenset(("armchair_shell", "wenge_armchair_legs")),
}


def _load_visible_meshes() -> dict[str, tuple[str, trimesh.Trimesh]]:
    scene = json.loads((HERE / "scene.json").read_text(encoding="utf-8"))
    out: dict[str, tuple[str, trimesh.Trimesh]] = {}

    xml_p = HERE / "hotel_room" / "hotel_room.xml"
    tree = ET.parse(xml_p)
    mdir = xml_p.parent / "meshes"
    mmap = {}
    for m in tree.findall(".//asset/mesh"):
        sc = np.array([float(x) for x in m.attrib.get("scale", "1 1 1").split()])
        mmap[m.attrib["name"]] = (mdir / m.attrib["file"], sc)
    for g in tree.findall(".//worldbody//geom"):
        if g.attrib.get("group") == "3":
            continue
        name = g.attrib["name"]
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
        T[:3, :3] = R
        T[:3, 3] = pos
        mesh = mesh.copy()
        mesh.apply_transform(T)
        out[name] = (gt, mesh)

    for s in scene["statics"]:
        m = trimesh.creation.box(extents=2 * np.array(s["half_extents"]))
        m.apply_translation(s["position"])
        out[s["name"]] = ("box", m)
    return out


class TestBedroomShowcase(unittest.TestCase):
    def test_no_primitive_props_and_size_cap(self) -> None:
        # 1. No primitive-built furniture or props
        tree = ET.parse(HERE / "hotel_room" / "hotel_room.xml")
        for g in tree.findall(".//worldbody//geom"):
            name = g.attrib["name"]
            gt = g.attrib.get("type", "sphere")
            if name in ARCH_SHELL or name in CANVAS_BOXES:
                continue
            self.assertEqual(gt, "mesh", f"Prop/furniture '{name}' must be a real mesh, got type={gt}")

        # 2. No host-specific paths in committed runtime/scene/build files
        for p in HERE.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".jpg", ".png", ".obj", ".npz"):
                continue
            if p.name in ("model_blender.py", "test_bedroom.py", "README.md"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertNotRegex(txt, HOST_PATH)

        # 3. Folder raw size <= 1.0 MB
        raw_bytes = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        self.assertLessEqual(raw_bytes, 1_048_576, f"bedroom raw size {raw_bytes} exceeds 1 MB cap")

    def test_support_gaps_within_5mm(self) -> None:
        objs = _load_visible_meshes()
        # axis:
        #   'z'  -> child rests on top of parent (child.zmin == parent.zmax)
        #   '+z' -> child hangs from / mounts under parent (child.zmax == parent.zmin)
        #   '+y' -> child mounts to +Y face of parent (child.ymax == parent.ymin)
        #   '+x' -> child mounts to +X face of parent (child.xmax == parent.xmin)
        #   '-x' -> child mounts to -X face of parent (child.xmin == parent.xmax)
        supports = [
            # Floor-standing furniture & legs
            ("wenge_nightstand", "floor_carpet", "z"),
            ("wenge_headboard", "floor_carpet", "z"),
            ("wenge_bed_base", "floor_carpet", "z"),
            ("wenge_desk_leg_f", "floor_carpet", "z"),
            ("wenge_desk_leg_r", "floor_carpet", "z"),
            ("wenge_armchair_legs", "floor_carpet", "z"),
            ("wenge_bench_leg1", "floor_carpet", "z"),
            ("wenge_bench_leg2", "floor_carpet", "z"),
            ("wenge_bench_leg3", "floor_carpet", "z"),
            ("wenge_bench_leg4", "floor_carpet", "z"),
            # Furniture stacking
            ("armchair_shell", "wenge_armchair_legs", "z"),
            ("wenge_wardrobe_back", "wenge_nightstand", "z"),
            ("wengeyz_wardrobe_side", "wenge_nightstand", "z"),
            ("wenge_wardrobe_upper", "wenge_wardrobe_back", "z"),
            ("wengeyz_wardrobe_side_r", "wenge_wardrobe_upper", "-x"),
            ("wenge_wardrobe_door_l", "wenge_wardrobe_upper", "+y"),
            ("wenge_wardrobe_door_r", "wenge_wardrobe_upper", "+y"),
            ("mattress_white", "wenge_bed_base", "z"),
            ("bed_duvet", "mattress_white", "z"),
            ("pillow_rear_l", "bed_duvet", "z"),
            ("pillow_rear_r", "bed_duvet", "z"),
            ("pillow_front_l", "bed_duvet", "z"),
            ("pillow_front_r", "bed_duvet", "z"),
            ("cushion_chartreuse", "bed_duvet", "z"),
            ("cushion_teal", "bed_duvet", "z"),
            ("wenge_desk_top", "wenge_desk_leg_f", "z"),
            ("folding_table", "wenge_bench_leg1", "z"),
            ("wenge_bench_apron", "folding_table", "+z"),
            # Tabletop / nightstand / desk props
            ("phone_desk", "wenge_nightstand", "z"),
            ("chrome_alarm_clock", "wenge_nightstand", "z"),
            ("coaster_book", "wenge_nightstand", "z"),
            ("chrome_desk_lamp", "wenge_desk_top", "z"),
            ("desk_notepad", "wenge_desk_top", "z"),
            ("desk_mug", "wenge_desk_top", "z"),
            ("amenity_tray", "folding_table", "z"),
            # Ceiling-mounted & hanging curtains/lamps
            ("chrome_curtain_track", "ceiling_cove_top", "+z"),
            ("sheer_curtain", "chrome_curtain_track", "+z"),
            ("drape_rear", "chrome_curtain_track", "+z"),
            ("drape_front", "chrome_curtain_track", "+z"),
            ("pendant_shade1", "ceiling_main", "+z"),
            ("pendant_shade2", "ceiling_main", "+z"),
            ("chrome_downlight", "ceiling_main", "+z"),
            # Wall-mounted fixtures
            ("bedlamp_reading", "wenge_wardrobe_back", "+y"),
            ("mirror_glass", "wall_back", "+y"),
            ("tv_bezel", "wall_right", "+x"),
            ("outlet_plate", "wall_right", "+x"),
            ("art_frame", "wall_right", "+x"),
            ("thermostat_body", "wall_right", "+x"),
        ]
        bad = []
        for child, parent, axis in supports:
            c0, c1 = objs[child][1].bounds
            p0, p1 = objs[parent][1].bounds
            if axis == "z":
                gap = abs(float(c0[2] - p1[2]))
            elif axis == "+z":
                gap = abs(float(c1[2] - p0[2]))
            elif axis == "+y":
                gap = abs(float(c1[1] - p0[1]))
            elif axis == "+x":
                gap = abs(float(c1[0] - p0[0]))
            elif axis == "-x":
                gap = abs(float(c0[0] - p1[0]))
            else:
                raise ValueError(axis)
            if gap > 0.005:
                bad.append((child, parent, axis, round(gap * 1000.0, 2)))
        self.assertEqual(bad, [], f"Support gaps > 5 mm: {bad}")

    def test_visual_interpenetration_within_3mm(self) -> None:
        objs = _load_visible_meshes()
        names = list(objs.keys())
        violations = []

        def _exact_penetration(m1: trimesh.Trimesh, m2: trimesh.Trimesh, aabb_min_ov: float) -> float:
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

    def test_physical_honesty_collision_free_and_fold(self) -> None:
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest("FBA two-way cloth+soft fold audit requires CUDA")
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        import run as bed_run

        cfg, _ = load_project(HERE / "scene.json")
        cache = Path(os.environ.get("ARS_CACHE_ROOT", tempfile.gettempdir()))
        ex = compile_scene(cfg, device=os.environ.get("ARS_TEST_DEVICE", "cuda:0"), use_cuda_graph=False, cache=cache)
        try:
            samples = [ex.snapshot()]
            res = bed_run.fold_towel(ex, samples=samples, record_every=2)
        finally:
            ex.close()

        self.assertLessEqual(res["fold_ratio_y"], 0.70, f"Towel did not fold cleanly: {res}")
        self.assertLess(res["final_towel"]["z_max"], 0.78, f"Towel snagged on retraction: {res}")
        self.assertGreater(res["towel_robot_contact_steps"], 50, f"Missing FBA robot-towel contacts: {res}")
        self.assertGreater(res["towel_robot_contact_max_N"], 2.0, f"Missing FBA robot-towel clamping force: {res}")
        self.assertGreaterEqual(res["towel_grasp_lift_contact_frac"], 0.90, f"Lost cloth contact during lift/fold: {res}")
        self.assertEqual(res["robot_self_collision_max_N"], 0.0, f"Robot self-collision: {res}")
        self.assertEqual(res["robot_scene_collision_max_N"], 0.0, f"Robot scene collision: {res}")
        self.assertLessEqual(res["arm_joint_vel_max_rad_s"], 2.5, f"Jerky joint velocity: {res}")
        self.assertLess(res["sample_dt_max_err_s"], 1e-6, f"Non-uniform sample timing: {res}")


    def test_bed_scenes_no_surrogates_valid_contracts(self) -> None:
        """Verify hotel_room_bed.xml, bedside_stand.xml, scene_pillows.json, scene_duvet.json, and appearance.json."""
        from ars.base.contracts.render.appearance import load_appearance
        from ars.base.project.loading import load_project

        # 1. Zero static pillow/duvet visual surrogates and zero primitive visible props in hotel_room_bed.xml
        bed_tree = ET.parse(HERE / "hotel_room" / "hotel_room_bed.xml")
        for g in bed_tree.findall(".//worldbody//geom"):
            name = g.attrib["name"]
            if g.attrib.get("group") == "3":
                continue
            lname = name.lower()
            self.assertNotIn("pillow", lname, f"Static pillow surrogate found in hotel_room_bed.xml: {name}")
            self.assertNotIn("cushion", lname, f"Static cushion surrogate found in hotel_room_bed.xml: {name}")
            self.assertNotIn("duvet", lname, f"Static duvet surrogate found in hotel_room_bed.xml: {name}")
            if name in ARCH_SHELL or name in CANVAS_BOXES:
                continue
            self.assertEqual(g.attrib.get("type", "sphere"), "mesh",
                             f"Visible prop '{name}' in hotel_room_bed.xml must be a real mesh")

        # 2. bedside_stand.xml visible geom is a real mesh grounded on floor (gap <= 5 mm)
        stand_tree = ET.parse(HERE / "hotel_room" / "bedside_stand.xml")
        stand_mesh = None
        for g in stand_tree.findall(".//worldbody//geom"):
            if g.attrib.get("group") == "3":
                continue
            self.assertEqual(g.attrib.get("type", "sphere"), "mesh")
            m_el = stand_tree.find(f".//asset/mesh[@name='{g.attrib['mesh']}']")
            self.assertIsNotNone(m_el)
            sc = np.array([float(x) for x in m_el.attrib.get("scale", "1 1 1").split()])
            stand_mesh = trimesh.load(HERE / "hotel_room" / "meshes" / m_el.attrib["file"], force="mesh")
            stand_mesh.apply_scale(sc)
            stand_mesh.apply_translation([float(x) for x in g.attrib.get("pos", "0 0 0").split()])
        self.assertIsNotNone(stand_mesh)
        self.assertLessEqual(abs(float(stand_mesh.bounds[0][2])), 0.005, "bedside_stand not flush with floor")
        stand_top = float(stand_mesh.bounds[1][2])

        # 3. Both new scenes + appearance.json validate cleanly, use volumetric FBA pillows/duvet, robot flush on stand
        load_appearance(HERE / "appearance.json")
        for sname, expect_softs, expect_cloths in [
            ("scene_pillows.json", {"pillow_main", "pillow_accent"}, set()),
            ("scene_duvet.json", {"pillow_left", "pillow_right"}, {"duvet"}),
        ]:
            cfg, _ = load_project(HERE / sname)
            soft_names = {s.name for s in (cfg.softs or [])}
            cloth_names = {c.name for c in (cfg.cloths or [])}
            self.assertEqual(soft_names, expect_softs, f"{sname}: unexpected softs {soft_names}")
            self.assertEqual(cloth_names, expect_cloths, f"{sname}: unexpected cloths {cloth_names}")
            self.assertTrue(cfg.fba is not None and cfg.fba.particle_enable_self_contact,
                            f"{sname}: FBA self-contact must be enabled")
            raw = json.loads((HERE / sname).read_text(encoding="utf-8"))
            self.assertEqual(len(raw["robots"]), 1)
            robot_z = float(raw["robots"][0]["position"][2])
            self.assertLessEqual(abs(robot_z - stand_top), 0.005,
                                 f"{sname}: robot base z={robot_z} not flush with bedside_stand top {stand_top}")

    def test_pillows_refluff_place_and_conform(self) -> None:
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest("FBA cotton pillow re-fluff & self-contact audit requires CUDA")
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        import run_pillows as bed_pillows

        cfg, _ = load_project(HERE / "scene_pillows.json")
        cache = Path(os.environ.get("ARS_CACHE_ROOT", tempfile.gettempdir()))
        ex = compile_scene(cfg, device=os.environ.get("ARS_TEST_DEVICE", "cuda:0"), use_cuda_graph=False, cache=cache)
        try:
            res = bed_pillows.run_pillows(ex, samples=[], record_every=2, device=os.environ.get("ARS_TEST_DEVICE", "cuda:0"))
        finally:
            ex.close()

        # Real cotton dent -> pat re-fluff recovery
        self.assertLessEqual(res["dented_loft_pct"], 85.0, f"Initial dent not visible: {res}")
        self.assertGreaterEqual(res["fluffed_loft_pct"], 92.0, f"Cotton re-fluff did not recover loft: {res}")
        self.assertLess(res["fluffed_compaction"], res["dented_compaction"] * 0.25,
                        f"Plasticity compaction did not drop after patting: {res}")
        # Headboard move + 2nd pillow carry & self-contact conformity
        self.assertGreaterEqual(res["pillow1_moved_y_m"], 0.08, f"Pillow 1 did not move toward headboard: {res}")
        self.assertGreaterEqual(res["pillow2_moved_y_m"], 0.12, f"Pillow 2 did not move onto pillow 1: {res}")
        self.assertLessEqual(res["pillow_pair_min_dist_mm"], 15.0, f"Pillows did not make self-contact: {res}")
        self.assertGreaterEqual(res["pillow_stack_xy_overlap_cm2"], 100.0, f"Pillows did not conform/overlap: {res}")
        # Physical honesty & zero collisions
        self.assertGreaterEqual(res["fba_contact_steps"], 200, f"Missing FBA contacts: {res}")
        self.assertEqual(res["robot_self_max_N"], 0.0, f"Robot self-collision: {res}")
        self.assertEqual(res["robot_scene_max_N"], 0.0, f"Robot scene collision: {res}")
        self.assertLess(res["dt_max_err_s"], 1e-6, f"Non-uniform sample timing: {res}")

    def test_duvet_corner_pull_two_way_with_pillows(self) -> None:
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest("FBA two-way duvet + cotton pillows audit requires CUDA")
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        import run_duvet as bed_duvet

        cfg, _ = load_project(HERE / "scene_duvet.json")
        cache = Path(os.environ.get("ARS_CACHE_ROOT", tempfile.gettempdir()))
        ex = compile_scene(cfg, device=os.environ.get("ARS_TEST_DEVICE", "cuda:0"), use_cuda_graph=False, cache=cache)
        try:
            res = bed_duvet.run_duvet(ex, samples=[], record_every=2, device=os.environ.get("ARS_TEST_DEVICE", "cuda:0"))
        finally:
            ex.close()

        # Real corner pull, coverage recovery, and two-way duvet-pillow contact
        self.assertGreaterEqual(res["corner_disp_xy_m"], 0.20, f"Duvet corner did not pull across bed: {res}")
        self.assertGreaterEqual(res["coverage_after_pct"], 90.0, f"Duvet corner did not cover bed corner: {res}")
        self.assertGreaterEqual(res["coverage_gain_pct"], 25.0, f"Insufficient coverage gain: {res}")
        self.assertGreaterEqual(res["peak_corner_height_mm"], 120.0, f"Duvet corner did not lift cleanly: {res}")
        self.assertLessEqual(res["min_duvet_pillow_dist_mm"], 12.0, f"Missing two-way duvet-pillow contact: {res}")
        self.assertGreaterEqual(res["pillow_left_disp_mm"], 20.0, f"No two-way pillow reaction from duvet pull: {res}")
        # Physical honesty & zero collisions
        self.assertGreaterEqual(res["fba_contact_steps"], 150, f"Missing FBA contacts: {res}")
        self.assertGreaterEqual(res["fba_peak_clamp_N"], 20.0, f"Missing FBA corner clamp force: {res}")
        self.assertEqual(res["robot_self_max_N"], 0.0, f"Robot self-collision: {res}")
        self.assertEqual(res["robot_scene_max_N"], 0.0, f"Robot scene collision: {res}")
        self.assertLess(res["dt_max_err_s"], 1e-6, f"Non-uniform sample timing: {res}")

if __name__ == "__main__":
    unittest.main()
