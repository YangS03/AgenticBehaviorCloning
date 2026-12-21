"""Unit and physics-honesty tests for examples/mobile-robots/living-room."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from showcase_paths import HOST_PATH
REPO = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ARCH_PREFIXES = (
    "ceiling_",
    "cornice_",
    "wall_",
    "win_",
    "mezz_",
    "stair_",
    "baseboard_",
    "courtyard_",
)


class LivingRoomStaticTests(unittest.TestCase):
    def test_repo_size_within_cap(self):
        """Scene files stay <= 1.0 MB, README pictures <= 0.25 MB, with no mp4/step/bulk artifacts or host paths."""
        files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        pictures = sum(p.stat().st_size for p in files if p.is_relative_to(HERE / "images"))
        scene = sum(p.stat().st_size for p in files) - pictures
        self.assertLessEqual(scene, 1_024_000, f"living-room scene files {scene} exceed the 1.0 MB cap")
        self.assertLessEqual(pictures, 256_000, f"living-room README pictures {pictures} exceed the 0.25 MB cap")
        for p in files:
            self.assertNotIn(p.suffix.lower(), {".mp4", ".step", ".stp", ".stl"})
        ref = HERE / "reference.jpg"
        self.assertTrue(ref.is_file(), "missing reference.jpg")
        self.assertLessEqual(ref.stat().st_size, 80_000, "reference.jpg exceeds 80 KB cap")
        for cfg in list((HERE / "evidence" / "look").glob("*.json")) + list((HERE / "packs").rglob("*.xml")):
            raw = cfg.read_text(encoding="utf-8")
            self.assertNotRegex(raw, HOST_PATH)

    def test_no_primitive_built_visible_props(self):
        """Every visible non-architectural prop in furniture, canister, and room packs is a real mesh."""
        bad: list[str] = []
        for pack_id in ("furniture", "canister", "room"):
            pdir = HERE / "packs" / pack_id
            root = ET.parse(pdir / f"{pack_id}.xml").getroot()
            for g in root.iter("geom"):
                if g.get("group") == "3":
                    continue
                name = g.get("name", "")
                if pack_id == "room" and name.startswith(ARCH_PREFIXES):
                    continue
                if g.get("type") != "mesh":
                    bad.append(f"{pack_id}:{name} (type={g.get('type')})")
                else:
                    mesh_file = pdir / "meshes" / f"{g.get('mesh')}.obj"
                    self.assertTrue(mesh_file.is_file(), f"missing mesh file {mesh_file}")
        self.assertEqual(bad, [], f"Primitive-built visible props found: {bad}")

    def test_looks_and_pack_digests_valid(self):
        """All look.v2 JSON files validate against scene_root and pack digests match manifests."""
        from ars.base.contracts.render.look import normalize_look

        for lf in sorted((HERE / "evidence" / "look").glob("*.json")):
            normalize_look(json.loads(lf.read_text(encoding="utf-8")), lf.stem, where=str(lf), scene_root=HERE)

        digests = json.loads((HERE / "packs" / "digests.json").read_text(encoding="utf-8"))
        for pid, expected in digests.items():
            actual = hashlib.sha256((HERE / "packs" / pid / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"stale digest for pack {pid}")

    def test_support_audit_le_5mm(self):
        """Every visible static prop rests on / hangs from / mounts to a support with gap <= 5.0 mm."""
        import audit_scene

        res = audit_scene.run_audit()
        bad = [r for r in res["support"] if not r["ok"]]
        self.assertTrue(res["support_all_ok"], f"Support gaps > {audit_scene.SUPPORT_LIMIT_MM} mm: {bad}")
        self.assertLessEqual(res["support_max_gap_mm"], audit_scene.SUPPORT_LIMIT_MM)

    def test_visual_interpenetration_le_3mm(self):
        """Mesh-vs-mesh overlap of every visible static object pair (and furniture vs walls) <= 3.0 mm."""
        import audit_scene

        res = audit_scene.run_audit()
        bad = [r for r in res["overlaps"] if not r["ok"]]
        self.assertTrue(res["overlap_all_ok"], f"Visual overlaps > {audit_scene.OVERLAP_LIMIT_MM} mm: {bad}")
        self.assertLessEqual(res["overlap_max_mm"], audit_scene.OVERLAP_LIMIT_MM)


    def test_ranger_gen3_mount_mesh_present(self):
        """Ranger->Gen3 arm stand uses a Blender CNC mesh (not primitive boxes) spanning deck -> Gen3 base."""
        import numpy as np

        mesh_path = HERE / "mounts" / "ranger_gen3_mount.obj"
        self.assertTrue(mesh_path.is_file(), f"missing {mesh_path}")
        verts = []
        for line in mesh_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
        arr = np.asarray(verts, float)
        self.assertGreater(len(arr), 200)
        self.assertLessEqual(abs(float(arr[:, 2].min()) - (-0.200)), 0.002)
        self.assertLessEqual(abs(float(arr[:, 2].max()) - 0.0), 0.001)


class LivingRoomPhysicsHonestyTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ARS_RUN_SHOWCASE_PHYSICS") == "1", "Set ARS_RUN_SHOWCASE_PHYSICS=1 to run full GPU physics check")
    def test_contact_grasp_collision_free_and_smooth(self):
        """Full simulation verifies real contact grasp, zero unintended robot collisions, and C2 smooth motion."""
        import run

        pack_env = os.environ.get("ARS_LIVING_ROOM_PACK")
        cache_env = os.environ.get("ARS_CACHE_ROOT")
        with tempfile.TemporaryDirectory() as tmp:
            rep = run.run_showcase(
                Path(tmp),
                device="cuda:0",
                pack=Path(pack_env) if pack_env else None,
                cache_root=Path(cache_env) if cache_env else None,
                render_video=False,
            )
            task = rep["task"]
            self.assertTrue(task["lifted_by_contact"], f"Grasp/lift failed: {task}")
            self.assertGreaterEqual(task["lift_m"], 0.88 * run.LIFT_M)
            self.assertLessEqual(task["pre_contact_drift_mm"], 2.0)
            # Verify composed Ranger->Gen3 arm stand renders as a visible mesh (zero primitive visuals on assembly_adapter)
            import mujoco

            used_pack = Path(pack_env) if pack_env else (Path(tmp) / "pack")
            cm = mujoco.MjModel.from_xml_path(str(used_pack / "ranger-gen3-2f85" / "model.xml"))
            adap_id = cm.body("assembly_adapter").id
            shown = [
                g for g in range(cm.ngeom)
                if cm.geom_bodyid[g] == adap_id and cm.geom_group[g] in (0, 1, 2) and cm.geom_rgba[g, 3] > 0.0
            ]
            self.assertTrue(shown, "assembly_adapter has no visible geom")
            self.assertTrue(all(cm.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in shown))

            lc = task["lift_contact_summary"]
            self.assertGreaterEqual(lc["min_finger_contacts"], 1)
            self.assertGreater(lc["min_finger_normal_N"], 5.0)
            self.assertLessEqual(lc["mean_finger_normal_N"], 30.0, f"Grip force too high: {lc}")
            self.assertLessEqual(lc["max_finger_normal_N"], 35.0, f"Peak grip force too high: {lc}")
            desc_f = max((r["finger_normal_N"] for r in rep["contact_timeline"] if r["phase"] == "descend"), default=0.0)
            self.assertEqual(desc_f, 0.0, f"Pre-grasp descent hit canister: {desc_f} N")
            self.assertEqual(lc["end_table_normal_N"], 0.0)
            self.assertEqual(task["unintended_robot_collisions"], 0, f"Robot collisions: {task['collision_events']}")
            self.assertTrue(rep["smoothness"]["all_motion_phases_smooth"], f"Motion not smooth: {rep['smoothness']}")
            self.assertEqual(rep["frame_timing"]["steps_per_video_frame"], 4.0)


if __name__ == "__main__":
    unittest.main()
