"""Unit, geometric audit, and GPU loco-manipulation physics tests for examples/sensing-render/art-studio."""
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
    "wall_",
    "concrete_",
    "win_",
    "mural_",
    "charcoal_accent",
)


class ArtStudioStaticTests(unittest.TestCase):
    def test_repo_size_within_cap(self):
        """Committed showcase files stay <= 1.0 MB with no mp4/step/bulk artifacts or host paths."""
        files = [p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        total = sum(p.stat().st_size for p in files)
        self.assertLessEqual(total, 1_024_000, f"art-studio raw size {total} exceeds 1.0 MB cap")
        for p in files:
            self.assertNotIn(p.suffix.lower(), {".mp4", ".step", ".stp", ".stl"})
        ref = HERE / "reference.jpg"
        self.assertTrue(ref.is_file(), "missing reference.jpg")
        self.assertLessEqual(ref.stat().st_size, 80_000, "reference.jpg exceeds 80 KB cap")
        cfg_files = (
            list((HERE / "evidence" / "look").glob("*.json"))
            + list((HERE / "packs").rglob("*.xml"))
            + [HERE / "scene.json", HERE / "anymal-c-piper-mount.json"]
        )
        for cfg in cfg_files:
            raw = cfg.read_text(encoding="utf-8")
            self.assertNotRegex(raw, HOST_PATH)

    def test_no_primitive_built_visible_props(self):
        """Every visible non-architectural prop in studio, pedestals, and vessel packs is a real mesh."""
        bad: list[str] = []
        for pack_id in ("studio", "pedestals", "vessel"):
            pdir = HERE / "packs" / pack_id
            root = ET.parse(pdir / f"{pack_id}.xml").getroot()
            for g in root.iter("geom"):
                if g.get("group") == "3":
                    continue
                name = g.get("name", "")
                if pack_id == "studio" and name.startswith(ARCH_PREFIXES):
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
        """Mesh-vs-mesh overlap of every visible static object pair (and props vs walls) <= 3.0 mm."""
        import audit_scene

        res = audit_scene.run_audit()
        bad = [r for r in res["overlaps"] if not r["ok"]]
        self.assertTrue(res["overlap_all_ok"], f"Visual overlaps > {audit_scene.OVERLAP_LIMIT_MM} mm: {bad}")
        self.assertLessEqual(res["overlap_max_mm"], audit_scene.OVERLAP_LIMIT_MM)


    def test_composed_anymal_piper_mount_has_visible_mesh(self):
        """Composed ANYmal C + PiPER pack has a visible CNC mesh on assembly_adapter bridging hatch -> PiPER base."""
        import mujoco
        import numpy as np
        import run

        cache_env = os.environ.get("ARS_CACHE_ROOT")
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            pack = run.compose_anymal_piper(tpath / "pack", Path(cache_env) if cache_env else (tpath / "cache"))
            prov = json.loads((pack / "provenance.json").read_text(encoding="utf-8"))
            self.assertIsNone(prov.get("seat"), f"Mount should sit flush without auto-seat lift: {prov.get('seat')}")
            model = mujoco.MjModel.from_xml_path(str(pack / "anymal-c-piper" / "model.xml"))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            adap_id = model.body("assembly_adapter").id
            shown = [
                g for g in range(model.ngeom)
                if model.geom_bodyid[g] == adap_id
                and model.geom_group[g] in (0, 1, 2)
                and model.geom_rgba[g, 3] > 0.0
            ]
            self.assertTrue(shown, "assembly_adapter has no visible geom")
            self.assertTrue(
                all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in shown),
                f"Expected mesh visual(s) on assembly_adapter, got types {[int(model.geom_type[g]) for g in shown]}",
            )
            b_pos = data.xpos[model.body("base").id]
            b_mat = data.xmat[model.body("base").id].reshape(3, 3)
            zs = []
            for g in shown:
                mid = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                zs.append(((w - b_pos) @ b_mat)[:, 2])
            all_z = np.concatenate(zs)
            self.assertLessEqual(abs(float(all_z.min()) - 0.0785), 0.002, f"Mount bottom {all_z.min():.4f} not flush to hatch 0.0785")
            self.assertLessEqual(abs(float(all_z.max()) - 0.2005), 0.001, f"Mount top {all_z.max():.4f} not flush to PiPER base 0.2005")


class ArtStudioLocoManipulationPhysicsTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("ARS_RUN_SHOWCASE_PHYSICS") == "1",
        "Set ARS_RUN_SHOWCASE_PHYSICS=1 to run full GPU ANYmal+PiPER loco-manipulation & 3-LiDAR check",
    )
    def test_walk_pick_carry_place_and_lidars(self):
        """Full GPU simulation verifies 4-foot RL locomotion, real contact pick/carry/place, 0 collisions, and 3 LiDARs."""
        import run

        pack_env = os.environ.get("ARS_ART_STUDIO_PACK")
        cache_env = os.environ.get("ARS_CACHE_ROOT")
        with tempfile.TemporaryDirectory() as tmp:
            rep = run.run_showcase(
                Path(tmp),
                device="cuda:0",
                robot_pack=Path(pack_env) if pack_env else None,
                cache_root=Path(cache_env) if cache_env else None,
                render_video=False,
            )
            manip = rep["manipulation"]
            self.assertTrue(manip["task_passed"], f"Loco-manipulation failed: {manip}")
            self.assertLessEqual(manip["pre_contact_drift_mm"], 2.0)
            self.assertGreaterEqual(manip["lift_m"], 0.08)
            self.assertGreaterEqual(manip["carry_contact_ratio"], 0.98)
            self.assertGreater(manip["carry_mean_finger_normal_N"], 0.5)
            self.assertEqual(manip["pick_lifted"]["ped_b_normal_N"], 0.0)
            self.assertGreater(manip["final_settle"]["ped_c_normal_N"], 0.3)
            self.assertEqual(manip["final_settle"]["finger_normal_N"], 0.0)
            self.assertLessEqual(manip["place_xy_error_mm"], 40.0)
            self.assertLessEqual(manip["place_tilt_deg"], 10.0)
            self.assertEqual(rep["unintended_robot_collisions"], 0, f"Collisions: {rep['unintended_collision_samples']}")
            for fb in run.FOOT_BODIES:
                self.assertGreaterEqual(rep["foot_contacts"][fb]["stance_samples"], 10, f"Foot {fb} missing stance")
                self.assertGreater(rep["foot_contacts"][fb]["mean_stance_N"], 50.0)
            self.assertEqual(len(rep["lidars"]), 2)
            for snap in rep["lidars"]:
                for sname in ("velodyne-vlp-16", "livox-mid-360", "hokuyo-ust-10lx"):
                    self.assertGreater(snap["sensors"][sname]["returns"], 500)
            self.assertEqual(rep["frame_timing"]["steps_per_video_frame"], 2.0)


if __name__ == "__main__":
    unittest.main()
