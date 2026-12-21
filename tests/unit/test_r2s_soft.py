import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import r2s_support  # noqa: F401  (ARS_TEST_TMP)
from ars.agent_workflows_verified.checks import ars, mj

PRIORS = {"foam": [1e3, 1e7]}
FINITE = {"particle_q": [[0., 0., 0.]], "particle_spans": [{"name": "pad", "start": 0, "end": 1}]}


class Soft(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "evidence").mkdir()

    def ctx(self, young=8000, material="foam", objects=()):
        (self.root / "evidence/pad.json").write_text(json.dumps({"object": "pad", "params": {"young": {"level": "inferred", "material": material}}}))
        table = {"EFF-10": {"material_young_pa": PRIORS}, "ARS-03": {"devices": ["cpu"]}}
        return SimpleNamespace(ws=SimpleNamespace(root=self.root), scene={"softs": [{"name": "pad", "young": young}]}, objects=list(objects),
                               th=lambda item, key: table[item][key])

    def test_eff10_material_prior_and_eff01_finite_state(self):
        from ars.agent_workflows_verified.checks import effects
        verdict = lambda ctx: ars._soft_material(ctx)[0]["verdict"]
        self.assertEqual(verdict(self.ctx()), "pass")
        self.assertEqual(verdict(self.ctx(young=1e8)), "fail")
        self.assertEqual(verdict(self.ctx(material="unobtainium")), "unknown")
        self.assertEqual(ars._soft_material(SimpleNamespace(scene={}))[0]["verdict"], "n/a")
        self.assertEqual(effects.finite_state([FINITE])[0]["verdict"], "pass")
        self.assertEqual(effects.finite_state([{**FINITE, "particle_q": [[math.nan, 0., 0.]]}])[0]["verdict"], "fail")

    def test_scene_cannot_bind_cloth_to_the_gripper(self):
        from ars.base.contracts.scene.fba import FBACouplingConfig, parse
        from ars.front.agent_terminal.tools.scene import SCENE_TOOLS
        with self.assertRaisesRegex(ValueError, "known fields"):
            parse(FBACouplingConfig, {"direction": "two_way", "assisted_grasps": [{"entity": "towel"}]})
        self.assertNotIn("assisted_grasps", SCENE_TOOLS["ars_scene_set_deformables"][2]["properties"])

    def test_phy07_needs_the_record_and_rejects_rigid_deformers(self):
        rows = [("a", {"deformation": {"visible": True, "cue": "dents"}}), ("b", {"deformation": {"visible": False, "cue": "rigid"}}), ("c", None)]
        ctx = self.ctx(objects=[SimpleNamespace(name=n, sidecar=s) for n, s in rows])
        self.assertEqual([v["verdict"] for v in ars._deformation(ctx)], ["fail", "pass", "unknown"])

    def test_phy02a_skips_soft_supported_chain(self):
        objects = [SimpleNamespace(name=n, sidecar={"support": s}) for n, s in (("block", "pad"), ("cup", "block"), ("table", "floor"))]
        ctx = SimpleNamespace(scene={"softs": [{"name": "pad"}]}, objects=objects)
        self.assertEqual(mj.soft_supported(ctx), {"block": "pad", "cup": "block"})

    def test_fba_runs_are_eager_with_per_device_steps(self):
        table = {"ARS-03": {"steps": 500, "devices": ["cpu", "cuda:0"], "fba_steps": {"cpu": 50, "cuda:0": 500}},
                 "PHY-02": {"settle_s": 1., "displacement_max_m": .001, "rotation_max_deg": .5}}
        def th(item, key):
            return table[item][key]
        calls = []
        def run_ars(ws, args, base):
            calls.append(args)
            return True, {"status": "COMPLETE"}, "", ""
        ctx = SimpleNamespace(ws=SimpleNamespace(config={"ars": {"candidate": "x"}}, scene_json="scene.json"), run_dir=self.root, objects=[],
                              scene={"control_hz": 50, "fba": {}}, thresholds=table, th=th, pre_trial={"ARS-03"})
        with (patch.dict("os.environ", CUDA_VISIBLE_DEVICES="mock"),
              patch("ars.agent_workflows_verified.checks.stability.verdict", return_value=ars.V("PHY-02b", "scene", "pass", "ars")),
              patch.object(ars, "run_ars", run_ars), patch.object(ars, "identity", lambda ctx: {}),
              patch.object(ars, "lanes", lambda ctx: (None, None)), patch.object(ars, "write_module", lambda *a: "out")):
            ars.run(ctx)
        runs = [(a[a.index("--device") + 1], a[a.index("--steps") + 1], "--eager" in a) for a in calls]
        self.assertEqual(runs, [("cpu", "50", True), ("cuda:0", "500", True)])

    def test_comparison_draws_soft_surface(self):
        from ars.agent_workflows_verified.driver.replay import comparisons
        Image.new("RGB", (32, 24), "gray").save(self.root / "frame.png")
        (self.root / "cameras.json").write_text(json.dumps({"frames": [dict(frame_id=0, file="frame.png", width=32, height=24, camera="c", t_s=0.,
            intrinsic_matrix=[[30, 0, 16], [0, 30, 12], [0, 0, 1]], camera_to_world_opencv=[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 2], [0, 0, 0, 1]])]}))
        particles = [[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]]
        import base64
        import hashlib
        import zlib
        from ars.base.records.samples import write_samples
        write_samples(self.root / "states.npz", [{"body_q": [], "particle_q": particles}])
        states = {"file": "states.npz", "sha256": hashlib.sha256((self.root / "states.npz").read_bytes()).hexdigest(), "t_s": [0.]}
        (self.root / "replay.json").write_text(json.dumps({"samples": states}))
        raw = np.array([[0, 1, 2], [0, 2, 3]], "<u4").tobytes()
        meta = {"data": base64.b64encode(zlib.compress(raw)).decode(), "sha256": hashlib.sha256(raw).hexdigest()}
        records = [{"section": "deformables", "value": {"entity_id": "pad", "start": 0, "end": 4, "triangles": meta}}]
        bridge = SimpleNamespace(records=lambda root: records, startup=SimpleNamespace(manifest={}))
        rows = json.loads(Path(comparisons(bridge, {"principal_camera": "c"}, self.root / "cameras.json", self.root, self.root / "replay.json", ports=None)).read_text())
        self.assertTrue((np.load(Path(rows[0]["render"]).with_suffix(".npz"))["seg"] == 0).all())


if __name__ == "__main__":
    unittest.main()
