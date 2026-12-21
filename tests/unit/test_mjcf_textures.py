"""MJCF material textures (base.contracts.render.mjcf_texture) reach ARS's renderers and the real2sim agent renders
with one mapping, and both sides agree on every shape's material (the comparison VIS-05 makes)."""
import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import mjcf_texture_scene as fixture
from r2s_support import Sandbox, run_rec


class SceneTextures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Sandbox()
        cls.scene = cls.box.init("scene")
        cls.png = (fixture.write(cls.scene).parent / "textures" / "quad.png").resolve()
        code, _, err = run_rec("edit", "-m", "textured object", "--scene", str(cls.scene))
        assert code == 0, err

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_agent_renders_and_ars_agree(self):
        from ars.agent_workflows_verified.scene_tools import render
        from ars.agent_workflows_verified.checks.ars import _same_material
        from ars.agent_workflows_verified.scene_tools.rendering import bundle as bundle_mod, looks
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        from ars.base.records.artifacts import checked_root
        from ars.base.project.loading import load_project
        from ars.app.runtime.session import visual
        from ars.app.runtime.media import appearance_probe
        from ars.base.contracts.render.scene import srgb_to_linear
        from ars.world.render.scene import mjcf_uv, render_scene
        from ars.world.scene.compiler import compile_scene
        ws = Workspace(self.scene)
        path, profile, expected, notes = render.ars_appearance(ws)
        by_geom = {label.rsplit("/", 1)[-1]: material for label, material in expected.items()}
        png = str(self.png)
        self.assertEqual(by_geom["floor"]["textures"], {"base_color_texture": {"path": png, "projection": "mjcf"}})
        self.assertEqual(by_geom["decal"]["textures"], {"base_color_texture": {
            "path": png, "projection": "mesh", "transform": {"scale": [2.0, 3.0]}}})
        # the geom rgba wins; MJCF rgba is sRGB, decoded to linear as ARS does
        np.testing.assert_allclose(by_geom["crate"]["base_color"], srgb_to_linear((.9, .6, .6)), atol=1e-6)
        self.assertEqual(by_geom["dots"]["textures"], {})  # builtin: rgba alone, as ARS shows it
        np.testing.assert_allclose(by_geom["dots"]["base_color"], srgb_to_linear((.2, .4, .6)), atol=1e-6)
        self.assertIn("MJCF textures ARS cannot map show their mean colour times rgba: 1 geom(s): T/dots (builtin texture)", notes)
        self.assertFalse(any("texture" in rule for rule in profile["materials"]))  # ARS reads MJCF textures from the MJCF

        _, _, geometry = render._load(argparse.Namespace(), ws)
        mats = bundle_mod.materials(geometry)
        uvs = {label: (group["uvs"], group["vertices"], group["faces"]) for group in bundle_mod.groups(geometry, mats)
               for label in group["labels"]}
        geoms = {g.label: g for g in geometry.geoms}
        floor, crate = geoms["T/floor"], geoms["T/crate"]
        corner = {tuple(np.round(p, 6)): tuple(np.round(uv, 6)) for p, uv in zip(floor.local[floor.faces].reshape(-1, 3),
                                                                                    uvs["T/floor"][0].reshape(-1, 2))}
        # MuJoCo: s = .5 + x / 2 size_x, t = .5 - y / 2 size_y, times texrepeat (4, 2); v = 1 - t (OBJ convention)
        self.assertEqual(corner, {(-1., -.5, 0.): (0., -1.), (1., -.5, 0.): (4., -1.), (1., .5, 0.): (4., 1.), (-1., .5, 0.): (0., 1.)})
        top = [i for i, f in enumerate(crate.faces) if np.allclose(crate.local[f][:, 2], .05)]
        crate_uvs = bundle_mod.uv_mod.corner_uvs(crate, dict(zip([g.label for g in geometry.geoms], mats))["T/crate"]["base_color_texture"])
        # texuniform: texrepeat (10, 10) times the box size (.2, .1)
        np.testing.assert_allclose(np.sort(crate_uvs[top].reshape(-1, 2), axis=0)[[0, -1]], [[0., 0.], [2., 1.]], atol=1e-9)

        cache = checked_root(Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP"))))
        out = cache / "shapes.json"
        appearance_probe.main(ws.scene_json, path, cache, out)
        rows = json.loads(out.read_text(encoding="utf-8"))["shapes"]
        want = {label.replace("-", "_"): material for label, material in expected.items()}
        rows = {label: row for label, row in rows.items() if label.replace("-", "_") in want}  # as VIS-05
        self.assertEqual(len(rows), len(want))
        for label, row in rows.items():
            got = looks.ars_effective(row["rule"], row["shape_color"], row["mesh"] if row["source_material"] else None)
            self.assertTrue(_same_material(got, want[label.replace("-", "_")]), (label, got))
        self.assertEqual(sorted(label.rsplit("/", 1)[-1] for label, row in rows.items() if row["source_material"]),
                         ["crate", "decal", "dots", "floor"])

        config, _ = load_project(ws.scene_json)
        execution = compile_scene(config, device="cpu", use_cuda_graph=False, cache=cache)
        shapes = {s.label.rsplit("/", 1)[-1]: s for s in render_scene(execution).shapes}
        for name in ("floor", "crate"):  # ARS's UVs at the agent render's corners
            g = geoms[f"T/{name}"]
            np.testing.assert_allclose(mjcf_uv(g.local[g.faces], shapes[name]), uvs[f"T/{name}"][0].reshape(-1, 2), atol=1e-9)
        front = {s["shape_index"]: s for s in visual.describe(execution)["shapes"]}  # the browser viewport
        front = {name: front[shape.index] for name, shape in shapes.items()}
        for name in ("floor", "crate", "decal"):
            self.assertIn("texture", front[name])
        # the textured factor is the linear base colour (three.js reads Color(r, g, b) as linear)
        np.testing.assert_allclose(front["crate"]["rgba"], [*srgb_to_linear((.9, .6, .6)), 1.], atol=1e-6)
        self.assertNotIn("texture", front["dots"])
        np.testing.assert_allclose(front["dots"]["color"][:3], srgb_to_linear((.2, .4, .6)), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
