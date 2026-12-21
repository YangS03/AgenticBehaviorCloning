"""Nyx draws MJCF material textures where MuJoCo's renderer does: the same top-down camera over the texture
fixture (tests/unit/mjcf_texture_scene.py), compared per region by the correlation of the pixel colours."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / 'unit'))  # shared fixtures, as test_r2s_ars.py does

import mjcf_texture_scene as fixture

WIDTH, HEIGHT, F = 400, 200, 450.
HEIGHT_M = 2.5  # camera height above the object frame
# Regions in the object frame (x0, x1, y0, y1, z): floor beside the crate, the crate top, the decal top.
REGIONS = {"floor": (-.9, .3, .15, .45, 0.), "crate": (-.47, -.13, -.08, .08, .35), "decal": (.42, .58, -.08, .08, .31)}


def view():
    z = fixture.POSITION[2] + HEIGHT_M
    return {"schema": "ars.render-view.v1", "enabled": True, "seq": 1, "renderer": "nyx_reference",
            "width": WIDTH, "height": HEIGHT, "intrinsics": {"fx": F, "fy": F, "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2},
            "world_from_optical": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, z], [0, 0, 0, 1]],
            "quality": 95, "fps_cap": 60, "options": {}}


def pixels(region):
    x0, x1, y0, y1, z = region
    depth = HEIGHT_M - z
    u = [round((WIDTH - 1) / 2 + F * x / depth) for x in (x0, x1)]
    v = [round((HEIGHT - 1) / 2 - F * y / depth) for y in (y1, y0)]
    return slice(v[0], v[1]), slice(u[0], u[1])


def structure(a, b):
    """Mean over RGB of the Pearson correlation of two images' pixels (0 when either is flat)."""
    a, b = (np.asarray(x, float).reshape(-1, 3) for x in (a, b))
    out = []
    for c in range(3):
        sa, sb = a[:, c].std(), b[:, c].std()
        out.append(0. if sa < 1e-6 or sb < 1e-6 else float(np.corrcoef(a[:, c], b[:, c])[0, 1]))
    return float(np.mean(out))


class NyxMatchesMuJoCo(unittest.TestCase):
    def test_textured_regions(self):
        if importlib.util.find_spec("newton") is None:
            self.skipTest("Newton unavailable")
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        from r2s_support import Sandbox, run_rec
        box = Sandbox()
        try:
            scene = box.init("scene")
            xml = fixture.write(scene)
            code, _, err = run_rec("edit", "-m", "textured object", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            env = dict(os.environ, MUJOCO_GL="egl")
            result = subprocess.run([sys.executable, "-B", __file__, str(scene / "scene.json"), str(xml), str(box.root)],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            nyx, mj = (np.load(box.root / f"{name}.npy") for name in ("nyx", "mujoco"))
        finally:
            box.cleanup()
        scores = {name: structure(nyx[pixels(r)], mj[pixels(r)]) for name, r in REGIONS.items()}
        print("nyx_reference vs MuJoCo structure:", json.dumps(scores), flush=True)
        for name, score in scores.items():
            self.assertGreaterEqual(score, .8, name)


if __name__ == "__main__":
    # Nyx's SDK globals require a fresh process; MuJoCo renders the object's MJCF alone from the same camera.
    import mujoco
    from ars.base.project.loading import load_project
    from ars.world.render.registry import renderers
    from ars.world.scene.compiler import compile_scene
    scene_json, xml, folder = sys.argv[1:]
    config, _ = load_project(Path(scene_json))
    execution = compile_scene(config, device="cuda:0", use_cuda_graph=False, cache=Path(folder) / "cache")
    spec = renderers({})["nyx_reference"]
    current = dict(view(), options=spec.resolve_options({}))
    backend = spec.create(execution, Path(folder))
    try:
        for _ in range(4):
            with execution.read_state() as state:
                rgb = backend.finish(backend.capture(state, current))[0]["color"]
    finally:
        backend.close()
    np.save(Path(folder) / "nyx.npy", np.asarray(rgb)[..., :3])
    mj = mujoco.MjSpec.from_file(xml)
    mj.worldbody.add_camera(name="top", pos=[0, 0, HEIGHT_M], fovy=math.degrees(2 * math.atan(HEIGHT / 2 / F)))
    model = mj.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        renderer.update_scene(data, camera="top")
        np.save(Path(folder) / "mujoco.npy", renderer.render())
