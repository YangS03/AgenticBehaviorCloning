"""The outside of a bent strap stays filled in each ray tracer."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class StripRender(unittest.TestCase):
    def test_bent_edge(self):
        import warp as wp
        from ars.world.render.registry import renderers
        if not wp.is_cuda_available():
            self.skipTest('CUDA required')
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('nyx_fast', 'ovrtx_fast'):
                with self.subTest(renderer=name):
                    if name not in renderers():
                        self.skipTest(name + ' unavailable')
                    subprocess.run([sys.executable, __file__, tmp, name], check=True)


if __name__ == '__main__':
    from ars.base.contracts.scene.config import SceneConfig
    from ars.base.contracts.scene.robots import ModelRobotInstance
    from ars.world.assets.build.pack import write_pack
    from ars.world.assets.mjcf.strip import segmented_strip
    from ars.world.render.registry import renderers
    from ars.world.scene.compiler import compile_scene

    root, renderer = Path(sys.argv[1]), sys.argv[2]
    (root / 'band').mkdir(exist_ok=True)
    (root / 'band/model.xml').write_text(segmented_strip(
        [.035, .035], [.02]*3, .005, mass=.01, stiffness=.034, damping=.00048, limit=1.05, rgb=(.05, .9, .08)))
    sha = write_pack(root, 'band', 'band/model.xml')
    band = ModelRobotInstance('band', str(root / 'packs/band/manifest.json'), sha, str(root),
                              position=(0., 0., .2), initial_joints={'bend1': 1.05})
    scene = SceneConfig(bodies=(), objects=(band,), solver='mujoco')
    execution = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=root / 'cache', warmup=False)
    spec = renderers()[renderer]
    backend = spec.create(execution, root)
    # Side view centred on the axle. At the near edge each mm spans ten pixels.
    view = dict(width=256, height=256, intrinsics=dict(fx=1000., fy=1000., cx=127.5, cy=127.5),
                world_from_optical=[[0, 0, -1, .11], [1, 0, 0, .035], [0, -1, 0, .2], [0, 0, 0, 1]],
                options=spec.resolve_options({}))
    try:
        with execution.read_state() as state:
            for _ in range(3):
                rgb = backend.finish(backend.capture(state, view))[0]['color']
        # The wedge between square ends would expose the background below the pivot.
        wedge = np.asarray(rgb)[134:141, 130:136, :3].astype(float)
        np.testing.assert_array_less(wedge[..., 0] + 15, wedge[..., 1])
    finally:
        backend.close()
