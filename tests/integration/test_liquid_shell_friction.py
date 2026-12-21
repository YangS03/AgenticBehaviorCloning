"""An unrelated towel stays on a 15-degree ramp when a liquid shell is active."""
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.world.assets.sources import digest
from ars.world.scene.compiler import compile_scene


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda') and importlib.util.find_spec('uipc'),
                     'CUDA and pyuipc required')
class LiquidShellFriction(unittest.TestCase):
    def test_towel_stays_on_ramp(self):
        rotation = Rotation.from_euler('y', 15., degrees=True).as_quat().tolist()
        towel = dict(name='towel', position=[0., 0., .535], quaternion=rotation,
                     size=[.11, .11], cells=[6, 6], fabric='cotton')
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            path = Path(tmp) / 'pouch.npz'
            np.savez(path, vertices=np.array([[0., 0., 0.], [.08, 0., 0.], [0., .08, 0.], [0., 0., .08]]),
                     faces=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))
            pouch = dict(name='pouch', position=[1., 0., .005], fabric='silicone_bladder',
                         surface=dict(root=tmp, path=path.name, license='CC0-1.0', sha256=digest(path)))
            ramp = dict(name='ramp', kind='box', position=[0., 0., .5], quaternion=rotation,
                        half_extents=[.50, .30, .02], friction=.5)
            coupling = dict(d_hat=.0006, max_dt=.02, cloth_friction=.5, liquid_shell='pouch',
                            cloths=[towel, pouch], colliders=[dict(body='world', shapes=['ramp'], friction=.5)])
            water = dict(name='water', material='water', spacing_m=.0065,
                         fill=dict(volume_ml=1., region=[[1.005, .005, .01], [1.025, .025, .03]]))
            config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', control_hz=50., substeps=2,
                                                bodies=[], ground_height=0., statics=[ramp],
                                                cloth_uipc=coupling, particles=[water]))
            slides = []
            for shell in (None, 'pouch'):
                scene = replace(config, cloth_uipc=replace(config.cloth_uipc, liquid_shell=shell))
                e = compile_scene(scene, device=os.environ['ARS_TEST_DEVICE'], use_cuda_graph=True,
                                  cache=Path(os.environ['ARS_CACHE_ROOT']))
                try:
                    cloth = effect(e, 'cloth_uipc')
                    start = cloth.cloth_positions('towel').mean(axis=0)
                    for _ in range(50):
                        e.step()
                    displacement = cloth.cloth_positions('towel').mean(axis=0) - start
                    slides.append(np.linalg.norm(displacement[:2]))
                finally:
                    e.close()
            self.assertLess(max(slides), .01)
            self.assertAlmostEqual(*slides, delta=.001)
