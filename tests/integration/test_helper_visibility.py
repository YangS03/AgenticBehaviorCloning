import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.render_export import export_render_scene
from ars.world.scene.compiler import compile_scene


class HelperVisibility(unittest.TestCase):
    def test_collision_and_thermal_roles(self):
        box = dict(position=[0, 0, 1], half_extents=[.05]*3, kinematic=True)
        bodies = [dict(box, name='source'), dict(box, name='drawn', role='visual+collision'),
                  dict(box, name='ordinary'), dict(box, name='movable', kinematic=False),
                  dict(box, name='proxy', role='collision')]
        nodes = [dict(name=name, capacity_j_k=1, setpoint_k=310) for name in ('source', 'drawn', 'movable')]
        static = dict(name='wall', kind='box', position=[0, 0, 0], half_extents=[1]*3, role='collision')
        config = SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=bodies,
                                            statics=[static], thermal=dict(nodes=nodes)))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            sim = compile_scene(config, device='cpu', cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp)),
                                use_cuda_graph=False)
            try:
                shapes = {s.label: s for s in export_render_scene(sim).shapes}
                for name in ('source', 'drawn', 'ordinary', 'movable', 'proxy', 'wall'):
                    shape = shapes[name]
                    visible = name in ('drawn', 'ordinary', 'movable')
                    self.assertEqual((shape.source_visual, shape.visual, shape.collision, shape.display_fallback),
                                     (visible, visible, True, False), name)
            finally:
                sim.close()
