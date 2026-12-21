"""One-way capabilities are explicit; unsupported combinations fail before allocation."""
import json,unittest
from dataclasses import replace
from pathlib import Path
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.solver import OneWayConfig
from ars.base.contracts.scene.config import SceneConfig


class OneWayTests(unittest.TestCase):
    def test_options(self):
        for kwargs in ({'full_surface':1},{'soft_contact_margin':-1},{'soft_iterations':0},{'soft_iterations':True}):
            with self.assertRaises(ValueError):OneWayConfig(**kwargs)
    def test_combinations_and_roundtrip(self):
        c=SceneConfig.from_dict(json.loads((Path(__file__).resolve().parents[1]/'fixtures/cloth.json').read_text(encoding='utf-8')))
        with self.assertRaises(ValueError):replace(c,one_way=OneWayConfig())
        with self.assertRaises(ValueError):replace(c,solver='mujoco')
        c=replace(c,solver='mujoco',bodies=(Box('plate',(0,0,1),(.1,.1,.01)),),one_way=OneWayConfig())
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))),c)
        with self.assertRaises(ValueError):replace(c,cloths=())

    def test_imported_robot_soft_scope(self):
        from ars.base.project.loading import load_project
        root=Path(__file__).resolve().parents[2]
        robot,_=load_project(root/'tests/fixtures/franka-panda.json')
        soft=SceneConfig.from_dict(json.loads((root/'tests/fixtures/soft.json').read_text(encoding='utf-8')))
        cloth=SceneConfig.from_dict(json.loads((root/'tests/fixtures/cloth.json').read_text(encoding='utf-8')))
        c=replace(robot,softs=soft.softs,one_way=OneWayConfig())
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))),c)
        # Imported robots of any number couple with cloths, soft volumes or both.
        for changed in (replace(c,softs=(),cloths=cloth.cloths),replace(c,cloths=cloth.cloths),
                        replace(c,model_robots=c.model_robots+(replace(c.model_robots[0],name='second'),)),
                        replace(c,softs=c.softs+(replace(c.softs[0],name='second'),))):
            self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(changed.to_dict()))),changed)
        with self.assertRaises(ValueError):replace(c,softs=())

    def test_self_contact_scope(self):
        from ars.base.contracts.scene.deformables import SelfContactConfig
        fixtures=Path(__file__).resolve().parents[1]/'fixtures'
        c=SceneConfig.from_dict(json.loads((fixtures/'cloth.json').read_text(encoding='utf-8')))
        c=replace(c,solver='mujoco',bodies=(Box('plate',(0,0,1),(.1,.1,.01)),),one_way=OneWayConfig())
        on=replace(c,self_contact=SelfContactConfig(distance=.003))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(on.to_dict()))),on)
        self.assertNotIn('self_contact',c.to_dict())  # default off: existing scenes and fingerprints unchanged
        with self.assertRaisesRegex(ValueError,'self_contact is qualified for VBD cloths only'):
            replace(on,one_way=None)
        soft=SceneConfig.from_dict(json.loads((fixtures/'soft.json').read_text(encoding='utf-8')))
        with self.assertRaisesRegex(ValueError,'self_contact is qualified for VBD cloths only'):
            replace(on,cloths=(),softs=soft.softs)

    def test_self_contact_solver_options(self):
        from types import SimpleNamespace
        from ars.base.contracts.scene.deformables import SelfContactConfig
        from ars.world.physics.core.assembly import _self_contact_options
        self.assertEqual(_self_contact_options(SimpleNamespace(self_contact=None)),dict(particle_enable_self_contact=False))
        c=SelfContactConfig(distance=.003,gap=.001,topological_filter=1,rest_exclusion=.002,vertex_capacity=16,edge_capacity=48)
        self.assertEqual(_self_contact_options(SimpleNamespace(self_contact=c)),dict(
            particle_enable_self_contact=True,particle_self_contact_margin=.003,particle_self_contact_gap=.001,
            particle_topological_contact_filter_threshold=1,particle_rest_shape_contact_exclusion_radius=.002,
            particle_vertex_contact_buffer_size=16,particle_edge_contact_buffer_size=48))
