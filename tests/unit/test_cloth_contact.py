"""Validate the explicit contact and static-shape contract before model allocation."""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.deformables import SelfContactConfig
from ars.base.contracts.scene.geometry import StaticShape


class ContactConfigTests(unittest.TestCase):
    def test_invalid_contact(self):
        for values in ({'distance':0},{'gap':-1},{'rest_exclusion':-1},
                       {'topological_filter':True},{'vertex_capacity':0},{'edge_capacity':1.5}):
            with self.subTest(values=values), self.assertRaises(ValueError):SelfContactConfig(**values)

    def test_invalid_shape(self):
        for values in ({'kind':'capsule'},{'radius':0},{'radius':.1,'half_extents':(1,1,1)},
                       {'quaternion':(0,0,0,0)},{'name':'ground'}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                StaticShape(**{**dict(name='ball',kind='sphere',position=(0,0,0),radius=.1),**values})

    def test_roundtrip_and_legacy_fingerprint(self):
        p=Path(__file__).resolve().parents[1]/'fixtures/cloth.json'
        config=SceneConfig.from_dict(json.loads(p.read_text(encoding='utf-8')))
        self.assertEqual(config.sha256,'57eaa13af020697b6986f05c4eb5a5777c8cd781a92c414c75b4c881e1b3ea57')
        changed=replace(config,self_contact=SelfContactConfig(),statics=(StaticShape('ball','sphere',(0,0,0),radius=.1),))
        self.assertEqual(changed,SceneConfig.from_dict(json.loads(json.dumps(changed.to_dict()))))
        with self.assertRaises(ValueError):replace(config,statics=(StaticShape(config.cloths[0].name,'sphere',(0,0,0),radius=.1),))
