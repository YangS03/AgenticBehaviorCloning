"""Polyline authority and static-post contract validation."""
from dataclasses import replace
import json,unittest
from pathlib import Path
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.geometry import StaticShape


class CenterlineTests(unittest.TestCase):
    def base(self):return SceneConfig.from_dict(json.loads((Path(__file__).resolve().parents[1]/'fixtures/rope.json').read_text(encoding='utf-8')))
    def test_nodes_are_authoritative(self):
        c=self.base();r=replace(c.rods[0],nodes=((0,0,1),(.1,0,1),(.1,.2,1)))
        self.assertAlmostEqual(r.length,.3);self.assertEqual(r.segments,2);self.assertEqual(r.start,(0.,0.,1.));self.assertEqual(r.direction,(1.,0.,0.))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(replace(c,rods=(r,)).to_dict()))).rods[0],r)
        for nodes in ([],[(0,0,0),(1,0,0)],[(0,0,0),(0,0,0),(1,0,0)],[(0,0,0),(1,0,0),(1,float('nan'),0)]):
            with self.assertRaises(ValueError):replace(r,nodes=nodes)
    def test_explicit_cylinder(self):
        post=StaticShape('post','cylinder',(0,0,0),radius=.1,half_height=.2,contact_ke=10000.,contact_kd=.1)
        c=replace(self.base(),statics=(post,));self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))),c)
        for values in ({'half_height':None},{'half_height':-1},{'half_extents':(1,1,1)},{'contact_kd':-1}):
            with self.assertRaises(ValueError):replace(post,**values)
