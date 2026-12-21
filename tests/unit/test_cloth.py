import dataclasses
import json
from pathlib import Path
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.base.records.state import validate_state

FIXTURE=Path(__file__).resolve().parents[1]/'fixtures/cloth.json'


class Cloth(unittest.TestCase):
    def test_strict_cloth_schema_and_capabilities(self):
        config,_=load_project(FIXTURE)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))),config)
        raw=json.loads(FIXTURE.read_text())
        for key,value in (('cells',[0,4]),('areal_density',-1),('particle_radius',0),('quaternion',[0,0,0,2]),('tri_ke',float('nan')),('zero_rest_angle',1)):
            bad=json.loads(FIXTURE.read_text());bad['cloths'][0][key]=value
            with self.assertRaises(ValueError):SceneConfig.from_dict(bad)
        for solver in ('xpbd','genesis','unknown'):
            with self.assertRaises(ValueError):SceneConfig.from_dict({**raw,'solver':solver})
        # solver vbd simulates free boxes with its cloths (test_solver_scope VBDFreeBox), not with self_contact
        boxed={**raw,'bodies':[{'name':'body','position':[0,0,1],'half_extents':[.1,.1,.1]}]}
        self.assertEqual(len(SceneConfig.from_dict(boxed).bodies),1)
        with self.assertRaisesRegex(ValueError,'free boxes only'):SceneConfig.from_dict({**boxed,'self_contact':{}})

    def test_particle_reader_shape_and_coverage(self):
        state={'schema':'ars.particle-state.v4','world_id':0,'step':0,'generation':0,'time_s':0.,'config_sha256':'0'*64,'body_names':[],'body_q':[],'body_qd':[],'particle_q':[[0.,0.,1.]],'particle_qd':[[0.,0.,0.]],'particle_spans':[{'name':'cloth','start':0,'end':1}]}
        validate_state(state)
        validate_state({**state,'particle_sets':{'cloth/tip':[0]}})
        with self.assertRaisesRegex(ValueError,'invalid particle set indices'):
            validate_state({**state,'particle_sets':{'cloth/tip':[1]}})
        for key,value in (('particle_qd',[]),('particle_q',[[0,float('nan'),1]]),('particle_spans',[{'name':'cloth','start':1,'end':2}])):
            with self.assertRaises(ValueError):validate_state({**state,key:value})
