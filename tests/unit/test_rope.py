import copy
import dataclasses
import json
from pathlib import Path
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.base.records.state import validate_state


class Rope(unittest.TestCase):
    def test_declaration_and_capabilities(self):
        config,_=load_project(Path(__file__).resolve().parents[1]/'fixtures/rope.json')
        rod=config.rods[0]
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))),config)
        for key,value in (('direction',[0,0,0]),('segments',1),('anchors',['start','start']),('radius',0),('bend_ke',float('nan'))):
            with self.assertRaises(ValueError):dataclasses.replace(rod,**{key:value})
        with self.assertRaises(ValueError):dataclasses.replace(config,solver='xpbd')
        raw=config.to_dict();raw['rods'][0]['joins']=[]
        with self.assertRaises(ValueError):SceneConfig.from_dict(raw)

    def test_twist_and_shear_fields(self):
        config,_=load_project(Path(__file__).resolve().parents[1]/'fixtures/rope.json')
        rod=config.rods[0]
        keys=('shear_ke','shear_kd','twist_ke','twist_kd')
        # Absent fields stay out of the document, so existing scene fingerprints are unchanged.
        self.assertFalse(config.rod_twist_shear)
        self.assertFalse(set(keys)&set(config.to_dict()['rods'][0]))
        raw=json.loads(json.dumps(config.to_dict()));raw['rods'][0].update(shear_ke=5e4,shear_kd=.5,twist_ke=.02,twist_kd=0.)
        twisted=SceneConfig.from_dict(raw)
        self.assertTrue(twisted.rod_twist_shear)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(twisted.to_dict()))),twisted)
        self.assertNotEqual(twisted.sha256,config.sha256)
        for key,value in (('twist_ke',0.),('twist_ke',-1.),('shear_ke',float('nan')),('twist_kd',-1.),('shear_kd',True)):
            with self.assertRaises(ValueError):dataclasses.replace(rod,**{key:value})

    def test_twist_and_shear_require_vbd_rods(self):
        raw=json.loads((Path(__file__).resolve().parents[2]/'examples/soft-goods/deformables/host/rod.json').read_text(encoding='utf-8'))
        SceneConfig.from_dict(raw)
        raw['rods'][0]['twist_ke']=.02
        with self.assertRaisesRegex(ValueError,'require solver vbd'):SceneConfig.from_dict(raw)

    def test_offline_chain_layout_rejection(self):
        state=dict(schema='ars.rod-state.v5',world_id=0,generation=0,step=0,time_s=0.,config_sha256='a'*64,
                   body_names=['a','b'],body_q=[[0,0,0,0,0,0,1]]*2,body_qd=[[0]*6]*2,
                   joint_q=[0.],joint_qd=[0.],rod_spans=[dict(name='cable',start=0,end=2)])
        self.assertEqual(validate_state(state),state)
        for change in (dict(start=1),dict(end=1),dict(end=True)):
            bad=copy.deepcopy(state);bad['rod_spans'][0].update(change)
            with self.assertRaises(ValueError):validate_state(bad)
