"""Pure boundary contracts and legacy identity checks."""
import json,unittest
from dataclasses import replace
from pathlib import Path
from ars.base.contracts.scene.deformables import ParticleSet
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.protocol.commands import Command


class SetTests(unittest.TestCase):
    def test_bad_selectors(self):
        for values in ({'indices':[]},{'indices':[0,0]},{'indices':[True]},{'indices':[-1]},
                       {'indices':[0],'axis':0},{'axis':True,'lower':0,'upper':1},
                       {'axis':0,'lower':1,'upper':0},{'axis':2,'lower':0,'upper':float('nan')}):
            with self.subTest(values=values),self.assertRaises(ValueError):ParticleSet('set',**values)

    def test_roundtrip_and_fixed_reference(self):
        path=Path(__file__).resolve().parents[1]/'fixtures/cloth.json'
        c=SceneConfig.from_dict(json.loads(path.read_text(encoding='utf-8')))
        self.assertEqual(c.sha256,'57eaa13af020697b6986f05c4eb5a5777c8cd781a92c414c75b4c881e1b3ea57')
        cloth=replace(c.cloths[0],sets=(ParticleSet('base',indices=(0,1)),),fixed_sets=('base',))
        changed=replace(c,cloths=(cloth,))
        self.assertEqual(changed,SceneConfig.from_dict(json.loads(json.dumps(changed.to_dict()))))
        with self.assertRaises(ValueError):replace(cloth,fixed_sets=('missing',))

    def test_motion_command_validation(self):
        base=dict(schema='ars.command.v1',request_id='move',generation=0,name='move_particles',
                  payload=dict(entity='cloth',set='edge',position=[0,0,1],quaternion=[0,0,0,1],steps=3))
        Command.from_dict(base)
        for change in ({'steps':0},{'steps':True},{'position':[0,0]},{'quaternion':[0,0,0,0]},{'set':'bad/path'}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                Command.from_dict({**base,'payload':{**base['payload'],**change}})
