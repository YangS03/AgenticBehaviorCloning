import json
import math
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.rules import unwrap_delta


class SceneRulesTest(unittest.TestCase):
    def test_validation(self):
        data = dict(schema_version=1, bodies=[dict(name="o",position=[0,0,1],half_extents=[.1,.1,.1])], solver='mujoco', constraints=[dict(id='axis',joint='o/twist',parent='world',anchor=[0,0,0])],
                    rules=[dict(id='r',when=dict(joint='o/twist',gte=4*math.pi),then=dict(release='axis'))])
        config = SceneConfig.from_dict(data)
        self.assertEqual(config, SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        for key, value in [('joint','missing'),('gte',float('nan'))]:
            bad = {**data,'rules':[dict(id='r',when={**data['rules'][0]['when'],key:value},then=dict(release='axis'))]}
            with self.assertRaises(ValueError):SceneConfig.from_dict(bad)
        with self.assertRaisesRegex(ValueError,'unknown release'):
            SceneConfig.from_dict({**data,'rules':[dict(id='r',when=data['rules'][0]['when'],then=dict(release='missing'))]})
        from ars.world.physics.core.assembly import resolve
        with self.assertRaisesRegex(ValueError,'unknown'):
            resolve(['o/model/twist'],'o/missing')

    def test_unwrap(self):
        samples = [(x*.2+math.pi)%(2*math.pi)-math.pi for x in range(101)]
        total = sum(unwrap_delta(b,a) for a,b in zip(samples,samples[1:]))
        self.assertAlmostEqual(total,20.)
        self.assertAlmostEqual(sum(unwrap_delta(a,b) for a,b in zip(samples,samples[1:])), -20.)
