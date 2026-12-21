"""Selected-path timing and rejection contracts, without loading engines."""
import json
import unittest
from dataclasses import replace
from pathlib import Path
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.solver import HostConfig, OneWayConfig
from ars.base.contracts.physics.coupling import describe_coupling


class CouplingSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.cloth = SceneConfig.from_dict(json.loads((Path(__file__).parents[1]/'fixtures/cloth.json').read_text()))

    def test_selected_timing_and_no_config_mutation(self):
        c = replace(self.cloth, solver='mujoco', bodies=(Box('plate',(0,0,1),(.1,.1,.01)),), host=HostConfig())
        before = c.to_dict(), c.sha256
        s = describe_coupling(c)
        self.assertEqual(s['direction'], 'bidirectional_delayed')
        self.assertEqual((s['native_dt_s'],s['host_dt_s'],s['exchange_interval_s']), (.0025,.005,.02))
        self.assertEqual(s['feedback_delay_s'], .02)
        self.assertEqual(s['rigid_deformable_collision_owner'], 'SuperDex')
        self.assertNotIn('checkpoint_supported', s)
        self.assertEqual(s['checkpoint_capability_source'], 'Execution.checkpoint_capabilities')
        self.assertEqual(before, (c.to_dict(),c.sha256))
        self.assertEqual(describe_coupling(replace(c,host=replace(c.host,feedback='off')))['feedback_model'],'none')
        one = describe_coupling(replace(c,host=None,one_way=OneWayConfig()))
        self.assertEqual(one['direction'],'rigid_to_deformable')
        self.assertEqual(one['exchange_interval_s'],.0025)
        self.assertIsNone(one['feedback_delay_s'])

    def test_unimplemented_modes_are_rejected(self):
        for key in ('proxy','coupling','exchange_substeps'):
            with self.assertRaises(ValueError):SceneConfig.from_dict({**self.cloth.to_dict(),key:{}})
        with self.assertRaises(ValueError):HostConfig(feedback='exact_wrench')

    def test_point_feedback_requires_explicit_torque_limit(self):
        for kwargs in ({'feedback':'contact_points'},{'feedback':'contact_points','torque_max':0},
                       {'feedback':'auto','torque_max':1},{'feedback':'native_wrench'}):
            with self.assertRaises(ValueError):HostConfig(**kwargs)
        c=replace(self.cloth,solver='mujoco',bodies=(Box('plate',(0,0,1),(.1,.1,.01)),),
                  host=HostConfig(feedback='contact_points',torque_max=.1))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))),c)
        self.assertEqual(describe_coupling(c)['feedback_model'],'contact_points_pos_b_approx')
        legacy=replace(c,host=HostConfig())
        self.assertNotIn('torque_max',legacy.to_dict()['host'])
        self.assertNotEqual(legacy.sha256,c.sha256)

    def test_impulse_mode_requires_tet_and_explicit_limit(self):
        h=HostConfig(feedback='contact_impulse',torque_max=.1)
        with self.assertRaises(ValueError):
            replace(self.cloth,solver='mujoco',bodies=(Box('plate',(0,0,1),(.1,.1,.01)),),host=h)
        with self.assertRaises(ValueError):HostConfig(feedback='contact_impulse')

    def test_exchange_rejects_invalid_counts_and_implicit_filter(self):
        for kw in ({'exchange_substeps':1},{'feedback':'contact_impulse','torque_max':.1,'exchange_substeps':True,'alpha':1},
                   {'feedback':'contact_impulse','torque_max':.1,'exchange_substeps':2}):
            with self.assertRaises(ValueError):HostConfig(**kw)
        base=SceneConfig.from_dict(json.loads((Path(__file__).parents[2]/'examples/soft-goods/deformables/host/tet.json').read_text()))
        for n,h,m in ((4,4,3),(4,3,2),(4,4,8)):
            with self.assertRaises(ValueError):replace(base,substeps=n,host=replace(base.host,substeps=h,feedback='contact_impulse',torque_max=.1,alpha=1,exchange_substeps=m))
        c=replace(base,substeps=4,host=replace(base.host,feedback='contact_impulse',torque_max=.1,alpha=1,exchange_substeps=1))
        self.assertEqual(describe_coupling(c)['exchange_interval_s'],.005)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))),c)
