import json
from pathlib import Path
import subprocess
import sys
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.fba import FBAConfig, FBACouplingConfig, parse

ROOT = Path(__file__).resolve().parents[2]


class FBAConfigurationTests(unittest.TestCase):
    def test_contact_partition(self):
        import numpy as np
        from ars.world.physics.backends.fba.solver import _contact_partition

        points = np.array([[0., 0., 0.], [.008, 0., 0.], [.1, 0., 0.], [.2, 0., 0.]])
        particles = np.array([2, 0, 2, 3, 1])
        shapes = np.array([0, 4, -1, -1, 0])
        extra = np.array([[-1], [-1], [1], [2], [-1]])
        order, count = _contact_partition(points, particles, extra, shapes, [4], .01)
        np.testing.assert_array_equal(order[:count], [1, 2, 4])
        np.testing.assert_array_equal(order[count:], [0, 3])
        self.assertEqual(_contact_partition(points, particles, extra, shapes, [5], .01)[1], 0)

    def test_coupling_has_no_assisted_grasps(self):
        self.assertEqual(parse(FBACouplingConfig,dict(direction='two_way')),FBACouplingConfig('two_way'))
        with self.assertRaisesRegex(ValueError,'known fields'):parse(FBACouplingConfig,dict(direction='two_way',assisted_grasps=[]))
    def data(self):
        d = json.loads((ROOT/'tests/fixtures/cloth.json').read_text())
        d.update(solver='fba',fba={})
        d['cloths'][0].update(tri_kd=0,edge_kd=0)
        return d

    def test_legacy_fba_scene_fingerprint(self):
        data = self.data()
        # Legacy fixture with rotation-free Rayleigh damping.
        self.assertEqual(SceneConfig.from_dict(data).sha256,
                         '60fe88d6b713c196bb075ac62e8cf21daa7b529c695f767e989cf9ba2309cee6')
        data['fba']['contact_partition_radius'] = .01
        self.assertEqual(SceneConfig.from_dict(data).to_dict()['fba']['contact_partition_radius'], .01)

    def test_removed_rayleigh_option_explains_upgrade(self):
        for value in (False, True):
            data = self.data()
            data['fba'] = dict(rayleigh_corotated=value, rayleigh_beta=.012, stretching_model='arap')
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'remove fba[.]rayleigh_corotated'):
                SceneConfig.from_dict(data)

    def test_truncation_fingerprint_for_changed_contact_physics(self):
        key = 'particle_self_contact_truncation'
        for options in ({'particle_enable_self_contact': True}, {'contact_stiffness': 1000.}):
            with self.subTest(options=options):
                data = dict(self.data(), fba=options)
                default = SceneConfig.from_dict(data)
                self.assertEqual(default.to_dict()['fba'][key], .85)
                options[key] = None
                disabled = SceneConfig.from_dict(data)
                self.assertIsNone(disabled.to_dict()['fba'][key])
                self.assertNotEqual(default.sha256, disabled.sha256)

    def test_roundtrip_and_legacy_omission(self):
        config = SceneConfig.from_dict(self.data())
        self.assertEqual(config,SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))))
        old = SceneConfig.from_dict(json.loads((ROOT/'tests/fixtures/cloth.json').read_text()))
        self.assertNotIn('fba',old.to_dict())
        self.assertNotIn('fba_coupling',old.to_dict())

    def test_unknown_options_and_types_rejected(self):
        for value in ({'model':1},{'integrate_with_external_rigid_solver':True},{'friction':1},
                      {'rayleigh_alpha':float('nan')},{'contact_capacity':True},{'contact_warmstart':True,'friction':False}):
            with self.subTest(value=value),self.assertRaises(ValueError):parse(FBAConfig,value)
        with self.assertRaises(ValueError):parse(FBACouplingConfig,{})

    def test_constructor_combinations_preflight(self):
        for options in ({'face_contacts':True,'friction':False},
                        {'nsn_sparse_storage':True,'nsn_schur_mode':'lite'},
                        {'nsn_lite_accumulate':True},
                        {'particle_enable_self_contact':True,'friction':False},
                        {'friction_anchors':True,'shape_particle_radius':[{'entity':'ground','radius':.001}]},
                        {'contact_stiffness':1000.,'nsn_schur_mode':'lite'},{'contact_stiffness':0.},
                        {'shape_particle_radius':[{'entity':'ground','radius':.01}]}):
            d=self.data();d['fba']=options
            with self.subTest(options=options),self.assertRaises(ValueError):SceneConfig.from_dict(d)

    def test_coupled_scenes_need_full_schur_four_substeps_no_cap(self):
        d=self.data();d.update(solver='mujoco',substeps=4,fba_coupling={'direction':'two_way'},
                               bodies=[dict(name='support',position=[0,0,.05],half_extents=[.3,.3,.05],density=1000,friction=.5)])
        d['fba']={'contact_stiffness':1000.};config=SceneConfig.from_dict(d)
        self.assertEqual(config.to_dict()['fba']['contact_stiffness'],1000.)
        self.assertNotIn('contact_stiffness',SceneConfig.from_dict(self.data()).to_dict()['fba'])
        for change,message in (({'substeps':2},'substeps'),({'fba':{'nsn_schur_mode':'lite'}},'full'),({'fba':{'lambda_cap':1.}},'lambda_cap')):
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,message):SceneConfig.from_dict(dict(d,**change))
        # one_way applies no reaction, so the delayed-exchange floor does not bind it
        self.assertEqual(SceneConfig.from_dict(dict(d,substeps=2,fba_coupling={'direction':'one_way'})).substeps,2)

    def test_unconsumed_damping_rejected(self):
        d = self.data();d['cloths'][0]['tri_kd'] = .01
        with self.assertRaisesRegex(ValueError,'does not consume'):SceneConfig.from_dict(d)

    def test_conflicts_and_stable_references(self):
        for extra in ({'solver':'xpbd'}, {'fba_coupling':{'direction':'two_way'}},
                      {'fba':{'shape_particle_radius':[{'entity':'missing','radius':.001}]}}):
            d=self.data();d.update(extra)
            with self.subTest(extra=extra),self.assertRaises(ValueError):SceneConfig.from_dict(d)

    def test_lightweight_import(self):
        result=subprocess.run([sys.executable,'-c',
            "import ars.base.contracts.scene.config,ars.world.physics.backends.fba,sys; assert 'newton' not in sys.modules; assert 'warp' not in sys.modules"],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_graph_and_world_rejected_before_engine_import(self):
        from ars.world.scene.compiler import compile_scene
        config=SceneConfig.from_dict(self.data())
        for options in ({'use_cuda_graph':True},{'use_cuda_graph':False,'num_worlds':1}):
            with self.assertRaisesRegex(ValueError,'FBA'):
                compile_scene(config,device='cpu',cache='unused',**options)
