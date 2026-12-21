"""S0 particle goals: frame statistics, intervals, replay and batched refusal."""
import math
import unittest
from types import SimpleNamespace
from ars.base.contracts.world_frame import cloth_corner
from ars.base.tasks.goals import GoalEvaluator
from ars.base.tasks.definition import Goal


class ParticleGoals(unittest.TestCase):
    def test_frame_statistics_distance_and_hold(self):
        s = dict(time_s=0., body_names=['table'], body_q=[[1., 2., 0., 0., 0., math.sqrt(.5), math.sqrt(.5)]],
                 particle_q=[[1., 2., 1.], [1., 4., 3.], [3., 2., 1.]],
                 particle_spans=[dict(name='cloth', start=0, end=3)], particle_sets={'cloth/edge': [0, 1], 'cloth/corner': [2]})
        for stat, value in [('mean', 1.), ('min', 0.), ('max', 2.)]:
            leaf = Goal.parse(dict(kind='particle_set_axis', subject='cloth/edge', frame='table', index=0,
                                   stat=stat, lower=value-1e-12, upper=value+1e-12))
            self.assertEqual(Goal.parse(leaf.to_dict()), leaf)
            self.assertTrue(GoalEvaluator(leaf)(s).success)
            self.assertAlmostEqual(GoalEvaluator(leaf)(s).metrics['goal.value'], value)
        distance = math.sqrt(6.)
        leaf = dict(kind='particle_set_distance', subject='cloth/edge', other='cloth/corner', lower=distance, upper=distance)
        goal = Goal.parse(dict(kind='hold_for', seconds=.5, of=[leaf]))
        evaluator = GoalEvaluator(goal)
        self.assertFalse(evaluator(s).success)
        self.assertTrue(evaluator(dict(s, time_s=.5)).success)
        moved = dict(s, time_s=.6, particle_q=[[1.,2.,1.], [1.,4.,3.], [9.,2.,1.]])
        self.assertFalse(evaluator(moved).success)
        scene = SimpleNamespace(bodies=[SimpleNamespace(name='table')], objects=[], model_robots=[], robots=[],
                                cloths=[SimpleNamespace(name='cloth', sets=[SimpleNamespace(name='edge'), SimpleNamespace(name='corner')])],
                                softs=[], particles=[], cables=[])
        goal.bind(scene)
        with self.assertRaisesRegex(ValueError, 'unknown goal particle set'):
            Goal.parse(dict(leaf, other='cloth/missing')).bind(scene)
        from ars.app.learning.tasks.goal.rewards import GoalProgram
        with self.assertRaisesRegex(ValueError, 'host GoalEvaluator'):
            GoalProgram(goal, s, 1, 'cpu')

    def test_rotated_grid_center(self):
        from ars.base.contracts.world_frame import compose_pose
        center, size, q = [1., 2., 3.], [.2, .4], [0., 0., math.sqrt(.5), math.sqrt(.5)]
        corner = cloth_corner(center, size, q)
        actual = compose_pose([*corner, *q], [size[0]/2, size[1]/2, 0., 0., 0., 0., 1.])[:3]
        for a, b in zip(actual, center):self.assertAlmostEqual(a, b)


class ClothContract(unittest.TestCase):
    def test_objects_cloth_requires_two_way_and_grasp_settings(self):
        import json
        from pathlib import Path
        from ars.base.contracts.scene.config import SceneConfig
        raw = json.loads((Path(__file__).parents[1]/'fixtures/cloth.json').read_text())
        raw.update(solver='mujoco', substeps=4, fba={'contact_stiffness':1000.}, fba_coupling={'direction':'two_way'},
                   objects=[dict(name='table',pack=str(Path('manifest.json').resolve()),pack_sha256='0'*64,source_root=str(Path('.').resolve()))])
        raw['cloths'][0].update(tri_kd=0.,edge_kd=0.)
        SceneConfig.from_dict(raw)
        self.assertEqual(SceneConfig.from_dict(dict(raw,fba_coupling={'direction':'one_way'})).fba_coupling.direction,'one_way')
        for change, message in [(dict(fba=None),'two_way'),
                                (dict(substeps=2),'substeps'),(dict(fba={'contact_stiffness':1000.,'nsn_schur_mode':'lite'}),'full'),
                                (dict(fba={'contact_stiffness':1000.,'lambda_cap':1.}),'lambda_cap'),(dict(fba={}),'contact_stiffness')]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,message):SceneConfig.from_dict(dict(raw,**change))

    def test_deep_particle_contact_is_an_abnormal_end(self):
        from ars.base.sim.health import Thresholds, grade
        depth = 1.1*Thresholds().penetration_hard_m
        result = grade([dict(step=[1],time_s=[.001],particle_penetration_m=[depth])])
        self.assertEqual(result['severity'],'INVALID')
        self.assertIn('PEN_FAIL',result['flags'])
        self.assertAlmostEqual(result['measures']['particle_penetration_m'],depth)

    def test_trial_refuses_direct_and_nested_particle_actions(self):
        import threading
        from ars.app.runtime.session.worker import _Controller
        controller = _Controller.__new__(_Controller)
        controller.lease = None
        controller.trial = object()
        controller.service = SimpleNamespace(execution=SimpleNamespace(config=SimpleNamespace(cloths=[SimpleNamespace(name='cloth')])))
        connection = SimpleNamespace(alive=threading.Event())
        connection.alive.set()
        for name,extra in [('pin_particles',{}),('release_particles',{}),
                           ('move_particles',dict(position=[0,0,0],quaternion=[0,0,0,1],steps=1)),
                           ('ride_particles',dict(body='object',local=[[0.,0.,0.]]))]:
            action = dict(name=name,payload=dict(entity='cloth',set='edge',**extra))
            command = dict(schema='ars.command.v1',generation=0,request_id='test',**action)
            with self.subTest(name=name):
                result = controller.dispatch(connection,dict(kind='command',command=command))
                self.assertIn('forbidden during trials',result['error'])
        action = dict(name='pin_particles',payload=dict(entity='cloth',set='edge'))
        command = dict(schema='ars.command.v2',generation=0,request_id='test',name='interaction_begin',
                       payload=dict(transaction_id='trial',action=action))
        self.assertIn('forbidden during trials',controller.dispatch(connection,dict(kind='command',command=command))['error'])


class ClothTools(unittest.IsolatedAsyncioTestCase):
    async def test_grid_preflight_and_tier_tags(self):
        from pathlib import Path
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.scene import SceneTools, SCENE_TOOL_TAGS
        from ars.front.agent_terminal.tools.core import ArsTools
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.session.common import ToolError
        tools = SceneTools()
        tools._repo = lambda: SimpleNamespace(root=Path('.'),scene=lambda:{})
        tools._scene_fields = AsyncMock(return_value={})
        row = dict(name='cloth',kind='grid',center=[0,0,1],size=[.12,.12],spacing=.005)
        with self.assertRaisesRegex(ToolError,'contact_stiffness'):
            await tools.ars_scene_set_deformables([],cloths=[row],backend='fba')
        tools._scene_fields.assert_not_called()
        with self.assertRaisesRegex(ToolError,'exceeds probe/budget'):
            await tools.ars_scene_set_deformables([],cloths=[dict(row,size=[1.,1.])],contact_stiffness=1000.)
        tools._scene_fields.assert_not_called()
        with self.assertRaisesRegex(ToolError,'world-fixation evidence'):
            await tools.ars_scene_set_deformables([],cloths=[dict(row,fixed_sets=['c00'])],contact_stiffness=1000.)
        tools._scene_fields.assert_not_called()
        await tools.ars_scene_set_deformables([],cloths=[row],contact_stiffness=1000.)
        fields = tools._scene_fields.call_args.args[1]
        report = tools._scene_fields.call_args.kwargs['cloth_report']
        self.assertEqual(fields['cloths'][0]['name'],'cloth')
        self.assertEqual(fields['cloths'][0]['position'],[-.06,-.06,1.])
        self.assertEqual(fields['fba_coupling']['direction'],'two_way')
        import json
        from ars.base.records.artifacts import RunContext
        root = RunContext.create(task_id='cloth-world-evidence',candidate_commit='0'*40).temporary
        (root/'evidence').mkdir()
        tools._repo = lambda: SimpleNamespace(root=root,scene=lambda:{})
        evidence = root/'evidence/cloth.json'
        evidence.write_text(json.dumps(dict(fixed_sets={'c00':dict(frame='arm',level='observed',cue='visible clamp')})))
        tools._scene_fields.reset_mock()
        with self.assertRaisesRegex(ToolError,'frame=world'):
            await tools.ars_scene_set_deformables([],cloths=[dict(row,fixed_sets=['c00'])],contact_stiffness=1000.)
        tools._scene_fields.assert_not_called()
        evidence.write_text(json.dumps(dict(fixed_sets={'c00':dict(frame='world',level='observed',cue='visible world clamp')})))
        await tools.ars_scene_set_deformables([],cloths=[dict(row,fixed_sets=['c00'])],contact_stiffness=1000.)
        self.assertEqual(tools._scene_fields.call_args.args[1]['cloths'][0]['fixed_sets'],['c00'])
        self.assertEqual(report['particles'],625)
        self.assertEqual(tags.untagged({'cloth_report':report},SCENE_TOOL_TAGS['ars_scene_set_deformables'][1]),[])
        for tier in (1,2,3):
            listed = {t['name'] for t in ArsTools.catalogue(tags.access(tier))}
            self.assertEqual('ars_cloth_state' in listed,tier<3)
            self.assertEqual('ars_scene_set_deformables' in listed,tier==1)
        sample = dict(centroid=[0,0,1],bbox={'min':[0,0,1],'max':[1,1,1]},coverage=1.,max_stretch=0.,height={'min':1.,'max':1.,'mean':1.},
                      sets={'all':[.5,.5,1]},contacts=[dict(body='table',rows=1,normal_N=1.,tangent_N=.1,Fz_N=-1.)],
                      leaves=[dict(value=1.)],particle_penetration_m=0.,cloth_faces_penetrating_rigid_hulls=2,step=0,time_s=0.,solver=dict(contact_rows=1,coverage_cell_m=.0025))
        self.assertEqual(tags.untagged(sample,SCENE_TOOL_TAGS['ars_cloth_state'][1]),[])


    async def test_cloth_defaults_spacing_fabric_stiffness_and_face_contact_radius(self):
        from pathlib import Path
        from unittest.mock import AsyncMock
        from ars.front.agent_terminal.tools.scene import SceneTools

        tools = SceneTools()
        tools._repo = lambda: SimpleNamespace(root=Path('.'), scene=lambda: {})
        tools._scene_fields = AsyncMock(return_value={})
        # Omitted spacing on a 0.60x0.34 m terry towel targets high resolution within the FBA contact-row budget.
        towel = dict(name='towel', kind='grid', center=[0, 0, .8], size=[.6, .34], fabric='terry')
        await tools.ars_scene_set_deformables([], cloths=[towel], contact_stiffness=1000.)
        declared = tools._scene_fields.call_args.args[1]['cloths'][0]
        report = tools._scene_fields.call_args.kwargs['cloth_report']
        self.assertGreaterEqual(report['particles'], 2200)
        self.assertLessEqual(report['estimate']['contact_rows'], 5250)
        self.assertAlmostEqual(declared['tri_ke'], 158.)
        self.assertAlmostEqual(declared['edge_ke'], 3e-6)
        self.assertAlmostEqual(declared['particle_radius'], .4 * report['spacing_m'][0], places=4)
        # Explicit stretch/bend override fabric defaults; face_contacts tightens particle radius to 0.25*spacing.
        tools._scene_fields.reset_mock()
        await tools.ars_scene_set_deformables(
            [], cloths=[dict(towel, spacing=.009375, thickness=.004, stretch=200., bend=1e-5)],
            fba=dict(face_contacts=True), contact_stiffness=1000.)
        declared2 = tools._scene_fields.call_args.args[1]['cloths'][0]
        self.assertAlmostEqual(declared2['tri_ke'], 200.)
        self.assertAlmostEqual(declared2['edge_ke'], 1e-5)
        self.assertAlmostEqual(declared2['particle_radius'], max(.002, .25 * .009375), places=6)

    async def test_plain_cloth_defaults_to_uipc_with_fabric_units_sets_and_checks(self):
        import json
        from pathlib import Path
        from unittest.mock import AsyncMock
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.records.artifacts import RunContext
        from ars.base.records.state import validate_state
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.session.common import ToolError
        from ars.front.agent_terminal.tools.scene import SceneTools, SCENE_TOOL_TAGS
        from ars.agent_workflows_verified.flows.human2sim.checks.contacts import coverage

        tools = SceneTools()
        tools._repo = lambda: SimpleNamespace(root=Path('.'), scene=lambda: {})
        tools._scene_fields = AsyncMock(return_value={})
        towel = dict(name='towel', kind='grid', center=[0, 0, .8], size=[.6, .34], fabric='terry',
                     sets=[dict(name='marked_hem', axis=0, lower=0., upper=.05)], color=[.85, .8, .7])
        await tools.ars_scene_set_deformables([], cloths=[towel])
        fields = tools._scene_fields.call_args.args[1]
        report = tools._scene_fields.call_args.kwargs['cloth_report']
        self.assertEqual(report['backend'], 'uipc')
        self.assertEqual(fields['cloths'], [])
        self.assertEqual(fields['solver'], 'mujoco')
        self.assertIsNone(fields['fba'])
        uipc = fields['cloth_uipc']
        self.assertTrue(uipc['auto_colliders'])
        self.assertEqual(uipc['tolerance'], 'tight')
        self.assertAlmostEqual(uipc['cloth_friction'], .5)
        c = uipc['cloths'][0]
        # 6 mm default spacing on 0.60x0.34 m -> 100x57 cells = 5,858 verts
        self.assertEqual(c['cells'], [100, 57])
        self.assertEqual(report['particles'], 5858)
        self.assertAlmostEqual(c['areal_density'], .475)
        self.assertAlmostEqual(c['stretch_stiffness'], 2. * 158. / .7)
        self.assertAlmostEqual(c['shear_young'], 2. * 1.3 * 158.)
        self.assertAlmostEqual(c['bending'], 3e-6 / 2.)
        self.assertAlmostEqual(c['thickness'], .15 * .006, places=6)
        self.assertEqual(c['color'], [.85, .8, .7])
        self.assertEqual({s['name'] for s in c['sets']}, {'c00', 'c10', 'c01', 'c11', 'marked_hem'})
        # Round-trips through SceneConfig and binds cloth particle Goals.
        cfg = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', cloth_uipc=uipc))
        Goal.parse(dict(kind='particle_set_distance', subject='towel/marked_hem', other='towel/c10', lower=0., upper=.2)).bind(cfg)
        Goal.parse(dict(kind='particle_set_axis', subject='towel/all', index=2, stat='mean', lower=.7, upper=.9)).bind(cfg)
        with self.assertRaisesRegex(ValueError, 'unknown goal particle set'):
            Goal.parse(dict(kind='particle_set_axis', subject='towel/missing', index=2, stat='mean', lower=0., upper=1.)).bind(cfg)
        # Tier tags accept the uipc cloth_report; h2s contact check recognizes cloth_uipc names; state validates cloth_uipc.
        self.assertEqual(tags.untagged({'cloth_report': report}, SCENE_TOOL_TAGS['ars_scene_set_deformables'][1]), [])
        cov = coverage([{'id': 'c1', 'object': 'towel', 'relation': 'manipulated'}], None, cfg.to_dict())
        self.assertEqual(cov['missing_objects'], [])
        validate_state(dict(schema='ars.particle-state.v4', world_id=0, generation=0, step=0, time_s=0.,
                            config_sha256='0'*64, body_names=['table'], body_q=[[0.,0.,0.,0.,0.,0.,1.]],
                            body_qd=[[0.,0.,0.,0.,0.,0.]],
                            particle_q=[[0.,0.,.8]], particle_qd=[[0.,0.,0.]],
                            particle_spans=[dict(name='towel', start=0, end=1)], particle_sets={'towel/c00': [0]},
                            cloth_uipc={'frame': 0}))
        # Finer spacing allowed; >50k verts refused; conflicts refused.
        tools._scene_fields.reset_mock()
        await tools.ars_scene_set_deformables([], cloths=[dict(towel, spacing=.005, fabric='woven_cotton')],
                                              cloth_uipc=dict(tolerance='fast', colliders=[dict(body='table/top', friction=.4)]))
        uipc2 = tools._scene_fields.call_args.args[1]['cloth_uipc']
        self.assertEqual(uipc2['cloths'][0]['cells'], [120, 68])
        self.assertAlmostEqual(uipc2['cloths'][0]['thickness'], .00055 / 2., places=6)
        self.assertTrue(uipc2['auto_colliders'])
        tools._scene_fields.reset_mock()
        await tools.ars_scene_set_deformables([], cloths=[towel], cloth_uipc=dict(colliders=[dict(body='table/top', friction=.4)], auto_colliders=False))
        self.assertFalse(tools._scene_fields.call_args.args[1]['cloth_uipc']['auto_colliders'])
        self.assertEqual(uipc2['tolerance'], 'fast')
        for bad_kwargs, msg in [
            (dict(softs=[], cloths=[dict(towel, spacing=.001)]), 'exceeds limit'),
            (dict(softs=[dict(name='s')], cloths=[towel], backend='uipc'), 'cannot be combined'),
            (dict(softs=[], cloths=[towel], backend='uipc', contact_stiffness=1000.), 'FBA options'),
            (dict(softs=[], cloths=[towel], backend='fba', cloth_uipc=dict(tolerance='fast'), contact_stiffness=1000.), 'cloth_uipc'),
            (dict(softs=[], cloths=[towel], backend='vbd'), 'uipc'),
        ]:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(ToolError, msg):
                    await tools.ars_scene_set_deformables(**bad_kwargs)
        # fixed_sets on uipc enforce world-fixation evidence just like FBA.
        with self.assertRaisesRegex(ToolError, 'world-fixation evidence'):
            await tools.ars_scene_set_deformables([], cloths=[dict(towel, fixed_sets=['c00'])])
        root = RunContext.create(task_id='uipc-world-evidence', candidate_commit='0'*40).temporary
        (root / 'evidence').mkdir()
        (root / 'evidence/towel.json').write_text(json.dumps(dict(fixed_sets={'c00': dict(frame='world', level='observed', cue='clamp')})))
        tools._repo = lambda: SimpleNamespace(root=root, scene=lambda: {})
        await tools.ars_scene_set_deformables([], cloths=[dict(towel, fixed_sets=['c00'])])
        self.assertEqual(tools._scene_fields.call_args.args[1]['cloth_uipc']['cloths'][0]['fixed_sets'], ['c00'])
        # Clearing cloths=[] clears cloth_uipc as well.
        await tools.ars_scene_set_deformables([], cloths=[])
        cleared = tools._scene_fields.call_args.args[1]
        self.assertEqual(cleared['cloths'], [])
        self.assertIsNone(cleared['cloth_uipc'])
