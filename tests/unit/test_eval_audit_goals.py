"""Recorded-sample Goal oracles and review-only regressions."""
import math
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from ars.app.evaluation.checkpoint import EvaluationCheckpoint
from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.trial import Trial
from ars.base.tasks.definition import Budgets, GOAL_KINDS, Goal
from ars.base.tasks.goals import GoalEvaluator


def state(name):
    return dict(kind='object_state', subject=name, lower=1)


def sample(step):
    unit = [0., 0., 0., 1.]
    yaw = [0., 0., math.sqrt(.5), math.sqrt(.5)]
    particle_q = [[-1., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [1., 0., 0.],
                  [0., -1., 0.], [0., 1., 0.], [0., 0., .5]]
    joint = lambda name, i: dict(label=name + '/rig/hinge', type='REVOLUTE', q_start=i, qd_start=i)
    shape = dict(centre=[0., 0., 0.], extents=[2., 1., .5], face_angles=[.5])
    sheet = dict(diagonal_m=2., layer_count_max=2, height_span_m=.5, coverage=.5,
                 creases=[dict(angle_rad=.5, rest_origin=[0., 0.], rest_direction=[1., 0.], span_frac=1.)],
                 rest_samples=dict(n=2, u=[-1., 1.], v=[-1., 1.], xyz=[[0., 0., 0.]]*4))
    return dict(step=step, time_s=step/4, generation=0, worker_session_id='audit',
                playback=dict(running=False), object_states=dict(done=int(step==4), x=1, y=0),
                body_names=['base', 'tool', 'r/0', 'r/1', 'cut/0'],
                body_q=[[1., 2., 0., *yaw], [1., 3., 0., *yaw], [0., 0., .5, *unit],
                        [0., 0., 1.5, *unit], [0., 0., 0., *unit]],
                articulations=dict(entities=[dict(joints=[joint('blue', 0)]), dict(joints=[joint('red', 1),joint('switch', 2)])]),
                effectors=[dict(id='blue', coordinates=[0]), dict(id='red', coordinates=[1])],
                joint_q=[-1., .5, float(step==2)], joint_qd=[-2., .25],
                body_qd=[[0.]*6, [3., 0., 4., 0., 0., .5], *([[0.]*6]*3)], temperature_k=dict(tool=300.),
                particle_q=particle_q, particle_spans=[dict(name=n, start=a, end=b) for n,a,b in
                    [('water',0,2), ('ink',2,4), ('bag',0,7)]],
                rod_spans=[dict(name='r', start=2, end=4)], particle_loads=dict(tool=[0., 0., -2.]),
                particle_regions=dict(water=dict(active=2, counts=dict(cup=1), volumes_ml=dict(cup=1.), fractions=dict(cup=.5))),
                cut_history=[dict(parent='cut/0', normal=[1., 0., 0.])],
                pieces={'cut': {'cut/0': .5}}, piece_shapes={'cut': {'cut/0': shape}},
                contact_pairs=dict(valid=True, pairs=[['red/hand', 'tool', 1, 2.]], patches=[['red/hand','tool',.5]]),
                embroidery=dict(threads=dict(thread=dict(count=2))), cloth_uipc=dict(sheets=dict(sheet=sheet)),
                film_state=dict(film=dict(peeled_fraction=.5)), surface_fluids=dict(cup=dict(coverage=.5)),
                surface_canvas=dict(page=dict(target_iou=.5), screen=dict(text='AB', presses=2, events=[], held=[])),
                surface_state=dict(page=dict(remaining=.5, revision=0, mask='', polish=dict(gloss_at_least=[.5]*101))))


def cases():
    """Exact boundary values independently calculated from sample()."""
    def leaf(kind, subject, value, **fields):
        return dict(kind=kind, subject=subject, lower=value, upper=value, **fields)
    line = [[0., 0., 0.], [1., 0., 0.]]
    box = dict(box=[2., 2., 2.])
    x, ends = state('x'), state('done')
    return [
        leaf('body_axis','tool',3,index=1), leaf('joint','red',.5,index=0),
        dict(kind='button_sequence',buttons=['switch/hinge'],expected=['switch/hinge'],pressed=.8,released=.2),
        leaf('object_joint','red/hinge',.5), leaf('object_joint_velocity','red/hinge',.25),
        leaf('body_speed','tool',5), leaf('body_speed','tool',.5,stat='angular'),
        leaf('object_link_axis','tool',1,frame='base',index=0), x,
        dict(kind='relative_pose',subject='tool',frame='base',position=[1.,0.,0.],
             quaternion=[0.,0.,0.,-1.],position_tolerance=1e-6,angle_tolerance=1e-6),
        leaf('temperature','tool',300), leaf('particle_set_axis','water',2,index=0,stat='extent'),
        leaf('particle_set_distance','water',0,other='ink'), leaf('liquid_volume','water',1,container='cup'),
        leaf('particle_load','tool',2), leaf('piece_count','cut',1), leaf('piece_length','cut',.5),
        leaf('piece_volume','cut/0',.5), leaf('piece_extent','cut',2,index=0), leaf('piece_aspect','cut',2,index=1),
        leaf('piece_face_angle','cut',.5), leaf('cut_angle','cut',0,axis=0),
        leaf('contact_force','red',2,targets=['tool']), leaf('contact_patch_area','red',.5),
        leaf('contact_time','red',1), leaf('indentation','water',0,index=2),
        leaf('rod_path','r',0,points=[[0.,0.,0.],[0.,0.,2.]]),
        leaf('rod_end','r',0,index=1,position=[0.,0.,2.]), leaf('rod_twist','r',0),
        leaf('rod_route','r',2,points=[[0.,0.,.5],[0.,0.,2.]],position_tolerance=.01),
        leaf('point_in_region','cut/0',1,points=[[0.,0.,0.]],region=box),
        leaf('bodies_in_region','cut/0',1,region=box), leaf('pieces_in_region','cut',1,region=box),
        leaf('particles_in_region','water',1,region=box),
        leaf('mixing_index','water',1,other='ink',region=box,grid=[2,1,1]),
        leaf('beanbag_shape','bag',.5,stat='loft'), leaf('crease_angle','sheet',.5),
        leaf('fold_line_error','sheet',0,points=line), leaf('fold_alignment','sheet',0,points=line),
        leaf('sheet_layers','sheet',2), leaf('sheet_flatness','sheet',.5), leaf('sheet_outline','sheet',.5,stat='coverage'),
        leaf('stitch','thread/count',2), leaf('film_state','film',.5,metric='peeled_fraction'),
        leaf('surface_pattern','cup',.5,metric='coverage'), leaf('surface_canvas','page',.5,metric='target_iou'),
        dict(kind='surface_clean',surface='page',threshold=.5),
        dict(kind='surface_polished',surface='page',gloss=.5,fraction=.5), dict(kind='display_text',subject='screen',text='AB'),
        dict(kind='python',source="def check(s):\n    return s['joint_q'][1] == .5",
             statement='Red joint is at its target.', obvious='The second coordinate belongs to red.'),
        dict(kind='all',of=[x,x]),dict(kind='any',of=[state('y'),x]),dict(kind='at_least',k=2,of=[x,x,state('y')]),
        dict(kind='sequence',of=[x,x]),dict(kind='sequence',strict=True,of=[x,ends]),dict(kind='always',of=[x]),dict(kind='during',of=[x,x,state('y')]),
        dict(kind='once',of=[x]),dict(kind='hold_for',seconds=1.,of=[x])]


def trial(goal):
    payload = dict(task='audit', period_s=.25, agents=True, usage={}, samples=None,
                   plan_goals={}, rollout=False, goal_evaluation=False)
    with patch('ars.app.evaluation.trial.load_task', return_value=SimpleNamespace(goal=goal,budgets=Budgets(),max_steps=8)):
        return Trial(payload, 4)


def replay(goal, samples, restore):
    runner = trial(goal)
    runner.start(samples[0])
    for s in samples[1:]:
        runner.observe(s)
        if restore and s['step']==2:
            runner.resume(samples, 2)
            runner.observe(dict(s, generation=1))
            break
    if restore:
        for s in samples:
            if s['step']>2:runner.observe(dict(s,generation=1))
    return runner.verdict['state'], runner.verdict['coord']['step'], runner.evaluator.goal_results


def recorded(device):
    import torch
    # Publish float32 fields to host using the same recorded values on either device.
    def publish(row):
        if isinstance(row, list) and row and all(type(x) is float for x in row):
            return torch.tensor(row, device=device, dtype=torch.float32).tolist()
        if isinstance(row, list):return [publish(x) for x in row]
        if isinstance(row, dict):return {k:publish(v) for k,v in row.items()}
        if type(row) is float:return torch.tensor(row, device=device, dtype=torch.float32).item()
        return row
    return [publish(sample(i)) for i in range(5)]


class RecordedGoals(unittest.TestCase):
    def test_kind_matrix(self):
        streams = [recorded('cpu')]
        if os.getenv('ARS_AUDIT_CUDA')=='1':streams.append(recorded('cuda:0'))
        self.assertEqual({g['kind'] for g in cases()}, GOAL_KINDS)
        for raw in cases():
            with self.subTest(kind=raw['kind']):
                goal = Goal.parse(dict(kind='all',of=[raw,state('done')]))
                reference = replay(goal, streams[0], False)
                self.assertEqual(reference[:2], ('succeeded',4))
                for stream in streams:
                    for stride in (1,2):
                        for restore in (False,True):
                            self.assertEqual(replay(goal,stream[::stride],restore), reference)
                leaf = goal.of[0]
                if leaf.kind not in ('relative_pose','python','display_text') and not leaf.of and leaf.upper is not None:
                    evaluator = GoalEvaluator(replace(leaf, lower=-2, upper=-1))
                    self.assertFalse([evaluator(s).success for s in streams[0]][-1])

    def test_serialized_evaluation_context_each_kind(self):
        from pathlib import Path
        from ars.base.tasks.definition import load_task
        task = load_task(Path(__file__).resolve().parents[1] / 'fixtures/reach-task.json')
        for raw in cases():
            with self.subTest(kind=raw['kind']):
                goal = Goal.parse(raw)
                evaluator = GoalEvaluator(goal)
                owner = SimpleNamespace(task=replace(task,goal=goal), evaluator=evaluator, episode=task.episode(0),
                                        _done=False, start_state=None, execution=SimpleNamespace(step_count=task.scene.control_hz))
                checkpoint = EvaluationCheckpoint(owner, 1, fleet=False)
                for i in range(3):evaluator(sample(i))
                field, = checkpoint.capture()
                expected = [evaluator(sample(i)) for i in (3,4)]
                evaluator.reset()
                checkpoint.restore({field.name:field}, owner.execution.step_count)
                self.assertEqual([evaluator(sample(i)) for i in (3,4)], expected)

    def test_revision_cannot_bind_to_other_robot(self):
        goal = Goal.parse(dict(kind='object_joint',subject='red/hinge',lower=.5))
        row = sample(4)
        self.assertTrue(GoalEvaluator(goal)(row).success)
        row['articulations']['entities'].pop()
        runner = trial(goal)
        runner.start(row)
        self.assertEqual(runner.verdict['state'], 'error')
        self.assertIn('red/hinge',runner.verdict['reason'])

    def test_during_close_boundary(self):
        goal = Goal.parse(dict(kind='during',of=[state('x'),state('open'),state('end')]))
        evaluator = GoalEvaluator(goal)
        for i,(x,start,end) in enumerate([(0,0,1),(1,1,0),(0,0,1)]):
            row = sample(i)
            row['object_states'].update(x=x,open=start,end=end)
            self.assertTrue(evaluator(row).success)


def judged_at_stride(goal, rows, stride):
    from unittest.mock import Mock
    from ars.app.runtime.session.stepping import advance_steps
    from ars.app.runtime.session.trial_requests import TrialRequests
    from threading import Condition
    # Keep the trial alive so even an initially true always is judged to the end.
    runner = trial(Goal.parse(dict(kind='all',of=[goal.to_dict(),state('never')])))
    for row in rows:row['object_states']['never']=0
    service = Mock(profile=None,step_sample=None,_tcp_goals={},checkpoints=False)
    service.execution.step_count=0
    service.execution.rule_events=None
    service.execution.effects=()  # no ControlStack: the trial records no control stream
    service.watch.active=False
    def step(count):service.execution.step_count+=count
    service.execution.step.side_effect=step
    service.publish_state.side_effect=lambda:rows[service.execution.step_count]
    controller=TrialRequests()
    controller.service,controller.trial,controller.trial_lock=service,None,Condition()
    controller.bus=SimpleNamespace(snapshot=rows[0])
    controller.batch_runner=Mock()
    controller.start_trial(object(),runner)
    for end in range(stride,len(rows),stride):
        advance_steps(service,stride)
        runner.observe(rows[end])
    return runner.evaluator.goal_results['goal.0']


class Regressions(unittest.TestCase):
    def test_during_open_tick_counts(self):
        g = Goal.parse(dict(kind='during',of=[state('y'),state('x'),state('x')]))
        self.assertFalse(GoalEvaluator(g)(sample(0)).success)

    def test_once_inside_during_starts_at_open(self):
        g = Goal.parse(dict(kind='during',of=[dict(kind='once',of=[state('x')]),state('y')]))
        evaluator = GoalEvaluator(g)
        evaluator(sample(0))
        row = sample(1)
        row['object_states'].update(x=0,y=1)
        self.assertFalse(evaluator(row).success)

    def test_hum18_final_keep_only(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.card import start_problems
        g = dict(kind='always',of=[state('x')])
        holds = lambda raw: GoalEvaluator(Goal.parse(raw))(sample(0)).success
        self.assertTrue(holds(g))
        self.assertTrue(start_problems([],g,holds))

    def test_hum18_unchanged_sequence(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.card import start_problems
        g = dict(kind='sequence',of=[state('x'),state('x')])
        holds = lambda raw: GoalEvaluator(Goal.parse(raw))(sample(0)).success
        self.assertTrue(start_problems([('repeat',g)],g,holds))

    def test_sparse_hold_cannot_certify_intervening_breach(self):
        g = Goal.parse(dict(kind='hold_for',seconds=1,of=[state('x')]))
        rows = [sample(i) for i in range(5)]
        rows[1]['object_states']['x'] = 0
        for stride in (1,2):self.assertFalse(judged_at_stride(g,rows,stride))

    def test_sparse_always_cannot_certify_intervening_breach(self):
        g = Goal.parse(dict(kind='always',of=[state('x')]))
        rows = [sample(i) for i in range(5)]
        rows[1]['object_states']['x'] = 0
        for stride in (1,2):self.assertFalse(judged_at_stride(g,rows,stride))

    def test_sparse_once_keeps_transit(self):
        g = Goal.parse(dict(kind='once',of=[state('y')]))
        rows = [sample(i) for i in range(5)]
        rows[1]['object_states']['y'] = 1
        for stride in (1,2):self.assertTrue(judged_at_stride(g,rows,stride))

    def test_one_sided_piece_length(self):
        g = Goal.parse(dict(kind='piece_length',subject='cut',upper=.5))
        self.assertTrue(GoalEvaluator(g)(sample(0)).success)

    def test_contact_nan_is_not_touch(self):
        g = Goal.parse(dict(kind='contact_time',subject='red',lower=.25))
        evaluator = OnlineEvaluator(g)
        for i in (0,1):
            row = sample(i)
            row['contact_pairs']['pairs'][0][-1] = math.nan
            self.assertFalse(evaluator(row)['success'])

    def test_count_with_unequal_particle_volumes(self):
        g = Goal.parse(dict(kind='particles_in_region',subject='water',region='cup',stat='count',lower=2))
        row = sample(0)
        # Of two active particles, one inside has nine times the remaining volume of the one outside.
        row['particle_regions']['water']['fractions']['cup'] = .9
        result = GoalEvaluator(g)(row)
        self.assertEqual(result.metrics['goal.value'],1)
        self.assertFalse(result.success)

    def test_disjoint_crease_segments(self):
        g = Goal.parse(dict(kind='fold_line_error',subject='sheet',points=[[0,0,0],[1,0,0]],upper=.01))
        row = sample(0)
        crease = row['cloth_uipc']['sheets']['sheet']['creases'][0]
        crease.update(rest_origin=[2.,0.],rest_endpoints=[[2.,0.],[3.,0.]])
        self.assertFalse(GoalEvaluator(g)(row).success)

    def test_restore_plan_goal_keeps_prior_success(self):
        runner = trial(Goal.parse(state('done')))
        runner.rollout = True
        runner.plan['tap'] = OnlineEvaluator(Goal.parse(state('y')))
        rows = [sample(i) for i in range(4)]
        rows[1]['object_states']['y'] = 1
        runner.start(rows[0])
        for row in rows[1:]:runner.observe(row)
        expected = runner.goals['plan.tap']
        runner.resume(rows,2)
        runner.observe(dict(rows[2],generation=1))
        runner.observe(dict(rows[3],generation=1))
        self.assertEqual(runner.goals['plan.tap'],expected)

    def test_restore_discards_future_boundary_labels(self):
        runner = trial(Goal.parse(dict(kind='all',of=[state('y'),state('done')])))
        rows = [dict(sample(i),joint_qd=[0.],body_qd=[[0.]*6]*5) for i in range(4)]
        rows[0]['checkpoints'] = dict(mode='boundaries')
        runner.start(rows[0])
        runner.observe(rows[1])
        rows[2]['object_states']['y'] = 1
        runner.observe(rows[2])
        runner.resume(rows,1)
        runner.observe(dict(rows[1],generation=1))
        runner.observe(dict(rows[2],generation=1))
        hits = [e for e in runner.events if e['kind']=='boundary' and 'goal.0' in e['label']]
        self.assertEqual([e['generation'] for e in hits],[0,1])

    def test_at_least_above_half(self):
        goal = Goal.parse(dict(kind='at_least',fraction=.5000000001,of=[state('x'),state('y')]))
        self.assertFalse(GoalEvaluator(goal)(sample(0)).success)

    def test_absent_active_particles(self):
        goal = Goal.parse(dict(kind='particle_set_axis',subject='water',index=2,lower=1))
        row = sample(0)
        row['particle_flags'] = [0]*len(row['particle_q'])
        runner = trial(goal)
        runner.start(row)
        self.assertIsNone(runner.verdict)
        self.assertFalse(runner.evaluator.goal_results['goal'])

    def test_contact_goal_does_not_pass_removed_subject(self):
        goal = Goal.parse(dict(kind='contact_force',subject='removed',upper=1))
        self.assertFalse(GoalEvaluator(goal)(sample(0)).success)

    def test_boundary_waits_for_body_motion(self):
        from ars.app.runtime.session.segments import SettledGoals
        settled = SettledGoals()
        row = dict(joint_qd=[],body_qd=[[2.,0.,0.,0.,0.,0.]],playback=dict(running=True))
        self.assertIsNone(settled.observe(row,{'goal.0':True}))
        row['playback']['running'] = False
        self.assertIsNone(settled.observe(row,{'goal.0':True}))


def volume_trace(device):
    """One active particle travels from the sole interior voxel through a solid voxel and back."""
    import numpy as np
    import warp as wp
    from ars.world.physics.core.particles.measures import Measures
    grid = np.zeros((4,3,3),dtype=np.uint8)
    grid[1,1,1],grid[2,1,1] = 1,2
    cavity = SimpleNamespace(name='cup',body=0,origin=np.zeros(3),r=.01,up=2,sign=1,rim=.03,floor=0.,
                             device_grid=wp.array(grid,dtype=wp.uint8,device=device))
    model = SimpleNamespace(particle_count=1,device=device,particle_flags=wp.array([1],dtype=int,device=device),
                            gravity=wp.array([[0.,0.,-9.81]],dtype=wp.vec3,device=device))
    measures = Measures(model,[cavity],[('water',0,1)],wp.array([.001],dtype=float,device=device),[])
    poses = wp.array([[0.,0.,0.,0.,0.,0.,1.]],dtype=wp.transform,device=device)
    goal = Goal.parse(dict(kind='liquid_volume',subject='water',container='cup',lower=.0009))
    evaluator = GoalEvaluator(goal)
    hits = []
    for x in (.015,.025,.045,.015):
        p = wp.array([[x,.015,.015]],dtype=wp.vec3,device=device)
        measures.update(p,poses)
        row = measures.regions(np.zeros((1,3)))
        hits.append(evaluator(dict(particle_regions=row)).success)
    return hits


class VolumeSource(unittest.TestCase):
    def test_exit_and_reentry(self):
        devices = ['cpu','cuda:0'] if os.getenv('ARS_AUDIT_CUDA')=='1' else ['cpu']
        for device in devices:
            trace = volume_trace(device)
            self.assertEqual([trace[i] for i in (0,2,3)],[True,False,True])

    def test_solid_voxel_excluded(self):
        self.assertFalse(volume_trace('cpu')[1])

class PrecisionRegressions(unittest.TestCase):
    def test_canvas_stroke_length_keeps_precision(self):
        import numpy as np
        from ars.world.physics.effects.common.writing.readout import canvas_readout
        field = np.zeros((1,1))
        canvas = SimpleNamespace(ink=field,wetness=field,atlas=SimpleNamespace(area=np.ones((1,1))),
                                 stroke_length_m=.099996,ledger_nl=[0,0])
        row = canvas_readout(canvas)
        goal = Goal.parse(dict(kind='surface_canvas',subject='page',metric='stroke_length_m',lower=.1))
        self.assertFalse(GoalEvaluator(goal)(dict(surface_canvas=dict(page=row))).success)

    def test_zero_quaternion_has_no_valid_axis(self):
        row = sample(0)
        row['body_q'][1][3:] = [0.,0.,0.,0.]
        goal = Goal.parse(dict(kind='object_link_axis',subject='tool',index=2,axis=2,lower=1))
        self.assertFalse(OnlineEvaluator(goal)(row)['success'])

    def test_flythrough_finishes_without_settling(self):
        goal = Goal.parse(dict(kind='body_axis',subject='tool',index=0,lower=0,upper=0))
        runner = trial(goal)
        rows = [sample(i) for i in range(3)]
        for i,row in enumerate(rows):
            row['body_q'][1][0] = i-1
            row['body_qd'] = [[4.,0.,0.,0.,0.,0.]]*len(row['body_q'])
        runner.start(rows[0])
        runner.observe(rows[1])
        runner.observe(rows[2])
        self.assertEqual((runner.verdict['state'],runner.verdict['coord']['step']),('succeeded',1))
        self.assertFalse(GoalEvaluator(goal)(rows[2]).success)

@unittest.skipUnless(os.getenv('ARS_AUDIT_PHYSICS'), 'requires the scene compiler and writable kernel cache')
class PhysicalTrace(unittest.TestCase):
    def test_two_rates_one_trajectory(self):
        from pathlib import Path
        from ars.app.evaluation.actions import Action
        from ars.app.evaluation.env import Env
        from ars.base.tasks.definition import load_task

        task = load_task(Path(__file__).resolve().parents[1] / 'fixtures/reach-task.json')
        env = Env(task,device=os.environ['ARS_AUDIT_PHYSICS'],cache=os.environ['ARS_CACHE_ROOT'],use_cuda_graph=False)
        self.addCleanup(env.close)
        obs, _ = env.reset()
        observations = [obs]
        for _ in range(4):
            obs, *_ = env.step(Action(commands=(('tool_blue',(.25,)),)))
            observations.append(obs)
        coordinate = next(e for e in obs['effectors'] if e['id']=='tool_blue')['coordinates'][0]
        target = obs['joint_q'][coordinate]
        finish = dict(kind='joint',subject='tool_blue',index=0,lower=target,upper=target)
        rows = []
        for i,obs in enumerate(observations):
            row = sample(i)
            row['effectors'].append(dict(id='tool_blue',coordinates=[2]))
            row['joint_q'].append(obs['joint_q'][coordinate])
            row['time_s'] = obs['time_s']
            rows.append(row)
        finish_eval = GoalEvaluator(Goal.parse(finish))
        self.assertEqual([finish_eval(s).success for s in rows],[False]*4+[True])
        duration = rows[-1]['time_s'] - rows[0]['time_s']
        for raw in cases():
            with self.subTest(kind=raw['kind']):
                if raw['kind']=='contact_time':raw=dict(raw,lower=duration,upper=duration)
                if raw['kind']=='hold_for':raw=dict(raw,seconds=duration)
                goal = Goal.parse(dict(kind='all',of=[raw,finish]))
                reference = replay(goal,rows,False)
                self.assertEqual(reference[:2],('succeeded',4))
                self.assertEqual(replay(goal,rows[::2],False),reference)
                self.assertEqual(replay(goal,rows[::2],True),reference)

class RestoredContact(unittest.TestCase):
    def test_contact_timer_continues_after_unsolved_restore(self):
        from ars.base.contracts.physics.seam import CONTACTS_AFTER_RESTORE
        goal = Goal.parse(dict(kind='contact_time',subject='red',lower=1))
        rows = [sample(i) for i in range(5)]
        runner = trial(goal)
        runner.start(rows[0])
        runner.observe(rows[1])
        runner.observe(rows[2])
        runner.resume(rows,2)
        runner.observe(dict(rows[2],generation=1,contact_pairs=dict(valid=False,reason=CONTACTS_AFTER_RESTORE)))
        for row in rows[3:]:runner.observe(dict(row,generation=1))
        self.assertEqual(runner.evaluator.goal_results['goal.value'],1)
        self.assertEqual(runner.verdict['coord']['step'],4)

    def test_unsolved_restore_preserves_independent_once_evidence(self):
        from ars.base.contracts.physics.seam import CONTACTS_AFTER_RESTORE
        goal = Goal.parse(dict(kind='all',of=[dict(kind='once',of=[state('x')]),
                                              dict(kind='contact_time',subject='red',lower=2)]))
        rows = [sample(i) for i in range(3)]
        runner = trial(goal)
        runner.start(rows[0])
        runner.observe(rows[1])
        self.assertTrue(runner.evaluator.goal_results['goal.0'])
        runner.resume(rows,1)
        runner.observe(dict(rows[1],generation=1,contact_pairs=dict(valid=False,reason=CONTACTS_AFTER_RESTORE)))
        self.assertIs(runner.evaluator.goal_results.get('goal.0'),True)


class DeviceProgram(unittest.TestCase):
    def test_pose_and_joint_program(self):
        import torch
        from ars.app.learning.tasks.goal.rewards import GoalProgram, INTERVAL_KINDS
        rows = [sample(i) for i in range(5)]
        rows[2]['joint_q'][1] = 4.
        raws = [g for g in cases() if g['kind'] in (*INTERVAL_KINDS,'relative_pose')]
        raws += [dict(kind='always',of=[raws[1]]), dict(kind='hold_for',of=[raws[1]],seconds=.25)]
        devices = ['cpu','cuda:0'] if os.getenv('ARS_AUDIT_CUDA')=='1' else ['cpu']
        for raw in raws:
            goal = Goal.parse(raw)
            for device in devices:
                with self.subTest(kind=goal.kind,device=device):
                    program = GoalProgram(goal,rows[0],1,device)
                    host = GoalEvaluator(goal)
                    for row in rows:
                        args = [torch.tensor([row[key]],device=device,dtype=torch.float32)
                                for key in ('body_q','joint_q','time_s','joint_qd')]
                        self.assertEqual(program(*args).success.item(),host(row).success)

class ResetRegressions(unittest.TestCase):
    def test_unrelated_once_does_not_exempt_pre_satisfied_part(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.card import start_problems
        g = dict(kind='all',of=[state('cup_upright'),dict(kind='once',of=[state('drawer_open')])])
        row = sample(0)
        row['object_states'].update(cup_upright=1,drawer_open=0)
        holds = lambda raw: GoalEvaluator(Goal.parse(raw))(row).success
        self.assertTrue(start_problems([],g,holds))

    def test_reset_breach_survives_first_env_step(self):
        from ars.app.evaluation.actions import Action
        from ars.app.evaluation.env import Env
        goal = Goal.parse(dict(kind='always',of=[state('x')]))
        before, after = sample(0), sample(1)
        before['object_states']['x'] = 0
        env = Env.__new__(Env)
        env.task = SimpleNamespace(episode=lambda i:dict(episode_id=i),terminate_on_success=True,max_steps=8,start_state=None)
        env.evaluator = GoalEvaluator(goal)
        env._checkpoint_service = None
        from unittest.mock import Mock
        env.execution = Mock()
        env.observe = Mock(side_effect=[before,after])
        _,initial = env.reset()
        self.assertFalse(initial['initial_success'])
        self.assertFalse(env.step(Action())[-1]['success'])
