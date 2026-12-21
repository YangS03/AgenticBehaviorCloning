"""Generic per-trial diagnostics (agent_workflows_verified/driver/diagnostics.py) on small synthetic trials: any robot, any object."""
import unittest

from ars.front.agent_terminal.backend.tags import TAGS
from ars.agent_workflows_verified.driver import diagnostics
from ars.app.evaluation.online import OnlineEvaluator
from ars.base.tasks.definition import GOAL_KINDS, Goal

DT = .1
ROBOTS = [dict(scene=dict(name='arm'), channels=dict(
    arm=dict(actuators=['a0'], servo_joints=['arm/j0'], ranges=dict(a0=[-3., 3.])),
    tool=dict(actuators=['a1'], servo_joints=['arm/j1'], ranges=dict(a1=[0., 1.]))))]
BODIES = ['arm/base', 'arm/hand', 'box/body', 'table/top']
UP = [0., 0., 0., 1.]


def lerp(a, b, u):
    return [x+(y-x)*min(1., max(0., u)) for x, y in zip(a, b)]


def trial(hand, box, contacts, joints=None):
    """Samples and contact records from per-sample hand/box positions and contacting body pairs."""
    samples, records = [], []
    for k, (h, b) in enumerate(zip(hand, box)):
        q = joints[k] if joints else [0., 0.]
        samples.append(dict(t_s=round(k*DT, 6), state=dict(time_s=k*DT, body_names=BODIES, joint_q=q,
            body_q=[[0., 0., 0., *UP], [*h, *UP], [*b, *UP], [0., 0., 0., *UP]],
            model_robots=[dict(instance='arm', coordinates={'arm/j0': 0, 'arm/j1': 1})])))
        records.append(None if k == 0 else dict(complete=True, pairs=[[*pair, 1, 2.5] for pair in contacts(k)]))
    return samples, records


def diagnose(samples, records, goal, **options):
    parsed = Goal.parse(goal)
    return diagnostics.diagnose(samples, parsed.to_dict(), OnlineEvaluator(parsed).evaluator, ROBOTS,
                                contacts_per_sample=records, **options)


def placed(x0, x1):
    return dict(kind='all', of=[dict(kind='body_axis', subject='box/body', index=0, lower=x0, upper=x1),
                                dict(kind='body_axis', subject='box/body', index=2, lower=0., upper=.07)])


def every_leaf(lo, hi, threshold):
    """One leaf of every Goal leaf kind: each holds while its value u is in [lo, hi] (piece counts 10u; surfaces
    while the remaining fraction 1-u/2 is at most threshold)."""
    return dict(
        body_axis=dict(kind='body_axis', subject='box/body', index=0, lower=lo, upper=hi),
        object_link_axis=dict(kind='object_link_axis', subject='box/body', frame='table/top', index=0, lower=lo,
                              upper=hi),
        relative_pose=dict(kind='relative_pose', subject='box/body', frame='table/top', position=[(lo+hi)/2, 0., 0.],
                           quaternion=UP, position_tolerance=(hi-lo)/2, angle_tolerance=.1),
        joint=dict(kind='joint', subject='arm', index=1, lower=lo, upper=hi),
        object_joint=dict(kind='object_joint', subject='box/lid', lower=lo, upper=hi),
        object_state=dict(kind='object_state', subject='lamp_on', lower=lo, upper=hi),
        piece_count=dict(kind='piece_count', subject='apple', lower=lo*10, upper=hi*10),
        piece_volume=dict(kind='piece_volume', subject='apple/1', lower=lo, upper=hi),
        surface_clean=dict(kind='surface_clean', surface='panel', region='left', threshold=threshold),
        particle_set_axis=dict(kind='particle_set_axis', subject='cloth/all', index=0, frame='table/top', stat='max',
                               lower=lo, upper=hi),
        particle_set_distance=dict(kind='particle_set_distance', subject='cloth/corner', other='cloth/edge', lower=lo,
                                   upper=hi),
        object_joint_velocity=dict(kind='object_joint_velocity', subject='box/lid', lower=lo, upper=hi),
        liquid_volume=dict(kind='liquid_volume', subject='water', container='table/top', lower=lo*100, upper=hi*100),
        particle_load=dict(kind='particle_load', subject='table/top', lower=lo, upper=hi),
        body_speed=dict(kind='body_speed', subject='box/body', lower=lo, upper=hi),
        beanbag_shape=dict(kind='beanbag_shape', subject='bag', stat='x', lower=lo, upper=hi),
        surface_pattern=dict(kind='surface_pattern', subject='latte', metric='heart_iou', lower=lo, upper=hi),
        surface_canvas=dict(kind='surface_canvas', subject='paper', metric='total_ink', lower=lo, upper=hi),
        cut_angle=dict(kind='cut_angle', subject='apple', axis=0, stat='max', lower=lo, upper=hi),
        piece_aspect=dict(kind='piece_aspect', subject='apple/1', index=0, lower=lo*10, upper=hi*10),
        piece_extent=dict(kind='piece_extent', subject='apple', index=0, stat='max', lower=lo, upper=hi),
        piece_face_angle=dict(kind='piece_face_angle', subject='apple', stat='min', lower=lo, upper=hi),
        contact_force=dict(kind='contact_force', subject='box/body', other='table', lower=lo, upper=hi),
        indentation=dict(kind='indentation', subject='cloth/dent', index=0, stat='max', lower=lo, upper=hi),
        rod_path=dict(kind='rod_path', subject='rope', points=[[0., 0., 0.], [1., 0., 0.]], stat='max', lower=lo, upper=hi),
        rod_end=dict(kind='rod_end', subject='rope', index=1, position=[1., 0., 0.], lower=lo, upper=hi),
        rod_route=dict(kind='rod_route', subject='cord', points=[[i/10, 0., 0.] for i in range(10)], position_tolerance=.05,
                       lower=lo*10, upper=hi*10),
        rod_twist=dict(kind='rod_twist', subject='rod', lower=lo, upper=hi),
        point_in_region=dict(kind='point_in_region', subject='box/body', points=[[-i/10, 0., 0.] for i in range(11)],
                             region={'box': [5., 1., 1.]}, position=[5., 0., 0.], stat='count', lower=lo*10+1, upper=hi*10+1),
        particles_in_region=dict(kind='particles_in_region', subject='cord', region={'box': [1., .5, .5]},
                                 position=[.5, 0., 0.], stat='count', lower=lo*10, upper=hi*10),
        bodies_in_region=dict(kind='bodies_in_region',subject=['box/body'],region={'box':[1,1,1]},
                              stat='count',lower=round(lo*2),upper=round(hi*2)),
        pieces_in_region=dict(kind='pieces_in_region',subject='apple',region={'box':[1,1,1]},
                              stat='count',lower=round(lo*2),upper=round(hi*2)),
        contact_time=dict(kind='contact_time',subject='box/body',targets=['table/top'],lower=lo,upper=hi),
        mixing_index=dict(kind='mixing_index',subject='cloth',other='rope',material='particles',grid=[2,1,1],
                          region={'box':[2,2,2]},position=[.5,0,0],lower=min(1,lo),upper=min(1,hi*2)),
        button_sequence=dict(kind='button_sequence',buttons=['box/switch'],expected=['box/switch'],pressed=hi,released=.1),
        piece_length=dict(kind='piece_length', subject='string/1', lower=lo, upper=hi),
        crease_angle=dict(kind='crease_angle', subject='paper', other='valley', stat='max', lower=lo, upper=hi),
        fold_line_error=dict(kind='fold_line_error', subject='paper', points=[[0., 0., 0.], [0., 1., 0.]], frame='rest', lower=lo, upper=hi),
        fold_alignment=dict(kind='fold_alignment', subject='paper', points=[[0.5, 0., 0.], [0.5, 1., 0.]], stat='max', lower=lo, upper=hi),
        sheet_layers=dict(kind='sheet_layers', subject='paper', stat='max', lower=lo*10, upper=hi*10),
        sheet_flatness=dict(kind='sheet_flatness', subject='paper', stat='height', lower=lo, upper=hi),
        sheet_outline=dict(kind='sheet_outline', subject='paper', stat='rectangularity', lower=lo, upper=hi),
        python=dict(kind='python', statement='The lamp state is in the band.', obvious='lamp_on is the published state.',
                    source=f"def check(s):\n    u = s['object_states']['lamp_on']\n    return {lo} <= u <= {hi}, dict(u=u)\n"),
        surface_polished=dict(kind='surface_polished', surface='panel', region='left', gloss=.5, fraction=1-threshold),
        display_text=dict(kind='display_text', subject='screen', text='AB' if lo < 1 else 'ABZ'),
        stitch=dict(kind='stitch', subject='floss/count', lower=lo*10, upper=hi*10),
        temperature=dict(kind='temperature', subject='sample', lower=290+lo, upper=290+hi),
        contact_patch_area=dict(kind='contact_patch_area', subject='box/body', targets=['table/top'], lower=lo, upper=hi),
        film_state=dict(kind='film_state', subject='seal', metric='peeled_fraction', lower=lo, upper=hi))


def every_kind_trial(n=11):
    """Samples where every measured value is u = k/(n-1): box x, joints, lid, state, piece volume, cloth x and the
    corner-edge distance; k pieces; remaining stain 1-u/2 and polished u/2; 100u mL of water on the table top,
    pressing it with u N; a cut u rad off the apple's x axis, a piece u long (aspect 10u) with a u rad edge; u N between
    box and table; the cloth's dent set pressed u along -x; the rope u off its line and target; k pegs routed by the
    cord; u rad of rod twist; k stitches of the floss; the seal film peeled u."""
    import math
    samples = []
    for k in range(n):
        u = k/(n-1)
        samples.append(dict(t_s=round(k*DT, 6), state=dict(
            time_s=k*DT, body_names=BODIES+['rod/0', 'rod/1', 'apple/1'], joint_q=[0., u, u, float(k==2)], joint_qd=[u],
            body_qd=[[u, 0., 0., 0., 0., 0.]]*7,
            body_q=[[0., 0., 0., *UP], [0., 0., .2, *UP], [u, 0., 0., *UP], [0., 0., 0., *UP],
                    [0., 0., 0., *UP], [0., 0., .1, 0., 0., math.sin(u/2), math.cos(u/2)], [0.,0.,0.,*UP]],
            rod_spans=[dict(name='rod', start=4, end=6)],
            cut_history=[dict(parent='apple', normal=[math.cos(u), math.sin(u), 0.], offset=0., children=['apple/1', 'apple/2'])],
            piece_shapes={'apple': {'apple/1': dict(centre=[0.,0.,0.], extents=[u, .1, .05], face_angles=[u, 2.])}},
            contact_pairs=dict(valid=True, reason='', pairs=[['box/body', 'table/top', 1, u]],
                               patches=[['box/body', 'table/top', u]]),
            temperature_k={'sample': 290+u},
            model_robots=[dict(instance='arm', coordinates={'arm/j0': 0, 'arm/j1': 1})],
            effectors=[dict(id='arm', coordinates=[0, 1])],
            articulations=dict(entities=[dict(joints=[dict(label='box/lid', type='REVOLUTE', q_start=2, qd_start=0),dict(label='box/switch',type='PRISMATIC',q_start=3,qd_start=0)])]),
            object_states={'lamp_on': u}, pieces={'apple': {f'apple/{i+1}': u for i in range(k)}, 'string': {'string/1': u}},
            surface_state={'panel': dict(remaining=1-u/2, regions={'left': 1-u/2},
                                         polish=dict(gloss_at_least=[u/2]*101, regions={'left': [u/2]*101}))},
            particle_spans=[dict(name='cloth', start=0, end=3), dict(name='rope', start=3, end=5),
                            dict(name='cord', start=5, end=16), dict(name='bag', start=16, end=19)],
            particle_sets={'cloth/corner': [0], 'cloth/edge': [1], 'cloth/dent': [2]},
            particle_q=[[u, 0., 0.], [0., 0., 0.], [-u, 0., 0.], [0., u, 0.], [1., u, 0.],
                        *([i/10, 0. if i < k else 1., 0.] for i in range(11)), [u-1, -1., 0.], [u, 0., 0.], [u+1, 1., 0.]],
            particle_regions={'water': dict(volumes_ml={'table/top': 100*u})},
            particle_loads={'table/top': [0., 0., -u]},
            surface_canvas={'paper': {'total_ink': u},
                            'screen': dict(text='AB' if .3 <= u <= .6 else 'A', presses=2, events=[], held=[])},
            surface_fluids={'latte': {'heart_iou': u}}, embroidery=dict(threads={'floss': dict(count=k)}), film_state={'seal': dict(peeled_fraction=u)},
            cloth_uipc=dict(sheets={'paper': dict(
                creases=[dict(sign='valley', angle_rad=u, angle_deg=u*57.3, edge_max_angle_rad=u,
                              rest_origin=[u, .5], rest_direction=[0., 1.], world_origin=[u, .5, 0.],
                              world_direction=[0., 1., 0.], length_m=1.)],
                layer_count=k, layer_count_max=k, height_span_m=u, flatness_m=u, plane_rms_m=u,
                panel_flatness_m=u, panel_rms_m=u, outline_extents_m=[1., .5], outline_rectangularity=u,
                outline_aspect=2., coverage=u,
                rest_samples=dict(n=2, u=[0., 1.], v=[0., 1.],
                                  xyz=[[0., 0., 0.], [0., 1., 0.], [u, 0., 0.], [u, 1., 0.]]),
                diagonal_m=1.4)}))))
    return samples


class TrialDiagnosticsTests(unittest.TestCase):
    def test_object_leaves_its_carrier_early(self):
        # The hand picks the box up at 1 s and carries it towards x = .4, but the box leaves it at 2 s, falls to the
        # table at x = .2 and stays there: the box was meant to arrive at x = .4 (the Goal), so the contact ended early.
        n = 41
        hand = [lerp([0, 0, .2], [0, 0, .05], k/10) if k <= 10 else lerp([0, 0, .05], [.4, 0, .2], (k-10)/20)
                for k in range(n)]
        box = [[0, 0, .05] if k <= 10 else hand[k] if k <= 20 else [.2, 0, .05] for k in range(n)]
        table = ('box/body', 'table/top')
        samples, records = trial(hand, box, lambda k: [('arm/hand', 'box/body')] if 10 <= k <= 20 else [table])
        goal = dict(kind='all', of=[dict(kind='once', of=[dict(kind='body_axis', subject='box/body', index=2,
                                                              lower=.1, upper=.3)]), placed(.38, .42)])
        result = diagnose(samples, records, goal)
        flags = result['contacts']['flags']
        self.assertEqual([f['kind'] for f in flags], ['moved_with_link_then_released'])
        self.assertEqual((flags[0]['robot'], flags[0]['object'], flags[0]['link'], flags[0]['t_s']),
                         ('arm', 'box', 'arm/hand', 2.1))
        self.assertEqual(flags[0]['unmet'], ['goal.1.0'])
        self.assertAlmostEqual(flags[0]['moved_with_link_m'], .2136, places=3)
        self.assertAlmostEqual(flags[0]['moved_after_m'], .075, places=3)
        self.assertIn('no arm link touched box again', flags[0]['text'])
        self.assertEqual(result['summary']['flags'], [flags[0]['text']])
        self.assertEqual(result['goals']['unmet'], ['goal.1'])
        first = result['goals']['first_failed']
        self.assertEqual((first['top'], first['how']), ('goal.1', 'never held'))
        self.assertEqual([p['label'] for p in first['predicates']], ['goal.1.0'])
        self.assertAlmostEqual(first['predicates'][0]['closest']['excess'], .38-.2, places=3)
        relation = result['contacts']['relations'][0]
        self.assertEqual((relation['robot'], relation['object'], relation['intervals']), ('arm', 'box', [[1.0, 2.0]]))
        changes = [(e['bodies'], e['change'], e['t_s']) for e in result['contacts']['events']]
        self.assertIn((['arm/hand', 'box/body'], 'end', 2.1), changes)
        self.assertIn((list(table), 'start', 2.1), changes)
        # The box's height predicate lost and regained: the change carries the box's contacts around it.
        lift = next(e for e in result['goals']['events'] if e['label'] == 'goal.1.1' and not e['became'])
        self.assertEqual(lift['contacts']['box'], dict(before=['arm/hand'], after=['arm/hand']))
        box_row = result['objects'][0]
        self.assertEqual((box_row['object'], box_row['goal_predicates']), ('box', ['goal.0.0', 'goal.1.0', 'goal.1.1']))
        self.assertAlmostEqual(box_row['bodies'][0]['end'][0], .2)
        # The plateau's measures: the lift (once) held, so reward .5; x stopped .18 short of a .04 band: 4.5 bands.
        self.assertEqual(result['summary']['progress'], dict(score=.5, gap=4.5, predicate='goal.1.0'))
        # Contacts read every 4th sample (as a long replay reads them): unread samples are unknown, not "no contact",
        # so the carry stays one interval and gives the same flag, ended at the first read sample without the contact.
        sparse = [r if k % 4 == 0 or k == n-1 else None for k, r in enumerate(records)]
        result = diagnose(samples, sparse, goal)
        self.assertEqual([(f['kind'], f['t_s']) for f in result['contacts']['flags']],
                         [('moved_with_link_then_released', 2.4)])
        self.assertEqual(result['contacts']['relations'][0]['intervals'], [[1.2, 2.0]])
        # Reads that stopped early (the wall-time cap): no flags from an incomplete picture.
        result = diagnose(samples, sparse, goal, contacts_reason='contact reads stopped at the 30 s wall-time cap')
        self.assertEqual((result['contacts']['flags'], result['summary']['contacts']), ([], 'sampled, incomplete: no flags'))

    def test_object_kept_until_the_end_while_its_goal_needs_it_put_down(self):
        n = 21
        hand = [lerp([0, 0, .05], [.4, 0, .2], k/20) for k in range(n)]
        samples, records = trial(hand, hand, lambda k: [('arm/hand', 'box/body')])
        result = diagnose(samples, records, placed(.38, .42))
        # Lifting it out of its height region in the hand is also a predicate lost in contact.
        self.assertEqual([(f['kind'], f['t_s']) for f in result['contacts']['flags']],
                         [('moved_with_link_at_end', .1), ('predicate_lost_in_contact', .3)])
        self.assertEqual(result['goals']['first_failed'], dict(top='goal.1', what='body_axis box/body[2] in [0, 0.07]',
            how='stopped holding', at_s=.3, predicates=[dict(label='goal.1', what='body_axis box/body[2] in [0, 0.07]',
                                                            held_until_s=.3)]))

    def test_contact_that_moves_a_placed_object_out_of_its_goal(self):
        # The box starts in its Goal region; the hand pushes it out from 1 s; the push ends and the box stays out.
        n = 31
        hand = [lerp([-.1, 0, .05], [.25, 0, .05], k/20) for k in range(n)]
        box = [[.4+max(0., (k-10)*.01), 0, .05] if k <= 20 else [.5, 0, .05] for k in range(n)]
        samples, records = trial(hand, box, lambda k: [('arm/hand', 'box/body')] if 10 <= k <= 20 else [])
        result = diagnose(samples, records, placed(.38, .425))
        # The push does not carry the box (it slides relative to the hand), so only the lost predicate is flagged.
        self.assertEqual([(f['kind'], f['predicate'], f['t_s']) for f in result['contacts']['flags']],
                         [('predicate_lost_in_contact', 'goal.0', 1.3)])
        first = result['goals']['first_failed']
        self.assertEqual((first['top'], first['how'], first['at_s']), ('goal.0', 'stopped holding', 1.3))

    def test_tracking_by_joint_group_against_commands_and_recorded_state(self):
        # Two joint groups; the 'tool' joint stops .3 short of its command from recorded sample 10 on.
        n = 20
        command = [[.01*k, min(1., .1*k)] for k in range(n)]
        state = [[.01*k, min(1., .1*k)] for k in range(n)]
        achieved = [[0., 0.]] + [[c[0], c[1]-(.3 if k >= 10 else 0.)] for k, c in enumerate(command)]
        recording = dict(schema='ars.recording.v2', streams=dict(
            arm=dict(kind='joint_position', role='action', names=['j0', 'j1'], unit='rad', values=command),
            arm_state=dict(kind='joint_position', role='state', names=['j0', 'j1'], unit='rad', values=state)))
        mapping = dict(schema='ars.replay-mapping.v2', bindings=[dict(instance='arm', stream='arm', actuators=['a0', 'a1'])])
        samples, records = trial([[0, 0, .3]]*(n+1), [[.4, 0, .05]]*(n+1), lambda k: [], joints=achieved)
        result = diagnose(samples, records, placed(.38, .42), recording=recording, mapping=mapping)
        rows = {(r['group'], r['reference']): r for r in result['tracking']}
        self.assertEqual(sorted(rows), [('arm', 'command'), ('arm', 'recorded_state'), ('tool', 'command'),
                                        ('tool', 'recorded_state')])
        tool = rows['tool', 'command']
        self.assertEqual((tool['worst_joint'], tool['max_abs'], tool['joints'][0]['mean'] < 0), ('arm/j1', .3, True))
        self.assertEqual(rows['arm', 'command']['max_abs'], 0.)
        self.assertEqual(rows['tool', 'recorded_state']['worst_at_s'], 1.1)
        self.assertEqual(result['summary']['worst_tracking']['command']['group'], 'tool')

    def test_unsampled_contacts_and_field_tags(self):
        samples, _ = trial([[0, 0, .3]]*5, [[.4, 0, .05]]*5, lambda k: [])
        result = diagnose(samples, None, placed(.38, .42))
        self.assertEqual((result['contacts']['sampled'], result['contacts']['flags'], result['summary']['contacts']),
                         (False, [], 'not sampled'))
        self.assertEqual((result['goals']['unmet'], result['goals']['first_failed']), ([], None))
        self.assertEqual(set(result), set(diagnostics.FIELD_TAGS))
        self.assertLessEqual(set(diagnostics.FIELD_TAGS.values()), set(TAGS))

    def test_every_goal_kind_is_described_named_and_timed(self):
        # A Goal kind without a leaf here or without diagnostics naming fails this test, not a trial's stage.
        combinators = {'all', 'once', 'hold_for', 'always', 'during', 'at_least', 'any', 'sequence'}
        self.assertEqual(set(every_leaf(0., 1., 1.)) | combinators, GOAL_KINDS)
        samples = every_kind_trial()
        for held, bands in ((True, (.3, .6, .6)), (False, (5., 6., .4))):
            leaves = every_leaf(*bands)
            parsed = Goal.parse(dict(kind='all', of=[*leaves.values(),
                dict(kind='once', of=[leaves['surface_clean']]), dict(kind='hold_for', seconds=.1, of=[leaves['joint']])]))
            goal = parsed.to_dict()
            result = diagnostics.diagnose(samples, goal, OnlineEvaluator(parsed).evaluator, ROBOTS)
            rows = {row['label']: row for row in result['goals']['timeline']}
            for i, (kind, leaf) in enumerate(leaves.items()):
                row = rows[f'goal.{i}']
                with self.subTest(kind=kind, held=held):
                    self.assertTrue(row['what'].startswith(kind+' ') and 'not described' not in row['what'], row['what'])
                    self.assertEqual(row['ever'], held)
                    if kind not in ('python', 'button_sequence'):  # Discrete verdicts have no distance to an interval.
                        self.assertEqual('closest' in row, not held)  # every leaf kind measures how close it came
                    references = [name for _, _, role, name, _ in Goal.parse(leaf).references()
                                  if role in ('body', 'object joint', 'cuttable', 'contact body', 'particle body', 'member')]
                    self.assertEqual(diagnostics._named(goal['of'][i]), references)
            self.assertEqual(rows['goal.8']['what'], 'surface_clean panel[left] in [0, %g]' % bands[2])
            self.assertEqual(rows['goal.10']['what'], 'particle_set_distance cloth/corner to cloth/edge in [%g, %g]'
                             % bands[:2])
            if not held:self.assertEqual(result['goals']['unmet'], [f'goal.{i}' for i in range(len(leaves)+2)])
            self.assertEqual({row['object'] for row in result['objects']}, {'box', 'table', 'apple', 'string'})
        # Reporting never raises: a leaf that cannot be described is reported as such.
        self.assertIn('not described: KeyError', diagnostics._what(dict(kind='hold_for', of=[])))

    def test_video_masks_keep_the_comparison_pixel_offset(self):
        # scene_tools.compare writes offset_px as [dx, dy] (None when a mask is missing); the PANDA-07 replay
        # diagnostics raised TypeError on rounding it as one number.
        samples, records = trial([[0, 0, .2]]*3, [[0, 0, .05]]*3, lambda k: [])
        comparisons = [dict(frame=7, t_s=.1, objects=[dict(object='box', iou=.78354, offset_px=[1.34, -6.96],
                                                           size_ratio=1.1171)]),
                       dict(frame=8, t_s=.2, objects=[dict(object='box', iou=None, offset_px=None, size_ratio=None)])]
        result = diagnose(samples, records, placed(-.1, .1), comparisons=comparisons)
        box = next(row for row in result['objects'] if row['object'] == 'box')
        self.assertEqual(box['video_masks'], [dict(frame=7, t_s=.1, iou=.784, offset_px=[1.3, -7.], size_ratio=1.117),
                                              dict(frame=8, t_s=.2, iou=None, offset_px=None, size_ratio=None)])

    def test_a_fall_below_the_lowest_support(self):
        # One row per instance at its lowest body; the support is the ground or, lower, the lowest body at the start.
        samples = [dict(t_s=k*DT, state=dict(body_names=BODIES, body_q=[[0., 0., 0., *UP], [0., 0., .5, *UP],
                                                                         [0., 0., z, *UP], [0., 0., .4, *UP]]))
                   for k, z in enumerate((.45, .1, -.3, -5398.))]
        rows = diagnostics.falls(samples)
        self.assertEqual(rows, [dict(body='box/body', start_z=.45, lowest_z=-5398., at_s=.3, support_z=0.)])
        self.assertEqual(diagnostics.falls(samples[:3]), [])  # 0.3 m below the support: within the limit
        self.assertEqual(diagnostics.falls(samples, ground=-6000.), [])
        self.assertEqual(diagnostics.falls(samples, ground=.4)[0]['support_z'], 0.)  # the arm base is lower

    def test_new_recon_scenes_keep_the_implicit_ground(self):
        from ars.agent_workflows_verified.scene_tools.rec import _initial_scene
        from ars.base.contracts.scene.config import implicit_ground_height
        self.assertEqual(implicit_ground_height(_initial_scene(-.02)), -.02)

    def test_contact_record_aggregates_active_contacts_per_body_pair(self):
        shapes = lambda a, b: [dict(body=a), dict(body=b)]
        data = dict(sample_valid=True, complete=True, contacts=[
            dict(shapes=shapes('box/body', 'arm/hand'), force_normal_N=1., constraint_active=True),
            dict(shapes=shapes('arm/hand', 'box/body'), force_normal_N=-2., constraint_active=True),
            dict(shapes=shapes('box/body', 'table/top'), force_normal_N=5., constraint_active=False)])
        self.assertEqual(diagnostics.contact_record(data),
                         dict(complete=True, pairs=[['arm/hand', 'box/body', 2, 3.]]))
        self.assertIsNone(diagnostics.contact_record(dict(sample_valid=False, contacts=[])))


if __name__ == '__main__':
    unittest.main()
