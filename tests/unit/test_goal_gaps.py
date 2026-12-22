"""Cut direction and piece shape, contact force and indentation, and rod/cable Goal leaves (base.tasks.measures):
parsing, scene reference checks, values on real cut geometry and synthetic samples, and the worker's contact sample."""
import math
from types import SimpleNamespace
from ars.base.contracts.scene.cutting import Cuttable
import unittest
from unittest import mock

import numpy as np
import trimesh

from ars.base.tasks.definition import EXTRA_FIELDS, Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.base.tasks.measures import MEASURES
from ars.world.physics.effects.common.cutting.geometry import solid
from ars.world.physics.effects.common.cutting.pieces import Piece, Pieces

UP = [0., 0., 0., 1.]


def holds(goal, *samples):
    evaluator = GoalEvaluator(Goal.parse(goal))
    return [evaluator(s) for s in samples][-1]


def cut(shape_mesh, planes, name='carrot'):
    """A Pieces with one cuttable cut by (parent, normal, offset) planes, and its published cut sample."""
    pieces = Pieces(SimpleNamespace(cuttables=[]))
    shape = solid(shape_mesh)
    pieces.parts[name] = Piece(name, SimpleNamespace(name=name, min_piece_volume_m3=Cuttable.min_piece_volume_m3), shape, [shape])
    pieces.next_id[name] = 1
    for parent, normal, offset in planes:
        pieces.divide(parent, np.asarray(normal, float), offset)
    return dict(pieces=pieces.volumes(), piece_shapes=pieces.shapes(), cut_history=pieces.history)


class GoalGapTests(unittest.TestCase):
    def test_extra_kinds_round_trip_and_measure_table_agrees(self):
        self.assertEqual(set(EXTRA_FIELDS), set(MEASURES))
        leaf = dict(kind='rod_route', subject='rope', points=[[.1, 0., 0.]], position_tolerance=.02, axis=2,
                    frame='world', lower=1., upper=1.)
        self.assertEqual(Goal.parse(leaf).to_dict(), leaf)
        for bad, message in ((dict(kind='cut_angle', subject='c', lower=0, upper=1), 'cut_angle requires axis'),
                             (dict(kind='cut_angle', subject='c', axis=0, index=0, stat='max', lower=0, upper=1), 'not both'),
                             (dict(kind='rod_end', subject='r', index=2, position=[0, 0, 0], lower=0, upper=1), 'index must be'),
                             (dict(kind='rod_path', subject='r', points=[[0, 0, 0]], lower=0, upper=1), 'two or more'),
                             (dict(kind='rod_route', subject='r', points=[[0, 0, 0]], position_tolerance=0, lower=0, upper=1), 'sign'),
                             (dict(kind='contact_force', subject='a', frame='world', lower=0, upper=1), 'unknown fields')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                Goal.parse(bad)

    def test_many_points_in_a_region_count_as_one_by_one(self):
        from ars.base.tasks import measures
        turn = [.1, -.2, .3, .9]
        rng = np.random.default_rng(3)
        local = np.concatenate([rng.uniform(-.2, .2, (400, 3)), [[.1, 0., 0.], [0., .05, .02], [.1 + 1e-12, 0., 0.], [math.nan, 0., 0.]]*30])
        for region, axis in ((('box', .1, .08, .05), None), (('cylinder', .1, .05), 1)):
            for pose in ([0., 0., 0., *UP], [.3, .2, -.1, *(np.array(turn)/np.linalg.norm(turn))]):
                goal = SimpleNamespace(region=region, position=[0., 0., 0.], axis=axis, frame='tray')
                sample = dict(body_names=['tray'], body_q=[pose])
                frame, _, _, inside = measures._region(goal, sample)
                points = (local@np.asarray(frame[1]).T + frame[0]).tolist()
                want = sum(map(inside, measures._local(points, *frame)))
                self.assertGreater(want, 20)
                self.assertEqual(measures._count_inside(goal, sample, points), want)

    def test_scene_references(self):
        named = lambda *names: [SimpleNamespace(name=n, sets=()) for n in names]
        scene = SimpleNamespace(bodies=named('table'), objects=named('egg'), model_robots=named('panda'), robots=[],
                                cuttables=named('carrot'), cloths=[], softs=[SimpleNamespace(name='cushion', sets=named('top'))],
                                rods=named('rod'), cables=[SimpleNamespace(name='cable', sets=(), cuttable=False)], contaminated_surfaces=[], particles=[],
                                particle_options=None, behavior=None)
        good = [dict(kind='contact_force', subject='panda', other='egg/body', lower=0, upper=5),
                dict(kind='contact_force', subject='carrot/2', other='world', lower=0, upper=5),
                dict(kind='indentation', subject='cushion/top', index=2, lower=0, upper=.01),
                dict(kind='cut_angle', subject='carrot', axis=0, lower=0, upper=.1),
                dict(kind='piece_aspect', subject='carrot/3', index=0, lower=3, upper=9),
                dict(kind='rod_path', subject='cable', points=[[0, 0, 0], [1, 0, 0]], frame='table', lower=0, upper=.01),
                dict(kind='rod_twist', subject='rod', lower=-.1, upper=.1)]
        self.assertEqual(Goal.parse(dict(kind='all', of=good)).check(scene, joint_types=()), [])
        bad = [dict(kind='contact_force', subject='spoon', lower=0, upper=5),
               dict(kind='indentation', subject='cushion/side', index=2, lower=0, upper=.01),
               dict(kind='cut_angle', subject='carrot/1', axis=0, lower=0, upper=.1),
               dict(kind='rod_twist', subject='cable', lower=-.1, upper=.1)]
        errors = Goal.parse(dict(kind='all', of=bad)).check(scene, joint_types=())
        self.assertEqual(len(errors), 4, errors)
        self.assertIn("unknown goal contact body 'spoon'", errors[0])
        self.assertIn('a cable simulates no torsion', errors[3])

    def test_particle_leaves_bind_on_every_particle_entity(self):
        # A container of beads and a block of dough are particle sets too, and so are the sheets of cloth_uipc.
        fill = lambda deferred=False: SimpleNamespace(deferred=deferred, container='bowl/body', emitter=None)
        entity = lambda name, **kw: SimpleNamespace(name=name, fill=fill(**kw), max_age_s=None, uses_lifecycle_extension=False)
        scene = SimpleNamespace(bodies=[SimpleNamespace(name='table')], objects=[], model_robots=[], robots=[], cloths=[],
                                softs=[SimpleNamespace(name='cushion', sets=[SimpleNamespace(name='top')])], cables=[],
                                particles=[entity('dough'), entity('syrup', deferred=True)], particle_options=None,
                                contaminated_surfaces=[],
                                cloth_uipc=SimpleNamespace(cloths=[SimpleNamespace(name='sheet', sets=[SimpleNamespace(name='hem')])]))
        leaves = lambda subject, other: [dict(kind='indentation', subject=subject, index=2, frame='table', lower=.01, upper=.02),
                                         dict(kind='particle_set_axis', subject=subject, index=2, stat='extent', lower=0, upper=1),
                                         dict(kind='particle_set_distance', subject=subject, other=other, lower=0, upper=1)]
        for subject, other in (('dough', 'syrup'), ('cushion/top', 'dough/all'), ('sheet/hem', 'cushion')):
            for leaf in leaves(subject, other):
                with self.subTest(kind=leaf['kind'], subject=subject):
                    Goal.parse(leaf).bind(scene)
        for leaf in leaves('dough/top', 'sheet/side'):
            with self.subTest(kind=leaf['kind']), self.assertRaisesRegex(ValueError, 'unknown goal particle set'):
                Goal.parse(leaf).bind(scene)
        # indentation keeps every particle's start, so an entry that emits or loses particles cannot be measured.
        with self.assertRaisesRegex(ValueError, 'emits or removes particles'):
            Goal.parse(leaves('syrup', 'dough')[0]).bind(scene)
        scene.particles[0].max_age_s = 1.
        with self.assertRaisesRegex(ValueError, 'emits or removes particles'):
            Goal.parse(leaves('dough', 'syrup')[0]).bind(scene)

    def test_body_speed_separates_passing_through_from_resting(self):
        def sample(t, x, linear, spin=0.):
            return dict(time_s=t, body_names=['cup', 'shelf'], body_q=[[x, 0., 0., *UP], [0., 0., 0., *UP]],
                        body_qd=[[linear, 0., 0., 0., 0., spin], [0.]*6])
        inside = dict(kind='body_axis', subject='cup', index=0, lower=-.1, upper=.1)
        still = dict(kind='body_speed', subject='cup', upper=.01)
        # Pushed through the target at 0.3 m/s: inside it for 0.6 s, never at rest there.
        slide = [sample(i*.02, -.2+.3*i*.02, .3) for i in range(80)]
        held = lambda *leaves: dict(kind='once', of=[dict(kind='hold_for', seconds=.5, of=[dict(kind='all', of=list(leaves))])])
        self.assertTrue(holds(held(inside), *slide).success)
        self.assertFalse(holds(held(inside, still), *slide).success)
        self.assertTrue(holds(held(inside, still), *[sample(i*.02, 0., 0.) for i in range(30)]).success)
        # Linear is the default and does not see a body that only spins.
        spinning = sample(0., 0., 0., 2.)
        self.assertTrue(holds(still, spinning).success)
        self.assertAlmostEqual(holds(dict(still, stat='angular'), spinning).metrics['goal.value'], 2.)
        self.assertFalse(holds(dict(still, stat='angular'), spinning).success)
        self.assertEqual(Goal.parse(still).to_dict(), dict(still, stat='linear'))
        with self.assertRaisesRegex(ValueError, 'linear or angular'):
            Goal.parse(dict(still, stat='max'))

    def test_crosswise_then_lengthwise_cut_angles_and_strip_shape(self):
        # A 10 x 2 x 2 cm carrot along x: a crosswise cut (normal x), then a lengthwise cut (normal y) of one half.
        sample = cut(trimesh.creation.box(extents=(.1, .02, .02)),
                     [('carrot', [1., 0., 0.], 0.), ('carrot/1', [0., 1., 0.], 0.)])
        cross = dict(kind='cut_angle', subject='carrot', axis=0, index=0, lower=0., upper=.05)
        length = dict(kind='cut_angle', subject='carrot', axis=0, index=1, lower=math.pi/2-.05, upper=math.pi/2)
        self.assertTrue(holds(cross, sample).success)
        self.assertTrue(holds(length, sample).success)
        self.assertFalse(holds(dict(cross, index=1), sample).success)
        self.assertEqual(holds(dict(cross, index=2), sample).metrics['goal.present'], False)  # no third cut
        self.assertAlmostEqual(holds(dict(kind='cut_angle', subject='carrot', axis=0, stat='max', lower=0, upper=9),
                                     sample).metrics['goal.value'], math.pi/2)
        # The lengthwise halves are 5 x 1 x 2 cm strips: longest/middle 2.5, middle/shortest 2; the uncut half is 5 x 2 x 2.
        shapes = sample['piece_shapes']['carrot']
        self.assertEqual(sorted(shapes), ['carrot/2', 'carrot/3', 'carrot/4'])
        np.testing.assert_allclose(shapes['carrot/3']['extents'], [.05, .02, .01], atol=1e-6)
        strip = dict(kind='piece_aspect', subject='carrot/3', index=0, lower=2.4, upper=2.6)
        self.assertTrue(holds(strip, sample).success)
        self.assertAlmostEqual(holds(dict(strip, subject='carrot', stat='min'), sample).metrics['goal.value'], 2.5)
        self.assertAlmostEqual(holds(dict(kind='piece_extent', subject='carrot/2', index=2, lower=0, upper=1),
                                     sample).metrics['goal.value'], .02)
        # Box pieces: every two adjacent cut faces meet square.
        angle = holds(dict(kind='piece_face_angle', subject='carrot/3', stat='max', lower=0, upper=9), sample)
        self.assertAlmostEqual(angle.metrics['goal.value'], math.pi/2, places=6)

    def test_wedge_edge_angle(self):
        # A disc halved through its axis, then each half cut through the axis 60 degrees off the first cut: two
        # 60 degree wedges and two 120 degree ones; the smallest edge angle over the pieces is the narrow wedge's.
        disc = trimesh.creation.cylinder(radius=.05, height=.02, sections=64)
        a = math.radians(60.)
        sample = cut(disc, [('carrot', [0., 1., 0.], 0.), ('carrot/1', [-math.sin(a), math.cos(a), 0.], 0.),
                            ('carrot/2', [-math.sin(a), math.cos(a), 0.], 0.)])
        smallest = holds(dict(kind='piece_face_angle', subject='carrot', stat='min', lower=0, upper=9), sample)
        self.assertAlmostEqual(smallest.metrics['goal.value'], a, places=6)
        self.assertTrue(holds(dict(kind='piece_face_angle', subject='carrot', stat='max', lower=2*a-.01, upper=2*a+.01),
                              sample).success)

    def test_contact_force_limits_over_a_trial(self):
        def sample(force, valid=True):
            return dict(contact_pairs=dict(valid=valid, reason='' if valid else 'more than 4096 contacts',
                                           pairs=[['egg/body', 'panda/hand/left_finger', 2, force], ['egg/body', 'world', 1, .5]]))
        never = dict(kind='always', of=[dict(kind='contact_force', subject='panda', other='egg', lower=0., upper=5.)])
        evaluator = GoalEvaluator(Goal.parse(never))
        self.assertEqual([evaluator(sample(f)).success for f in (1., 4.9, 6., 2.)], [True, True, False, False])
        total = holds(dict(kind='contact_force', subject='egg', lower=0, upper=99), sample(3.))
        self.assertAlmostEqual(total.metrics['goal.value'], 3.5)  # every contact on the egg, the ground included
        with self.assertRaisesRegex(ValueError, 'no valid contact sample'):
            holds(never, sample(1., valid=False))
        with self.assertRaisesRegex(ValueError, 'contact_force needs contact samples'):
            holds(never, {})

    def test_indentation_from_the_first_sample(self):
        def sample(dz, base=0.):
            return dict(body_names=['plate'], body_q=[[0., 0., base, *UP]], particle_spans=[dict(name='cushion', start=0, end=3)],
                        particle_sets={'cushion/top': [1, 2]},
                        particle_q=[[0., 0., 0.], [0., 0., .1-dz], [.1, 0., .1-dz/2]])
        goal = dict(kind='indentation', subject='cushion/top', index=2, stat='max', lower=.008, upper=.012)
        evaluator = GoalEvaluator(Goal.parse(goal))
        self.assertEqual([evaluator(sample(d)).success for d in (0., .005, .01, .02)], [False, False, True, False])
        self.assertAlmostEqual(evaluator(sample(.01)).metrics['goal.value'], .01)
        evaluator.reset()
        self.assertEqual(evaluator(sample(.01)).metrics['goal.value'], 0.)  # a reset restarts from that sample
        framed = GoalEvaluator(Goal.parse(dict(goal, frame='plate', stat='mean')))
        framed(sample(0.))
        self.assertAlmostEqual(framed(sample(.0, base=-.01)).metrics['goal.value'], -.01)  # the frame sank under the set

    def test_rod_path_end_route_and_twist(self):
        half = math.radians(30.)
        rod = dict(body_names=['rod/0', 'rod/1', 'rod/2'], rod_spans=[dict(name='rod', start=0, end=3)],
                   body_q=[[0., 0., .05, *UP], [0., 0., .15, 0., 0., math.sin(half/2), math.cos(half/2)],
                           [0., 0., .25, 0., 0., math.sin(half), math.cos(half)]])
        self.assertAlmostEqual(holds(dict(kind='rod_twist', subject='rod', lower=-9, upper=9), rod).metrics['goal.value'],
                               2*half)
        start = holds(dict(kind='rod_end', subject='rod', index=0, position=[0., 0., 0.], lower=0, upper=1e-6), rod)
        self.assertTrue(start.success, start.metrics)
        end = holds(dict(kind='rod_end', subject='rod', index=1, position=[0., 0., .3], lower=0, upper=1e-6), rod)
        self.assertTrue(end.success, end.metrics)
        straight = dict(kind='rod_path', subject='rod', points=[[0., 0., 0.], [0., 0., 1.]], stat='max', lower=0, upper=1e-6)
        self.assertTrue(holds(straight, rod).success)
        # A cable around two posts (vertical lines), then a third it misses; routing order counts.
        cable = dict(particle_spans=[dict(name='cable', start=0, end=5)],
                     particle_q=[[0., 0., 0.], [.1, .02, .3], [.2, 0., 0.], [.3, -.02, .5], [.4, 0., 0.]])
        route = dict(kind='rod_route', subject='cable', points=[[.1, 0., 0.], [.3, 0., 0.], [.5, .2, 0.]],
                     position_tolerance=.03, axis=2, lower=2, upper=2)
        self.assertTrue(holds(route, cable).success)
        self.assertEqual(holds(dict(route, points=route['points'][1::-1]), cable).metrics['goal.value'], 1)  # wrong order
        self.assertEqual(holds({k: v for k, v in route.items() if k != 'axis'}, cable).metrics['goal.value'], 0)
        with self.assertRaisesRegex(ValueError, 'cables simulate no torsion'):
            holds(dict(kind='rod_twist', subject='cable', lower=0, upper=1), cable)

    def test_patch_goal_selects_largest_loaded_disk_on_target(self):
        goal = dict(kind='contact_patch_area', subject='hand/F0/tip', targets=['part'], lower=.00007, upper=.00009)
        rows = [['part', 'hand/world/F0/base/F0/tip', .00008], ['hand/F0/tip', 'table', .0002],
                ['hand/world/F1/base/F1/tip', 'part', .0003]]
        self.assertTrue(holds(goal, dict(contact_pairs=dict(valid=True, patches=rows))).success)
        self.assertFalse(holds(goal, dict(contact_pairs=dict(valid=True, pairs=[]))).success)

    def test_worker_contact_sample(self):
        from ars.app.evaluation.trial import _uses_contacts
        from ars.world.physics.probes import contact_forces
        self.assertTrue(_uses_contacts([Goal.parse(dict(kind='always', of=[dict(kind='contact_force', subject='a', lower=0, upper=1)]))]))
        self.assertFalse(_uses_contacts([Goal.parse(dict(kind='piece_count', subject='a', lower=0, upper=1))]))
        execution = SimpleNamespace(read_state=mock.MagicMock())
        contact = lambda a, b, f, active=True: dict(constraint_active=active, force_normal_N=f, shapes=[dict(body=a), dict(body=b)])
        sample = dict(supported=True, sample_valid=True, truncated=False, complete=True,
                      contacts=[contact('egg', 'hand', -2.), contact('hand', 'egg', 1.), contact('egg', 'world', 3., False)])
        with mock.patch.object(contact_forces, 'read_contact_forces', return_value=sample):
            self.assertEqual(contact_forces.contact_pairs(execution), dict(valid=True, reason='', pairs=[['egg', 'hand', 2, 3.]]))
        with mock.patch.object(contact_forces, 'read_contact_forces', return_value=dict(
                supported=True, sample_valid=False, reason='no completed physics step since initialization or reset')):
            self.assertEqual(contact_forces.contact_pairs(execution)['valid'], True)
        with mock.patch.object(contact_forces, 'read_contact_forces', return_value=dict(
                supported=False, sample_valid=False, reason='requires a MuJoCo rigid solver')):
            self.assertEqual(contact_forces.contact_pairs(execution)['valid'], False)


def tilted(angle, x=0., beans_on=8):
    """A spoon at x tilted by `angle` about y, a dish at x = 1, 10 beans of which `beans_on` sit in the spoon's bowl."""
    q = [0., math.sin(angle/2), 0., math.cos(angle/2)]
    bowl = [[x + .08*math.cos(angle), 0., .1 - .08*math.sin(angle)]]
    return dict(time_s=x, body_names=['spoon/body', 'dish/body'], body_q=[[x, 0., .1, *q], [1., 0., 0., *UP]],
                particle_spans=[dict(name='beans', start=0, end=10)], particle_sets={},
                particle_q=bowl*beans_on + [[5., 5., 0.]]*(10-beans_on), object_states={'lamp_on': 1.})


LOADED = dict(kind='particles_in_region', subject='beans', frame='spoon/body', position=[.08, 0., 0.],
              region={'box': [.02, .02, .02]}, stat='count', lower=5, upper=1e9)
OVER_DISH = dict(kind='point_in_region', subject='spoon/body', points=[[.08, 0., 0.]], frame='dish/body',
                 position=[0., 0., .07], region={'cylinder': [.05, .05]}, lower=1, upper=1)
LEVEL = dict(kind='object_link_axis', subject='spoon/body', frame='world', index=2, axis=2, lower=math.cos(math.radians(20)), upper=1.)


class ScopedRegionPythonTests(unittest.TestCase):
    def test_tool_tip_inside_container_is_part_level(self):
        # The bowl (8 cm ahead of the origin) is over the dish while the spoon origin is not.
        self.assertTrue(holds(OVER_DISH, tilted(0., x=.92)).success)
        self.assertFalse(holds(OVER_DISH, tilted(0., x=1.)).success)
        self.assertFalse(holds(dict(OVER_DISH, points=[[0., 0., 0.]]), tilted(0., x=.92)).success)
        both = dict(OVER_DISH, points=[[.08, 0., 0.], [0., 0., 0.]], stat='fraction', lower=.5, upper=.5)
        self.assertTrue(holds(both, tilted(0., x=.92)).success)
        self.assertEqual(Goal.parse(OVER_DISH).to_dict(), dict(OVER_DISH, axis=2, frame='dish/body', stat='fraction'))

    def test_contents_stay_on_the_tool(self):
        self.assertTrue(holds(LOADED, tilted(.3, beans_on=8)).success)
        self.assertFalse(holds(LOADED, tilted(.3, beans_on=3)).success)

    def test_during_scopes_a_keep_condition_to_a_phase(self):
        goal = dict(kind='during', of=[LEVEL, LOADED, OVER_DISH])
        tilt = math.radians(40)
        # Tilted before loading and while pouring over the dish: fine; level while carried.
        ok = [tilted(tilt, beans_on=0), tilted(0., x=.3), tilted(.1, x=.6), tilted(tilt, x=.92), tilted(tilt, x=.92, beans_on=0)]
        verdict = holds(goal, *ok)
        self.assertTrue(verdict.success, verdict.metrics)
        self.assertTrue(verdict.metrics['goal.opened'] and verdict.metrics['goal.closed'])
        # Tilted while carried: fails and stays failed.
        bad = [tilted(0., x=.3), tilted(tilt, x=.5), tilted(0., x=.92)]
        verdict = holds(goal, *bad)
        self.assertFalse(verdict.success)
        self.assertTrue(verdict.metrics['goal.broken'])
        # Never loaded: the constraint holds vacuously; the task's own goal decides success.
        self.assertTrue(holds(goal, tilted(tilt, beans_on=0)).success)
        # The direct outcome check as the scoped condition: no beans spilled while carried.
        kept = dict(kind='during', of=[dict(LOADED, lower=7), LOADED, OVER_DISH])
        self.assertFalse(holds(kept, tilted(0., x=.3), tilted(.2, x=.5, beans_on=6)).success)
        with self.assertRaisesRegex(ValueError, 'during takes'):
            Goal.parse(dict(kind='during', of=[LEVEL]))

    def test_during_matches_the_batched_goal_program(self):
        import torch
        from ars.app.learning.tasks.goal.rewards import GoalProgram
        goal = Goal.parse(dict(kind='during', of=[LEVEL, dict(kind='body_axis', subject='spoon/body', index=0, lower=.2, upper=9),
                                                   dict(kind='body_axis', subject='spoon/body', index=0, lower=.9, upper=9)]))
        frames = [tilted(a, x=x) for a, x in ((.9, 0.), (0., .3), (.9, .95), (0., .5))]
        program = GoalProgram(goal, frames[0], worlds=1, device='cpu')
        host = GoalEvaluator(goal)
        for frame in frames:
            body_q = torch.tensor([frame['body_q']], dtype=torch.float64)
            batched = program(body_q, torch.zeros(1, 0, dtype=torch.float64), torch.tensor([frame['time_s']]), torch.zeros(1, 0, dtype=torch.float64))
            self.assertEqual(bool(batched.success[0]), host(frame).success)

    def test_python_leaf(self):
        leaf = dict(kind='python', statement='The spoon bowl is higher than the dish rim.',
                    obvious='A bowl below the rim would be inside or under the dish.',
                    source="def check(s):\n    tip = body_point(s, 'spoon/body', [.08, 0, 0])\n"
                           "    rim = body_pose(s, 'dish/body')[2] + .03\n    return tip[2] > rim, dict(height=tip[2] - rim)\n")
        self.assertEqual(Goal.parse(leaf).to_dict(), leaf)
        verdict = holds(dict(kind='once', of=[leaf]), tilted(0.), tilted(.5))
        self.assertTrue(verdict.success)
        self.assertAlmostEqual(verdict.metrics['goal.0.height'], .1 - .08*math.sin(.5) - .03)
        self.assertFalse(holds(dict(kind='always', of=[leaf]), tilted(0.), tilted(1.4)).success)

    def test_python_leaf_rejects_unsafe_slow_and_nondeterministic_checks(self):
        def leaf(body):
            return dict(kind='python', statement='x.', obvious='y.', source='def check(s):\n' + body)
        for body, message in (('    import os\n    return True\n', 'Import is not allowed'),
                              ("    return open('/etc/passwd') is None\n", "'open' is not available"),
                              ('    return s.__class__ is None\n', 'starting with "_"'),
                              ("    return getattr(s, 'x')\n", "'getattr' is not available"),
                              ('    while True:\n        pass\n', 'While is not allowed'),
                              ("    return '{0.__class__}'.format(s) == ''\n", 'not allowed'),
                              ('    return 10**100 > 0\n', 'exponent'),
                              ("    return len('a' * 99) > 0\n", 'repeating'),
                              ('    return eval("1") == 1\n', "'eval' is not available")):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, message):
                Goal.parse(leaf(body))
        with self.assertRaisesRegex(ValueError, 'one plain-language sentence'):
            Goal.parse(dict(leaf('    return True\n'), statement=''))
        slow = Goal.parse(leaf('    n = 0\n    for i in range(1000000):\n        n += i\n    return n > 0\n'))
        with self.assertRaisesRegex(TimeoutError, 'steps'):
            GoalEvaluator(slow)(tilted(0.))
        for body in ('    s["n"] = 1\n    return True\n', '    s.update(n=1)\n    return True\n'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'not allowed'):
                Goal.parse(leaf(body))
        from ars.base.tasks import python_goal
        flaky = Goal.parse(leaf('    return True\n'))
        calls = iter((True, False))
        with mock.patch.dict(python_goal._COMPILED, {flaky.source: [lambda s: next(calls), False]}):
            with self.assertRaisesRegex(ValueError, 'not deterministic'):
                GoalEvaluator(flaky)(tilted(0.))
        broken = Goal.parse(leaf("    return s['nope'] > 0\n"))
        with self.assertRaisesRegex(ValueError, "check raised KeyError"):
            GoalEvaluator(broken)(tilted(0.))



class OutcomeTests(unittest.TestCase):
    def test_member_and_interval_probes(self):
        def drawer(**bounds):return dict(kind='object_joint',subject='cabinet/drawer',**bounds)
        box = dict(box=[.2,.15,.05])
        cups = dict(kind='bodies_in_region',frame='tray/base',region=box)
        rice = dict(kind='particles_in_region',subject='rice',frame='pot/base',region=dict(cylinder=[.1,.08]))
        wipe = dict(kind='contact_time',subject='sponge/base',lower=3)
        powders = dict(kind='mixing_index',subject='flour',other='cocoa',frame='bowl/base',region=dict(cylinder=[.1,.05]),lower=.8)
        pieces = dict(kind='pieces_in_region',frame='pan/base',region=box,lower=.9)
        for raw in [
            dict(cups,subject=[f'cup{i}/base' for i in range(5)],stat='count',lower=3),
            dict(cups,subject='cup0/base',lower=1),dict(rice,lower=.7),dict(rice,upper=.05),
            dict(kind='sequence',of=[drawer(lower=.2),drawer(upper=.01)]),
            dict(kind='sequence',of=[drawer(lower=.2,upper=.5),drawer(lower=0,upper=.01)]),
            dict(kind='object_joint',subject='oven/door',lower=.8),
            dict(kind='liquid_volume',subject='water',container='cup',lower=96),
            dict(kind='body_axis',subject='box/base',index=2,lower=.3),
            dict(kind='always',of=[dict(kind='contact_force',subject='gripper',other='egg',upper=20)]),
            dict(wipe,targets=['table']),wipe,dict(kind='contact_force',subject='sponge/base',targets=['table'],lower=1),
            powders,dict(powders,material='particles',grid=[4,4,1]),
            dict(kind='mixing_index',subject='dough/left',other='dough/right',material='particles',grid=[4,1,1],
                 region=dict(box=[.1]*3),lower=.5),
            dict(kind='sequence',of=[dict(kind='hold_for',seconds=1,of=[drawer(lower=0,upper=.01)]),
                                     dict(kind='object_state',subject='button',lower=1,upper=1)]),
            dict(kind='sequence',of=[dict(kind='contact_time',subject='spoon/base',targets=['pot/base'],lower=3),
                                     dict(kind='liquid_volume',subject='soup',container='bowl',lower=100,upper=1e4)]),
            dict(kind='at_least',fraction=.7,of=[drawer(lower=0,upper=1)]*10),
            dict(pieces,subject='zucchini'),dict(pieces,subject=['zucchini','eggplant']),
            dict(kind='piece_count',subject='zucchini',lower=5),
            dict(kind='point_in_region',subject='knife/blade',points=[[.1,0,0]],frame='holder/base',region=box,lower=1)
        ]:
            with self.subTest(raw=raw):
                parsed = Goal.parse(raw)
                self.assertEqual(parsed,Goal.parse(parsed.to_dict()))
        for raw,reason in [
            (dict(kind='at_least',k=3,of=[drawer(lower=0,upper=1)]*2),'number of children'),
            (dict(cups,subject=['a/b'],region=dict(sphere=[.1]),lower=1),'box.*cylinder'),
            (dict(cups,subject=['a/b'],axis=0,lower=1),'axis applies to a cylinder')]:
            with self.assertRaisesRegex(ValueError,reason):Goal.parse(raw)

    def test_timed_waypoints_and_moving_contact(self):
        closed = dict(kind='object_state',subject='closed',lower=1)
        wipe = dict(kind='contact_time',subject='brush/head',min_speed=.1,lower=2)
        seq = dict(kind='sequence',of=[dict(kind='hold_for',of=[closed],seconds=1),wipe])
        def sample(t,x):
            return dict(time_s=t,object_states=dict(closed=t>=2),body_names=['brush/head','tile'],
                        body_q=[[x,0,0,*UP],[0,0,0,*UP]],contact_pairs=dict(valid=True,pairs=[['tile','brush/head',1,2.]]))
        samples = [sample(i,i) for i in range(5)]
        self.assertFalse(holds(seq,*samples).success)
        self.assertFalse(holds(seq,*samples,sample(5,4)).success)
        self.assertTrue(holds(seq,*samples,sample(5,5)).success)

    def test_mixed_members_in_declared_container(self):
        from ars.app.runtime.session.trial_requests import TrialRequests
        cavity = SimpleNamespace(name='bin',body=0,origin=np.zeros(3),r=1.,grid=np.array([[[1]],[[0]]]))
        measures = SimpleNamespace(model=SimpleNamespace(body_label=['bin']),cavities=[cavity],region_masks={})
        execution = SimpleNamespace(solver=SimpleNamespace(pbf=SimpleNamespace(measures=measures)))
        requests = SimpleNamespace(service=SimpleNamespace(execution=execution))
        s = dict(body_names=['bin','cup/handle','cup/base','fruit/4','fruit/5'],
                 articulations=dict(entities=[dict(entity_id='cup',bodies=[dict(index=1,parent=2),dict(index=2,parent=-1)])]),
                 body_q=[[x,0,0,*UP] for x in (0,1.5,.5,.5,1.5)],
                 pieces={'fruit':{'fruit/4':.002,'fruit/5':.001}},
                 piece_shapes={'fruit':{f'fruit/{i}':dict(centre=[0.,0.,0.]) for i in (4,5)}})
        s = TrialRequests.judged(requests,SimpleNamespace(containers={'bin'}),s)
        raw = dict(kind='pieces_in_region',subject=['fruit','cup'],region='bin',lower=1)
        self.assertFalse(holds(raw,s).success)
        self.assertTrue(holds(dict(raw,min_volume=.002),s).success)
        self.assertFalse(holds(dict(raw,max_volume=.001),s).success)

    def test_named_particle_sets_and_rigid_groups(self):
        s = dict(body_names=['a','b'],body_q=[[x,0,0,*UP] for x in (-.5,.5)],
                 particle_spans=[dict(name='dough',start=0,end=4)],
                 particle_sets={'dough/left':[0,1],'dough/right':[2,3]},
                 particle_q=[[x,0,0] for x in (-.5,.5,-.5,.5)])
        goal = dict(kind='mixing_index',subject='dough/left',other='dough/right',additional=[['a','b']],
                    region=dict(box=[1.,1.,1.]),cell_size=1.,lower=.95)
        self.assertTrue(holds(goal,s).success)
        s['body_q'][1][0] = -.5
        self.assertFalse(holds(goal,s).success)

    def test_quorums_and_order(self):
        a,b,c = [dict(kind='object_state',subject=name,lower=1,upper=1) for name in 'abc']
        def replay(goal, *states):
            parsed = Goal.parse(goal)
            self.assertEqual(parsed, Goal.parse(parsed.to_dict()))
            return holds(goal, *(dict(time_s=i,object_states={k:int(k in state) for k in 'abc'})
                                 for i,state in enumerate(states))).success
        for rule,hit,miss in [(dict(kind='any'),'b',''), (dict(kind='at_least',k=2),'ac','a'),
                              (dict(kind='at_least',fraction=.8),'abc','ac')]:
            goal = dict(rule,of=[a,b,c])
            self.assertTrue(replay(goal,hit))
            self.assertFalse(replay(goal,miss))
        with self.assertRaisesRegex(ValueError,'exactly one'):
            Goal.parse(dict(kind='at_least',of=[a,b],k=1,fraction=.5))
        seq = dict(kind='sequence',of=[a,b,c])
        self.assertFalse(replay(seq,'c','b','a'))
        self.assertFalse(replay(seq,'abc'))
        self.assertTrue(replay(seq,'a','','b','c',''))
        self.assertFalse(replay(dict(seq,max_gap_s=1),'a','','b','c'))
        self.assertTrue(replay(dict(seq,max_gap_s=1),'a','ab','b','c'))

    def test_strict_order_rejects_a_step_done_too_early(self):
        a,b,c = [dict(kind='object_state',subject=name,lower=1,upper=1) for name in 'abc']
        def replay(goal, *states):
            return holds(goal, *(dict(time_s=i,object_states={k:int(k in state) for k in 'abc'})
                                 for i,state in enumerate(states)))
        loose = dict(kind='sequence',of=[a,b,c])
        strict = dict(loose,strict=True)
        self.assertEqual(Goal.parse(strict).to_dict(),strict)
        # An absent or false strict keeps the published form (task and checkpoint identity) and today's verdicts.
        self.assertEqual(Goal.parse(dict(loose,strict=False)).to_dict(),loose)
        for bad in (dict(loose,strict=1),dict(kind='all',of=[a],strict=True)):
            with self.assertRaises(ValueError):Goal.parse(bad)
        # b was finished before a: only the strict order refuses it, and says which step was early.
        early = ('b','ab','ab','abc')
        self.assertTrue(replay(loose,*early).success)
        verdict = replay(strict,*early)
        self.assertFalse(verdict.success)
        self.assertTrue(verdict.metrics['goal.1.already_met'])
        # Undoing the early step and doing it again after a counts, and so does the honest order.
        self.assertTrue(replay(strict,'b','ab','a','ab','abc').success)
        self.assertTrue(replay(strict,'','a','ab','abc').success)
        # A hold timer that starts on the preceding hit is no new event.
        wait = dict(strict,of=[a,dict(kind='hold_for',seconds=2,of=[dict(kind='all',of=[b,c])])])
        self.assertTrue(replay(dict(wait,strict=False),'bc',*['abc']*5).success)
        self.assertFalse(replay(wait,'bc',*['abc']*5).success)
        self.assertTrue(replay(wait,'bc','abc','ab',*['abc']*3).success)
        # Re-arming an expired phase forgets that the step had been undone.
        gap = dict(strict,of=[a,b],max_gap_s=1)
        self.assertFalse(replay(gap,'a','','b','ab','ab').success)
        self.assertTrue(replay(gap,'a','','b','a','ab').success)
        # A later step usually repeats the earlier condition; a dropout of that part (a contact flickering while the
        # gripper leaves) does not undo what the step adds.
        for keep in (dict(kind='all',of=[a,b]),dict(kind='hold_for',seconds=0,of=[dict(kind='all',of=[dict(kind='all',of=[a]),b])])):
            both = dict(strict,of=[a,keep])
            self.assertFalse(replay(both,'b','ab','b','ab','ab').success)
            self.assertTrue(replay(both,'','a','','a','ab').success)
        # A step that only repeats an earlier one must be undone and done again.
        again = dict(strict,of=[a,b,a])
        self.assertFalse(replay(again,'a','ab','ab').success)
        self.assertTrue(replay(again,'a','ab','b','ab').success)

    def test_members_and_cut_centres(self):
        sample = cut(trimesh.creation.box(), [('carrot',[1,0,0],0.)])
        sample.update(body_names=['carrot/1','carrot/2','bin','pin','clip','lid'],
                      body_q=[[x,0,0,*UP] for x in (0,0,.25,.25,1,1)])
        region = dict(frame='bin',region={'box':[.1,.5,.5]})
        bodies = dict(region,kind='bodies_in_region',subject=['pin','clip'],lower=.5)
        pieces = dict(region,kind='pieces_in_region',subject='carrot',stat='count',lower=1)
        for goal in (bodies,pieces):
            self.assertTrue(holds(goal,sample).success)
            self.assertFalse(holds(dict(goal,lower=1 if goal==bodies else 2),sample).success)
        self.assertTrue(holds(dict(pieces,from_region=dict(box=[.1,.5,.5],position=[.25,0,0]),stat='fraction'),sample).success)
        self.assertTrue(holds(dict(kind='piece_count',subject='carrot',lower=1),sample).success)

    def test_cumulative_contact(self):
        from ars.app.evaluation.trial import _uses_contacts
        goal = dict(kind='contact_time',subject='brush/head',targets=['tile','grout'],lower=2)
        self.assertTrue(_uses_contacts([Goal.parse(goal)]))
        def sample(i,part):
            pairs = [[target,'brush/worldbody/'+part,1,2.] for target in ('tile','grout')]
            return dict(time_s=i,contact_pairs=dict(valid=True,pairs=pairs))
        samples = [sample(i,p) for i,p in enumerate(['head','head','handle','head','head'])]
        self.assertFalse(holds(goal,*samples[:-1]).success)
        self.assertTrue(holds(goal,*samples).success)

    def test_label_segregation(self):
        for material in ('particles','pieces'):
            goal = dict(kind='mixing_index',subject='a',other='b',material=material,grid=[2,1,1],
                        region={'box':[1,1,1]},lower=.8)
            for xs,expected in [([-.5,.5,-.4,.4],True), ([-.5,-.4,.4,.5],False),
                                ([-.5,-.4,-.3,-.2],False), ([-.5,.5,2,3],False)]:
                points = [[x,0,0] for x in xs]
                sample = dict(particle_q=points,particle_spans=[dict(name='a',start=0,end=2),dict(name='b',start=2,end=4)],
                              body_names=['a/1','a/2','b/1','b/2'],body_q=[[*p,*UP] for p in points],
                              piece_shapes={n:{f'{n}/{i}':dict(centre=[0,0,0]) for i in (1,2)} for n in 'ab'})
                del sample['piece_shapes' if material=='particles' else 'particle_spans']
                self.assertEqual(holds(goal,sample).success,expected)


class BodyNames(unittest.TestCase):
    """A leaf that reads a body takes an instance for its root, as bodies_in_region does."""

    def test_an_instance_is_its_root_in_every_leaf(self):
        sample = dict(body_names=['cup/cup/worldbody/cup', 'spoon/spoon/worldbody/spoon'],
                      body_q=[[1., 0., 0., 0., 0., 0., 1.], [1.01, 0., 0., 0., 0., 0., 1.]], body_qd=[[0.]*6, [.1, 0., 0., 0., 0., 0.]])
        region = dict(kind='point_in_region', region=dict(box=[.05, .05, .05]), position=[0, 0, 0], points=[[0, 0, 0]], lower=1)
        for cup, spoon in (('cup', 'spoon'), ('cup/cup', 'spoon/spoon')):
            for leaf in (dict(region, subject=spoon, frame=cup), dict(kind='body_speed', subject=spoon, lower=.05)):
                with self.subTest(leaf=leaf):
                    self.assertTrue(GoalEvaluator(Goal.parse(leaf))(sample).success)
        with self.assertRaisesRegex(ValueError, 'plate'):
            GoalEvaluator(Goal.parse(dict(region, subject='spoon', frame='plate')))(sample)


if __name__ == '__main__':
    unittest.main()
