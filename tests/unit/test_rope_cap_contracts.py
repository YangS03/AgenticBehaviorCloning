"""Contracts of cuttable cables (base.contracts.scene.cables, world.physics.effects.common.cutting.cables CableCuts), the piece goals
on cables (base.tasks piece_count / piece_length) and force-threshold fits (base.contracts.scene.behavior Fit).
Pure Python: no physics is stepped."""
import unittest

from ars.base.contracts.scene.behavior import ObjectBehavior
from ars.base.contracts.scene.config import SceneConfig
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator

ROPE = dict(name='rope', start=[0, 0, .1], direction=[1, 0, 0], length=.6, segments=30, radius=.004, mass=.03,
            young=2e7)
SCENE = dict(schema_version=1, solver='mujoco', mujoco_integrator='discrete', bodies=[
    dict(name='knife', position=[0, 0, .2], half_extents=[.001, .04, .02], density=2000.)])


def scene(**cable):
    return SceneConfig.from_dict(dict(SCENE, cables=[dict(ROPE, **cable)]))


class CuttableCable(unittest.TestCase):
    def test_validation(self):
        self.assertTrue(scene(cut_force_n=2., cutters=[['knife']]).cables[0].cuttable)
        self.assertFalse(scene().cables[0].cuttable)
        for bad in (dict(cut_force_n=2.), dict(cutters=[['knife']]), dict(cut_force_n=0., cutters=[['knife']]),
                    dict(cut_force_n=1., cutters=[['a', 'b', 'c']]), dict(cut_force_n=1., cutters=[['a', 'a']]),
                    dict(cut_force_n=1., cutters=[[]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scene(**bad)

    def test_uncut_scene_dict_is_unchanged(self):
        # Scenes without cutting keep their canonical form (and so their fingerprints).
        self.assertNotIn('cut_force_n', scene().to_dict()['cables'][0])
        self.assertEqual(scene(cut_force_n=2., cutters=[['knife']]).to_dict()['cables'][0]['cutters'], [['knife']])
        self.assertFalse(scene().cuts_topology)
        self.assertTrue(scene(cut_force_n=2., cutters=[['knife']]).cuts_topology)

    def test_pieces_split_replay(self):
        from ars.world.physics.effects.common.cutting.cables import CableCuts
        cuts = CableCuts(scene(cut_force_n=2., cutters=[['knife']]))
        self.assertEqual(cuts.lengths(), {'rope': {'rope': .6}})
        a, b = cuts.split('rope', .2, step=3)
        self.assertEqual((a.name, b.name), ('rope/1', 'rope/2'))
        c, d = cuts.split('rope/2', .41)
        self.assertEqual([p.name for p in cuts.pieces['rope']], ['rope/1', 'rope/3', 'rope/4'])
        self.assertAlmostEqual(sum(cuts.lengths()['rope'].values()), .6, places=12)
        # Piece vertices: the ends plus the cable's own vertices not within END_MERGE segments of an end.
        self.assertEqual(cuts.coordinates(c)[0], .2)
        self.assertEqual(cuts.coordinates(c)[-1], .41)
        self.assertTrue(all(.2 + .3 * .02 < s < .41 - .3 * .02 for s in cuts.coordinates(c)[1:-1]))
        # A cut leaving a piece shorter than one segment is refused.
        self.assertFalse(cuts.can_split(d, .6 - .01))
        with self.assertRaises(ValueError):
            cuts.split('rope/4', .6 - .01)
        again = CableCuts(scene(cut_force_n=2., cutters=[['knife']]))
        again.replay(cuts.history)
        self.assertEqual(again.lengths(), cuts.lengths())
        self.assertEqual(again.history[0]['step'], 3)


class PieceGoals(unittest.TestCase):
    def test_cable_piece_goals(self):
        config = scene(cut_force_n=2., cutters=[['knife']])
        goal = Goal.parse(dict(kind='all', of=[dict(kind='piece_count', subject='rope', lower=3, upper=3),
                                               dict(kind='piece_length', subject='rope', lower=.19, upper=.21)]))
        goal.bind(config)
        good = dict(pieces={'rope': {'rope/1': .2, 'rope/3': .195, 'rope/4': .205}}, time_s=1.)
        self.assertTrue(GoalEvaluator(goal)(good).success)
        bad = dict(pieces={'rope': {'rope/1': .2, 'rope/3': .17, 'rope/4': .23}}, time_s=1.)
        self.assertFalse(GoalEvaluator(goal)(bad).success)
        two = dict(pieces={'rope': {'rope/1': .2, 'rope/2': .4}}, time_s=1.)
        self.assertFalse(GoalEvaluator(goal)(two).success)
        one = Goal.parse(dict(kind='piece_length', subject='rope/3', lower=.19, upper=.21))
        one.bind(config)
        self.assertTrue(GoalEvaluator(one)(good).success)

    def test_cable_goal_references(self):
        for raw, config in ((dict(kind='piece_volume', subject='rope/1', lower=0, upper=1), scene(cut_force_n=2., cutters=[['knife']])),
                            (dict(kind='piece_count', subject='rope', lower=1, upper=2), scene()),
                            (dict(kind='piece_length', subject='rope/x', lower=0, upper=1), scene(cut_force_n=2., cutters=[['knife']]))):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                Goal.parse(raw).bind(config)


FIT = dict(id='cap', constraint='hold', state='on', axis=[0, 0, -2], insert_force=2, pull_force=3)
BEHAVIOR = dict(state=[dict(name='on', initial=1, lower=0, upper=1)],
                constraints=[dict(id='hold', type='weld', body1='pen/pen', body2='pen/cap')], fits=[FIT])


class Fits(unittest.TestCase):
    def test_round_trip_and_metrics(self):
        behavior = ObjectBehavior.from_dict(BEHAVIOR)
        fit = behavior.fits[0]
        self.assertEqual(fit.axis, (0., 0., -1.))
        self.assertEqual((fit.position_tolerance, fit.angle_tolerance), (.002, .1))
        self.assertEqual(ObjectBehavior.from_dict(behavior.to_dict()), behavior)
        self.assertEqual(fit.metrics(), ('cap.insert_force_n', 'cap.pull_force_n', 'cap.attaches', 'cap.detaches'))

    def test_validation(self):
        rows = [dict(BEHAVIOR, fits=[dict(FIT, constraint='nope')]),
                dict(BEHAVIOR, constraints=[dict(id='hold', type='connect', body1='pen/pen', body2='pen/cap')]),
                dict(BEHAVIOR, fits=[dict(FIT, state='missing')]),
                dict(BEHAVIOR, state=[dict(name='on', initial=0, lower=0, upper=1)]),
                dict(BEHAVIOR, state=[dict(name='on', initial=1, lower=1, upper=1)]),
                dict(BEHAVIOR, fits=[dict(FIT, pull_force=0)]),
                dict(BEHAVIOR, fits=[dict(FIT, axis=[0, 0, 0])]),
                dict(BEHAVIOR, fits=[FIT, dict(FIT, id='other')])]
        for raw in rows:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ObjectBehavior.from_dict(raw)


if __name__ == '__main__':
    unittest.main()
