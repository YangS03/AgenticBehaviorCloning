import unittest

from ars.base.contracts.scene.goal import Goal
from ars.base.tasks.goals import GoalEvaluator


class ButtonSequenceTests(unittest.TestCase):
    def test_downstroke_history(self):
        keys = ['pad/a', 'pad/b']
        goal = Goal.parse(dict(kind='button_sequence', buttons=keys, expected=[keys[0], *keys],
                               pressed=-.8, released=-.2))
        joints = [dict(label=name, type='PRISMATIC', q_start=i) for i, name in enumerate(keys)]
        rest, a, b, chord = (0, 0), (-1, 0), (0, -1), (-1, -1)
        for passed, moves in [(True, [a, (-.7, 0), a, rest, a, rest, b, rest]),
                              (False, [a, rest, b, rest]), (False, [b, rest, a, rest, a, rest]),
                              (False, [a, rest, a, rest, b, rest, b, rest]),
                              (False, [chord, rest, a, rest]), (False, [a, rest, a, rest, b])]:
            with self.subTest(moves=moves):
                judge = GoalEvaluator(goal)
                for q in [rest, *moves]:
                    verdict = judge(dict(joint_q=q, articulations=dict(entities=[dict(joints=joints)])))
                self.assertEqual(verdict.success, passed)
                if passed:
                    self.assertEqual(verdict.metrics['goal.strokes'], list(goal.expected))
