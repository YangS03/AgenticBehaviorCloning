"""The lipstick task judges an opened lipstick in the hand, wherever the cap ends up."""
import json
from pathlib import Path
import unittest

from ars.base.contracts.scene.goal import Goal
from ars.base.tasks.goals import GoalEvaluator

TASK = Path(__file__).resolve().parents[2] / 'examples/benchmark/study/lipstick/task.json'
DT = 1 / 120
BARREL, CAP, HAND, DESK = 'lipstick/barrel', 'lipstick/cap', 'left_arm/hand__r_palm', 'desk/desk'
SEATED, HALF, OFF = .052, .068, .080  # cap origin above the barrel origin; the lipstick tip is at .070, the rim .008 lower
UP, DOWN = .87, .75


class Judge:
    """The task's own goal on hand-made poses and contacts."""

    def __init__(self):
        self.goal = GoalEvaluator(Goal.parse(json.loads(TASK.read_text(encoding='utf-8'))['goal']))
        self.ticks, self.success = 0, False

    def hold(self, seconds, cap, barrel=UP, contacts=((BARREL, HAND),), speed=0.):
        cap = (0., 0., barrel + cap) if isinstance(cap, float) else cap
        for _ in range(round(seconds / DT)):
            self.ticks += 1
            self.success = self.goal(dict(
                step=self.ticks, time_s=self.ticks * DT, body_names=[BARREL, CAP, HAND, DESK],
                body_q=[[0., 0., barrel, 0, 0, 0, 1], [*cap, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]],
                body_qd=[[speed, 0, 0, 0, 0, 0]] + [[0] * 6] * 3,
                object_states=dict(capped=int(cap[2] - barrel < SEATED + .003 and abs(cap[0]) < .003)),
                contact_pairs=dict(valid=True, pairs=[[a, b, 1.] for a, b in contacts]))).success
        return self


class StudyLipstick(unittest.TestCase):
    ON_DESK = (.10, .05, DOWN + .01)

    def lifted(self):
        return Judge().hold(.2, SEATED)

    def test_capped_or_half_pulled_fails(self):
        for cap in (SEATED, HALF):
            with self.subTest(cap=cap):
                self.assertFalse(self.lifted().hold(1., cap).success)

    def test_cap_off_passes_wherever_it_is(self):
        self.assertTrue(self.lifted().hold(.6, OFF).success)
        self.assertTrue(self.lifted().hold(.6, self.ON_DESK, contacts=((BARREL, HAND), (CAP, DESK))).success)
        self.assertFalse(self.lifted().hold(.3, self.ON_DESK).success)  # half a second is needed

    def test_the_barrel_stays_still_in_the_hand(self):
        for label, change in (('dropped', dict(barrel=DOWN + .01, contacts=((BARREL, DESK),))),
                              ('pressed on the desk', dict(contacts=((BARREL, HAND), (BARREL, DESK)))),
                              ('not touched', dict(contacts=())), ('moving', dict(speed=.05))):
            with self.subTest(label):
                self.assertFalse(self.lifted().hold(1., self.ON_DESK, **change).success)

    def test_it_must_be_lifted_with_the_cap_on(self):
        self.assertFalse(Judge().hold(1., self.ON_DESK).success)


if __name__ == '__main__':
    unittest.main()
