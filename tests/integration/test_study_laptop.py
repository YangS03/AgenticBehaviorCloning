"""The laptop typing task judges the text on the screen and the released keys, whatever path the typing took."""
import json
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.scene.goal import Goal
from ars.base.contracts.scene.writing import KeyDisplay
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.effects.common.writing.canvas import SurfaceCanvas
from ars.world.physics.effects.common.writing.display import KeyDisplay as Live, layout

LAPTOP = Path(__file__).resolve().parents[2] / 'examples/benchmark/study/laptop'
BACK = 'laptop/key_backspace'
WIDTH, HEIGHT = .3, .19  # a screen face for the canvas; the state machine does not depend on it


def key(char):
    return BACK if char == '<' else f'laptop/key_{char}'


class Typist:
    """The scene's own key display and the task's own goal, driven by key travel."""

    def __init__(self):
        scene = json.loads((LAPTOP / 'scene.json').read_text(encoding='utf-8'))
        goal = json.loads((LAPTOP / 'task.json').read_text(encoding='utf-8'))['goal']
        self.dt = 1 / scene['control_hz']
        self.judge = GoalEvaluator(Goal.parse(goal))
        self.keys = [leaf['subject'] for leaf in goal['of'][0]['of'] if leaf['kind'] == 'object_joint']
        self.q = np.zeros(len(self.keys))
        display = self.display = Live.__new__(Live)
        display.spec = KeyDisplay.from_dict(scene['writing']['displays'][0])
        display.q_index = np.array([self.keys.index(joint) for joint, _ in display.spec.keys])
        display.direction = 1. if display.spec.pressed > display.spec.released else -1.
        display.width, display.height, display.mirror, display.projection = WIDTH, HEIGHT, False, 'planar_xz'
        display.canvas = SurfaceCanvas(((-WIDTH / 2, -HEIGHT / 2), (WIDTH / 2, HEIGHT / 2)), 64)
        display.reset()
        self.joints = [dict(label=name, type='PRISMATIC', q_start=i) for i, name in enumerate(self.keys)]
        self.success, self.ticks = False, 0

    def wait(self, seconds):
        for _ in range(round(seconds / self.dt)):
            self.ticks += 1
            self.display.step(self.q, self.dt)
            sample = dict(step=self.ticks, time_s=self.ticks * self.dt, joint_q=self.q,
                          articulations=dict(entities=[dict(joints=self.joints)]),
                          surface_canvas=dict(screen=self.display.readout()))
            self.success = self.judge(sample).success

    def type(self, text, hold=False):
        for i, char in enumerate(text):
            k = self.keys.index(key(char))
            self.q[k] = 1.2 * self.display.spec.pressed
            self.wait(.1)
            if hold and i == len(text) - 1:
                break
            self.q[k] = 0
            self.wait(.1)
        return self


class StudyLaptop(unittest.TestCase):
    def test_only_the_final_screen_counts(self):
        for text, shown, passed in (('ABC', 'ABC', True), ('AX<BC', 'ABC', True), ('ABX', 'ABX', False),
                                    ('ABCD', 'ABCD', False), ('ABCD<', 'ABC', True), ('<ABC', 'ABC', True)):
            with self.subTest(text=text):
                typist = Typist().type(text)
                self.assertFalse(typist.success)  # not before the text has stood for the hold time
                typist.wait(.6)
                self.assertEqual(typist.display.text, shown)
                self.assertEqual(typist.success, passed)

    def test_backspace_on_an_empty_screen_does_nothing(self):
        typist = Typist().type('<')
        self.assertEqual(typist.display.text, '')
        self.assertFalse(typist.success)

    def test_no_key_may_be_held_at_the_end(self):
        typist = Typist().type('ABC', hold=True)
        typist.wait(1.)
        self.assertEqual(typist.display.text, 'ABC')
        self.assertFalse(typist.success)
        typist.q[:] = 0
        typist.q[typist.keys.index('laptop/key_shift_l')] = typist.display.spec.pressed  # any key, also a silent one
        typist.wait(1.)
        self.assertFalse(typist.success)
        typist.q[:] = 0
        typist.wait(.6)
        self.assertTrue(typist.success)

    def test_every_key_is_judged_and_long_text_wraps(self):
        typist = Typist()
        self.assertLessEqual({joint for joint, _ in typist.display.spec.keys}, set(typist.keys))
        points = [p for stroke in layout('ABCDEFGH' * 2, typist.display.spec.columns, WIDTH, HEIGHT)[0] for p in stroke]
        first = [p for stroke in layout('ABCDEFGH', typist.display.spec.columns, WIDTH, HEIGHT)[0] for p in stroke]
        self.assertGreater(len(points), len(first))  # the second line is drawn
        self.assertTrue(all(abs(x) < WIDTH / 2 and abs(y) < HEIGHT / 2 for x, y in points))
        self.assertLess(min(y for _, y in points), min(y for _, y in first))


if __name__ == '__main__':
    unittest.main()
