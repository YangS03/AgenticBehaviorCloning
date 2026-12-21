"""Key displays (writing.displays): the contract, the face mapping, the debounced press state machine and the
display_text Goal leaf, without a simulator."""
import unittest

import numpy as np

from ars.base.contracts.scene.writing import KeyDisplay, STROKE_FONT, WritingConfig, parse_writing

RAW = {'name': 'screen', 'target': 'laptop/display', 'face': '-y', 'pressed': -.0014, 'released': -.0004,
       'keys': {'laptop/key_A': 'A', 'laptop/key_B': 'b', 'laptop/key_back': 'BACKSPACE', 'laptop/key_space': 'SPACE'}}


class Contract(unittest.TestCase):
    def test_parse(self):
        spec = KeyDisplay.from_dict(RAW)
        self.assertEqual(spec.keys, (('laptop/key_A', 'A'), ('laptop/key_B', 'B'), ('laptop/key_back', '\b'),
                                     ('laptop/key_space', ' ')))
        self.assertEqual(KeyDisplay.from_dict(dict(RAW, keys=[list(k) for k in spec.keys])), spec)  # to_dict form
        config = parse_writing({'writing': {'displays': [RAW]}})
        self.assertEqual(config.displays, (spec,))
        self.assertEqual(config.surfaces, ())
        self.assertIsNone(parse_writing({'writing': {}}))
        for char in '3456789Q':
            self.assertIn(char, STROKE_FONT)

    def test_rejects(self):
        for bad in (dict(RAW, keys={}), dict(RAW, keys={'a/k': 'é'}), dict(RAW, keys={'a/k': 'AB'}),
                    dict(RAW, released=RAW['pressed']), dict(RAW, face='y'), dict(RAW, columns=0),
                    dict(RAW, text_color=[2, 0, 0]), dict(RAW, extra=1), {k: v for k, v in RAW.items() if k != 'keys'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                KeyDisplay.from_dict(bad)
        with self.assertRaises(ValueError):
            WritingConfig(displays=(RAW, RAW))

    def test_scene_fingerprint_unchanged_without_displays(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.contracts.scene.writing import WritingSurface  # noqa: F401
        scene = SceneConfig.from_dict({'schema_version': 1, 'bodies': [{'name': 'screen_box', 'position': [0, 0, .1],
                                                                         'half_extents': [.1, .01, .06]}],
                                       'writing': {'displays': [dict(RAW, target='screen_box', keys={'screen_box/k': 'A'})]}})
        self.assertIn('displays', scene.to_dict()['writing'])
        with self.assertRaises(ValueError):  # keys and target name scene objects or bodies
            SceneConfig.from_dict({'schema_version': 1, 'bodies': [], 'writing': {'displays': [RAW]}})


class Face(unittest.TestCase):
    def test_face_frame(self):
        from ars.world.physics.effects.common.writing.display import face_frame
        half = np.array([.1, .002, .06])
        self.assertEqual(face_frame('-y', half), (0, 1, 2, 'planar_xz'))   # seen from -y: right is +x
        self.assertEqual(face_frame('+y', half), (0, -1, 2, 'planar_xz'))  # seen from +y: right is -x (mirrored)
        self.assertEqual(face_frame('', half), (0, -1, 2, 'planar_xz'))    # default: + side of the thinnest axis
        self.assertEqual(face_frame('+z', half), (0, 1, 1, 'planar_xy'))
        self.assertEqual(face_frame('+x', half), (1, 1, 2, 'planar_yz'))
        self.assertEqual(face_frame('-x', half), (1, -1, 2, 'planar_yz'))

    def test_layout(self):
        from ars.world.physics.effects.common.writing.display import layout
        strokes, radius = layout('AB', 4, .2, .1)
        self.assertEqual(len(strokes), len(STROKE_FONT['A']) + len(STROKE_FONT['B']))
        points = np.array([p for s in strokes for p in s])
        self.assertTrue((np.abs(points[:, 0]) < .1).all() and (np.abs(points[:, 1]) < .05).all())
        a = np.array([p for s in strokes[:len(STROKE_FONT['A'])] for p in s])
        self.assertLess(a[:, 0].max(), points[:, 0].max())  # A left of B
        self.assertGreater(radius, 0)
        self.assertEqual(len(layout('ABCDEFGHIJKLMNOP', 4, .2, .1)[0]),
                         len(layout('ABCDEFGH', 4, .2, .1)[0]))  # only the lines that fit are drawn


class Presses(unittest.TestCase):
    def display(self, **changes):
        from ars.world.physics.effects.common.writing.canvas import SurfaceCanvas
        from ars.world.physics.effects.common.writing.display import KeyDisplay as Live
        display = Live.__new__(Live)
        display.spec = KeyDisplay.from_dict(dict(RAW, **changes))
        display.q_index = np.arange(4)
        display.direction = 1. if display.spec.pressed > display.spec.released else -1.
        display.width, display.height, display.mirror, display.projection = .2, .1, False, 'planar_xz'
        display.canvas = SurfaceCanvas(((-.1, -.05), (.1, .05)), 64)
        display.reset()
        return display

    def run_keys(self, display, rows, dt=.01):
        for row in rows:
            display.step(np.asarray(row, float), dt)

    def test_debounce_and_hysteresis(self):
        d = self.display(debounce_s=.03)
        down, mid, up = -.0018, -.0009, 0.
        self.run_keys(d, [[down, up, up, up]] * 2)  # 20 ms: a bounce, not a press
        self.assertEqual(d.text, '')
        self.run_keys(d, [[up] * 4, [down, up, up, up], [down, up, up, up], [down, up, up, up]])
        self.assertEqual(d.text, 'A')
        self.run_keys(d, [[mid, up, up, up]] * 5 + [[down, up, up, up]] * 5)  # never back past released: one press
        self.assertEqual(d.text, 'A')
        self.assertEqual(d.readout()['held'], ['laptop/key_A'])
        self.run_keys(d, [[up] * 4] + [[down, up, up, up]] * 3 + [[up] * 4] + [[up, down, up, up]] * 3)
        self.assertEqual(d.text, 'AAB')
        self.run_keys(d, [[up] * 4] + [[up, up, down, up]] * 3 + [[up] * 4] + [[up, up, up, down]] * 3)
        self.assertEqual(d.text, 'AA ')
        self.assertEqual([e['char'] for e in d.readout()['events']], ['A', 'A', 'B', 'BACKSPACE', ' '])
        self.assertEqual([e['step'] for e in d.events], sorted(e['step'] for e in d.events))

    def test_state_round_trip_and_canvas(self):
        d = self.display(debounce_s=0., max_chars=2)
        self.assertEqual(float(d.canvas.ink.sum()), 0.)
        for k in (0, 1, 0):
            row = [0.] * 4
            row[k] = -.002
            self.run_keys(d, [row, [0.] * 4])
        self.assertEqual(d.text, 'AB')  # max_chars keeps the first two
        self.assertEqual(d.readout()['presses'], 3)
        ink = d.canvas.ink.copy()
        self.assertGreater(float(ink.sum()), 0.)
        state = d.state()
        other = self.display(debounce_s=0., max_chars=2)
        other.load(state)
        self.assertEqual(other.readout(), d.readout())
        np.testing.assert_array_equal(other.canvas.ink, ink)
        d.reset()
        self.assertEqual(d.readout(), dict(text='', presses=0, events=[], held=[]))

    def test_mirrored_face_flips_image(self):
        from ars.world.physics.effects.common.writing.display import DisplayTexture
        d = self.display(debounce_s=0.)
        self.run_keys(d, [[-.002, 0, 0, 0]])
        plain = DisplayTexture(d).render_rgb()
        d.mirror = True
        np.testing.assert_array_equal(DisplayTexture(d).render_rgb(), plain[:, ::-1])
        self.assertEqual(DisplayTexture(d).projection, 'planar_xz')


class DisplayTextGoal(unittest.TestCase):
    def test_goal(self):
        from ars.base.contracts.scene.goal import GOAL_KINDS
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        self.assertIn('display_text', GOAL_KINDS)
        goal = Goal.parse({'kind': 'display_text', 'subject': 'screen', 'text': 'ABC'})
        self.assertEqual(goal.to_dict(), {'kind': 'display_text', 'subject': 'screen', 'text': 'ABC'})
        for bad in ({'kind': 'display_text', 'subject': 'screen', 'text': 'abc'},
                    {'kind': 'display_text', 'subject': 'screen', 'text': ''},
                    {'kind': 'display_text', 'subject': 'screen', 'text': 'A', 'lower': 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Goal.parse(bad)

        def shown(text):
            return {'surface_canvas': {'screen': {'text': text, 'presses': len(text), 'events': [], 'held': []}}}
        for text, success, reward in (('', False, 0.), ('AB', False, 2 / 3), ('ABC', True, 1.), ('AX', False, 1 / 3),
                                      ('ABCD', False, .75)):
            verdict = GoalEvaluator(goal)(shown(text))
            self.assertEqual((verdict.success, round(verdict.reward, 9)), (success, round(reward, 9)), text)

    def test_reference_check(self):
        from ars.base.contracts.agent.goal_references import leaf_references
        self.assertEqual(list(leaf_references({'kind': 'display_text', 'subject': 'screen', 'text': 'A'})),
                         [('subject', 'key display', 'screen')])


if __name__ == '__main__':
    unittest.main()
