"""Key displays end to end on the special-objects key-display keypad: a contact-only finger presses A, B, C; the
display shows A, AB, ABC from the debounced press events, the display_text Goal reads the same events, a checkpoint
restores the text, and Nyx and newton_warp draw the text on the screen. ARS_TEST_DEVICE selects the device (cpu default)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[2] / 'examples' / 'articulated' / 'special-objects'


def special_objects():
    sys.path.insert(0, str(EXAMPLES))
    try:
        import special_objects
    finally:
        sys.path.remove(str(EXAMPLES))
    return special_objects


class KeyDisplayRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls.device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        cls.module = special_objects()
        cls.scene = cls.module.build('key-display', Path(cls.tmp.name) / 'key-display')
        cls.interaction = json.loads((cls.scene.parent / 'interaction.json').read_text(encoding='utf-8'))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def execution(self, **options):
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        config, _ = load_project(self.scene)
        self.hz = config.control_hz
        e = compile_scene(config, device=self.device, use_cuda_graph=False, cache=Path(self.tmp.name) / 'cache', **options)
        self.addCleanup(e.close)
        start = e.model.joint_target_q_start.numpy()
        from ars.base.contracts.scene.rules import resolve
        self.index = {name: int(start[resolve(e.model.joint_label, name)]) for name in self.interaction['keys'][0][1]}
        return e

    def play(self, e, first, last, every=None):
        """Drive the finger through control steps [first, last); with `every`, the display readout each `every` steps."""
        seen = []
        for step in range(first, last):
            targets = e.control.joint_target_q.numpy()
            for name, value in self.module.keyframes(self.interaction, (step + 1) / self.hz).items():
                targets[self.index[name]] = value
            e.control.joint_target_q.assign(targets)
            e.step(1)
            if every and (step + 1) % every == 0:
                seen.append(e.snapshot()['surface_canvas']['screen']['text'])
        return seen

    def steps(self):
        return round(self.interaction['duration'] * self.hz)

    def test_presses_type_text_and_goal(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        e = self.execution()
        texts = self.play(e, 0, self.steps(), every=5)
        shown = [t for i, t in enumerate(texts) if i == 0 or t != texts[i - 1]]
        self.assertEqual(shown, ['', 'A', 'AB', 'ABC'])  # each press appears once: hysteresis, no bounce repeats
        last = e.snapshot()
        readout = last['surface_canvas']['screen']
        self.assertEqual([(ev['key'], ev['char'], ev['text']) for ev in readout['events']],
                         [('keypad/key_A', 'A', 'A'), ('keypad/key_B', 'B', 'AB'), ('keypad/key_C', 'C', 'ABC')])
        self.assertEqual(readout['held'], [])
        verdict = GoalEvaluator(Goal.parse(self.interaction['goal']))(last)
        self.assertTrue(verdict.success, verdict.metrics)
        ab = dict(last, surface_canvas=dict(screen=dict(readout, text='AB')))
        partial = GoalEvaluator(Goal.parse(self.interaction['goal']))(ab)
        self.assertFalse(partial.success)
        self.assertAlmostEqual(partial.reward, 2 / 3)
        e.reset()
        self.assertEqual(e.snapshot()['surface_canvas']['screen'], dict(text='', presses=0, events=[], held=[]))

    def test_checkpoint_restores_text(self):
        from ars.base.contracts.physics.effects import effect
        e = self.execution(checkpoints=True)
        mid = round(1.0 * self.hz)  # after A, finger between keys
        self.play(e, 0, mid)
        self.assertEqual(e.snapshot()['surface_canvas']['screen']['text'], 'A')
        checkpoint = e.capture_checkpoint()
        self.play(e, mid, self.steps())
        first = e.snapshot()['surface_canvas']['screen']
        ink = effect(e, 'writing').canvas('screen').ink.copy()
        e.restore_checkpoint(checkpoint)
        self.assertEqual(e.snapshot()['surface_canvas']['screen']['text'], 'A')
        self.play(e, mid, self.steps())
        self.assertEqual(e.snapshot()['surface_canvas']['screen'], first)
        np.testing.assert_array_equal(effect(e, 'writing').canvas('screen').ink, ink)

    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'Nyx renders on CUDA')
    def test_nyx_draws_text_on_screen(self):
        self.draws_text('nyx_fast', dict(spp=8, denoise=False))

    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cpu').startswith('cuda'), 'the camera test runs on CUDA')
    def test_newton_warp_draws_text_on_screen(self):
        self.draws_text('newton_warp', {})

    def draws_text(self, name, options):
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        e = self.execution()
        renderer = RENDERERS[name].create(e, Path(self.tmp.name) / name)
        self.addCleanup(renderer.close)
        view = dict(width=320, height=240, fx=300., fy=300., cx=159.5, cy=119.5, options=options,
                    world_from_optical=look_at_matrix(self.interaction['view']['eye'], self.interaction['view']['target']))
        images, done = [], 0
        for until in (round(1.0 * self.hz), round(2.0 * self.hz), self.steps()):
            images.append(renderer.render(e.state_0, [view], ('color',))[0]['color'].astype(float))
            self.play(e, done, until)
            done = until
        images.append(renderer.render(e.state_0, [view], ('color',))[0]['color'].astype(float))
        for before, after in zip(images, images[1:]):
            self.assertGreater(np.abs(after - before).mean(), .05)  # '', A, AB, ABC: each letter changes the picture


if __name__ == '__main__':
    unittest.main()
