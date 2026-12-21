"""base.contracts.render.image_content: mostly black, flat or uniform rendered views fail; lit, varied ones pass."""
import json
import unittest
from pathlib import Path

import numpy as np

from ars.base.contracts.render import image_content

THRESHOLDS = Path(__file__).resolve().parents[2] / 'src/ars/agent_workflows_verified/rubric/thresholds.json'
H, W = 400, 640


def rgb(luma):
    return (np.clip(np.repeat(luma[..., None], 3, -1), 0, 1) * 255).astype(np.uint8)


def scene(light=1.):
    """A lit tabletop-like image: a grey floor gradient with a darker object."""
    y = np.linspace(.3, .8, H)[:, None] * np.ones((H, W))
    y[160:280, 240:440] = .15
    return rgb(y * light)


def edge_cases():
    """The synthetic VIS-09 calibration cases (rubric thresholds.json VIS-09.content), as luma images."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:H, :W]
    noise = lambda level, sigma: np.full((H, W), level) + rng.normal(0, sigma, (H, W))
    night = noise(.01, .003)  # a night room lit by one small lamp (~1% of pixels) and its glow
    r = np.hypot(yy - 120, xx - 400)
    night += .5 * np.exp(-(r / 60) ** 2)
    night[r < 25] = .95
    floor = noise(.6, .002)  # a small object (~1.6% of pixels) and its shadow on a flat lit floor
    floor[180:230, 280:360] = .2
    floor[230:236, 280:364] -= .15
    tiny = noise(.6, .002)  # an object of ~0.4% of pixels: the floor still reads as flat
    tiny[190:210, 300:340] = .2
    tiny[210:216, 300:344] -= .15
    black = np.zeros((H, W))  # a black frame with a label of ~0.1% of pixels
    black[4:12, 4:40] = 1.
    return dict(night_lamp=night, object_on_floor=floor, tiny_object_on_floor=tiny, flat_wall=noise(.59, .003),
                black_label=black)


class ImageContent(unittest.TestCase):
    def test_black_flat_and_lit_images(self):
        problem = lambda image: image_content.problem(image_content.stats(image))
        cases = {name: problem(rgb(luma)) for name, luma in edge_cases().items()}
        self.assertEqual({name: why and why.split(' (')[0] for name, why in cases.items()},
                         dict(night_lamp=None, object_on_floor=None, tiny_object_on_floor='flat or uniform',
                              flat_wall='flat or uniform', black_label='mostly black'))
        self.assertIsNone(problem(scene()))
        self.assertIsNone(problem(scene().astype(np.float32) / 255))
        self.assertIsNone(problem(np.dstack([scene(), np.full((H, W), 255, np.uint8)])))  # RGBA
        self.assertIsNone(problem(scene(light=.08)))  # a dark but shaded room is still informative
        self.assertIn('mostly black', problem(scene(light=.02)))

    def test_a_view_fails_when_most_rendered_frames_are_uninformative(self):
        good, dark = image_content.stats(scene()), image_content.stats(np.zeros((8, 8, 3), np.uint8))
        rows = lambda flags: [[k * .1, *(dark if f else good).values()] for k, f in enumerate(flags)]
        views, problems = image_content.judge({'overview': rows([0] * 10), 'inside': rows([0] * 4 + [1] * 6),
                                               'side': rows([1] * 5 + [0] * 5)})
        self.assertEqual({v: r['fraction'] for v, r in views.items()}, {'overview': 0., 'inside': .6, 'side': .5})
        self.assertEqual(views['inside']['first_uninformative']['time_s'], .4)
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith('inside: 6 of 10 rendered frames are uninformative'), problems)
        self.assertIn('light the view', problems[0])
        _, problems = image_content.judge({}, [dict(view='cam', time_s=0., **dark), dict(view='top', time_s=0., **good)])
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith('cam still at 0.00 s is mostly black'), problems)

    def test_tone_and_comparison_with_a_source_frame(self):
        flat, lit = rgb(np.full((H, W), .5)), scene()
        self.assertEqual(image_content.tone(flat), dict(mean=round(int(flat[0, 0, 0]) / 255, 4), std=0.))
        self.assertGreater(image_content.tone(lit)['std'], .05)
        dim = (lit * .5).astype(np.uint8)  # half as bright, half the contrast, other size
        row = image_content.compare(dim, np.dstack([lit, np.full((H, W), 255, np.uint8)])[::2, ::2])
        self.assertAlmostEqual(row['contrast_ratio'], .5, delta=.02)
        self.assertAlmostEqual(row['render']['mean'] / row['source']['mean'], .5, delta=.02)
        self.assertEqual(len(row['cells']), image_content.GRID)
        self.assertTrue(all(cell <= 0 for cells in row['cells'] for cell in cells))
        self.assertIsNone(image_content.compare(lit, flat)['contrast_ratio'])

    def test_colour_telemetry_against_a_source_frame(self):
        """Advice-only colour numbers: clipped share, saturation ratio and white-balance shift of a render."""
        source = np.zeros((H, W, 3), np.uint8)
        source[:, :W // 2] = (200, 100, 100)  # chromatic, HSV saturation .5
        source[:, W // 2:] = (150, 150, 150)  # neutral grey
        render = source.copy()
        render[:, :W // 2] = (200, 50, 50)  # saturation .75
        render[:, W // 2:] = (156, 150, 144)  # a warmer grey, still near-neutral
        render[:H // 10] = 255  # a tenth of the frame clipped
        row = image_content.compare(render, source)['colour']
        self.assertAlmostEqual(row['clip_pct']['render'], 10., delta=1.)
        self.assertEqual(row['clip_pct']['source'], 0.)
        self.assertAlmostEqual(row['saturation_ratio'], 1.5, delta=.01)
        np.testing.assert_allclose(row['white_balance_shift'], [1.04, 1., .96], atol=.002)
        grey = np.full((H, W, 3), 150, np.uint8)
        self.assertEqual(image_content.colour(grey, grey),
                         dict(clip_pct=dict(render=0., source=0.), saturation=dict(render=None, source=None),
                              saturation_ratio=None, white_balance_shift=[1., 1., 1.]))

    def test_limits_are_the_rubric_thresholds(self):
        rubric = json.loads(THRESHOLDS.read_text(encoding='utf-8'))['VIS-09']
        self.assertEqual({k.removeprefix('content_'): v for k, v in rubric.items() if k.startswith('content_')},
                         image_content.LIMITS)


if __name__ == '__main__':
    unittest.main()
