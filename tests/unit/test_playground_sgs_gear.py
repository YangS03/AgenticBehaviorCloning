"""SGS gear-mesh playground: gear geometry, shaft layout and the success Goal (no physics)."""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'examples' / 'playground' / 'sgs-gear'


def load(name, *, siblings=()):
    key = f'sgs_gear_{name}'
    spec = importlib.util.spec_from_file_location(key, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    bare = {path.stem for path in HERE.glob('*.py')}
    saved_mods = {n: sys.modules.get(n) for n in bare}
    sys.modules[key] = module
    try:
        for s, mod in dict(siblings).items():
            sys.modules[s] = mod
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        for n, old in saved_mods.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
    return module


class GearSceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gears = load('gears')
        cls.build = load('build', siblings={'gears': cls.gears})

    def test_centre_distances_leave_half_a_millimetre_of_backlash(self):
        g = self.gears
        pitch = {kind: g.MODULE * spec['teeth'] / 2 for kind, spec in g.GEARS.items()}
        self.assertAlmostEqual(g.CENTRE_SMALL - pitch['small'] - pitch['medium'], .0005)
        self.assertAlmostEqual(g.CENTRE_LARGE - pitch['medium'] - pitch['large'], .0005)
        shafts = g.shaft_positions()
        self.assertAlmostEqual(shafts['medium'][0] - shafts['small'][0], g.CENTRE_SMALL)
        self.assertAlmostEqual(shafts['large'][0] - shafts['medium'][0], g.CENTRE_LARGE)

    def test_tooth_tips_stay_inside_the_addendum_circle(self):
        g = self.gears
        outline = np.asarray(g.tooth_outline(40, .015))
        radius = np.linalg.norm(outline.reshape(-1, outline.shape[-1])[:, :2], axis=1)
        self.assertLessEqual(radius.max(), g.MODULE * 42 / 2 + 1e-9)
        self.assertGreater(radius.max(), g.MODULE * 40 / 2)

    def test_models_are_written_with_the_medium_gear_free_and_light(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.gears.write_all(folder)
            self.assertEqual(set(report), {'board', 'gear_small', 'gear_medium', 'gear_large'})
            self.assertTrue(.02 < report['gear_medium']['mass_kg'] < .035)
            self.assertIn('<freejoint', (Path(folder) / 'gear_medium' / 'gear_medium.xml').read_text())
            self.assertIn('hinge', (Path(folder) / 'gear_large' / 'gear_large.xml').read_text())

    def test_goal_gates_position_depth_and_tilt_on_the_medium_shaft(self):
        goal = self.build.goal()
        self.assertEqual((goal['kind'], goal['seconds']), ('hold_for', .2))
        x, y, z, tilt = goal['of'][0]['of']
        sx, sy = self.gears.shaft_positions()['medium']
        self.assertAlmostEqual((x['lower'] + x['upper']) / 2, sx)
        self.assertAlmostEqual((y['lower'] + y['upper']) / 2, sy)
        self.assertAlmostEqual(x['upper'] - x['lower'], .005)
        self.assertAlmostEqual(z['upper'], self.gears.PLATE_TOP + .0015)
        self.assertAlmostEqual(tilt['lower'], math.cos(math.radians(5.)))
        self.assertTrue(all(leaf['subject'] == 'gear_medium/gear_medium' for leaf in (x, y, z, tilt)))

    def test_clip_events_are_in_order(self):
        times = [t for t, _ in load('render').CLIP_EVENTS]
        self.assertEqual(times, sorted(times))


if __name__ == '__main__':
    unittest.main()
