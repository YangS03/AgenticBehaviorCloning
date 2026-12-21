"""SGS nut-threading playground: thread geometry, written models, the success Goal and the swipe loop (no physics)."""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'examples' / 'playground' / 'sgs-nut'


def load(name, *, siblings=()):
    key = f'sgs_nut_{name}'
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


class NutSceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nutbolt = load('nutbolt')
        cls.build = load('build', siblings={'nutbolt': cls.nutbolt})

    def test_thread_is_m16_with_clearance_between_nut_and_stud(self):
        n = self.nutbolt
        self.assertAlmostEqual(n.PITCH, .002)
        self.assertAlmostEqual(n.MAJOR_R, .008)
        stud = np.vstack([p for name, p in n.stud_pieces((0., 0.), 0.).items() if name.startswith('stud_thread')])
        lugs = np.vstack([p for name, p in n.nut_pieces().items() if name.startswith('thread')])
        self.assertAlmostEqual(np.hypot(stud[:, 0], stud[:, 1]).max(), n.MAJOR_R - n.RADIAL_CLEARANCE, places=5)
        self.assertAlmostEqual(np.hypot(lugs[:, 0], lugs[:, 1]).min(), n.MINOR_R + n.RADIAL_CLEARANCE, places=5)
        self.assertLess(n.PILOT_R, n.MINOR_R + n.RADIAL_CLEARANCE)       # the nut's bore drops over the pilot

    def test_nut_is_a_24_mm_hexagon_with_its_origin_on_the_bottom_face(self):
        n = self.nutbolt
        pieces = [p for name, p in n.nut_pieces().items() if not name.startswith('thread')]
        self.assertEqual(len(pieces), 6)        # one convex piece per flat: plate contacts and candidate pairs scale with it
        for p in pieces:                        # the bore face of every piece clears the stud's crest
            inner = p[np.argsort(np.hypot(p[:, 0], p[:, 1]))[:2], :2]
            self.assertGreaterEqual(np.hypot(*inner.mean(0)), n.MAJOR_R + n.RADIAL_CLEARANCE - 1e-9)
        body = np.vstack(pieces)
        self.assertAlmostEqual(np.hypot(body[:, 0], body[:, 1]).max(), n.NUT_FLATS / math.sqrt(3), places=5)
        self.assertAlmostEqual(body[:, 2].min(), 0., places=6)
        self.assertAlmostEqual(body[:, 2].max(), n.NUT_HEIGHT, places=6)

    def test_models_are_written_with_a_free_nut_of_about_30_g_and_no_joint_on_the_board(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.nutbolt.write_all(folder)
            self.assertEqual(set(report), {'board', 'nut'})
            self.assertTrue(.025 < report['nut']['mass_kg'] < .035)
            self.assertIn('<freejoint', (Path(folder) / 'nut' / 'nut.xml').read_text())
            board = (Path(folder) / 'board' / 'board.xml').read_text()
            self.assertNotIn('joint', board)
            self.assertNotIn('weld', board)

    def test_goal_gates_position_depth_and_tilt_on_the_stud(self):
        goal = self.build.goal()
        self.assertEqual((goal['kind'], goal['seconds']), ('hold_for', .2))
        x, y, z, tilt = goal['of'][0]['of']
        sx, sy = self.nutbolt.STUD_XY
        self.assertAlmostEqual((x['lower'] + x['upper']) / 2, sx)
        self.assertAlmostEqual((y['lower'] + y['upper']) / 2, sy)
        self.assertAlmostEqual(x['upper'] - x['lower'], .005)
        self.assertAlmostEqual(z['upper'], self.nutbolt.PLATE_TOP + .0005)
        self.assertAlmostEqual(tilt['lower'], math.cos(math.radians(5.)))
        self.assertTrue(all(leaf['subject'] == 'nut/nut' for leaf in (x, y, z, tilt)))
        # the depth gate lies below where the nut rests before it is turned: the thread starts 10 mm above the plate
        self.assertGreater(self.nutbolt.STUD_THREAD - self.nutbolt.NUT_HEIGHT / 2, z['upper'] - self.nutbolt.PLATE_TOP)

    def test_swipe_loop_passes_between_the_flats_and_the_corners_and_is_closed(self):
        run = load('run', siblings={'nutbolt': self.nutbolt})
        table, on_arc = run.Expert.swipe_path(types.SimpleNamespace(hz=100))
        radius = np.hypot(table[:, 0], table[:, 1])
        self.assertEqual(len(table), round(run.SWIPE_PERIOD_S * 100))
        self.assertAlmostEqual(radius.min(), run.SWIPE_RADIUS, places=4)
        self.assertTrue(self.nutbolt.NUT_FLATS / 2 < run.SWIPE_RADIUS < self.nutbolt.NUT_FLATS / math.sqrt(3))
        self.assertTrue(np.allclose(radius[on_arc], run.SWIPE_RADIUS, atol=2e-4))
        self.assertLess(np.linalg.norm(np.diff(np.vstack((table, table[:1])), axis=0), axis=1).max(), .004)
        self.assertEqual(table[on_arc, 2].max(), 0.)

    def test_clip_events_are_in_order(self):
        times = [t for t, _ in load('render').CLIP_EVENTS]
        self.assertEqual(times, sorted(times))


if __name__ == '__main__':
    unittest.main()
