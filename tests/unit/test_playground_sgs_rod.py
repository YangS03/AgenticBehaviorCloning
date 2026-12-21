"""SGS rod-in-hole playground: rod and hole geometry, start pose and the success Goal (no physics)."""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'examples' / 'playground' / 'sgs-rod'


def load(name, *, siblings=()):
    key = f'sgs_rod_{name}'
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


class RodSceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.board = load('board')
        cls.build = load('build', siblings={'board': cls.board})

    def test_hole_sectors_clear_the_rod_and_fill_the_block(self):
        b = self.board
        sectors = b.hole_sectors()
        self.assertEqual(len(sectors), b.HOLE_SECTORS)
        centre = np.array(b.HOLE_XY)
        area = 0.
        for points in sectors.values():
            ring = points[::2, :2] - centre
            inner = sorted(ring, key=np.linalg.norm)[:2]
            self.assertAlmostEqual(np.linalg.norm((inner[0] + inner[1]) / 2), b.ROD_R + b.HOLE_CLEARANCE)     # flat to axis
            self.assertLessEqual(np.abs(ring).max(), b.HOLE_BLOCK + 1e-9)
            area += b.ConvexHull(ring).volume
        hole = b.HOLE_SECTORS * (b.ROD_R + b.HOLE_CLEARANCE) ** 2 * math.tan(math.pi / b.HOLE_SECTORS)
        self.assertAlmostEqual(area, (2 * b.HOLE_BLOCK) ** 2 - hole)

    def test_models_are_written_with_a_free_steel_rod(self):
        b = self.board
        with tempfile.TemporaryDirectory() as folder:
            report = b.write_all(folder)
            self.assertEqual(set(report), {'board', 'rod'})
            self.assertTrue(.074 < report['rod']['mass_kg'] < .080)       # 16 x 50 mm steel
            self.assertIn('<freejoint', (Path(folder) / 'rod' / 'rod.xml').read_text())
            self.assertNotIn('joint', (Path(folder) / 'board' / 'board.xml').read_text())
        radius = np.linalg.norm(b.rod_points()[:, :2], axis=1)
        self.assertAlmostEqual(radius.max(), b.ROD_R)
        self.assertAlmostEqual(np.ptp(b.rod_points()[:, 2]), b.ROD_L)

    def test_rod_starts_lying_just_above_the_plate(self):
        from scipy.spatial.transform import Rotation
        b = self.board
        position, quaternion = self.build.lying(b.ROD_START, b.ROD_START_YAW)
        axis = Rotation.from_quat(quaternion).apply([0., 0., 1.])
        self.assertAlmostEqual(axis[2], 0.)
        self.assertAlmostEqual(math.atan2(axis[1], axis[0]), b.ROD_START_YAW)
        self.assertTrue(0 < position[2] - b.PLATE_TOP - b.ROD_R < .001)

    def test_goal_gates_position_depth_and_tilt_at_the_hole(self):
        b = self.board
        goal = self.build.goal()
        self.assertEqual((goal['kind'], goal['seconds']), ('hold_for', .2))
        x, y, z, tilt_x, tilt_y = goal['of'][0]['of']
        self.assertAlmostEqual((x['lower'] + x['upper']) / 2, b.HOLE_XY[0])
        self.assertAlmostEqual((y['lower'] + y['upper']) / 2, b.HOLE_XY[1])
        self.assertAlmostEqual(x['upper'] - x['lower'], .005)
        self.assertTrue(z['lower'] < b.SEATED_Z < z['upper'] < b.SEATED_Z + .002)
        self.assertAlmostEqual(b.PLATE_TOP - (b.SEATED_Z - b.ROD_L / 2), .022)          # seated 22 mm deep
        self.assertAlmostEqual(math.hypot(tilt_x['upper'], tilt_y['upper']), math.sin(math.radians(5.)))
        self.assertTrue(all(leaf['subject'] == 'rod/rod' for leaf in (x, y, z, tilt_x, tilt_y)))

    def test_clip_events_are_in_order(self):
        times = [t for t, _ in load('render').CLIP_EVENTS]
        self.assertEqual(times, sorted(times))


if __name__ == '__main__':
    unittest.main()
