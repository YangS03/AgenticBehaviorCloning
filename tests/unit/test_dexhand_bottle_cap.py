"""dexhand-factory station 2, kinematics only: the finger joints alone roll three fingertips along the bottle cap's rim
over a whole gait stroke while the hand base stays put, and the scene holds the bottle with nothing but the hands."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples' / 'mechanics' / 'dexhand-factory' / 'station2.py'


def load_station2():
    spec = importlib.util.spec_from_file_location('dexhand_factory_station2', EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BottleCapGait(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s2 = load_station2()
        cls.hand = cls.s2.Hand(ROOT, 'right')

    def tips(self, angle_deg, gap):
        """Fingertip-centre targets in the hand frame for a cap at its nominal place in the hand."""
        s2 = self.s2
        z = s2.GAIT_AXIS / np.linalg.norm(s2.GAIT_AXIS)
        x = np.cross(z, [0.0, 1.0, 0.01])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        targets = {}
        for finger, phase, height in zip(s2.FINGERS, s2.GAIT_PHASE, s2.GAIT_HEIGHT):
            r = s2.STATION_2['cap_outer_r'] + self.hand.pad[finger] + gap
            a = phase + math.radians(angle_deg)
            targets[f'{finger}_centre'] = (s2.GAIT_CAP + r * (math.cos(a) * x + math.sin(a) * y) + height * z).tolist()
        return targets

    def test_fingers_alone_cover_the_stroke(self):
        s2, start, end = self.s2, *self.s2.STROKE_DEG
        self.assertGreaterEqual(end - start, 90.0)
        seed = self.hand.named(s2.GAIT_SEED)
        path = [(a, -s2.PRESS) for a in np.arange(0.0, start - 1e-6, -5.0)]
        path += [(a, -s2.PRESS) for a in np.arange(start, end + 1e-6, 5.0)]            # roll the cap
        path += [(a, s2.OPEN) for a in np.arange(end, start - 1e-6, -5.0)]              # come back clear of it
        first = True
        for angle, gap in path:
            result = self.hand.solver.solve(self.tips(angle, gap), seed=seed, max_joint_delta=2.5 if first else 0.5, restarts=0)
            limit = 5e-4 if gap < 0 else s2.OPEN / 2                                    # on the way back: just stay clear
            self.assertLess(result['max_position_error_m'], limit, f'cap angle {angle:.0f} deg, gap {gap * 1000:.0f} mm')
            for name, value in result['joints'].items():
                low, high = self.hand.model.joint(name).range
                self.assertTrue(low - 1e-6 <= value <= high + 1e-6, f'{name} = {value:.3f} outside [{low:.3f}, {high:.3f}]')
            seed, first = dict(result['joints']), False

    def test_nothing_but_hands_holds_the_bottle(self):
        self.assertNotIn('fixture', self.s2.STATION_2)
        source = (EXAMPLE.parent / 'build_assets.py').read_text(encoding='utf-8')
        self.assertNotIn('bottle_fixture', source)


if __name__ == '__main__':
    unittest.main()
