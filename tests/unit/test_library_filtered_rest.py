"""The MJCF rest check measures only geom pairs MuJoCo collides and tolerates up to 1 mm of overlap."""
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/asset_library'))
from process import REST_PENETRATION_LIMIT_M, rest_pairs, validate

BOX = '<geom name="{name}" type="box" size=".05 .05 .05" pos="{x} 0 0" {extra}/>'


def free_pair(overlap, extra=('', ''), contact=''):
    bodies = ''.join(f'<body name="b{i}"><freejoint/>' + BOX.format(name=f'g{i}', x=i*(.1-overlap), extra=extra[i]) + '</body>'
                     for i in range(2))
    return f'<mujoco><worldbody>{bodies}</worldbody>{contact}</mujoco>'


def hinge_pair(overlap, option=''):
    child = '<body name="child"><joint name="hinge" type="hinge" axis="0 0 1" range="-1 1"/>' + \
            BOX.format(name='link', x=.1-overlap, extra='') + '</body>'
    return f'<mujoco>{option}<worldbody><body name="base"><freejoint/>' + BOX.format(name='base', x=0, extra='') + \
           child + '</body></worldbody></mujoco>'


class RestPenetration(unittest.TestCase):
    def check(self, xml):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'model.xml'
            model.write_text(xml)
            return validate(model)

    def assert_matches_mujoco(self, xml):
        model = mujoco.MjModel.from_xml_string(xml)
        model.geom_margin[:] = 1.
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        collided = {tuple(sorted(pair)) for pair in data.contact.geom.tolist()}
        self.assertEqual({tuple(map(int, pair)) for pair in rest_pairs(model)}, collided)

    def test_hinge_neighbours_do_not_collide(self):
        result = self.check(hinge_pair(.0005))
        self.assertEqual(result['rest_penetration_m'], 0)
        self.assertEqual(self.check(hinge_pair(.002))['rest_penetration_m'], 0)
        with self.assertRaisesRegex(ValueError, 'rest penetration base/link'):
            self.check(hinge_pair(.002, '<option><flag filterparent="disable"/></option>'))
        result = self.check(hinge_pair(.0005, '<option><flag filterparent="disable"/></option>'))
        self.assertAlmostEqual(result['rest_penetration_m'], .0005, places=6)
        for option in ('', '<option><flag filterparent="disable"/></option>'):
            self.assert_matches_mujoco(hinge_pair(.002, option))

    def test_unrelated_bodies(self):
        with self.assertRaisesRegex(ValueError, 'rest penetration g0/g1'):
            self.check(free_pair(.002))
        result = self.check(free_pair(.0005))
        self.assertEqual(result['rest_penetration_limit_m'], REST_PENETRATION_LIMIT_M)
        self.assertEqual(result['rest_penetration_pair'], 'g0/g1')
        self.assertAlmostEqual(result['rest_penetration_m'], .0005, places=6)
        self.assertEqual(self.check(free_pair(.002, contact='<contact><exclude body1="b0" body2="b1"/></contact>'))
                         ['rest_penetration_m'], 0)

    def test_disjoint_collision_bitmasks(self):
        disjoint = ('contype="1" conaffinity="1"', 'contype="2" conaffinity="2"')
        self.assertEqual(self.check(free_pair(.002, disjoint))['rest_penetration_m'], 0)
        crossed = ('contype="1" conaffinity="2"', 'contype="2" conaffinity="4"')
        with self.assertRaisesRegex(ValueError, 'rest penetration'):
            self.check(free_pair(.002, crossed))
        for extra in (disjoint, crossed):
            self.assert_matches_mujoco(free_pair(.002, extra))


if __name__ == '__main__':
    unittest.main()
