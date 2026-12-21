"""Soft layer inside the drawn fingertip: contact starts at the surface, follows the material, and has a stiff core."""
import unittest
import xml.etree.ElementTree as ET

import mujoco

from ars.world.physics.backends.mujoco.fingertip_pads import apply_pads, layer_stiffness, youngs_modulus_pa

RADIUS = .005


def pressed(region, load_n, dt=.002):
    root = ET.fromstring('<mujoco><option cone="elliptic"/><worldbody><geom type="plane" size="1 1 .1"/>'
                         '<body name="tip" pos="0 0 .01"><joint type="slide" axis="0 0 1"/>'
                         '<geom name="shell" pos=".05 0 .05" size=".001" mass="0"/>'
                         '<geom name="pad" size=".01" mass=".05"/></body></worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    region = dict(geoms=[".//geom[@name='pad']"], **region)
    apply_pads(root, model, dict(regions=[region], radius_m=RADIUS, rolling_length_m=.0005))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.opt.timestep = dt
    data = mujoco.MjData(model)
    data.qfrc_applied[0] = .05 * 9.81 - load_n
    mujoco.mj_step(model, data, nstep=round(.5 / dt))
    return model, data.contact[0]


class PadCompression(unittest.TestCase):
    def test_hardness_formula(self):
        self.assertAlmostEqual(youngs_modulus_pa(dict(shore_a=30)) / 1e6, 1.14, delta=.01)
        self.assertAlmostEqual(youngs_modulus_pa(dict(shore_a=50)) / 1e6, 2.46, delta=.01)

    def test_light_load_follows_the_layer(self):
        region = dict(thickness_m=.005, shore_a=30)
        expected = 1. / layer_stiffness(region, RADIUS)
        for dt in (.002, .001):
            model, contact = pressed(region, 1., dt)
            self.assertEqual(model.geom("shell").margin[0], 0)
            self.assertEqual(contact.dim, 6)
            self.assertEqual(contact.includemargin, 0)
            self.assertAlmostEqual(-contact.dist, expected, delta=expected * .02)
            self.assertAlmostEqual(1.5 * contact.friction[2] / contact.friction[0], RADIUS)
            self.assertEqual(contact.friction[3], .0005)

    def test_core_stops_the_soft_layer(self):
        region = dict(thickness_m=.002, modulus_pa=68948.)
        linear = 20. / layer_stiffness(region, RADIUS)
        self.assertGreater(linear, 3 * region['thickness_m'])
        self.assertLess(-pressed(region, 20.)[1].dist, region['thickness_m'])

    def test_hard_materials_keep_the_solver_bound(self):
        for load in (1., 5.):
            self.assertLess(-pressed(dict(thickness_m=.001, modulus_pa=2e9), load)[1].dist, .0002)


if __name__ == '__main__':
    unittest.main()
