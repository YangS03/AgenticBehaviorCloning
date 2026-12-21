"""The mounted grasp checklist measures the part: its poses, its table and its failure reasons."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ASSEMBLY = '''<mujoco><worldbody>
  <body name="chassis" pos="0 0 .2"><freejoint/><geom type="box" size=".4 .3 .1"/>
    <body name="arm__base" pos="{base}" euler="0 0 90"><geom type="box" size=".05 .05 .05" pos="0 0 .05"/>
      <body name="arm__hand" pos="0 0 .3"><geom type="box" size=".02 .02 .02"/></body></body></body>
</worldbody><keyframe><key name="home" qpos="0 0 .2 1 0 0 0"/></keyframe></mujoco>'''


def given(value):
    return dict(value=value, source='test')


def prepared(folder, name, xml, home=None, bodies=()):
    path = Path(folder) / (name + '.xml')
    path.write_text(xml)
    return SimpleNamespace(xml=path, ir=SimpleNamespace(bodies=[dict(id=i, parentid=0 if i < 2 else 1, name=n) for i, n in enumerate(bodies)],
                                                         semantics={'home': home} if home else {}))


class MountedGraspFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(self.tmp.cleanup)

    def test_poses_follow_the_parts_own_world_frame(self):
        from ars.world.robots.parts.verification import mounted_config
        # The part's root body sits 12 cm above its own MJCF world (xarm7 link_base); its checklist poses are in that world.
        arm = prepared(self.tmp.name, 'arm', '<mujoco><worldbody><body name="base" pos="0 0 .12"><geom type="box" size=".05 .05 .05"/>'
                                             '</body></worldbody></mujoco>', bodies=('world', 'base'))
        assembly = prepared(self.tmp.name, 'assembly', ASSEMBLY.format(base='.1 0 .1'), home='home')
        config = dict(grasp_position_m=given([.35, 0., .32]), grasp_quaternion_xyzw=given([0., 0., 0., 1.]))
        mounted = mounted_config(config, assembly, arm, 'arm__')
        # Base at (.1, 0, .3) turned 90 deg about z: the point .35 m ahead and .2 m above the base keeps that offset.
        np.testing.assert_allclose(mounted['grasp_position_m']['value'], [.1, .35, .5], atol=1e-9)
        self.assertAlmostEqual(mounted['table_height'], .18)  # the part's own floor, .12 m below its base
        turned = Rotation.from_euler('z', 90, degrees=True).as_quat()
        np.testing.assert_allclose(np.abs(mounted['grasp_quaternion_xyzw']['value']), np.abs(turned), atol=1e-9)
        self.assertEqual(config['grasp_position_m']['value'], [.35, 0., .32])

    def table_contacts(self, assembly, config):
        from ars.world.robots.parts.playtest.config import object_parameters, support_box
        spec = mujoco.MjSpec.from_file(str(assembly.xml))
        for item in config['grasp_objects']:
            position, half, centre = support_box(config, object_parameters(config, item))
            spec.worldbody.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=centre)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        table = model.geom('table').id
        return [float(c.dist) for c in data.contact[:data.ncon] if table in c.geom]

    def test_table_is_fitted_clear_of_the_deck(self):
        from ars.world.robots.parts.verification import SUPPORT_CLEARANCE_M, supported_config
        assembly = prepared(self.tmp.name, 'deck', ASSEMBLY.format(base='0 0 .1'), home='home')
        box = dict(shape='box', size_m=given([.03, .03, .05]), mass_kg=given(.1))
        config = dict(grasp_position_m=given([.2, 0., .36]), table_height=.31, gripper=dict(stroke_m=given(.08)), grasp_objects=[box])
        # The checklist's own .7 m table, top 1 cm above the deck (top at .3 m), sits inside the deck and the arm base.
        self.assertTrue(self.table_contacts(assembly, config))
        fitted, reason = supported_config(config, assembly, 'arm__base')
        self.assertIsNone(reason)
        self.assertLess(fitted['table_half_thickness_m'], .005)
        self.assertGreater(fitted['table_half_width_m'], .015)
        self.assertEqual(self.table_contacts(assembly, fitted), [])
        self.assertNotIn('table_half_thickness_m', config)
        # A table that already clears the assembly keeps the checklist's size.
        far = dict(config, grasp_position_m=given([1.2, 0., .36]))
        self.assertEqual(supported_config(far, assembly, 'arm__base'), (far, None))
        # An object that cannot stand clear of the deck is not measured, and the row says why.
        sunk = dict(config, table_height=.295)
        self.assertEqual(supported_config(sunk, assembly, 'arm__base')[0], sunk)
        reason = supported_config(sunk, assembly, 'arm__base')[1]
        self.assertTrue(reason.startswith('not measured: the box at the mounted grasp pose is -5.0 mm from chassis'), reason)
        self.assertIn(f'{SUPPORT_CLEARANCE_M * 1000:.0f} mm', reason)

    def test_failed_rows_name_the_missed_bounds(self):
        from ars.app.evaluation.robots.gripper_checklist import measured_row
        from ars.world.robots.parts.checks import describe, severity
        from ars.base.contracts.robots.acceptance import health_failures, healthy
        health = dict(finite=True, fault=None, overflow=dict(events=0), penetration_m=.0248, penetration_pair=['table', 'finger'],
                      penetration_phase='initial', self_collision=dict(max_depth_m=0.))
        self.assertFalse(healthy(health))
        self.assertEqual(health_failures(health), ["penetration 24.8 mm > 3 mm (['table', 'finger'], initial)"])
        self.assertEqual(health_failures(dict(health, penetration_m=0.)), [])
        hold = dict(check='arm.hold', measurements=dict(health, home=dict(displacement_m=0., rotation_deg=0.),
                                                               stretched=dict(displacement_m=.001, rotation_deg=0.)))
        self.assertEqual(severity(hold), 'blocking')
        self.assertEqual(describe(hold), "arm.hold: home drift 0.00 mm / 0.00 deg, stretched drift 1.00 mm / 0.00 deg, "
                         "penetration 24.8 mm > 3 mm (['table', 'finger'], initial)")
        result = dict(objects=[], passed=False, failed=['cylinder: slip 9.6 mm > 5 mm', 'cylinder: place error 18.0 mm > 10 mm'])
        row = measured_row('yam.yam.grasp', False, result)
        self.assertEqual(severity(row), 'blocking')
        self.assertEqual(describe(row), 'yam.yam.grasp: cylinder: slip 9.6 mm > 5 mm; cylinder: place error 18.0 mm > 10 mm')
        self.assertNotIn('reason', measured_row('yam.yam.grasp', True, dict(result, passed=True, failed=[])))

    def test_native_reference_takes_the_scene_contact_defaults(self):
        from ars.world.physics.core.assembly import DEFAULT_CONTACT_SOLIMP, MUJOCO_SOLREF, mujoco_contact_defaults
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
                                               '<geom type="box" size=".1 .1 .1" solref=".05 2" solimp=".8 .9 .01 .5 2"/></worldbody></mujoco>')
        np.testing.assert_allclose(model.geom_solref[0], MUJOCO_SOLREF)
        self.assertEqual(mujoco_contact_defaults(model, SimpleNamespace(control_hz=100, substeps=5)), 1)
        np.testing.assert_allclose(model.geom_solref, [[.004, 1.], [.05, 2.]])
        np.testing.assert_allclose(model.geom_solimp[0], DEFAULT_CONTACT_SOLIMP)


if __name__ == '__main__':
    unittest.main()
