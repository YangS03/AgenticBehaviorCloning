from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco

from ars.base.records.samples import read_samples, write_samples
from ars.world.robots.parts.collision_coverage import collision_coverage
from ars.world.robots.parts.playtest.reports import pack_coverage
from ars.world.robots.parts.playtest.self_collision import trial_self_proximity


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / 'content/robots/assemblies'


class RobotCollisionCoverage(unittest.TestCase):
    def test_pad_reference_and_unrelated_geom_order(self):
        root = ET.fromstring('<mujoco><worldbody><body name="finger">'
                             '<geom name="housing" type="box" size=".02 .02 .02" group="3"/>'
                             '<geom name="ars_material_geom_1" type="box" size=".021 .02 .02" contype="0" conaffinity="0"/>'
                             '</body></worldbody></mujoco>')
        body = root.find('.//body')
        shape = dict(type='ellipsoid', pos='.022 0 0', size='.003 .014 .014')
        layer = ET.SubElement(body, 'geom', dict(shape, name='finger/contact_pad_0', group='3', mass='0'))
        pads = dict(regions=[dict(geoms=[".//geom[@name='housing']"], thickness_m=.006, surface=shape)])
        with tempfile.TemporaryDirectory() as folder:
            xml = Path(folder) / 'robot.xml'

            def measure():
                ET.ElementTree(root).write(xml)
                return collision_coverage(xml, contact_pads=pads)['bodies']['finger']

            original = measure()
            self.assertEqual(original['pad_deviation_m'], 0.)
            root.find('worldbody').insert(0, ET.Element('geom', name='unrelated', size='.01'))
            body.find("geom[@name='ars_material_geom_1']").set('name', 'ars_material_geom_2')
            self.assertEqual(measure(), original)
            layer.set('pos', '.034 0 0')
            shifted = measure()
            self.assertGreater(shifted['pad_deviation_m'], .01)
            self.assertFalse(shifted['passed'])

    def test_z1_shoulder_wrist_and_forearm(self):
        with tempfile.TemporaryDirectory() as cache:
            report = pack_coverage(LIBRARY / 'unitree-z1-dex1', cache)
        for name in ('link01', 'link05', 'link03'):
            with self.subTest(body=name):
                row = report['bodies'][name]
                self.assertFalse(row['visual_without_collision'])
                self.assertLessEqual(row['deviation_m'], report['deviation_max_m'])

    def test_z1_shoulder_bearing_is_filtered_at_ik_clearance(self):
        pack = LIBRARY / 'unitree-z1-dex1'
        model = mujoco.MjModel.from_xml_path(str(pack / 'unitree-z1-dex1/model.xml'))
        data = mujoco.MjData(model)
        model.geom_margin[:] = .01
        bearing = {model.body('link00').id, model.body('link01').id}
        joint = model.joint('joint1')
        for angle in (*joint.range, 0.):
            data.qpos[joint.qposadr[0]] = angle
            mujoco.mj_forward(model, data)
            self.assertFalse(any(set(model.geom_bodyid[c.geom]) == bearing for c in data.contact))

    def test_trial_self_proximity(self):
        xml = """<mujoco><worldbody><body name="base"><geom type="sphere" size=".1"/>
          <body name="first"><joint type="hinge"/><geom type="sphere" size=".3"/>
          <body name="second" pos=".5 0 0"><joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".1"/></body></body></body></worldbody></mujoco>"""
        robots = [dict(instance=name, coordinates={'slide': index}) for index, name in enumerate(('a', 'b'))]
        with tempfile.TemporaryDirectory() as folder:
            model, trial = Path(folder) / 'robot.xml', Path(folder) / 'samples.npz'
            model.write_text(xml)
            write_samples(trial, [dict(step=step, joint_q=q, model_robots=robots)
                                  for step, q in [(12, [0., .2]), (24, [-.35, .3])]])
            rows = trial_self_proximity(read_samples(trial), dict(a=model, b=model))
        self.assertEqual(rows['a']['bodies'], ['base', 'second'])
        self.assertEqual(rows['a']['step'], 24)
        self.assertAlmostEqual(rows['a']['distance_m'], -.05)
        self.assertEqual(rows['b']['step'], 12)
        self.assertAlmostEqual(rows['b']['distance_m'], .5)
