"""The controller record of a robot pack (base.contracts.robots.controller): what the check refuses, how values are spread
over joints, how a composed robot and an old pack behave, and that template, packs and README sections are up to date."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ars.base.contracts.robots import controller, controller_doc
from ars.world.robots.parts.checks import _model
from ars.world.robots.parts.controller_checks import check_controller, recommended_modes, template_text

ROOT = Path(__file__).resolve().parents[2]
PACKS = sorted(p.parent for p in (ROOT / 'content/robots').rglob(controller.FILE))
JOINTS = ['a1', 'a2', 'b1']


def row(value, unit='', level='datasheet', **more):
    return dict(value=value, unit=unit, level=level, source='manual', **more)


def record():
    return dict(schema=controller.SCHEMA, device=dict(name='X', hardware='1', firmware='2'), sources=dict(manual=dict(note='a manual')), simulated_as='a servo', groups=dict(a=['a1', 'a2']),
                neighbours=[['a1', 'a2']], default_mode='servo', not_published=[],
                modes=dict(servo=dict(kind='mit_pd', law='t = kp e', kp=row({'a': 2., 'b1': 3.}, 'N*m/rad'))),
                motors=dict(max_current=row(1.5, 'A')), limits=dict(torque=row({'*': 1., 'a1': 2.}, 'N*m')))


class ControllerRecord(unittest.TestCase):
    def test_right_record_has_no_problems(self):
        self.assertEqual(controller.problems_of(record(), JOINTS), [])

    def test_every_mistake_is_named(self):
        def change(path, value):
            data = record()
            *way, last = path
            target = data
            for key in way:
                target = target[key]
            target[last] = value
            return data
        cases = {
            'unknown field': change(['colour'], 1),
            'modes is missing': {k: v for k, v in record().items() if k != 'modes'},
            'expected .A.': change(['motors', 'max_current'], row(1.5, 'mA')),
            'level': change(['motors', 'max_current'], row(1.5, 'A', level='guess')),
            'needs its range': change(['motors', 'max_current'], row(1.5, 'A', level='estimated')),
            'outside its range': change(['motors', 'max_current'], row(1.5, 'A', level='fitted', range=[2., 3.])),
            'neither joints nor groups': change(['limits', 'torque'], row({'c': 1.}, 'N*m')),
            'say why in note': change(['limits', 'torque'], row({'a1': 1.}, 'N*m')),
            'not in sources': change(['motors', 'max_current'], {**row(1.5, 'A'), 'source': 'other'}),
            'is not in modes': change(['default_mode'], 'speed'),
            'not a pair of joints': change(['neighbours'], [['a1', 'c']]),
            'no law': change(['modes', 'servo', 'law'], ''),
            'expected .url': change(['sources', 'manual'], 'a manual'),
            'device: no': change(['device'], dict(name='X', hardware='1')),
            'not_published': change(['not_published'], [dict(what='x')]),
            'motors.speed: unknown field': change(['motors', 'speed'], row(1., 'rad/s')),
            "level 'chosen'": change(['motors', 'max_current'], row(1.5, 'A', level='chosen')),
        }
        for expected, data in cases.items():
            with self.subTest(expected):
                problems = controller.problems_of(data, JOINTS)
                self.assertEqual(len(problems), 1, problems)
                self.assertRegex(problems[0], expected)

    def test_values_per_joint_and_simulation_first(self):
        data = record()
        self.assertEqual(controller.modelled(data, JOINTS), {'kp': {'a1': 2., 'a2': 2., 'b1': 3.}, 'torque': {'a1': 2., 'a2': 1., 'b1': 1.}})
        data['simulation'] = dict(kp=row({'b1': 9.}, 'N*m/rad', level='chosen', note='b1 only'))
        self.assertEqual(controller.problems_of(data, JOINTS), [])
        self.assertEqual(controller.modelled(data, JOINTS)['kp'], {'a1': 2., 'a2': 2., 'b1': 9.})

    def test_composed_robot_keeps_both_records(self):
        both = controller.composed([('l_', record()), ('', None), ('r_', record())])
        joints = [s + j for s in ('l_', 'r_') for j in JOINTS]
        self.assertEqual(controller.problems_of(both, joints), [])
        found = controller.records(both, [*joints, 'arm'])
        self.assertEqual([r.joints for r in found], [tuple(joints[:3]), tuple(joints[3:])])
        self.assertEqual(found[1].values('limits', 'torque'), [2., 1., 1.])
        self.assertIsNone(controller.composed([('', None)]))

    def test_joints_of_a_part_without_a_record_stay_out(self):
        joints = [*JOINTS, 'gripper__f']
        data = controller.composed([('', record()), ('gripper__', None)])
        self.assertEqual(controller.problems_of(data, joints), [])
        self.assertEqual([r.joints for r in controller.records(data, joints)], [tuple(JOINTS)])

    def test_pack_without_a_record(self):
        self.assertIsNone(controller.load(ROOT / 'tests'))
        self.assertEqual(controller.records(None, JOINTS), [])
        self.assertEqual(controller.gravity_factors(None), {})
        self.assertIn('motors.resistance', controller.records(record(), JOINTS)[0].missing_for_motors())

    def test_readme_section_is_replaced_not_repeated(self):
        for language in ('en',):
            section = controller_doc.readme_section(record(), JOINTS, language)
            once = controller_doc.with_section('# X\n\ntext\n\n## Other\n', section)
            self.assertIn(section, once)
            self.assertEqual(controller_doc.with_section(once, section), once)
            self.assertIn('## Other', once)
        self.assertTrue(controller_doc.readme_section(record(), JOINTS, 'en').isascii())

    def test_template_is_generated(self):
        self.assertEqual((ROOT / 'content/robots/controller.template.json').read_text(encoding='utf-8'), template_text())

    def test_packs_agree_with_model_and_readme(self):
        for pack in PACKS:
            with self.subTest(pack.name):
                result = check_controller(pack / 'manifest.json', ROOT)
                self.assertEqual(result['problems'] if result else [], [])
                if pack.name.startswith('wuji-hand-2'):
                    self.assertTrue(result['motor_model'])
                    self.assertEqual(len(result['joints']), 20)
        self.assertTrue(PACKS)

    def test_overrides_of_a_pack_with_its_own_model_are_checked(self):
        model, _ = _model(ROOT / 'content/robots/arms/kinova-gen3/manifest.json', ROOT)
        self.assertEqual((model.actuator('joint_1').forcerange[1], model.actuator('joint_7').forcerange[1]), (39., 9.))

    def test_every_recorded_mode_fits_the_pack_model(self):
        """Each mode a scene can choose gives a model that compiles with finite, stable-signed gains."""
        import mujoco
        import numpy as np
        import xml.etree.ElementTree as ET
        from ars.world.robots.actuators.mode import apply, driven
        tried = 0
        for pack in PACKS:
            entry = pack / json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))['entry']
            if '/mobile_manipulators/' not in entry.as_posix() and '/humanoids/' not in entry.as_posix():
                continue
            data, joints = controller.load(pack), driven(mujoco.MjModel.from_xml_path(str(entry)))
            for name in controller.selectable_modes(data, joints):
                with self.subTest(pack=pack.name, mode=name):
                    spec = mujoco.MjSpec.from_file(str(entry))
                    mode, _ = apply(spec, ET.parse(entry).getroot(), name, data)
                    model = spec.compile()
                    if mode:
                        rows = [driven(model)[j] for j in mode['joints']]
                        self.assertTrue((model.actuator_biasprm[rows, 1] < 0).all() and (model.actuator_biasprm[rows, 2] <= 0).all())
                        self.assertTrue(np.isfinite(model.actuator_dynprm[rows]).all())
                        tried += 1
        self.assertGreater(tried, 5)

    def test_mounted_copies_hold_the_records_of_their_parts(self):
        copies = [*sorted((ROOT / 'examples').rglob(controller.FILE)), *(p for p in PACKS if 'parts' in controller.load(p))]
        records = {p.name: controller.load(p) for p in PACKS}
        for folder in (c if c.is_dir() else c.parent for c in copies):
            with self.subTest(folder.name):
                result = check_controller(folder / 'manifest.json', ROOT)
                self.assertEqual(result['problems'], [])
                for part in controller.load(folder)['parts']:
                    if part['controller'] is None:continue  # a part without a record
                    device = {k: v for k, v in part['controller'].items() if k != 'simulation'}  # a mounted model may state its own
                    self.assertIn(device, [{k: v for k, v in r.items() if k != 'simulation'} for r in records.values()])
        self.assertTrue(copies)

    def test_a_default_mode_of_some_joints_stays_on_them(self):
        data = controller.load(ROOT / 'content/robots/arms/yam-v1-linear-4310')
        joints = [*data['groups']['arm'], 'left_finger']
        self.assertEqual(controller.mode_joints(data, 'MIT gripper', joints), ['left_finger'])
        self.assertIsNone(controller.chosen_mode(data, joints, 'MIT gripper'))

    def test_recommended_mode(self):
        data = controller.load(ROOT / 'content/robots/arms/ur10e')
        joints = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
        row = controller.recommendation(data)
        self.assertEqual((row['mode'], [o['mode'] for o in row['other']]), ('servoj', ['direct_torque']))
        self.assertIn('ki', row['estimated'])
        self.assertEqual(list(controller.recommendation(controller.composed([('left_', data)]))), ['left_'])
        self.assertIsNone(controller.recommendation({**data, 'recommended_mode': {**data['recommended_mode'], 'name': 'model_pd'}})['mode'])
        for wrong, words in (({'name': 'servoL', 'reason': 'x'}, "cannot choose 'servoL'"), ({'name': 'servoj'}, 'expected {name, reason, other}'),
                             ({'name': 'servoj', 'reason': 'x', 'other': [{'mode': 'speedj', 'when': 'x'}]}, 'a mode a scene can choose')):
            self.assertIn(words, ' '.join(controller.problems_of({**data, 'recommended_mode': wrong}, joints)))

    def test_table_of_recommended_modes_is_generated(self):
        self.assertEqual(recommended_modes(ROOT)['status'], 'PASS', 'run `ars robots controller --write`')

    def test_file_is_plain_json(self):
        for pack in PACKS:
            json.loads((pack / controller.FILE).read_text(encoding='utf-8'), parse_constant=self.fail)


class EstimatedGains(unittest.TestCase):
    def test_a_servo_with_a_given_delay(self):
        """tools/robots/servo_gains.py: speed over kp is the delay, the pack's joint damping included."""
        import importlib.util
        import mujoco
        spec = importlib.util.spec_from_file_location('servo_gains', ROOT / 'tools/robots/servo_gains.py')
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint name="j" damping="3" armature="1.5"/><geom size=".1" mass="2" pos=".5 0 0"/></body></worldbody></mujoco>')
        inertia = 1.5 + 2 * (.25 + .4 * .01)
        gains = tool.gains(model, ['j'], .05, ratio=2.)
        self.assertAlmostEqual(gains['kp']['j'] / (inertia * 80 ** 2), 1, delta=5e-3)
        self.assertAlmostEqual((gains['kd']['j'] + 3) / gains['kp']['j'], .05, delta=5e-4)
        self.assertAlmostEqual(gains['ki']['j'] / gains['kp']['j'], 2, delta=1e-2)


class PositionServos(unittest.TestCase):
    def test_every_streamed_position_mode_carries_a_load(self):
        """Each arm that offers a position servo with an integral part, in plain MuJoCo: it reaches a target step of
        0.03 rad on the second joint and brings the flange back when a load its integral part can carry (at most 1 kg)
        hangs on it."""
        import mujoco
        from ars.world.robots.actuators.mode import driven
        from ars.world.robots.manager import RobotManager
        models, found = ROOT / 'third_party/mujoco_menagerie', []
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            for pack in PACKS:
                record, source = controller.load(pack), json.loads((pack / 'manifest.json').read_text(encoding='utf-8'))['source']
                servos = [n for n, m in record.get('modes', {}).items() if m['kind'] == 'position_servo' and 'ki' in m]
                if pack.parent.name != 'arms' or not servos or source == 'mujoco_menagerie' and not (models / '.git').exists():
                    continue
                manager = RobotManager(models if source == 'mujoco_menagerie' else pack, Path(tmp) / pack.name)
                for name in servos:
                    with self.subTest(pack=pack.name, mode=name):
                        model = mujoco.MjModel.from_xml_path(str(manager.prepare(pack / 'manifest.json', controller_mode=name).xml))
                        rows, data = driven(model), mujoco.MjData(model)
                        mujoco.mj_resetDataKeyframe(model, data, 0)
                        joints, tool = [model.joint(j) for j in rows], int(model.joint(list(rows)[-1]).bodyid[0])
                        read = lambda: np.array([data.qpos[j.qposadr[0]] for j in joints])
                        target = read()
                        second = joints[1]
                        target[1] += -.03 if second.limited[0] and target[1] + .03 > second.range[1] else .03
                        data.ctrl[list(rows.values())] = target
                        model.opt.timestep = .002
                        carried = controller.chosen_mode(record, list(rows), name)['joints'][list(rows)[1]]['integral_limit']
                        for weight in (0., min(9.81, carried / 1.3)):  # no arm reaches further than 1.3 m
                            data.xfrc_applied[tool, 2] = -weight
                            mujoco.mj_step(model, data, 1500)
                            np.testing.assert_allclose(read(), target, atol=1e-3)
                        found.append(pack.name)
        self.assertGreater(len(found), 10)


if __name__ == '__main__':
    unittest.main()
