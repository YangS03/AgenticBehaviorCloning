"""tools/robots/apply_controller.py: the rows of controller.json become the servo of the joint, whatever set it before."""
import json
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/robots'))
from apply_controller import apply_controller, manifest_overrides, part_limits  # noqa: E402
from ars.base.contracts.robots.controller import SCHEMA  # noqa: E402

MODEL = """<mujoco><default><default class="servo"><joint damping="0.1" armature="0.001" actuatorfrcrange="-9 9"/>
<position kp="1" dampratio="1" ctrlrange="-1 1"/></default></default>
<worldbody><body><joint name="hand__a" class="servo"/><geom size=".01" mass="1"/>
<body pos=".1 0 0"><joint name="hand__b" class="servo"/><geom size=".01" mass="1"/></body></body></worldbody>
<actuator><position name="sa" joint="hand__a" class="servo"/><position name="sb" joint="hand__b" class="servo"/></actuator></mujoco>"""


def controller(**rows):
    """A record of joint a; joint b is another device's."""
    def table(**fields):
        return {field: dict(value={'a': rows[key]}, unit=unit, source='the maker', level='datasheet', note='joint a only')
                for field, (key, unit) in fields.items() if key in rows}
    return dict(schema=SCHEMA, device=dict(name='X', hardware='1', firmware='1'), sources={}, simulated_as='a servo', default_mode='PD',
                modes=dict(PD=dict(kind='mit_pd', law='t = kp e - kd v', **table(kp=('kp', 'N*m/rad'), kd=('kd', 'N*m*s/rad'), ki=('ki', 'N*m/(rad*s)')))),
                limits=table(torque=('torque_limit', 'N*m')), not_published=[],
                motors=table(viscous_friction=('viscous_friction', 'N*m*s/rad'), rotor_inertia=('rotor_inertia', 'kg*m^2')))


class ApplyControllerTests(unittest.TestCase):
    def apply(self, data, prefix='hand__'):
        root = ET.fromstring(MODEL)
        record = apply_controller(mujoco.MjModel.from_xml_string(MODEL), root, data, prefix)
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), record

    def test_rows_replace_gains_limit_and_joint_values(self):
        model, record = self.apply(controller(kp=3, kd=.2, torque_limit=.4, viscous_friction=0, rotor_inertia=.002))
        self.assertEqual([3, -3, -.2], [model.actuator_gainprm[0][0], *model.actuator_biasprm[0][1:3]])
        self.assertEqual([.4, .4, 0, .002], [model.actuator_forcerange[0][1], model.jnt_actfrcrange[0][1],
                                            model.dof_damping[0], model.dof_armature[0]])
        self.assertEqual(1, model.actuator_ctrlrange[0][1])
        self.assertEqual((1, .1), tuple(record['model_values_before']['hand__a'][key] for key in ('kp', 'damping')))
        self.assertEqual((1, .1), (model.actuator_gainprm[1][0], model.dof_damping[1]))  # joint b has no row

    def test_optional_rows_left_out_keep_the_joint(self):
        model, _ = self.apply(controller(kp=3, kd=.2, torque_limit=.4))
        self.assertEqual((.1, .001), (model.dof_damping[0], model.dof_armature[0]))

    def test_unknown_joint_and_integral_servo(self):
        with self.assertRaisesRegex(ValueError, 'no position servo'):
            self.apply(controller(kp=3, kd=.2, torque_limit=.4), prefix='other__')
        with self.assertRaisesRegex(ValueError, 'neither joints nor groups'):
            self.apply(controller(kp=3, kd=.2, torque_limit=.4), prefix='')
        with self.assertRaisesRegex(ValueError, 'no integral part'):
            self.apply(controller(kp=3, kd=.2, ki=1, torque_limit=.4))

    def test_manifest_overrides_and_part_limits(self):
        model = mujoco.MjModel.from_xml_string(MODEL.replace('<joint damping', '<joint range="-90 90" damping').replace('hand__', ''))
        record = controller(kp=4, kd=.2, torque_limit=.4, viscous_friction=.3, rotor_inertia=.002)
        old = [dict(kind='actuator', name='sa', field='forcerange', value=[-9, 9], reason='old'),
               dict(kind='body', name='b', field='mass', value=1, reason='other')]
        rows = {(row['name'], row['field']): row['value'] for row in manifest_overrides(model, record, old, ['sa'])}
        self.assertEqual({('b', 'mass'): 1, ('sa', 'gainprm'): [4.] + 9 * [0.], ('sa', 'biasprm'): [0., -4., -.2] + 7 * [0.],
                          ('sa', 'forcerange'): [-.4, .4], ('sa', 'ctrlrange'): [-1.6707963, 1.6707963], ('a', 'damping'): .3, ('a', 'armature'): .002}, rows)
        self.assertEqual({}, part_limits(model, record))  # no speed row
        record['sources'] = dict(sheet=dict(url='https://maker.example/a'))
        record['limits']['speed'] = dict(value={'a': 5}, unit='rad/s', source='sheet', level='derived', note='no load')
        limits = part_limits(model, record)['sa']
        self.assertEqual(('a', 'rad/s', 5., 'inferred', 'https://maker.example/a (no load)'),
                         (limits['joint'], limits['speed_unit'], *(limits['max_speed'][k] for k in ('value', 'level', 'source'))))

    def test_hands_are_unchanged_by_a_second_run(self):
        # The numbers of the record are already in model.xml: applying them compiles to the same model.
        hands = [p for p in sorted((ROOT/'content/robots/hands').glob('*/controller.json'))
                 if 'controller' in json.loads((p.parent/'provenance.json').read_bytes())]
        self.assertTrue(hands)
        for path in hands:
            with self.subTest(hand=path.parent.name):
                xml = path.parent/json.loads((path.parent/'manifest.json').read_bytes())['entry']
                model, tree = mujoco.MjModel.from_xml_path(str(xml)), ET.parse(xml)
                before = apply_controller(model, tree.getroot(), json.loads(path.read_bytes()))['model_values_before']
                driven = [a for a in range(model.nu) if model.actuator(a).trntype[0] == mujoco.mjtTrn.mjTRN_JOINT]
                self.assertEqual(len(driven), len(before))
                servos = {node.get('name'): node for node in tree.getroot().find('actuator')}
                for a in driven:
                    now = servos[model.actuator(a).name]
                    self.assertAlmostEqual(model.actuator_gainprm[a][0], float(now.get('kp')), places=5)
                    self.assertAlmostEqual(-model.actuator_biasprm[a][2], float(now.get('kv')), places=5)
                    self.assertAlmostEqual(model.actuator_forcerange[a][1], float(now.get('forcerange').split()[1]), places=5)


if __name__ == '__main__':
    unittest.main()
