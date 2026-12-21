import math
import unittest

from ars.front.agent_terminal.backend.leak import check


CONTEXT = {
    'task_text': 'Open the drawer and loosen the lid. 打开抽屉，拧松盖子。',
    'robot': {'names': ['student_arm'], 'joints': ['wrist_joint'], 'actuators': ['finger_drive']},
    'structure_names': ['drawer', '抽屉', 'cabinet/slide_joint', 'lid_geom', '支撑连杆',
                        'wrist_joint', 'finger_drive'],
    'world_values': [{'name': 'object.x', 'value': .2, 'unit': 'm'},
                     {'name': 'object.y', 'value': -.1, 'unit': 'm'},
                     {'name': 'object.z', 'value': 0., 'unit': 'm'},
                     {'name': 'lid.angle', 'value': math.pi / 6, 'unit': 'rad'},
                     {'name': 'gap', 'value': .02, 'unit': 'm'}],
}


class LeakTests(unittest.TestCase):
    def test_messages_and_annotation_labels(self):
        cases = [
            ('The lid is still tight.', None, None),
            ('盖子还没拧松，抽屉还没拉够。', None, None),
            ('Open the drawer slowly.', None, None),
            ('夹爪再向下 2 cm', None, None),
            ('手腕再转 30°', None, None),
            ('Move the gripper down another 2 cm.', None, None),
            ('Rotate your wrist 30 degrees.', None, None),
            ('wrist_joint is at 30°', None, None),
            ('wrist_joint当前为30度', None, None),
            ('finger_drive is ready.', None, None),
            ('The gap is 2 cm.', 'world_value', '2 cm'),
            ('间距为2厘米', 'world_value', '2厘米'),
            ('The lid angle is 30°.', 'world_value', '30°'),
            ('盖子转角为30度', 'world_value', '30度'),
            ('Object height: 204 mm.', 'world_value', '204 mm'),
            ('Object height: 205 mm.', None, None),
            ('Object y: -10 cm.', 'world_value', '-10 cm'),
            ('Object z: 0 m.', 'world_value', '0 m'),
            ('Use cabinet/slide_joint.', 'structure_name', 'cabinet/slide_joint'),
            ('Watch lid_geom.', 'structure_name', 'lid_geom'),
            ('对准支撑连杆', 'structure_name', '支撑连杆'),
            ('Position [0.2, 0, 1]', 'coordinate_array', '[0.2, 0, 1]'),
            ('姿态 (0, 0, 0, 1)', 'coordinate_array', '(0, 0, 0, 1)'),
            ('Move the wrist down 2 cm; the lid angle is 30°.', 'world_value', '30°'),
        ]
        for message, rule, span_text in cases:
            with self.subTest(message=message):
                result = check(message, CONTEXT)
                self.assertEqual(result['text'], message)
                self.assertEqual(result['ok'], rule is None)
                self.assertEqual(len(result['hits']), int(rule is not None))
                if rule:
                    hit = result['hits'][0]
                    self.assertEqual(hit['rule'], rule)
                    self.assertEqual(message[slice(*hit['span'])], span_text)
                    self.assertTrue(hit['why'])
