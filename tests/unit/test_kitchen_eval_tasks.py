import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

from ars.base.tasks.definition import load_task

ROOT = Path(__file__).resolve().parents[2] / 'examples/benchmark/kitchen'
TASKS = ('pour', 'dough', 'pot')


class KitchenEvalTasks(unittest.TestCase):
    def test_tasks_load_with_the_designated_cameras(self):
        for name, body in [('pour', 'pour_cup'), ('dough', 'dough_stamp'), ('pot', 'saucepan')]:
            with self.subTest(task=name):
                task = load_task(ROOT / name / 'task.json')
                start, = task.start_state["objects"]
                self.assertEqual(start['bodies'], [body])
                self.assertLess(*start['x_m'])
                self.assertEqual(task.name, name)
                self.assertEqual([robot.name for robot in task.scene.model_robots], ['arm_hand'])
                robot = task.scene.model_robots[0]
                self.assertEqual(json.loads(Path(robot.pack).read_text())['id'], 'kuka-iiwa-14-allegro-right')
                self.assertEqual({joint for joint in robot.initial_joints if joint.startswith('hand__')},
                                 {f'hand__{finger}j{i}' for finger in ('ff', 'mf', 'rf', 'th') for i in range(4)})
                self.assertEqual([camera.id for camera in task.scene.camera_rig.cameras],
                                 ['hero', 'wrist_d405'])
                wrist = task.scene.camera_rig.cameras[1]
                self.assertEqual((wrist.width, wrist.height), (1280, 720))
                self.assertEqual(wrist.mount.site, 'wrist_d405__optical_depth')
                self.assertEqual(robot.attachments[-1].body, 'hand__palm')

    def test_only_the_hand_can_move_the_objects(self):
        """No second articulation, no loose scene bodies and a two-sided grasp in every goal."""
        def leaves(goal):
            if goal['kind'] == 'contact_force' and 'lower' in goal:
                yield {target.split('hand__')[1][:2] for target in goal['targets']}
            for child in goal.get('of', []):
                yield from leaves(child)
        for name in TASKS:
            with self.subTest(task=name):
                raw = json.loads((ROOT / name / 'task.json').read_text())
                scene = json.loads((ROOT / name / raw['scene']).read_text())
                self.assertEqual([robot['name'] for robot in scene['robots']], ['arm_hand'])
                self.assertFalse(scene.get('bodies'))
                for item in scene['objects']:
                    pack = (ROOT / name / raw['scene']).parent / 'packs' / item['name']
                    model = ElementTree.parse(pack / item['name'] / 'model.xml')
                    self.assertFalse([*model.iter('joint'), *model.iter('equality'), *model.iter('actuator')])
                fingers = list(leaves(raw['goal']))
                self.assertIn({'th'}, fingers)
                self.assertIn({'ff', 'mf', 'rf'}, fingers)

    def test_recorded_motion_starts_at_the_scene_pose_and_fits_the_budget(self):
        for name in TASKS:
            with self.subTest(task=name):
                task = load_task(ROOT / name / 'task.json')
                motion = json.loads((ROOT / name / 'motion.json').read_text())
                start = list(task.scene.model_robots[0].initial_joints.values())
                self.assertEqual(len(motion['names']), len(start))
                self.assertLess(max(abs(a - b) for a, b in zip(motion['start'], start)), 1e-6)
                self.assertLessEqual(sum(knot[0] for knot in motion['knots']), task.max_steps)
