"""ars_robot_model's views (ars.world.robots.description.robot_view) on two reference robots: the lathe run's Panda with a
Robotiq 2F-85 and the desk run's ALOHA. The compact view stays small, every robot fact those runs' agents used is in it
or one section call away, a matching if_changed answers only the hash, and every field carries a tier tag."""
from pathlib import Path
import tempfile
import unittest

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import RESULT_LIMIT, ROBOT_MODEL_RULE, TOOLS, compact
from ars.world.robots.description import SECTIONS, robot_view

ROOT = Path(__file__).resolve().parents[2]
ROBOTS = {'panda_2f85': ('content/robots/assemblies/franka-panda-robotiq-2f85/manifest.json',
                         'content/robots/assemblies/franka-panda-robotiq-2f85'),
          'aloha': ('content/robots/assemblies/aloha/manifest.json', 'third_party/mujoco_menagerie')}
CAPS = {'panda_2f85': 4096, 'aloha': 5376}
USED = {'panda_2f85': ('joint1', 'assembly_tcp', 'gripper__pinch', 'gripper__fingers_actuator', 'green', 'white'),
        'aloha': ('left/gripper', 'right/gripper', 'right/left_finger', 'right/right_g0', 'right/left_g0', 'wrist_cam_left',
                  'wrist_cam_right')}


def model_of(key, cache):
    from ars.world.assets.sources import digest
    from ars.base.contracts.scene.robots import ModelRobotInstance
    from ars.base.contracts.scene.config import SceneConfig
    from ars.world.robots.description import robot_model
    from ars.world.scene.compiler import compile_scene
    pack, source = (ROOT / p for p in ROBOTS[key])
    instance = ModelRobotInstance('robot_1', str(pack), digest(pack), str(source))
    execution = compile_scene(SceneConfig(bodies=(), solver='mujoco', model_robots=(instance,)), device='cpu',
                              use_cuda_graph=False, cache=cache)
    return robot_model(execution, 'robot_1')


class RobotModelViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.models = {key: model_of(key, Path(folder)) for key in ROBOTS}

    def test_compact_view_is_small(self):
        for key, model in self.models.items():
            with self.subTest(key):
                size = len(compact(robot_view(model)).encode('utf-8'))
                self.assertLessEqual(size, CAPS[key])
                old = len(compact(model).encode('utf-8'))   # what one call returned before: the cut full description
                if key == 'panda_2f85':
                    self.assertGreaterEqual(old, 5 * size)

    def test_used_facts_are_compact_or_one_section_away(self):
        for key, model in self.models.items():
            view = compact(robot_view(model))
            sections = [compact(robot_view(model, s)) for s in SECTIONS]
            sections = [text for text in sections if len(text) <= RESULT_LIMIT]   # a cut section does not count

            def named(fact):
                for section in SECTIONS:
                    try:
                        return fact in compact(robot_view(model, section, fact))
                    except ValueError:
                        pass
                return False
            for fact in USED[key]:
                with self.subTest(key, fact=fact):
                    self.assertTrue(fact in view or any(fact in text for text in sections) or named(fact))
            s = model['summary']
            for row in s['joints']:   # every joint's type, limits and parent > child are in the compact view
                self.assertIn(row['name'], view)
            self.assertTrue(all(tcp['site'] in view for tcp in s['tcps'].values()))
            self.assertTrue(all(a['name'] in view for a in s['actuators']))

    def test_sections_and_names(self):
        model = self.models['panda_2f85']
        pad = robot_view(model, 'geoms', 'gripper__right_pad')
        self.assertEqual({g['body'] for g in pad['data']}, {'gripper__right_pad'})
        self.assertTrue(any(g['collision'] and g['type'] == 'box' for g in pad['data']))
        link, = robot_view(model, 'bodies', 'link1')['data']
        self.assertEqual((link['parent'], link['geoms']['collision']), ('link0', 1))
        self.assertIn('inertia', link)
        self.assertTrue(robot_view(model, 'mjcf', 'joint1')['data'].startswith('<joint name="joint1"'))
        self.assertEqual(robot_view(model, 'tcps', 'default')['data'][0]['site'], 'assembly_tcp')
        for section, name in (('joints', 'nope'), ('manifest', 'joint1'), ('mjcf', 'nope'), (None, 'joint1'), ('everything', None)):
            with self.subTest(section=section, name=name), self.assertRaises(ValueError):
                robot_view(model, section, name)

    def test_unchanged_answers_only_the_hash(self):
        model = self.models['aloha']
        view = robot_view(model)
        self.assertEqual(robot_view(model, if_changed=view['hash']), {'unchanged': True, 'hash': view['hash']})
        self.assertEqual(robot_view(model, if_changed='0' * 16), view)
        cameras = robot_view(model, 'cameras', if_changed=view['hash'])
        self.assertEqual(cameras, robot_view(model, 'cameras'))  # the compact view's hash: this section was never sent
        self.assertEqual(robot_view(model, 'cameras', if_changed=cameras['hash']), {'unchanged': True, 'hash': cameras['hash']})
        moved = dict(model, instance=dict(model['instance'], initial_joints={'left/waist': .1}))
        self.assertNotEqual(robot_view(moved)['hash'], view['hash'])

    def test_every_field_is_tagged_and_kept_for_the_policy_tier(self):
        fields = TOOLS['ars_robot_model'].fields
        for key, model in self.models.items():
            views = [robot_view(model), robot_view(model, if_changed=robot_view(model)['hash'])]
            views += [robot_view(model, s) for s in SECTIONS]
            for view in views:
                with self.subTest(key, section=view.get('section')):
                    self.assertEqual(tags.untagged(view, fields), [])
                    self.assertEqual(tags.filtered(view, fields, tags.TIER_TAGS[3]), view)

    def test_agent_flows_carry_the_rule(self):
        for flow in ('human2sim', 'real2sim'):
            with self.subTest(flow):
                text = (ROOT / f'src/ars/agent_workflows_verified/flows/{flow}/FLOW.md').read_text(encoding='utf-8')
                core = text.split('## Core habits\n', 1)[1].split('\n## ', 1)[0]
                self.assertIn('- Call `ars_robot_model` before planning motion (compact first, then sections', core)


if __name__ == '__main__':
    unittest.main()
