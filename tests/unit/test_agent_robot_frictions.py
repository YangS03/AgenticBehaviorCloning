from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.tools.robot import composition_node
from ars.front.agent_terminal.tools.core import ArsTools, TOOLS, argument_aliases
from ars.base.contracts.scene.repo import FRAMEWORK

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'ars.robot-composition.v1'


def tools_in(root, catalogue=ROOT):
    agent = root / '.agent'
    agent.mkdir(exist_ok=True)
    startup = SimpleNamespace(interpreter=sys.executable, context=SimpleNamespace(cache=root / 'cache', temporary=root / 'tmp'),
                              catalogue=catalogue, device='cpu')
    tools = ArsTools(SimpleNamespace(startup=startup), None)
    tools._repo = lambda: SimpleNamespace(prepare_agent_dir=lambda: agent)
    return tools


class ComposeShapes(unittest.IsolatedAsyncioTestCase):
    def test_nodes_agents_write(self):
        pack = 'content/robots/arms/franka-panda-nohand'
        for node in (pack, {'pack': pack}, {'part': pack}, {'part': {'pack': pack + '/manifest.json'}}):
            self.assertEqual(composition_node(node, 'root', 'robot'), {'instance': 'robot', 'part': {'pack': pack}})
        self.assertEqual(composition_node({'id': 'arm', 'part': pack}, 'root', 'robot'), {'instance': 'arm', 'part': {'pack': pack}})
        with self.assertRaisesRegex(ToolError, r'root.part.pack must name a part pack directory; a composition is'):
            composition_node({'instance': 'arm'}, 'root')

    async def test_errors_name_the_shape_and_a_ready_pack_is_used_as_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            tools = tools_in(Path(folder))
            for spec, error in (({'schema': SCHEMA, 'name': 'x', 'root': {'part': 'content/robots/arms/ur5e'}, 'edges': [{'parent': 'robot'}]},
                                 'edge 0.child must be an object'),
                                ({'schema': SCHEMA, 'name': 'x', 'root': {'part': 'content/robots/arms/ur5e'},
                                  'edges': [{'parent': 'robot', 'child': {'part': 'content/robots/arms/ur5e'}}]}, 'a composition is'),
                                ([], 'a composition is')):
                with self.subTest(error), self.assertRaisesRegex(ToolError, error) as raised:
                    await tools.ars_robot_compose(spec)
                self.assertEqual(raised.exception.tag, 'structure')
            spec = {'schema': SCHEMA, 'name': 'panda', 'root': 'content/robots/arms/franka-panda', 'edges': []}
            result = await tools.ars_robot_compose(spec)
            self.assertEqual(tags.untagged(result, TOOLS['ars_robot_compose'].fields), [])
            self.assertEqual(result['manifest'], f'{FRAMEWORK}/content/robots/arms/franka-panda/manifest.json')
            self.assertIn('not composed', result['warnings'][0])
            with self.assertRaisesRegex(ToolError, 'has no manifest.json; ars_robot_parts_search lists the packs'):
                await tools.ars_robot_compose(dict(spec, root={'part': 'content/robots'}))
            with self.assertRaisesRegex(ToolError, 'has no manifest.json; a pack named robotiq-2f85 is at '
                                                   'content/robots/grippers/robotiq-2f85$'):
                await tools.ars_robot_compose(dict(spec, root={'part': 'content/robots/robotiq-2f85'}))

    def test_missing_part_names_the_pack_with_that_name(self):
        from ars.world.robots.parts.spec import resolve_part
        with self.assertRaisesRegex(ValueError, r'^composition part content/robots/robotiq-2f85: manifest.json not found; '
                                                r'a pack named robotiq-2f85 is at content/robots/grippers/robotiq-2f85$'):
            resolve_part(ROOT, {'pack': 'content/robots/robotiq-2f85'})
        with self.assertRaisesRegex(ValueError, r'^composition part content/robots/no-such-gripper: manifest.json not found$'):
            resolve_part(ROOT, {'pack': 'content/robots/no-such-gripper'})

    async def test_check_writes_its_cache_outside_the_scene_checkout(self):
        # The scene repository is a Git checkout; artifacts.checked_root refuses caches inside one.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = root / 'scene'
            (scene / '.git').mkdir(parents=True)
            tools = tools_in(scene)
            tools.bridge.startup.context = SimpleNamespace(cache=root / 'cache', temporary=root / 'tmp')
            async def static(*arguments):  # the CLI static rows are not under test
                return dict(checks=[], pack_sha256='0' * 64), {}
            tools._robots = static
            checked = await tools.ars_robot_check('content/robots/arms/franka-panda')
            self.assertIn('collision_coverage', checked)
            self.assertTrue((root / 'cache').is_dir())


class ArgumentShapes(unittest.IsolatedAsyncioTestCase):
    def test_docs_read_aliases(self):
        schema = TOOLS['ars_docs_read'].schema
        self.assertIn('names', schema['properties'])
        self.assertEqual(argument_aliases('ars_docs_read', {'path': 'TRIAL.md'}, schema), {'names': ['TRIAL.md']})
        self.assertEqual(argument_aliases('ars_docs_read', {'paths': ['a', 'b']}, schema), {'names': ['a', 'b']})
        self.assertEqual(argument_aliases('ars_docs_read', {'path': 'a', 'names': ['b']}, schema), {'path': 'a', 'names': ['b']})

    async def test_unexpected_arguments_list_what_the_tool_takes(self):
        with tempfile.TemporaryDirectory() as folder:
            text, failed = await tools_in(Path(folder))._call('ars_robot_part_families', {'kind': 'arm'})
        self.assertTrue(failed)
        self.assertEqual(text, "ars_robot_part_families: unexpected ['kind'] / missing [] arguments; it takes [], required []")


class Messages(unittest.TestCase):
    def test_summary_takes_plain_issue_lines(self):
        from ars.agent_workflows_verified.checks.common import summary
        verdicts = [dict(id='TRC-01', target='trace', verdict='fail', measure=dict(issues=['step 3 has no end frame'])),
                    dict(id='TRC-02', target='trace', verdict='fail', measure=dict(issues=[dict(field='steps[0]', reason='empty')]))]
        text = summary('task', verdicts, 'verdicts.json')
        self.assertIn('TRC-01  trace: step 3 has no end frame', text)
        self.assertIn('TRC-02  trace: steps[0]: empty', text)

    def test_unknown_stream_suggests_the_one_it_names(self):
        import json
        from ars.base.contracts.robots.sensor import rig_rows
        spec = json.loads((ROOT / 'content/robots/sensors/stereolabs-zed-mini/sensor.json').read_text(encoding='utf-8'))
        with self.assertRaisesRegex(ValueError, r"unknown stream left; listed: \['color_left', 'color_right', 'depth'\]; did you mean color_left\?"):
            rig_rows(spec, robot='r', binding='b', streams=['left'])
        with self.assertRaisesRegex(ValueError, r"'depth'\]$"):
            rig_rows(spec, robot='r', binding='b', streams=['color'])  # two streams contain it: no guess


if __name__ == '__main__':
    unittest.main()
