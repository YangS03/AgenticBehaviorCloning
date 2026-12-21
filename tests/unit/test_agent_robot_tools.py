"""Build-only robot tools run the CLI and tag every returned field."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.common import ToolError
from ars.front.agent_terminal.tools.core import ArsTools, TOOLS


ROOT = Path(__file__).resolve().parents[2]


class RobotToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_check_is_static_rows_only(self):
        import json
        from unittest import mock
        from ars.front.agent_terminal.tools.robot import ROBOT_TOOLS
        from ars.world.robots.parts import checks
        from ars.world.robots.parts.checks import FIXTURE_GENERATOR, fixture_root
        self.assertEqual(set(ROBOT_TOOLS['ars_robot_check'][1]['properties']), {'manifest', 'seed'})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            agent = root / '.agent'
            catalogue = root / 'catalogue'
            for name, generator in (('arm', None), ('stand', FIXTURE_GENERATOR)):
                (catalogue / name).mkdir(parents=True)
                (catalogue / name / 'provenance.json').write_text(json.dumps({'generator': generator}), encoding='utf-8')
            def composed(name, root_pack):
                (agent / name).mkdir(parents=True)
                (agent / name / 'manifest.json').write_text('{}', encoding='utf-8')
                (agent / name / 'semantics.json').write_text('{}', encoding='utf-8')
                composition = {'composition': {'root': {'part': {'pack': root_pack}}}} if root_pack else {}
                (agent / name / 'provenance.json').write_text(json.dumps(composition), encoding='utf-8')
                return agent / name / 'manifest.json'
            on_arm, on_stand, ready = composed('on-arm', 'arm'), composed('on-stand', 'stand'), composed('ready', None)
            self.assertEqual(fixture_root(on_stand, catalogue), catalogue / 'stand')
            with self.assertRaisesRegex(ValueError, 'catalogue-relative'):
                fixture_root(on_stand)
            with mock.patch.object(checks, 'fixture_checks', return_value=['fixture rows']), \
                    mock.patch.object(checks, 'torque_checks', return_value=['torque']), \
                    mock.patch.object(checks, 'reach_checks', return_value=['reach']):
                self.assertEqual(checks.static_checks(on_stand, repo=catalogue), ['fixture rows'])
                for manifest in (on_arm, ready):
                    self.assertEqual(checks.static_checks(manifest, repo=catalogue), ['torque', 'reach'])
            startup = SimpleNamespace(interpreter=sys.executable, context=SimpleNamespace(cache=root / 'cache'),
                                      catalogue=catalogue, device='cpu')
            tools = ArsTools(SimpleNamespace(startup=startup), None)
            tools._repo = lambda: SimpleNamespace(prepare_agent_dir=lambda: agent)
            ran = []

            async def static(*arguments):
                ran.append(arguments)
                return dict(checks=[dict(check='torque.joint1', value=.9, unit='fraction', threshold=.8, passed=False)],
                            pack_sha256='0' * 64), {}
            tools._robots = static
            with mock.patch('ars.world.robots.parts.playtest.reports.pack_coverage', return_value={'bodies': []}):
                checked = await tools.ars_robot_check(str(on_arm.relative_to(root)))
            self.assertEqual([a[0] for a in ran], ['check'])
            self.assertEqual(checked['warnings'], ['torque.joint1: 0.9 fraction against threshold 0.8 fraction'])
            self.assertNotIn('playtest', checked)

    async def test_build_tools_compose_check_and_tag_results(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            agent = root / '.agent'
            agent.mkdir()
            scene = SimpleNamespace(prepare_agent_dir=lambda: agent)
            startup = SimpleNamespace(interpreter=sys.executable, context=SimpleNamespace(cache=root / 'cache'),
                                      catalogue=ROOT, device='cpu')
            tools = ArsTools(SimpleNamespace(startup=startup), None)
            tools._repo = lambda: scene
            with self.assertRaises(ToolError): tools._robot_pack(12)
            with self.assertRaises(ToolError): tools._robot_pack('C:/host/pack')
            with self.assertRaisesRegex(ToolError, '`sensor` must be catalogue-relative .* got the absolute path'):
                tools._sensor_pack('/host/sensors/cam')
            async def call(tool, **arguments):
                value = await getattr(tools, tool)(**arguments)
                self.assertEqual(tags.untagged(value, TOOLS[tool].fields), [])
                for tier in (2, 3):
                    self.assertIsNotNone(tools.refusal(tool, arguments, tags.access(tier)))
                return value
            families = await call('ars_robot_part_families')
            searched = await call('ars_robot_parts_search', query={'class': 'arm', 'limit': 1})
            self.assertEqual(len(searched['parts']), 1)
            self.assertTrue(searched['truncated'])
            for bad in ({'where': [{'op': 'exists'}]}, {'related': [{'type': 'used_by'}]},
                        {'where': [{'facet': 'ars:mass_kg', 'op': '<', 'value': 'x'}]}):
                with self.assertRaises(ToolError):
                    await tools.ars_robot_parts_search(bad)
            self.assertIn('torso_frame', families['families'])
            fixture = await call('ars_robot_design_fixture', kind='column', name='support',
                                 parameters={'profile': 'HFS8-8080', 'pillars': 1, 'height_m': .3})
            pack = root / fixture['manifest']
            self.assertTrue(pack.is_file())
            spec = {'schema': 'ars.robot-composition.v1', 'name': 'supported-arm',
                    'root': {'part': {'pack': Path(fixture['manifest']).parent.as_posix()}, 'instance': 'support'},
                    'edges': [{'parent': 'support', 'port': 'top', 'child': {'part': {'pack': 'content/robots/arms/ur5e'}, 'instance': 'arm'}, 'child_port': 'base'}],
                    'composer': 'ars-compose-tree-1'}
            self.assertEqual(fixture['part']['pack'], spec['root']['part']['pack'])
            result = await call('ars_robot_compose', spec=spec)
            self.assertTrue(result['checks']['edges'][0]['checks'])
            # The draw commits these names: the fixture as .agent/..., never its host path (GEN-06).
            self.assertEqual(tools._robot_records()[tools._manifest_file(result['manifest'])]['packs'],
                             [spec['root']['part']['pack'], 'content/robots/arms/ur5e'])
            self.assertIn('adapter_mass_kg', result['ports'][0])
            checked = await call('ars_robot_check', manifest=result['manifest'], seed=3)
            from ars.world.assets.sources import digest
            self.assertEqual(checked['pack_sha256'], digest(root / result['manifest']))
            from ars.base.contracts.scene.robots import ModelRobotInstance
            from ars.base.contracts.scene.config import SceneConfig
            from ars.world.robots.description import robot_model
            from ars.world.scene.compiler import compile_scene
            import mujoco
            manifest = root / result['manifest']
            instance = ModelRobotInstance('assembly', str(manifest), digest(manifest), str(manifest.parent))
            execution = compile_scene(SceneConfig(bodies=(), solver='mujoco', model_robots=(instance,)), device='cpu',
                                      use_cuda_graph=False, cache=root / 'cache')
            model = robot_model(execution, 'assembly')
            compiled = mujoco.MjModel.from_xml_path(execution.model_bindings[0].kinematic_xml)
            self.assertEqual([b['mass'] for b in model['summary']['bodies']], compiled.body_mass.tolist())
            self.assertGreater(compiled.njnt, 0)
            self.assertEqual([j['name'] for j in model['summary']['joints']], [compiled.joint(i).name for i in range(compiled.njnt)])
            self.assertIn(model['summary']['joints'][0]['name'], model['mjcf'])
            from ars.world.robots.description import robot_view
            for view in (robot_view(model), robot_view(model, 'bodies')):
                self.assertEqual(tags.untagged(view, TOOLS['ars_robot_model'].fields), [])
                self.assertEqual(tags.filtered(view, TOOLS['ars_robot_model'].fields, tags.TIER_TAGS[3]), view)
            names = [row['check'] for row in checked['checks']]
            self.assertIn('reach.arm', names)
            self.assertTrue(any(name.startswith('torque.') for name in names))
            startup.catalogue = None
            with self.assertRaisesRegex(ToolError, 'robot catalogue unavailable: the editor was started without ARS_CATALOGUE_ROOT'):
                await tools.ars_robot_compose(spec)
            with self.assertRaisesRegex(ToolError, 'outside') as refused:
                await tools.ars_robot_design_fixture('column', {'profile': 'HFS8-8080', 'pillars': 1, 'height_m': 5}, 'bad')
            self.assertEqual(refused.exception.tag, 'structure')
