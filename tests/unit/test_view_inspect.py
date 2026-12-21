"""ars inspect (app.runtime.media.inspect + base.tasks.goals.goal_moments) on two boxes under a top camera, CPU newton_warp,
and the ars_view_* agent tools over it."""
from ars.base.contracts.checkpoint import CheckpointMode
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import types
import unittest

from ars.front.agent_terminal.tools import scene as scene_tools
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools, WorkerBridge
from ars.app.evaluation.assets import contract
from ars.front.cli.main import main
from ars.base.records.samples import write_samples
from test_agent_scene_tools import Lease, StubReloader, git, temp_root

TOP = dict(id='top', model='pinhole', width=160, height=120, intrinsics=dict(fx=150., fy=150., cx=79.5, cy=59.5),
           mount=dict(kind='world', position=[0, 0, 2], quaternion=[1, 0, 0, 0]))  # 2 m up, looking down
SCENE = {'schema_version': 1, 'ground_height': 0.0,
         'bodies': [{'name': 'target', 'position': [0, 0, .1], 'half_extents': [.2, .2, .1], 'density': 500., 'friction': .5},
                    # covers the +x half of the target in the top view
                    {'name': 'blocker', 'position': [.1, 0, .6], 'half_extents': [.1, .2, .05], 'density': 500., 'friction': .5}],
         'camera_rig': {'schema': 'ars.camera-rig.v1', 'cameras': [TOP]}}
SIDE = dict(id='side', eye=[2, 0, .3], target=[0, 0, .3], width=160, height=120)  # horizon in the middle row
LIFTED = dict(name='lifted', goal=dict(kind='body_axis', subject='target', index=2, lower=.25, upper=1.))


def samples():
    rows = []
    for step, (target_z, blocker_x) in enumerate([(.1, .1), (.1, .1), (.3, 1.5)]):  # lifted clear at the last sample
        rows.append(dict(time_s=step * .1, step=step, generation=0, worker_session_id='w', config_sha256='c',
                         body_names=['target', 'blocker'], body_q=[[0, 0, target_z, 0, 0, 0, 1], [blocker_x, 0, .6, 0, 0, 0, 1]]))
    return rows


def run_cli(request_path):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(['inspect', str(request_path)])
    return code, scene_tools._last_json(out.getvalue())  # after Warp's start banner


class Inspect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = temp_root()
        (cls.temp / 'scene.json').write_text(json.dumps(SCENE), encoding='utf-8')
        write_samples(cls.temp / 'run-samples.npz', samples())

    @classmethod
    def tearDownClass(cls):
        contract.remove_tree(cls.temp)

    def request(self, **fields):
        path = self.temp / 'request.json'
        path.write_text(json.dumps(dict(scene=str(self.temp / 'scene.json'), device='cpu', cache=str(self.temp / 'cache'),
                                        out=str(self.temp / 'out'), **fields)), encoding='utf-8')
        code, result = run_cli(path)
        self.assertEqual(code, 0, result)
        return result

    def test_start_state(self):
        result = self.request(views=[SIDE], measures=['visibility', 'coverage', 'aabb'])
        rows = {(r['object'], r['view']): r for r in result['visibility']}
        self.assertEqual(result['objects'], ['blocker', 'target'])
        self.assertAlmostEqual(rows['target', 'top']['visible_frac'], .5, delta=.02)
        self.assertEqual(rows['target', 'top']['occluders'][0]['by'], 'blocker')
        self.assertEqual(rows['target', 'side']['visible_frac'], 1.)
        coverage = {r['view']: r for r in result['coverage']}
        self.assertEqual(coverage['top']['empty_frac'], 0.)  # the ground fills a downward view
        self.assertAlmostEqual(coverage['side']['empty_frac'], .5, delta=.03)
        self.assertEqual((coverage['side']['empty_grid'][0][0], coverage['side']['empty_grid'][-1][0]), (1., 0.))
        self.assertTrue(Path(result['coverage_images'][1]['path']).is_file())
        bounds = {r['object']: r['bounds'] for r in result['aabb']}
        self.assertEqual(bounds['target'], [[-.2, -.2, 0.], [.2, .2, .2]])
        self.assertEqual(self.request(measures=['aabb'], cameras=[])['aabb'], result['aabb'])  # bounds need no view

    def test_goal_moment(self):
        result = self.request(samples=str(self.temp / 'run-samples.npz'), goals=[LIFTED], measures=['visibility', 'change'])
        self.assertEqual(result['moments'], [dict(name='lifted', sample=2, objects=['target'])])
        self.assertEqual(result['objects'], ['target'])
        (change,) = result['change']
        self.assertEqual((change['before'], change['sample']), (0, 2))  # from the start: no earlier Goal
        self.assertGreater(change['changed_frac'], .5)
        self.assertGreater(change['depth_change_m'], .1)
        self.assertTrue(Path(change['crops']).is_file())
        (worst,) = result['worst']
        self.assertAlmostEqual(worst['best_view_min_frac'], .5, delta=.02)
        self.assertEqual([r['visible_frac'] for r in result['at_moments']], [1.])


class Tools(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = temp_root()
        self.root = self.temp / 'scene'
        self.root.mkdir()
        git(self.root, 'init', '-q')
        (self.root / 'scene.json').write_text(json.dumps(SCENE), encoding='utf-8')
        git(self.root, 'add', '-A')
        git(self.root, 'commit', '-q', '-m', 'init')
        write_samples(self.temp / 'run-samples.npz', samples())
        startup = types.SimpleNamespace(config=self.root / 'scene.json', status='READY', interpreter='python', device='cpu',
                                        context=types.SimpleNamespace(temporary=None, cache=self.temp / 'cache'),
                                        reloader=StubReloader(self.root), checkpoint_mode=CheckpointMode.parse(False),
                                        owner=types.SimpleNamespace(revision={'config_sha256': 'c0'}))
        self.tools = ArsTools(WorkerBridge(startup, Lease()), None)

        async def in_process(tools, group, *args, cwd=None):
            request = json.loads(Path(args[0]).read_text(encoding='utf-8'))
            Path(args[0]).write_text(json.dumps(dict(request, cache=str(self.temp / 'cache'))), encoding='utf-8')
            code, result = run_cli(args[0])
            if code:
                raise scene_tools.ToolError(str(result))
            return result, {}
        self._ars = scene_tools.SceneTools._ars
        scene_tools.SceneTools._ars = in_process

    async def asyncTearDown(self):
        scene_tools.SceneTools._ars = self._ars
        contract.remove_tree(self.temp)

    async def test_tools_tagged_and_build_only(self):
        samples = str(self.temp / 'run-samples.npz')
        for name, arguments in (('ars_view_visibility', dict(out='vis', views=[SIDE])),
                                ('ars_view_coverage', dict(out='cov', samples=samples)),
                                ('ars_view_change', dict(out='chg', samples=samples, goals=[LIFTED]))):
            with self.subTest(name):
                text, failed = await self.tools.call(name, arguments)
                self.assertFalse(failed, text)
                result = json.loads(text)
                self.assertEqual(tags.untagged(result, TOOLS[name].fields), [])
                self.assertTrue((self.root / '.agent' / result['detail']).is_file())
                for tier in (2, 3):
                    self.assertIsNotNone(self.tools.refusal(name, arguments, tags.access(tier)))
        self.assertEqual([r['empty_frac'] for r in json.loads((self.root / '.agent/cov/inspect.json').read_text())['coverage']], [0., 0.])


if __name__ == '__main__':
    unittest.main()
