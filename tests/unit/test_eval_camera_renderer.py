"""Which renderer draws the cameras of an evaluated agent: flag, suite, scene, then auto; what drew is recorded."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.app.evaluation.env import EnvConfig, camera_choice
from ars.front.cli.eval_results import summarize
from ars.front.cli.eval_suite import load
from ars.world.render import registry
from ars.world.render.contract import RendererStartError
from ars.world.render.observation import camera_use


def execution(*effects):
    return SimpleNamespace(effects=effects, model=SimpleNamespace(device='cuda:0'))


INK = SimpleNamespace(info=SimpleNamespace(render_channel=''), render=lambda: {'surface_textures': {'screen': object()}})


class CameraRenderer(unittest.TestCase):
    def setUp(self):
        self.issues = {}
        specs = {k: SimpleNamespace(id=k, capabilities=s.capabilities, ray_traced=s.ray_traced, view_issue=lambda view: None,
                                    availability=lambda e, k=k: self.issues.get(k))
                 for k, s in registry.renderers({'ARS_RENDER_OVRTX': '1'}).items()}
        host = registry.Choice(still='ovrtx_fast', check='ovrtx_reference', final='ovrtx')
        for patch in (mock.patch.object(registry, 'RENDERERS', specs), mock.patch.object(registry, 'host_choice', return_value=host)):
            patch.start()
            self.addCleanup(patch.stop)

    def used(self, requested, *effects, **settings):
        return camera_use(execution(*effects), [{}], requested, **settings)[2]

    def test_auto(self):
        self.assertEqual(self.used('auto'), dict(requested='auto', renderer='ovrtx_fast', note=''))
        ink = self.used('auto', INK)
        self.assertEqual(ink['renderer'], 'nyx_fast')
        self.assertIn('ovrtx_fast does not draw changing surface_textures', ink['note'])
        self.issues = {k: 'CUDA_REQUIRED' for k in registry.RENDERERS if k != 'newton_warp'}
        last = self.used('auto', INK)
        self.assertEqual(last['renderer'], 'newton_warp')
        self.assertIn('CUDA_REQUIRED', last['note'])
        self.assertNotIn('newton_warp does not draw', last['note'])

    def test_named_renderer_and_its_fallback(self):
        self.assertEqual(self.used('newton_warp'), dict(requested='newton_warp', renderer='newton_warp', note=''))
        ink = self.used('ovrtx_fast', INK)   # drawn as asked, and said
        self.assertEqual(ink['renderer'], 'ovrtx_fast')
        self.assertIn('does not draw changing', ink['note'])

        def create(spec):
            if spec.id.startswith('ovrtx'):
                raise RendererStartError('OVRTX_START_FAILED: x')
        failed = self.used('ovrtx_fast', create=create)
        self.assertEqual(failed['renderer'], 'nyx_fast')
        self.assertIn('OVRTX_START_FAILED', failed['note'])
        with mock.patch.dict(registry.RENDERERS):
            del registry.RENDERERS['ovrtx_reference']
            absent = self.used('ovrtx_reference')
        self.assertEqual(absent['renderer'], 'nyx_fast')
        self.assertIn('ovrtx_reference is not installed', absent['note'])

    def test_final_video(self):
        from ars.agent_workflows_verified.scene_tools import final_video

        def draw(samples, paths, *, renderer, live_textures=False, **_):   # recording.render_recording's rule
            if live_textures and (reason := registry.texture_issue(registry.RENDERERS[renderer], execution(INK))):
                raise ValueError(reason)
            for path in paths.values():
                Path(str(path)+'.json').write_text(json.dumps(dict(options={}, samples_sha256='', duration_s=1.)))
            return {k: dict(size=[1, 1], frames=1, video_sha256='', status='PASS', render_fps=1.) for k in paths}

        for profile, expected in (('auto', 'nyx_reference'), ('ovrtx', 'ovrtx_reference')):
            with TemporaryDirectory() as work, mock.patch.object(final_video, 'trial_duration', return_value=1.):
                root = Path(work)
                (root/'samples.npz').write_bytes(b'x')
                (root/'scene.json').write_text(json.dumps(dict(camera_rig=dict(cameras=[dict(id='a', width=640, height=480)]))))
                record = final_video.render(root/'scene.json', root/'samples.npz', root/'out', render_recording=draw,
                                            video_writer=None, profile=profile, host_choice=registry.host_choice)
            self.assertEqual(record['renderer'], expected)
            self.assertEqual('does not draw changing surface_textures' in ' '.join(record['fallback']), profile == 'auto')

    def test_who_names_it_and_the_receipts(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            scene = SimpleNamespace(camera_renderer='newton_warp')
            for text, config, expected in (
                    ({}, EnvConfig(), ('newton_warp', 'default')),
                    ({}, EnvConfig(camera_renderer_default='auto'), ('auto', 'default')),
                    ({'camera_renderer': 'newton_warp'}, EnvConfig(camera_renderer_default='auto'), ('newton_warp', 'scene')),
                    ({'camera_renderer': 'newton_warp'}, EnvConfig(camera_renderer='nyx_fast', camera_renderer_default='auto'),
                     ('nyx_fast', 'option'))):
                (root/'scene.json').write_text(json.dumps(text))
                self.assertEqual(camera_choice(config, root/'scene.json', scene), expected)
            suite = dict(schema='ars.eval-suite.v1', environments=[dict(id='a', bundle='a.arsscene')], agent=dict(
                adapter='codex', model='m', effort='medium', budgets=dict(wall_s=1, tool_calls=1, tokens=1)))

            def named(flag=None, **fields):
                (root/'suite.json').write_text(json.dumps(dict(suite, **fields)))
                return load(root/'suite.json', flag)[1][0].camera_renderer
            self.assertIsNone(named())
            self.assertEqual(named(camera_renderer='nyx_fast'), 'nyx_fast')
            self.assertEqual(named('auto', camera_renderer='nyx_fast'), 'auto')
            with self.assertRaisesRegex(ValueError, 'camera_renderer must be one of auto'):
                named(camera_renderer='rtx')
            row = dict(id='a', folder='f', seed=0, repeat=1, verdict='success', first_success=None, usage=None, wall_s=1.,
                       camera_renderer=dict(requested='ovrtx_fast', source='option', renderer='nyx_fast', note='no VRAM', captured=True))
            summarize(root, [row])
            text = (root/'summary.md').read_text()
            self.assertIn('| nyx_fast |', text)
            self.assertIn('nyx_fast instead of ovrtx_fast: no VRAM', text)
            self.assertEqual(json.loads((root/'summary.json').read_text())['runs'][0]['camera_renderer'], row['camera_renderer'])


if __name__ == '__main__':
    unittest.main()
