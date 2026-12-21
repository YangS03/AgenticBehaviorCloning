"""The final video rendered chunk by chunk in child processes (scene_tools.final_video.render_chunked), with a fake
renderer child that really encodes H.264 segments and can die mid-encode like OVRTX's native crashes: a crashed chunk
is rendered again one camera per process, a renderer that keeps crashing hands over to the next one, and when none
completes a camera its playable prefix is kept and the record lists it as incomplete. Also: OVRTX's sidecar stays off
sys.path until OVRTX loads (its usd-core DLLs shadow Nyx's). CPU only, small synthetic videos."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from ars.agent_workflows_verified.scene_tools import final_video

CONTROL_ENV = 'ARS_TEST_FAKE_PART_CONTROL'
FPS = 30


def fake_render_recording(samples, paths, *, renderer, fps, speed, heights, start, end, encoder, **_):
    """A render_recording stand-in for the child: one solid colour per camera, frames as frame_indices counts them;
    the control file's rules crash it (os._exit after some frames, file left unclosed) or make it raise."""
    from ars.base.project.media import Video
    from ars.base.records.samples import read_samples, timeline
    times = timeline(read_samples(samples, keys=('time_s', 'generation')))
    first = int(round((start - times[0]) * fps / speed))
    last = len(times) - 1 if end is None else int(round((end - times[0]) * fps / speed))
    count = last - first + 1
    spec_chunk = int(os.environ.get('ARS_TEST_CHUNK', '-1'))
    control = Path(os.environ[CONTROL_ENV])
    rules = json.loads(control.read_text())
    action = None
    for rule in rules:
        if (rule['renderer'] == renderer and rule.get('chunk', spec_chunk) == spec_chunk and rule['times'] != 0
                and (rule.get('camera') is None or rule['camera'] in paths)
                and (rule.get('group') is None or rule['group'] == len(paths))):
            rule['times'] -= 1
            action = rule
            break
    control.write_text(json.dumps(rules))
    if action is not None and action['do'] == 'raise':
        raise ValueError(f'FAKE_UNAVAILABLE: {renderer} cannot draw')
    writers = {camera: Video(path, (64, heights[camera] // 10 * 2), fps, crf=30, preset='ultrafast')
               for camera, path in paths.items()}
    for k in range(count):
        if action is not None and action['do'] == 'crash' and k == action.get('at', count // 2):
            sys.stdout.flush()
            os._exit(0xC5)  # a native crash: no summary, no result, the mp4 index never written
        for camera, writer in writers.items():
            writer.write(np.full((writer.stream.height, 64, 3), 40 + 20 * k % 200, dtype=np.uint8))
    summaries = {}
    for camera, writer in writers.items():
        writer.close()
        path = Path(paths[camera])
        summary = dict(schema='ars.recording-video.v1', video=str(path), video_sha256=final_video._sha256(path),
                       renderer=renderer, cameras=[camera], size=[64, writer.stream.height], fps=fps, speed=speed,
                       frames=count, renders=count, options={}, samples_sha256='s', duration_s=0.,
                       frame_samples=list(range(first, first + count)),
                       content_frames={camera: [[float(times[first + k]), 200, .5] for k in range(count)]},
                       content=dict(views={camera: dict(mean=.5, std=.1)}), timings=dict(render_s=.01 * count),
                       status='PASS', render_fps=10.)
        Path(str(path) + '.json').write_text(json.dumps(summary))
        summaries[camera] = summary
    return summaries


def child(spec_path):
    os.environ['ARS_TEST_CHUNK'] = str(json.loads(Path(spec_path).read_text())['chunk'])
    sys.exit(final_video.render_part(spec_path, render_recording=fake_render_recording))


class Chunked(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='final-chunks-', dir=os.environ.get('ARS_TEST_TMP'))
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        cameras = [dict(id=name, width=64, height=48, mount=dict(kind='world')) for name in ('a', 'b')]
        self.scene = self.root / 'scene' / 'scene.json'
        self.scene.parent.mkdir()
        self.scene.write_text(json.dumps(dict(camera_rig=dict(cameras=cameras))))
        from ars.base.records.samples import write_samples
        self.samples = self.root / 'samples.npz'
        write_samples(self.samples, [dict(time_s=k / FPS, generation=0) for k in range(61)])  # 61 frames at x1
        self.control = self.root / 'control.json'
        for name, value in dict(CHUNK_MIN=1, CHUNK_MAX=20, PART_VIEW_FRAMES=40).items():  # 2 cameras: 20-frame chunks
            patcher = mock.patch.object(final_video, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def render(self, rules, profile='nyx', name='out', **options):
        from ars.base.project.media import Video
        self.control.write_text(json.dumps(rules))
        with mock.patch.dict(os.environ, {CONTROL_ENV: str(self.control)}):
            return final_video.render(self.scene, self.samples, self.root / name, render_recording=None,
                                      video_writer=Video, tile=False, profile=profile,
                                      part_command=(sys.executable, '-B', __file__, '--child'), **options)

    def assertPlays(self, out, record, frames):
        for row in record['videos']:
            self.assertEqual(final_video.playable_frames(out / row['video']), frames[row['camera']], row)
            summary = json.loads((out / row['summary']).read_text())
            self.assertEqual(summary['frames'], frames[row['camera']])
            self.assertEqual(summary['frame_samples'], list(range(frames[row['camera']])))
            self.assertEqual(summary['video_sha256'], final_video._sha256(out / row['video']))
        self.assertFalse((out / final_video.PARTS).exists())  # no segment, crashed or not, is left behind

    def test_only_changed_camera_segments_render_again(self):
        git = ['git', '-C', str(self.scene.parent), '-c', 'user.name=test', '-c', 'user.email=test@localhost']
        subprocess.run([*git, 'init', '-q'], check=True)
        cache = self.root / 'segments'

        def render_commit(name):
            subprocess.run([*git, 'add', 'scene.json'], check=True)
            subprocess.run([*git, 'commit', '-qm', name], check=True)
            commit = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
            return self.render([], name=name, segment_cache=cache, commit=commit)

        first = render_commit('first')
        scene = json.loads(self.scene.read_text())
        scene['camera_rig']['cameras'][1]['mount']['position'] = [1, 0, 0]
        self.scene.write_text(json.dumps(scene))
        second = render_commit('second')
        for attempt in second['attempts']:
            self.assertEqual(attempt['cameras'], ['a'] if attempt['outcome'] == 'cached' else ['b'])
        self.assertEqual(sum(row['outcome'] == 'cached' for row in second['attempts']), 4)
        self.assertPlays(self.root / 'second', second, dict(a=61, b=61))
        self.assertEqual(first['videos'][0]['video_sha256'], second['videos'][0]['video_sha256'])

    def test_crash_mid_encode_is_rendered_again_one_camera_per_process(self):
        # the two-camera child of chunk 1 dies after 7 frames; camera b alone crashes once more, then renders
        record = self.render([dict(renderer='nyx_reference', chunk=1, group=2, do='crash', at=7, times=1),
                              dict(renderer='nyx_reference', chunk=1, camera='b', group=1, do='crash', at=3, times=1)])
        out = self.root / 'out'
        self.assertEqual(record['renderer'], 'nyx_reference')
        self.assertNotIn('incomplete', record)
        self.assertEqual(record['fallback'], [])
        self.assertEqual(record['chunks'], dict(frames=20, count=4))
        self.assertPlays(out, record, dict(a=61, b=61))
        outcomes = [(row['chunk'], tuple(row['cameras']), row['outcome']) for row in record['attempts']]
        self.assertEqual(outcomes, [(0, ('a', 'b'), 'ok'), (1, ('a', 'b'), 'crash'), (1, ('a',), 'ok'),
                                    (1, ('b',), 'crash'), (1, ('b',), 'ok'), (2, ('a', 'b'), 'ok'),
                                    (3, ('a', 'b'), 'ok')])
        self.assertIsNone(final_video.incomplete_text(record))

    def test_a_renderer_that_keeps_crashing_hands_over_to_the_next(self):
        record = self.render([dict(renderer='ovrtx_fast', chunk=2, do='crash', at=4, times=-1)], profile='ovrtx_small')
        self.assertEqual(record['renderer'], 'nyx_reference')  # every camera from the one renderer
        self.assertNotIn('profile', record)
        self.assertEqual(len(record['fallback']), 1)
        self.assertIn('ovrtx_fast: crashed 3 times', record['fallback'][0])
        self.assertPlays(self.root / 'out', record, dict(a=61, b=61))

    def test_a_renderer_that_raises_hands_over_without_retries(self):
        record = self.render([dict(renderer='nyx_reference', chunk=0, do='raise', times=-1)])
        self.assertEqual(record['renderer'], 'nyx_fast')
        self.assertIn('FAKE_UNAVAILABLE', record['fallback'][0])
        self.assertEqual([row['outcome'] for row in record['attempts'] if row['renderer'] == 'nyx_reference'], ['error'])

    def test_no_renderer_completes_a_camera_keeps_its_playable_prefix_and_says_so(self):
        # camera b crashes from chunk 2 on with every renderer; nyx_reference rendered the most (a whole, b 40 frames)
        record = self.render([dict(renderer='nyx_reference', chunk=2, camera='b', do='crash', at=5, times=-1),
                              dict(renderer='nyx_fast', chunk=0, do='crash', at=1, times=-1)])
        out = self.root / 'out'
        self.assertEqual(record['renderer'], 'nyx_reference')
        self.assertEqual(record['incomplete'], [dict(camera='b', frames=40, expected=61, reason=mock.ANY)])
        self.assertIn('crashed 3 times', record['incomplete'][0]['reason'])
        self.assertPlays(out, record, dict(a=61, b=40))
        self.assertIn('final video incomplete: b 40/61 frames', final_video.incomplete_text(record))
        # in a scene repository, the record is not a complete final video
        scene = self.root / 'repo'
        (scene / final_video.DIR).mkdir(parents=True)
        for path in out.iterdir():
            (scene / final_video.DIR / path.name).write_bytes(path.read_bytes())
        self.assertIn('final video incomplete', final_video.missing_video(scene))

    def test_nothing_rendered_raises_and_leaves_no_video(self):
        with self.assertRaisesRegex(RuntimeError, 'no renderer rendered any frame'):
            self.render([dict(renderer=name, chunk=0, do='crash', at=0, times=-1)
                         for name in ('nyx_reference', 'nyx_fast')])
        self.assertEqual(sorted(p.name for p in (self.root / 'out').iterdir()), [])


class Concat(unittest.TestCase):
    def test_segments_join_without_reencoding(self):
        from ars.base.project.media import Video
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            tmp = Path(tmp)
            parts = []
            for n, count in enumerate((7, 5, 1)):
                writer = Video(tmp / f'{n}.mp4', (32, 16), FPS, crf=20, preset='medium')  # B-frames: negative dts
                for k in range(count):
                    writer.write(np.full((16, 32, 3), 30 * n + 5 * k, dtype=np.uint8))
                writer.close()
                parts.append(tmp / f'{n}.mp4')
            final_video.concat_segments(parts, tmp / 'all.mp4')
            self.assertEqual(final_video.playable_frames(tmp / 'all.mp4'), 13)
            import av
            with av.open(str(tmp / 'all.mp4')) as container:
                stream = container.streams.video[0]
                frames = list(container.decode(stream))
                stamps = [float(frame.pts * stream.time_base) for frame in frames]
            self.assertEqual(len(frames), 13)
            np.testing.assert_allclose(np.diff(stamps), 1 / FPS, atol=1e-6)
            (tmp / 'broken.mp4').write_bytes((tmp / '0.mp4').read_bytes()[:200])
            self.assertIsNone(final_video.playable_frames(tmp / 'broken.mp4'))


class OvrtxSidecar(unittest.TestCase):
    def test_missing_modules_looks_into_the_sidecar_without_joining_it(self):
        from ars.world.render import ovrtx as ovrtx_pkg
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            for name in ovrtx_pkg.REQUIRED_MODULES:
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / '__init__.py').write_text('')
            before = list(sys.path)
            with mock.patch.dict(os.environ, {ovrtx_pkg.SIDECAR_ENV: tmp}), \
                    mock.patch('importlib.util.find_spec', return_value=None):
                self.assertEqual(ovrtx_pkg.missing_modules(), [])
            self.assertEqual(sys.path, before)  # pxr stays out of reach until OVRTX loads (overlay)
            with mock.patch.dict(os.environ, {ovrtx_pkg.SIDECAR_ENV: 'none'}), \
                    mock.patch('importlib.util.find_spec', return_value=None):
                self.assertEqual(ovrtx_pkg.missing_modules(), list(ovrtx_pkg.REQUIRED_MODULES))

    def test_registry_import_leaves_pxr_unimportable_in_a_fresh_process(self):
        code = ('import importlib.util, sys; from ars.world.render import registry; registry.renderers(); '
                'print("PXR" if importlib.util.find_spec("pxr") else "NOPXR", any("ovrtx" in p.lower() for p in sys.path))')
        before = subprocess.run([sys.executable, '-B', '-c', 'import importlib.util; '
                                 'print(bool(importlib.util.find_spec("pxr")))'], capture_output=True, text=True)
        run = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        if before.stdout.strip() == 'False':  # the main environment has no usd-core of its own
            self.assertEqual(run.stdout.split()[-2:], ['NOPXR', 'False'])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']:
        child(sys.argv[2])
    unittest.main()
