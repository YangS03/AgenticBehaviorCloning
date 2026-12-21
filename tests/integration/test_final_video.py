"""The seal-time final video (agent_workflows_verified/scene_tools/final_video.py): a short CPU recording rendered with the fixed settings,
one mp4 per full-video camera fitted into the seal size without overlay, a tiled overview, and the record VIS-09
reads."""
import importlib.util
import json
import math
import os
from pathlib import Path
import unittest

from ars.base.records.artifacts import RunContext
from ars.base.records.samples import write_samples
from ars.base.project.loading import load_project
from ars.base.project.revisions import prepare_revision
from ars.world.scene.compiler import compile_scene

HEAD = '0' * 40
REPO = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu')


@unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda'),
                     'Nyx SDK and a CUDA device required')
class FinalVideo(unittest.TestCase):
    def test_seal_settings_per_camera_videos_and_tile(self):
        import av
        from ars.agent_workflows_verified.scene_tools import final_video
        from ars.base.project.media import Video
        from ars.app.runtime.media.recording import render_recording
        from ars.world.render.registry import host_choice
        # Injected by ars.front.cli.main in production, the host's renderer choice included (profile 'auto').
        ports = dict(render_recording=render_recording, video_writer=Video, host_choice=host_choice)
        ctx = RunContext.create(task_id='final-video', candidate_commit=HEAD)
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text(encoding='utf-8'))
        s = math.sqrt(.5)  # optical +z along world +y, +y down: looking at the boxes from -y
        mount = dict(kind='world', position=[.35, -3., .8], quaternion=[-s, 0., 0., s])
        scene['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[
            dict(id='front', model='pinhole', width=160, height=120, intrinsics=dict(fx=150., fy=150., cx=79.5, cy=59.5),
                 mount=mount),
            dict(id='wide', model='pinhole', width=192, height=108, intrinsics=dict(fx=120., fy=120., cx=95.5, cy=53.5),
                 mount=mount)])
        path = ctx.temporary / 'scene.json'
        path.write_text(json.dumps(scene), encoding='utf-8')
        prepare_revision(path, ctx, 0)
        execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        rows = []
        for _ in range(30):
            snapshot = execution.snapshot()
            rows.append({k: snapshot[k] for k in ('generation', 'step', 'time_s', 'config_sha256', 'body_names', 'body_q')})
            execution.step()
        execution.close()
        samples = ctx.path / 'episode-test-samples.npz'
        write_samples(samples, rows)

        out = ctx.temporary / 'final'
        record = final_video.render(path, samples, out, device=DEVICE, cache=ctx.cache, **ports)
        # profile 'auto': the host's choice (OVRTX 'ovrtx'/'ovrtx_small' where installed, else 'nyx'), recorded with why.
        expected = host_choice(ordinal=int(DEVICE.split(':')[1]) if ':' in DEVICE else 0)
        self.assertEqual((record['renderer_choice']['requested'], record['renderer_choice']['profile']), ('auto', expected.final))
        self.assertEqual(record.get('profile', 'nyx'), expected.final)
        settings = final_video.profile_settings(expected.final)
        renderer = settings['renderers'][0]
        self.assertEqual((record['schema'], record['renderer'], record['fallback']), (final_video.SCHEMA, renderer, []))
        self.assertEqual(record['settings']['options'], settings['options'])
        self.assertEqual((record['settings']['fps'], record['settings']['max_video_s'], record['settings']['size']),
                         (30, 120, settings['size']))
        self.assertEqual((record['speed'], [row['video'] for row in record['videos']]), (1., ['front_x1.mp4', 'wide_x1.mp4']))
        self.assertEqual([row['camera'] for row in record['videos']], ['front', 'wide'])
        self.assertEqual(json.loads((out / 'final_video.json').read_text(encoding='utf-8')), record)
        frames = None
        for row, size in zip(record['videos'], ((640, 480), (640, 360))):  # 4:3 and 16:9 fitted into 640x480
            summary = json.loads((out / row['summary']).read_text(encoding='utf-8'))
            self.assertEqual((summary['renderer'], summary['cameras'], summary['status'], summary['fps'], summary['speed']),
                             (renderer, [row['camera']], 'PASS', 30, 1.))
            self.assertEqual(summary['video_sha256'], row['video_sha256'])
            with av.open(str(out / row['video'])) as container:
                decoded = [f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
            self.assertEqual(decoded[0].shape, (size[1], size[0], 3))  # no overlay bar
            self.assertEqual(row['size'], list(size))
            frames = frames or len(decoded)
            self.assertEqual(len(decoded), frames)
        self.assertEqual(frames, record['videos'][0]['frames'])
        with av.open(str(out / record['tile']['video'])) as container:
            tiles = [f.to_ndarray(format='rgb24') for f in container.decode(video=0)]
        width, height = settings['tile']['size']
        self.assertEqual((len(tiles), tiles[0].shape), (frames, (height, width, 3)))
        with self.assertRaises(ValueError):  # never over an earlier render
            final_video.render(path, samples, out, device=DEVICE, cache=ctx.cache, **ports)
        from ars.world.render import ovrtx as ovrtx_backend
        if ovrtx_backend.missing_modules():  # OVRTX (or its sidecar) not installed: the ovrtx profile falls back
            fb_out = ctx.temporary / 'final-ovrtx-fallback'
            fb = final_video.render(path, samples, fb_out, device=DEVICE, cache=ctx.cache, profile='ovrtx', **ports)
            self.assertNotIn('profile', fb)
            self.assertEqual(fb['renderer'], 'nyx_reference')
            self.assertEqual(fb['settings']['options'], settings['options'])
            self.assertEqual(len(fb['fallback']), 1)
            self.assertIn('OVRTX_UNAVAILABLE', fb['fallback'][0])


if __name__ == '__main__':
    unittest.main()
