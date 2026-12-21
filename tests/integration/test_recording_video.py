"""Recorded run -> video: record a few CPU physics steps, render them with Nyx on the GPU (app.runtime.media.recording)."""
import importlib.util
import json
import math
import os
from pathlib import Path
import unittest

import numpy as np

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
class RecordingVideo(unittest.TestCase):
    def test_nyx_video_of_cpu_recording(self):
        import av
        from ars.app.runtime.media.recording import render_recording
        ctx = RunContext.create(task_id='recording-video', candidate_commit=HEAD)
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text(encoding='utf-8'))
        s = math.sqrt(.5)  # optical +z along world +y, +y down: looking at the boxes from -y
        scene['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=[dict(
            id='front', model='pinhole', width=160, height=120, intrinsics=dict(fx=150., fy=150., cx=79.5, cy=59.5),
            mount=dict(kind='world', position=[.35, -3., .8], quaternion=[-s, 0., 0., s]))])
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
        write_samples(ctx.path / 'episode-test-samples.npz', rows)

        out = ctx.temporary / 'video.mp4'
        result = render_recording(ctx.path, out, renderer='nyx_fast', fps=10, size=(160, 120), device=DEVICE, cache=ctx.cache)
        self.assertEqual((result['frames'], result['cameras'], result['provenance']['used']), (6, ['overview', 'front'], 'definition'))
        self.assertEqual((result['status'], result['problems'], sorted(result['content']['views'])),
                         ('PASS', [], ['front', 'overview']))
        self.assertNotIn('content_frames', result)
        frames = json.loads(Path(str(out) + '.json').read_text(encoding='utf-8'))['content_frames']
        self.assertEqual([len(frames[v]) for v in ('overview', 'front')], [result['renders']] * 2)
        with av.open(str(out)) as container:
            frames = [f.to_ndarray(format='rgb24').astype(np.int16) for f in container.decode(video=0)]
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[0].shape, (120 + 22, 160 + 160, 3))
        for panel in (slice(0, 160), slice(160, 320)):  # both views see the boxes fall
            self.assertGreater(np.abs(frames[0][40:, panel] - frames[-1][40:, panel]).mean(), 1.)

    def test_nyx_flags_a_closed_room_interior(self):
        # Four walls and a ceiling block Nyx's one default (shadowed directional) key light: a camera inside sees black.
        # One appearance point light inside the room lights it. Video views are judged; stills are measured only.
        from ars.base.contracts.render import image_content
        from ars.app.runtime.media.recording import render_recording
        ctx = RunContext.create(task_id='recording-closed-room', candidate_commit=HEAD)
        wall = lambda name, pos, half: dict(name=name, kind='box', position=pos, half_extents=half)
        scene = dict(schema_version=1, solver='mujoco', control_hz=50, substeps=4, ground_height=0., statics=[
            wall('wall_px', [1, 0, .6], [.02, 1, .6]), wall('wall_nx', [-1, 0, .6], [.02, 1, .6]),
            wall('wall_py', [0, 1, .6], [1, .02, .6]), wall('wall_ny', [0, -1, .6], [1, .02, .6]),
            wall('ceiling', [0, 0, 1.22], [1.02, 1.02, .02])],
            bodies=[dict(name='item', position=[.1, .05, .05], half_extents=[.08, .05, .05])],
            camera_rig=dict(schema='ars.camera-rig.v1', cameras=[dict(
                id='inside', model='pinhole', width=160, height=120, intrinsics=dict(fx=120., fy=120., cx=80., cy=60.),
                mount=dict(kind='world', position=[0., 0., .9], quaternion=[1., 0., 0., 0.]))]))
        path = ctx.temporary / 'scene.json'
        path.write_text(json.dumps(scene), encoding='utf-8')
        prepare_revision(path, ctx, 0)
        execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        rows = []
        for _ in range(10):
            snapshot = execution.snapshot()
            rows.append({k: snapshot[k] for k in ('generation', 'step', 'time_s', 'config_sha256', 'body_names', 'body_q')})
            execution.step()
        execution.close()
        write_samples(ctx.path / 'episode-test-samples.npz', rows)
        light = ctx.temporary / 'point-light.json'
        light.write_text(json.dumps({'schema': 'ars.render-appearance.v2', 'lights': [
            {'type': 'point', 'position': [0, 0, 1.1], 'range': 5, 'color': [1, 1, 1], 'intensity_cd': 3}]}), encoding='utf-8')
        render = lambda name, **options: render_recording(ctx.path, ctx.temporary / name, renderer='nyx_fast', fps=10,
            size=(160, 120), device=DEVICE, cache=ctx.cache, options={'spp': 16}, stills=[0.], **options)
        dark, lit = render('dark.mp4'), render('lit.mp4', appearance=light)
        inside = [p for p in dark['problems'] if p.startswith('inside: ')]
        self.assertEqual(dark['status'], 'FAIL')
        self.assertEqual(len(inside), 1, dark['problems'])
        self.assertIn('rendered frames are uninformative', inside[0])
        self.assertIn('mostly black', inside[0])
        still = next(r for r in dark['stills'] if r['view'] == 'inside')
        self.assertTrue(image_content.problem(still['content']).startswith('mostly black'), still)
        self.assertFalse([p for p in lit['problems'] if p.startswith('inside: ')], lit['problems'])
        self.assertEqual(lit['content']['views']['inside']['uninformative'], 0, lit['content'])
        diagnostic = lit['lighting_diagnostic']
        self.assertEqual(diagnostic['sample'], 0)
        point = next(row for row in diagnostic['lights'] if row['type'] == 'point')
        self.assertIn('over_range', point['flags'])
        self.assertIn('ceiling', point['receiver'])

if __name__ == '__main__':
    unittest.main()
