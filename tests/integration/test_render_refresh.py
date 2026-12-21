"""Render-only revisions on the running worker (worker render_refresh / render_check, the SceneReloader render path):
the new lighting shows in the same process's viewport frames; a revision that is not the prepared one, one that changes
physics and one whose cameras do not bind are refused, and the worker keeps running its revision."""
import asyncio
import base64
import importlib.util
import io
import json
from pathlib import Path
import unittest

import numpy as np

from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from test_render_stream import DEVICE, GRAPH, HEAD, REPO, _centred_view, _worker_frame

NYX = importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda')


def lighting(lux):
    return dict(key_light=False, lights=[dict(type='directional', direction=[.2, .3, -1], color=[1, 1, 1], intensity_lux=lux)])


class RenderRefresh(unittest.IsolatedAsyncioTestCase):
    async def test_render_fields_swap_in_the_running_worker(self):
        from PIL import Image
        ctx = RunContext.create(task_id='render-refresh', candidate_commit=HEAD)
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text(encoding='utf-8'))
        path = ctx.temporary / 'scene.json'
        revisions = []

        def revision(**fields):
            path.write_text(json.dumps({**scene, **fields}), encoding='utf-8')
            revisions.append(prepare_revision(path, ctx, len(revisions)))
            return revisions[-1]

        first = revision(lighting=lighting(.5))
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), first, ctx, device=DEVICE, index=0,
                                         use_cuda_graph=GRAPH, visual_publication=True)
        try:
            pid = worker.process.pid

            async def exchange(kind, payload=None):
                return await asyncio.to_thread(worker.client.exchange, kind, None, payload)

            def brightness(frame):
                return float(np.asarray(Image.open(io.BytesIO(base64.b64decode(frame['data']['jpeg']))).convert('L')).mean())

            self.assertEqual((await exchange('acquire'))['status'], 'ACQUIRED')
            view = _centred_view(64, 48, 'nyx_fast' if NYX else 'newton_warp')
            self.assertEqual((await exchange('view', view))['status'], 'ACCEPTED')
            dim = await _worker_frame(worker.client, 0)
            manifest = (await exchange('manifest'))['data']['manifest_id']

            bright = revision(lighting=lighting(60.))
            self.assertEqual((await exchange('render_check', {'definition': bright['definition']}))['status'], 'READY')
            # The identity check: the definition must hash to the revision the editor prepared.
            stale = await exchange('render_refresh', {'definition': bright['definition'], 'config_sha256': first['config_sha256']})
            self.assertEqual((stale['status'], stale['code']), ('REJECTED', 'IDENTITY'))
            done = await exchange('render_refresh', {'definition': bright['definition'], 'config_sha256': bright['config_sha256']})
            self.assertEqual(done['status'], 'READY', done)
            self.assertEqual(done['data']['config_sha256'], bright['config_sha256'])
            self.assertNotEqual(done['data']['manifest_id'], manifest)
            lit = await _worker_frame(worker.client, dim['data']['frame_seq'])
            self.assertEqual(lit['data']['session_id'], worker.ready['session_id'])
            if NYX:  # newton_warp shades without the scene lights
                self.assertGreater(brightness(lit), brightness(dim) + 10., (brightness(dim), brightness(lit)))
            record = json.loads((Path(worker.ready['access_file']).parent / 'config.json').read_text(encoding='utf-8'))
            self.assertEqual(record['sha256'], bright['config_sha256'])
            self.assertEqual([r['from'] for r in record['render_refreshes']], [first['config_sha256']])

            moved = revision(lighting=lighting(60.), bodies=[dict(scene['bodies'][0], position=[0., 0., 1.2]), scene['bodies'][1]])
            refused = await exchange('render_refresh', {'definition': moved['definition'], 'config_sha256': moved['config_sha256']})
            self.assertEqual((refused['status'], refused['code']), ('REJECTED', 'PHYSICS_CHANGED'))

            camera = dict(id='wrist', model='pinhole', width=32, height=24, intrinsics=dict(fx=30., fy=30., cx=16., cy=12.),
                          mount=dict(kind='robot_site', instance='nobody', site='camera_mount', position=[0, 0, 0],
                                     quaternion=[0, 0, 0, 1]))
            unbound = revision(lighting=lighting(60.), camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera]))
            for kind, payload in (('render_check', {'definition': unbound['definition']}),
                                  ('render_refresh', {'definition': unbound['definition'], 'config_sha256': unbound['config_sha256']})):
                with self.subTest(kind=kind):
                    result = await exchange(kind, payload)
                    self.assertEqual((result['status'], result['code']), ('REJECTED', 'RENDER_INVALID'), result)
            self.assertEqual(json.loads((Path(worker.ready['access_file']).parent / 'config.json').read_text(encoding='utf-8'))['sha256'],
                             bright['config_sha256'])
            self.assertIsNone(worker.process.poll())
            self.assertEqual(worker.process.pid, pid)
        finally:
            await asyncio.to_thread(worker.client.exchange, 'acquire')
            await asyncio.to_thread(worker.close)


    async def test_look_file_refresh_reaches_live_renderer(self):
        """A look edit in evidence/look/<object>.json refreshes the running worker via render_refresh (same PID,
        unchanged config_sha256) and visibly changes the Nyx viewport frame."""
        from PIL import Image
        from ars.base.project.bundle import canonical, sha
        from ars.world.assets.build.pack import SOURCE as SCENE_SOURCE
        ctx = RunContext.create(task_id='render-refresh-look', candidate_commit=HEAD)
        scene_dir = ctx.temporary / 'scene'
        model = scene_dir / 'box-model'
        model.mkdir(parents=True)
        xml = b'<mujoco model="box"><worldbody><body name="box" pos="0 0 .5"><geom name="cube" type="box" size=".45 .45 .45"/></body></worldbody></mujoco>'
        (model / 'model.xml').write_bytes(xml)
        pack = scene_dir / 'packs' / 'box'
        pack.mkdir(parents=True)
        semantics = canonical({})
        (pack / 'semantics.json').write_bytes(semantics)
        manifest = canonical(dict(schema_version=2, id='box', source=SCENE_SOURCE, entry='box-model/model.xml',
                                  semantics='semantics.json', semantics_sha256=sha(semantics)))
        (pack / 'manifest.json').write_bytes(manifest)
        scene_path = scene_dir / 'scene.json'
        scene_path.write_text(json.dumps({
            'schema_version': 1, 'solver': 'mujoco', 'bodies': [], 'lighting': lighting(40.),
            'objects': [{'name': 'box', 'pack': 'packs/box/manifest.json', 'pack_sha256': sha(manifest),
                         'source_root': '.', 'position': [0, 0, 0], 'quaternion': [0, 0, 0, 1]}]}), encoding='utf-8')
        look_path = scene_dir / 'evidence' / 'look' / 'box.json'
        look_path.parent.mkdir(parents=True)

        def write_look(color, tex=None):
            mat = {'base_color': color, 'roughness': 0.8, 'source': 'test'}
            if tex is not None:
                mat['base_color_texture'] = {'path': tex, 'projection': 'planar_xy', 'size': [1.0, 1.0]}
            look_path.write_text(json.dumps({
                'schema': 'scene-recon.look.v2', 'object': 'box',
                'materials': {'coat': mat},
                'assign': [{'geoms': '*', 'material': 'coat'}]}), encoding='utf-8')

        write_look([0.95, 0.02, 0.02])
        first = prepare_revision(scene_path, ctx, 0)
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), first, ctx, device=DEVICE, index=0,
                                         use_cuda_graph=GRAPH, visual_publication=True)
        try:
            pid = worker.process.pid

            async def exchange(kind, payload=None):
                return await asyncio.to_thread(worker.client.exchange, kind, None, payload)

            def rgb_mean(frame):
                arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame['data']['jpeg']))).convert('RGB'), dtype=float)
                return tuple(float(arr[..., c].mean()) for c in range(3))

            self.assertEqual((await exchange('acquire'))['status'], 'ACQUIRED')
            view = _centred_view(64, 48, 'nyx_fast' if NYX else 'newton_warp')
            self.assertEqual((await exchange('view', view))['status'], 'ACCEPTED')
            red = await _worker_frame(worker.client, 0)
            manifest_before = (await exchange('manifest'))['data']['manifest_id']

            tex_path = scene_dir / 'evidence' / 'look' / 'tex' / 'blue.png'
            tex_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 16), (10, 10, 250)).save(tex_path)
            write_look([1.0, 1.0, 1.0], tex='evidence/look/tex/blue.png')
            second = prepare_revision(scene_path, ctx, 1)
            self.assertEqual(second['config_sha256'], first['config_sha256'])
            done = await exchange('render_refresh', {'definition': second['definition'], 'config_sha256': second['config_sha256']})
            self.assertEqual(done['status'], 'READY', done)
            self.assertNotEqual(done['data']['manifest_id'], manifest_before)
            blue = await _worker_frame(worker.client, red['data']['frame_seq'])
            self.assertEqual(blue['data']['session_id'], worker.ready['session_id'])
            self.assertEqual(worker.process.pid, pid)
            if NYX:
                r1, _, b1 = rgb_mean(red)
                r2, _, b2 = rgb_mean(blue)
                self.assertGreater(r1 - b1, 5., (r1, b1))
                self.assertGreater(b2 - r2, 5., (r2, b2))
        finally:
            await asyncio.to_thread(worker.client.exchange, 'acquire')
            await asyncio.to_thread(worker.close)


    async def test_ground_look_refresh_reaches_live_renderer(self):
        """Writing evidence/look/ground.json replaces the default stage grey checker on the live Nyx renderer via
        render_refresh (same worker PID, unchanged config_sha256)."""
        from PIL import Image
        ctx = RunContext.create(task_id='render-refresh-ground-look', candidate_commit=HEAD)
        scene_dir = ctx.temporary / 'scene'
        scene_dir.mkdir(parents=True)
        scene_path = scene_dir / 'scene.json'
        scene_path.write_text(json.dumps({
            'schema_version': 1, 'solver': 'mujoco',
            'bodies': [{'name': 'far', 'position': [10., 10., .5], 'half_extents': [.1, .1, .1]}],
            'lighting': lighting(40.)}), encoding='utf-8')
        first = prepare_revision(scene_path, ctx, 0)
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), first, ctx, device=DEVICE, index=0,
                                         use_cuda_graph=GRAPH, visual_publication=True)
        try:
            pid = worker.process.pid

            async def exchange(kind, payload=None):
                return await asyncio.to_thread(worker.client.exchange, kind, None, payload)

            def rgb_mean(frame):
                arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame['data']['jpeg']))).convert('RGB'), dtype=float)
                return tuple(float(arr[..., c].mean()) for c in range(3))

            self.assertEqual((await exchange('acquire'))['status'], 'ACQUIRED')
            view = _centred_view(64, 48, 'nyx_fast' if NYX else 'newton_warp', eye=(0., -2., 2.), target=(0., 0., 0.))
            self.assertEqual((await exchange('view', view))['status'], 'ACCEPTED')
            before = await _worker_frame(worker.client, 0)
            manifest_before = (await exchange('manifest'))['data']['manifest_id']

            tex_path = scene_dir / 'evidence' / 'look' / 'tex' / 'ground' / 'blue.png'
            tex_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 16), (10, 10, 250)).save(tex_path)
            look_path = scene_dir / 'evidence' / 'look' / 'ground.json'
            look_path.write_text(json.dumps({
                'schema': 'scene-recon.look.v2', 'object': 'ground',
                'materials': {'floor': {
                    'base_color': [1.0, 1.0, 1.0], 'roughness': 0.8, 'source': 'test',
                    'base_color_texture': {'path': 'evidence/look/tex/ground/blue.png',
                                           'projection': 'planar_xy', 'size': [1.0, 1.0]}}},
                'assign': [{'geoms': '*', 'material': 'floor'}]}), encoding='utf-8')
            second = prepare_revision(scene_path, ctx, 1)
            self.assertEqual(second['config_sha256'], first['config_sha256'])
            done = await exchange('render_refresh', {'definition': second['definition'], 'config_sha256': second['config_sha256']})
            self.assertEqual(done['status'], 'READY', done)
            self.assertNotEqual(done['data']['manifest_id'], manifest_before)
            after = await _worker_frame(worker.client, before['data']['frame_seq'])
            self.assertEqual(worker.process.pid, pid)
            if NYX:
                r1, _, b1 = rgb_mean(before)
                r2, _, b2 = rgb_mean(after)
                self.assertLess(abs(r1 - b1), 5., (r1, b1))
                self.assertGreater(b2 - r2, 10., (r2, b2))
        finally:
            await asyncio.to_thread(worker.client.exchange, 'acquire')
            await asyncio.to_thread(worker.close)


if __name__ == '__main__':
    unittest.main()
