"""Headless scene-designated camera capture through the real worker."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import numpy as np
from PIL import Image
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from ars.front.agent_terminal.tools import calls, core
from ars.world.assets.sources import digest
from test_multicamera_observation import HEAD, assets, camera_rig


class DesignatedCameras(unittest.TestCase):
    def test_recorded_overview_uses_designated_camera(self):
        from ars.app.runtime.media.recording import render_recording
        ctx = RunContext.create(task_id='designated-overview', candidate_commit=HEAD)
        scene = assets(ctx)
        value = json.loads(scene.read_bytes())
        rig = camera_rig()
        camera = rig['cameras'][0]
        camera['intrinsics']['fy'] = camera['intrinsics']['fx']
        camera['mount']['position'] = [.9, 0., 2.]
        names = ['overview', 'fixed']
        fish = dict(camera, id='fish', model='fisheye', lens=dict(k=[.03, -.006, .001, 0.], fov_deg=170.),
                    intrinsics=dict(fx=10., fy=10., cx=22., cy=16.))
        rig['cameras'] = [dict(camera, id=name) for name in names] + [fish]
        names.append('fish')
        value.update(camera_rig=rig, camera_renderer='newton_warp')
        scene.write_text(json.dumps(value))
        device = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu')
        result = render_recording(None, ctx.temporary / 'start.mp4', scene=scene, renderer='newton_warp',
                                  cameras=names, size=(camera['width'] + 16, camera['height']), device=device,
                                  cache=ctx.cache, overlay=False)
        stills = [np.asarray(Image.open(row['path'])).copy() for row in result['stills']]
        np.testing.assert_array_equal(*stills[:2])
        self.assertEqual(stills[2][0, -1].max(), 0)  # outside the image circle
        self.assertGreater(np.ptp(stills[2]), 0)
        self.assertGreater(np.ptp(stills[0]), 0)
        worker = WorkerProcess(current_interpreter(), prepare_revision(scene, ctx, 0), ctx, device=device,
                               index=0, use_cuda_graph=False)
        try:
            capture = worker.command('observe_designated_cameras', payload=dict(cameras=names))
            folder = Path(worker.ready['access_file']).parent
            live = [np.asarray(Image.open(folder / row['image']['file'])).copy() for row in capture['data']['cameras']]
            for image, still in zip(live, stills, strict=True):
                np.testing.assert_array_equal(image, still)
        finally:
            worker.close()

    def test_worker_world_and_wrist(self):
        ctx = RunContext.create(task_id='designated-camera-test', candidate_commit=HEAD)
        scene = assets(ctx)
        value = json.loads(scene.read_text())
        rig = camera_rig()
        rig['cameras'][0]['mount']['position'] = [.9, 0., 2.]
        for camera in rig['cameras']:camera['intrinsics']['fy'] = 60.
        value.update(camera_rig=rig, camera_renderer=os.environ.get('ARS_CAMERA_TEST_RENDERER', 'newton_warp'))
        scene.write_text(json.dumps(value))
        revision = prepare_revision(scene, ctx, 0)
        worker = WorkerProcess(current_interpreter(), revision, ctx,
            device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu'), index=0, use_cuda_graph=False)
        try:
            folder = Path(worker.ready['access_file']).parent
            def capture(rid):
                receipt = worker.command('observe_designated_cameras',
                    payload=dict(cameras=['fixed', 'wrist']), request_id=rid)
                self.assertEqual(receipt['status'], 'APPLIED', receipt)
                self.assertEqual(receipt['before'], receipt['after'])
                rows = receipt['data']['cameras']
                self.assertEqual([row['camera'] for row in rows], ['fixed', 'wrist'])
                images = {}
                for row in rows:
                    self.assertEqual(row['worker_session_id'], worker.ready['session_id'])
                    self.assertEqual(row['step'], receipt['after']['step'])
                    self.assertEqual(row['generation'], receipt['after']['generation'])
                    self.assertNotIn('world_from_optical', row)
                    path = folder / row['image']['file']
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['image']['sha256'])
                    with Image.open(path) as image:rgb = np.asarray(image).copy()
                    self.assertEqual(rgb.shape, (row['height'], row['width'], 3))
                    self.assertGreater(np.count_nonzero(rgb), 0)
                    self.assertGreater(np.ptp(rgb), 0)
                    images[row['camera']] = rgb
                return receipt, images
            first, initial = capture('first')
            self.assertEqual(first['after']['step'], 0)
            self.assertEqual(worker.command('observe_designated_cameras',
                payload=dict(cameras=['fixed','wrist']), request_id='first'), first)
            self.assertEqual(worker.command('actuators', payload=dict(instance='robot', values={'drive':.25}))['status'], 'APPLIED')
            self.assertEqual(worker.command('step', payload=dict(count=20))['status'], 'APPLIED')
            moved, images = capture('moved')
            self.assertEqual(moved['after']['step'], 20)
            self.assertGreater(np.mean(np.abs(images['wrist'].astype(float)-initial['wrist'])), 1.)
            # A reset restores the mounted view along with the arm, while retaining worker identity.
            self.assertEqual(worker.command('reset')['status'], 'APPLIED')
            with self.assertRaisesRegex(RuntimeError, 'stale generation'):
                worker.command('observe_designated_cameras', payload=dict(cameras=['wrist']))
            reset = worker.command('observe_designated_cameras', generation=1, payload=dict(cameras=['wrist']))
            self.assertEqual(reset['status'], 'APPLIED', reset)
            self.assertEqual(reset['data']['cameras'][0]['generation'], 1)
            with self.assertRaisesRegex(RuntimeError, 'unknown designated camera'):
                worker.command('observe_designated_cameras', generation=1, payload=dict(cameras=['missing']))
        finally:
            self.assertEqual(worker.close()['status'], 'CLOSED')

class LongWorkerCalls(unittest.IsolatedAsyncioTestCase):
    async def start(self, scene, ctx, manifest):
        with patch.dict(os.environ, ARS_STEP_PACING='playback', ARS_BUS_QUEUE_WAIT_S='5'):
            worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), prepare_revision(scene, ctx, 0),
                                             ctx, device='cpu', index=0, use_cuda_graph=False)
        self.addAsyncCleanup(asyncio.to_thread, worker.close)
        owner = SimpleNamespace(worker=worker, access=worker.ready['access_file'])
        receipts = []
        async def control(cmd):
            if cmd is None:return {}
            result = await asyncio.to_thread(worker.client.exchange, 'command', cmd, timeout=35.)
            if result['status']=='APPLIED':receipts.append(result)
            return result
        bridge = core.WorkerBridge(SimpleNamespace(status='READY', owner=owner), control)
        bridge.manifest = lambda:manifest
        self.addAsyncCleanup(bridge.close)
        return core.ArsTools(bridge, AsyncMock(return_value=True)), receipts

    async def test_capture_behind_paced_step(self):
        ctx = RunContext.create(task_id='camera-queue', candidate_commit=HEAD)
        scene = assets(ctx)
        cfg = json.loads(scene.read_text())
        cfg.update(camera_rig=camera_rig(), control_hz=10)
        scene.write_text(json.dumps(cfg))
        tools, receipts = await self.start(scene, ctx, {'designated_cameras':['fixed']})
        started = time.monotonic()
        cmd = core.command(0, 'step', dict(count=71))
        step = asyncio.create_task(tools.bridge.write(cmd))
        while not step.done() and (await tools.bridge.state())['step']==0:await asyncio.sleep(.05)
        content, failed = await tools.call('ars_camera_capture', {})
        self.assertFalse(failed, content)
        self.assertTrue(any(row['type']=='image' for row in content))
        result = await step
        self.assertGreaterEqual(time.monotonic()-started, 7)
        self.assertEqual(receipts, [result])
        self.assertEqual(result['after']['step'], 71)

    async def test_detached_base_move(self):
        ctx = RunContext.create(task_id='detached-base', candidate_commit=HEAD)
        pack = Path(__file__).resolve().parents[2]/'content/robots/mobile_bases/stanford-tidybot-plus-plus/manifest.json'
        scene = ctx.temporary/'scene.json'
        scene.write_text(json.dumps(dict(schema_version=1,bodies=[],solver='mujoco',control_hz=50,substeps=40,
            model_robots=[dict(name='pilot',pack=str(pack),source_root=str(pack.parent),
                               pack_sha256=digest(pack),base='dynamic_planar')])))
        tools, receipts = await self.start(scene, ctx, {'robots':[{'instance':'pilot'}]})
        args = dict(target=dict(x=.2,y=0.,yaw_deg=0.), speed=dict(lin_m_s=.1))
        with patch.object(calls, 'DETACH_S', .2):
            first, failed = await tools.call('ars_base_move', args)
            self.assertFalse(failed, first)
            self.assertEqual(json.loads(first)['status'], 'RUNNING')
        final, failed = await tools.call('ars_base_move', dict(args, call_id=json.loads(first)['call_id']))
        self.assertFalse(failed, final)
        self.assertEqual(json.loads(final)['status'], 'reached')
        self.assertEqual(len(receipts), 1)
