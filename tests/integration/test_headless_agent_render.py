"""Build and privileged image tools against a real worker without an editor page."""
import asyncio
import base64
import io
import json
import os
import subprocess
import time
from types import SimpleNamespace
import unittest
import numpy as np
from PIL import Image
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.repo import git_command
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge, command
from ars.front.agent_terminal.tools.vision import ViewHub
from ars.front.editor.server import PAGE_SOCKET_S
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from test_multicamera_observation import HEAD, assets, camera_rig


class HeadlessAgentRender(unittest.IsolatedAsyncioTestCase):
    async def test_build_and_privileged_images_at_current_step(self):
        ctx = RunContext.create(task_id='headless-agent-render', candidate_commit=HEAD)
        scene = assets(ctx)
        source = ctx.temporary / 'source'
        model = source / 'camera_robot/model.xml'
        model.write_text(model.read_text().replace('<worldbody>', '<compiler angle="radian"/><worldbody>'))
        subprocess.run([*git_command(source), '-c', 'user.name=ARS test', '-c', 'user.email=test@invalid',
                        'commit', '-am', 'Use radians for headless motion fixture'], check=True, capture_output=True)
        value = json.loads(scene.read_text())
        rig = camera_rig()
        rig['cameras'][0]['mount']['position'] = [.9, 0., 2.]
        # Resolve the tiny fixture's stiff position actuator on CPU as well as CUDA.
        value.update(camera_rig=rig, camera_renderer='newton_warp', substeps=100)
        scene.write_text(json.dumps(value))
        worker = WorkerProcess(current_interpreter(), prepare_revision(scene, ctx, 0), ctx,
            device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu'), index=0, use_cuda_graph=False, visual_publication=True)
        self.addCleanup(worker.close)
        startup = SimpleNamespace(status='READY', owner=SimpleNamespace(worker=worker, access=worker.ready['access_file']),
                                  manifest=worker.client.exchange('manifest')['data'])
        async def control(cmd):
            return await asyncio.to_thread(worker.client.exchange, 'command', cmd, timeout=PAGE_SOCKET_S)

        bridge = WorkerBridge(startup, control)
        tools = ArsTools(bridge, None, ViewHub())
        timings = []
        try:
            async def capture(name, arguments, access):
                started = time.perf_counter()
                content, failed = await tools.call(name, arguments, access)
                elapsed = (time.perf_counter() - started) * 1000
                self.assertFalse(failed, content)
                images = []
                for block in content:
                    if block['type'] != 'image':continue
                    self.assertEqual(block['mimeType'], 'image/png')
                    with Image.open(io.BytesIO(base64.b64decode(block['data']))) as image:
                        images.append(np.asarray(image).copy())
                    self.assertGreater(np.ptp(images[-1]), 0)
                self.assertTrue(images)
                timings.append(dict(tier=access.tier, tool=name, images=len(images), ms_per_image=elapsed / len(images)))
                return images, [json.loads(block['text']) for block in content if block['type'] == 'text']

            view = dict(position=[.6, -.25, 1.1], target=[.6, 0., 1.], width=320, height=240)
            for tier in (1, 2):
                tools.vision = ViewHub() if tier == 1 else None
                access = tags.access(tier)
                before = await bridge.state()
                initial, metadata = await capture('ars_view_render', view, access)
                self.assertEqual(metadata[0]['step'], before['step'])
                self.assertAlmostEqual(metadata[0]['time_s'], before['time_s'])
                self.assertEqual(initial[0].shape, (240, 320, 3))
                await capture('ars_camera_capture', {}, access)
                await capture('ars_view_capture', {}, access)
                target = .4 if tier == 1 else -.4
                self.assertEqual(worker.command('actuators', payload=dict(instance='robot', values={'drive':target}))['status'], 'APPLIED')
                receipt = await bridge.write(command(before['generation'], 'step', dict(count=20)))
                self.assertEqual(receipt['status'], 'APPLIED', receipt)
                moved, metadata = await capture('ars_view_render', view, access)
                self.assertEqual(metadata[0]['step'], before['step'] + 20)
                self.assertFalse(np.array_equal(moved[0], initial[0]))
                after = await bridge.state()
                self.assertEqual(after['step'], before['step'] + 20)
                self.assertAlmostEqual(after['joint_q'][-1], target, delta=.01)
            self.assertTrue((await tools.call('ars_view_render', view, tags.access(3)))[1])
            self.assertFalse(tools.untagged, tools.untagged)
            ctx.write('latency.json', timings)
            print('HEADLESS_LATENCY ' + json.dumps(dict(path=str(ctx.path), measurements=timings)))
        finally:
            await bridge.close()
            self.assertEqual(worker.close()['status'], 'CLOSED')
