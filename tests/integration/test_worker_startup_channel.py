"""Native output during a worker start and an editor reload."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from ars.base.project.revisions import prepare_revision
from ars.base.records.artifacts import RunContext

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class WorkerStartupChannel(unittest.TestCase):
    def setUp(self):
        self.context = RunContext.create(task_id='worker-channel', candidate_commit='0' * 40)

    def test_native_output_during_start(self):
        popen = subprocess.Popen

        def launch(args, **kwargs):
            if '-m' in args:
                index = args.index('-m')
                code = ("import os,runpy; os.write(1,b'junk\\n'); "
                        "os.write(2,b'native output\\n'); runpy.run_module('ars',run_name='__main__')")
                args = [*args[:index], '-c', code, *args[index + 2:]]
            return popen(args, **kwargs)

        revision = prepare_revision(ROOT / 'tests/fixtures/drop.json', self.context, 0)
        with patch.object(subprocess, 'Popen', launch):
            worker = WorkerProcess(current_interpreter(), revision, self.context, device=DEVICE, index=0, use_cuda_graph=False)
        self.addCleanup(worker.close)
        self.assertIn(b'junk\n', worker.stdout_path.read_bytes())
        self.assertEqual(worker.command('status')['status'], 'APPLIED')

    @unittest.skipUnless(DEVICE.startswith('cuda') and importlib.util.find_spec('uipc'), 'CUDA and pyuipc required')
    def test_reload_cloth_uipc(self):
        from ars.front.editor.server import EditorStartup, create_app

        scene = self.context.temporary / 'scene.json'
        raw = dict(schema_version=1, solver='mujoco', bodies=[
            dict(name='block', position=[0, 0, .05], half_extents=[.1, .1, .05], density=1000.)])
        scene.write_text(json.dumps(raw))
        startup = EditorStartup(scene, self.context, current_interpreter(), DEVICE, 0, use_cuda_graph=False)
        create_app(ROOT / 'src/ars/front/editor/web', startup)

        async def reload():
            try:
                startup.begin()
                await startup.task
                self.assertEqual(startup.status, 'READY', startup.error)
                raw['cloth_uipc'] = dict(cloths=[dict(name='towel', position=[-.05, -.05, .2],
                                                      size=[.1, .1], cells=[4, 4])])
                scene.write_text(json.dumps(raw))
                receipt = await startup.reloader.reload('cloth', {'carry': 'none'}, origin='http')
                self.assertEqual(receipt['status'], 'RELOADED', receipt)
            finally:
                await startup.close()

        asyncio.run(reload())
