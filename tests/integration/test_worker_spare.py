"""Editor spare workers (process.SparePool, session/spare.py) with real processes on CPU: a spare becomes the same
worker a fresh process would be, an unused or unsuitable spare stops cleanly, and none outlives its owner."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from ars.base.project.revisions import prepare_revision
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.process import SparePool, WorkerProcess, current_interpreter
from test_worker_lifecycle import alive, kill

ROOT = Path(__file__).resolve().parents[2]
OWNER = r'''
import sys, time
from pathlib import Path
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.process import SparePool, current_interpreter
root = Path(sys.argv[1])
pool = SparePool(current_interpreter(), RunContext.create(task_id='owner', candidate_commit='0'*40, root=root/'owner', cache=root/'cache'), device='cpu')
pool.start()
print(pool.spare.process.pid, flush=True)
time.sleep(600)  # the test kills this owner
'''


class Spares(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='worker-spare-', dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.context = RunContext.create(task_id='spare', candidate_commit='0' * 40, root=root / 'runs', cache=root / 'cache')
        self.pool = SparePool(current_interpreter(), self.context, device='cpu')
        self.addCleanup(self.pool.close)

    def worker(self, spare, index=0):
        worker = WorkerProcess(current_interpreter(), prepare_revision(ROOT / 'tests/fixtures/drop.json', self.context, index),
                               self.context, device='cpu', index=index, use_cuda_graph=False, spare=spare)
        self.addCleanup(worker.close)
        return worker

    def test_a_spare_becomes_the_worker(self):
        self.pool.start()
        spare = self.pool.take()
        self.assertIsNotNone(spare); self.assertIsNone(self.pool.take())
        worker = self.worker(spare)
        self.assertIs(worker.spare, spare); self.assertIs(worker.process, spare.process)  # (a Windows venv launcher's pid differs from hello's)
        self.assertEqual(worker.client.exchange('command', dict(schema='ars.command.v1', request_id='status-1', generation=0,
                                                                name='status', payload={}))['status'], 'APPLIED')
        # The worker writes its own logs as a fresh process does; the spare's log keeps only its hello.
        self.assertIn(b'ARS_STARTUP ', worker.stderr_path.read_bytes())
        self.assertEqual(json.loads(spare.stdout_path.read_text().splitlines()[0])['schema'], 'ars.worker-spare.v1')
        closed = worker.close()
        self.assertEqual((closed['status'], closed['returncode'], closed['forced']), ('CLOSED', 0, False))
        manifest = json.loads((Path(worker.ready['access_file']).parent / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'CLOSED')

    def test_an_unused_spare_stops_on_close(self):
        self.pool.start()
        spare = self.pool.spare
        self.assertIsNotNone(spare.wait_ready(time.monotonic() + 300))
        self.pool.close()
        self.assertEqual(spare.process.returncode, 0)
        self.pool.start()  # a closed pool starts no spare
        self.assertIsNone(self.pool.spare)

    def test_a_spare_for_another_device_is_not_used(self):
        self.pool.device = 'cpu:other'
        self.pool.start()
        spare = self.pool.take()
        worker = self.worker(spare)
        self.assertIsNone(worker.spare); self.assertEqual(spare.process.returncode, 0)
        self.assertNotEqual(worker.process.pid, spare.process.pid)

    def test_a_spare_ends_with_its_owner(self):
        owner = subprocess.Popen([str(current_interpreter()), '-I', '-B', '-c', OWNER, str(self.context.path.parents[2])],
                                 stdout=subprocess.PIPE, cwd=self.context.temporary)
        self.addCleanup(lambda: (owner.poll() is None and owner.kill(), owner.wait(), owner.stdout.close()))
        pid = int(owner.stdout.readline())
        self.addCleanup(kill, pid)
        owner.kill(); owner.wait(30)
        deadline = time.monotonic() + 60
        while alive(pid) and time.monotonic() < deadline:time.sleep(.1)
        self.assertFalse(alive(pid), f'spare {pid} outlived its owner')

    def test_a_dead_spare_is_not_taken(self):
        self.pool.start()
        self.pool.spare.process.kill(); self.pool.spare.process.wait(30)
        self.assertIsNone(self.pool.take())

    def test_driver_editor_reloads_use_spares(self):
        """Verified-driver Editor.open() attaches SparePool when ARS_SPARE_WORKER is on; reloads hit the spare and
        close() stops the unused next spare."""
        import asyncio
        from types import SimpleNamespace
        from ars.agent_workflows_verified.driver.editor import Editor
        from ars.front.cli.main import pipeline_ports
        root = Path(self.context.path.parents[2]) / 'driver-spare'
        (root / 'stage').mkdir(parents=True)
        (root / 'cwd').mkdir()
        scene = root / 'scene.json'
        scene.write_bytes((ROOT / 'tests/fixtures/drop.json').read_bytes())
        pipeline = SimpleNamespace(ports=pipeline_ports(), candidate='0' * 40, device='cpu',
                                   editor_root=ROOT / 'src/ars/front/editor/web',
                                   profile={'behaviour_scripts': False})
        stage = SimpleNamespace(root=root / 'stage', services={}, outcomes=[], reason=None, blocked=None,
                                sample=lambda *a, **k: None)

        async def run():
            editor = Editor(pipeline, stage, scene, root / 'cwd')
            await editor.open()
            try:
                self.assertIsNotNone(editor.startup.spares)
                hits = 0
                for i in range(2):
                    spare = editor.startup.spares.spare
                    self.assertIsNotNone(spare)
                    self.assertIsNotNone(await asyncio.to_thread(spare.wait_ready, time.monotonic() + 300))
                    receipt = await editor.startup.reloader.reload(f'driver-spare-{i}', {'carry': 'none'}, origin='http')
                    self.assertEqual(receipt['status'], 'RELOADED', receipt)
                    if editor.startup.owner.worker.spare is not None:
                        hits += 1
                self.assertEqual(hits, 2)
                for n in (1, 2):
                    log = editor.directory / f'worker-spare-{n:04d}-stdout.log'
                    self.assertEqual(json.loads(log.read_text(encoding='utf-8').splitlines()[0])['schema'], 'ars.worker-spare.v1')
                trailing = editor.startup.spares.spare
                self.assertIsNotNone(trailing)
            finally:
                await editor.close()
            self.assertIsNotNone(trailing.process.returncode)

        env = {'ARS_SPARE_WORKER': '1', 'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(root / 'cwd')}
        prev = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            asyncio.run(run())
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == '__main__':
    unittest.main()
