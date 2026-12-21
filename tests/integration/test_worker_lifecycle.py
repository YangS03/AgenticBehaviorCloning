"""A worker never outlives its owner: an owner killed (SIGKILL, as a gate module timeout does) or exiting without
close() leaves no `ars worker` running. Before the owner pipe, such workers ran on forever under init."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time
import unittest

from ars.app.runtime.session.process import current_interpreter

ROOT = Path(__file__).resolve().parents[2]
OWNER = r'''
import json, sys, time
from pathlib import Path
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
root, scene, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
context = RunContext.create(task_id='owner', candidate_commit='0'*40, root=root/'runs', cache=root/'cache')
worker = WorkerProcess(current_interpreter(), prepare_revision(scene, context, 0), context, device='cpu', index=0,
                       use_cuda_graph=False)
print(json.dumps(dict(pid=worker.process.pid, access=worker.ready['access_file'])), flush=True)
if mode == 'wait':
    time.sleep(600)  # the test kills this owner
'''


def alive(pid):
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:return False
        try:return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid, 0)
    except ProcessLookupError:return False
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:return True  # no procfs


def worker_children(pid=None):
    """Live `ars worker` and spare worker (process.SparePool) children of `pid` (this process), from /proc; [] where
    there is none."""
    pid = os.getpid() if pid is None else pid
    found = []
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            state, ppid = (entry/'stat').read_text().rsplit(')', 1)[1].split()[:2]
            argv = (entry/'cmdline').read_bytes().split(b'\0')
        except (OSError, ValueError, IndexError):
            continue
        spare = b'ars.app.runtime.session.spare' in argv
        if int(ppid) == pid and state != 'Z' and (spare or b'ars' in argv and argv[argv.index(b'ars')+1:][:1] == [b'worker']):
            found.append(int(entry.name))
    return found


class NoWorkerLeft:
    """Test mixin: every editor worker the test started is closed by its end (the pipeline's in-process exit paths)."""
    def tearDown(self):
        self.assertEqual(worker_children(), [], 'workers still running after the test')
        super().tearDown()


def kill(pid):
    if not alive(pid):return
    if os.name == 'nt':subprocess.run(['taskkill', '/PID', str(pid), '/F'], capture_output=True)
    else:os.kill(pid, signal.SIGKILL)


class WorkerLifecycle(unittest.TestCase):
    def owned_worker(self, mode):
        root = Path(tempfile.mkdtemp(prefix='worker-owner-', dir=os.environ.get('ARS_TEST_TMP')))
        owner = subprocess.Popen([str(current_interpreter()), '-I', '-B', '-c', OWNER, str(root),
                                  str(ROOT/'tests/fixtures/drop.json'), mode], cwd=root, stdout=subprocess.PIPE)
        self.addCleanup(lambda: (kill(owner.pid), owner.wait(), owner.stdout.close()))
        line = []
        reader = threading.Thread(target=lambda: line.append(owner.stdout.readline()), daemon=True)
        reader.start(); reader.join(300)
        self.assertTrue(line and line[0], 'the owner exited or hung before its worker was ready')
        ready = json.loads(line[0])
        self.addCleanup(kill, ready['pid'])  # a worker that outlived its owner must not outlive the test
        return owner, ready

    def assertWorkerEnds(self, ready, timeout=30.):
        deadline = time.monotonic()+timeout
        while alive(ready['pid']) and time.monotonic() < deadline:time.sleep(.1)
        self.assertFalse(alive(ready['pid']), f"worker {ready['pid']} outlived its owner")
        # It stopped as on `stop` (state and manifest written), not by the grace-period exit.
        manifest = json.loads((Path(ready['access']).parent/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['status'], 'CLOSED')

    def test_killed_owner_ends_its_worker(self):
        owner, ready = self.owned_worker('wait')
        owner.kill(); owner.wait(30)
        self.assertWorkerEnds(ready)

    def test_owner_exit_without_close_ends_its_worker(self):
        owner, ready = self.owned_worker('exit')
        self.assertEqual(owner.wait(60), 0)
        self.assertWorkerEnds(ready)

    @unittest.skipUnless(Path('/proc').is_dir(), 'lists children from /proc')
    def test_worker_children_lists_live_workers(self):
        owner, ready = self.owned_worker('wait')
        self.assertEqual(worker_children(owner.pid), [ready['pid']])


if __name__ == '__main__':
    unittest.main()
