import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import unittest

import ars

SOURCES = str(Path(ars.__file__).resolve().parents[1])
# Watches stdin like `ars worker --owner-stdin`, then imports numpy (extension DLLs) and waits for the owner to go.
WORKER = r'''
import json, sys, threading, time
from ars.app.runtime.session.worker import watch_owner
stop = threading.Event(); watch_owner(stop, grace_s=30.)
started = time.perf_counter()
import numpy
print(json.dumps(dict(numpy_s=time.perf_counter()-started)), flush=True)
sys.exit(0 if stop.wait(120) else 3)
'''
# Holds the worker's pipe as WorkerProcess does, reports the worker pid and waits to be killed.
OWNER = r'''
import json, os, subprocess, sys, time
worker = subprocess.Popen([sys.executable, '-B', '-c', sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, 'PYTHONPATH': sys.argv[2]})
print(json.dumps(dict(pid=worker.pid, line=json.loads(worker.stdout.readline()))), flush=True)
time.sleep(600)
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
    except FileNotFoundError:return not Path('/proc').is_dir()
    except OSError:return True


def kill(pid):
    if not alive(pid):return
    if os.name == 'nt':subprocess.run(['taskkill', '/PID', str(pid), '/F'], capture_output=True)
    else:os.kill(pid, signal.SIGKILL)


def read_line(stream, timeout):
    line = []
    reader = threading.Thread(target=lambda: line.append(stream.readline()), daemon=True)
    reader.start(); reader.join(timeout)
    return line[0] if line else b''


class OwnerPipe(unittest.TestCase):
    def test_worker_loads_extensions_while_watching_and_ends_on_close(self):
        worker = subprocess.Popen([sys.executable, '-B', '-c', WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env={**os.environ, 'PYTHONPATH': SOURCES})
        self.addCleanup(lambda: (kill(worker.pid), worker.wait(), worker.stdout.close()))
        line = read_line(worker.stdout, 60)
        self.assertTrue(line, 'the watching worker hung importing numpy')
        self.assertLess(json.loads(line)['numpy_s'], 60)
        worker.stdin.close()  # WorkerProcess.close after stop
        self.assertEqual(worker.wait(30), 0)

    def test_killed_owner_ends_its_worker(self):
        owner = subprocess.Popen([sys.executable, '-B', '-c', OWNER, WORKER, SOURCES], stdout=subprocess.PIPE,
                                 env={**os.environ, 'PYTHONPATH': SOURCES})
        self.addCleanup(lambda: (kill(owner.pid), owner.wait(), owner.stdout.close()))
        line = read_line(owner.stdout, 60)
        self.assertTrue(line, 'the owner or its watching worker hung')
        pid = json.loads(line)['pid']
        self.addCleanup(kill, pid)
        owner.kill(); owner.wait(30)
        deadline = time.monotonic()+30
        while alive(pid) and time.monotonic() < deadline:time.sleep(.1)
        self.assertFalse(alive(pid), f'worker {pid} outlived its owner')


if __name__ == '__main__':
    unittest.main()
