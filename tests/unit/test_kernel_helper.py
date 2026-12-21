"""The helper process that compiles kernels of a cold start: resources, claims, order, fallback (no GPU required)."""
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.world.scene import kernel_helper as helper

GIB = 1 << 30


class KernelHelper(unittest.TestCase):
    def test_switch(self):
        self.assertEqual(helper.worker_limit({helper.ENV: '0'}), 0)
        self.assertEqual(helper.worker_limit({helper.ENV: '3'}), 3)
        self.assertEqual(helper.worker_limit({}), 0 if os.name == 'nt' else helper.MAX_WORKERS)
        with self.assertRaises(ValueError):
            helper.worker_limit({helper.ENV: 'yes'})

    def test_worker_count_follows_free_resources(self):
        self.assertEqual(helper.worker_count(8, 24, 60 * GIB, 40 * GIB), 8)
        self.assertEqual(helper.worker_count(8, 4, 60 * GIB, 40 * GIB), 3)       # one core stays with the start
        self.assertEqual(helper.worker_count(2, 24, 60 * GIB, 40 * GIB), 2)
        self.assertEqual(helper.worker_count(8, 24, 4 * GIB, 40 * GIB), 0)       # a 4 GiB memory limit
        self.assertEqual(helper.worker_count(8, 24, 60 * GIB, 2 * GIB), 0)       # a nearly full GPU
        self.assertEqual(helper.worker_count(8, 0, 60 * GIB, 40 * GIB), 0)
        fewer = helper.worker_count(8, 24, helper.HELPER_BYTES + helper.RESERVE_BYTES + 2 * helper.WORKER_BYTES, 40 * GIB)
        self.assertEqual(fewer, 2)
        self.assertGreater(helper.free_memory(), 0)
        self.assertLessEqual(helper.free_cores(), os.cpu_count())

    def test_one_claim_per_module(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(helper.claim(directory, 'a.ptx'))
            self.assertFalse(helper.claim(directory, 'a.ptx'))
            self.assertTrue(helper.claim(directory, 'b.ptx'))
        self.assertTrue(helper.claim(directory, 'c.ptx'))  # the helper has ended and removed its directory

    def test_largest_source_compiles_first(self):
        slots, order = helper._LargestFirst(), []

        def compile_module(size):
            slots.acquire(size)
            order.append(size)
            slots.release()
        threads = [threading.Thread(target=compile_module, args=(size,)) for size in (3, 9, 1, 7)]
        for thread in threads:
            thread.start()
        while len(slots.waiting) < len(threads):
            time.sleep(.001)
        slots.release()
        for thread in threads:
            thread.join()
        self.assertEqual(order, [9, 7, 3, 1])

    def test_start_compiles_itself_when_the_helper_ends_or_fails(self):
        assist = helper._Assist({}, 1)
        self.addCleanup(assist.stop)
        assist.claims = tempfile.mkdtemp()
        built = Path(assist.claims, 'built')
        assist.process = subprocess.Popen([sys.executable, '-c', 'import sys;sys.stdin.read()'], stdin=subprocess.PIPE)
        built.touch()
        self.assertTrue(assist.wait('a', [str(built)]))
        Path(assist.claims, 'b.failed').touch()
        self.assertFalse(assist.wait('b', [str(built) + '-missing']))
        assist.process.kill()
        assist.process.wait()
        self.assertFalse(assist.wait('c', [str(built) + '-missing']))

    def test_no_helper_with_a_long_temporary_path(self):
        with tempfile.TemporaryDirectory() as directory:
            deep = Path(directory, 'x' * 120)
            deep.mkdir()
            device = SimpleNamespace(free_memory=40 * GIB)
            log = io.StringIO()
            with (patch.object(tempfile, 'tempdir', str(deep)), patch.object(helper, 'worker_count', return_value=2),
                  redirect_stderr(log)):
                assist = helper._Assist({}, 2)
                assist.start(device)
            self.assertIsNone(assist.process)
            self.assertEqual(list(deep.iterdir()), [])
            self.assertEqual(len(log.getvalue().splitlines()), 1)
            self.assertIn('too long', log.getvalue())

    def waiting(self, child, seconds):
        """Wait for a module of a helper with one compile process that runs ``child``; returns (answer, assist)."""
        assist = helper._Assist({}, 1)
        self.addCleanup(assist.stop)
        assist.claims = tempfile.mkdtemp()
        module = Path(assist.claims, 'module')
        code = ('import subprocess,sys;p=subprocess.Popen([sys.executable,"-c",sys.argv[1],sys.argv[2]]);sys.stdin.read();p.kill()')
        assist.process = subprocess.Popen([sys.executable, '-c', code, child, str(module)], stdin=subprocess.PIPE)
        with (patch.object(helper, 'STALL_S', seconds), patch.object(helper, 'STALL_CPU_S', .01),
              patch.object(helper, 'WAIT_S', seconds), redirect_stderr(io.StringIO())):
            return assist.wait('a', [str(module)]), assist

    def test_a_helper_without_progress_is_given_up(self):
        ready, assist = self.waiting('import time;time.sleep(5)', 1.)
        self.assertFalse(ready)
        self.assertIsNone(assist.process)
        self.assertIsNone(assist.claims)

    @unittest.skipIf(os.name == 'nt', 'processor time is read from /proc')
    def test_a_slow_helper_that_works_is_waited_for(self):
        work = ('import sys,time;any(False for _ in iter(lambda:time.process_time()<3,False));'
                'open(sys.argv[1],"w").close()')
        ready, assist = self.waiting(work, 1.)
        self.assertTrue(ready)
        self.assertIsNotNone(assist.process)


if __name__ == '__main__':
    unittest.main()
