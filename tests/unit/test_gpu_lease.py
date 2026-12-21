import importlib.util
import os
from pathlib import Path
import tempfile
import threading
import time
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    if not (ROOT / path).is_file():
        raise unittest.SkipTest("Host scheduling tools are unavailable")
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


locks = load('ars_host_locks_test', 'tools/dev/host_locks.py')
compare = load('ars_compare_test_results_test', 'tools/dev/compare_test_results.py')


@unittest.skipIf(os.name == 'nt', 'fcntl lease; a no-op on Windows')
class GpuLease(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.events = []
        self.guard = threading.Lock()

    def lease(self):
        return locks.GpuLease(self.dir, 'GPU-test')  # one object per holder, as separate processes would have

    def hold(self, name, exclusive, seconds, started=None):
        with self.lease().hold(exclusive):
            with self.guard:
                self.events.append(('in', name, time.monotonic()))
            if started is not None:
                started.set()
            time.sleep(seconds)
            with self.guard:
                self.events.append(('out', name, time.monotonic()))

    def spans(self):
        begin = {n: t for e, n, t in self.events if e == 'in'}
        return {n: (begin[n], t) for e, n, t in self.events if e == 'out'}

    def test_shared_holders_overlap(self):
        threads = [threading.Thread(target=self.hold, args=(f's{i}', False, .4)) for i in range(3)]
        for t in threads: t.start()
        for t in threads: t.join()
        spans = self.spans()
        self.assertLess(max(b for b, _ in spans.values()), min(e for _, e in spans.values()))

    def test_exclusive_waits_for_shared_and_blocks_new_shared(self):
        first = threading.Event()
        a = threading.Thread(target=self.hold, args=('shared-a', False, .6, first))
        a.start(); first.wait()
        x = threading.Thread(target=self.hold, args=('exclusive', True, .4))
        x.start(); time.sleep(.2)
        b = threading.Thread(target=self.hold, args=('shared-b', False, .1))  # arrives while the exclusive waits
        b.start()
        for t in (a, x, b): t.join()
        spans = self.spans()
        self.assertGreaterEqual(spans['exclusive'][0], spans['shared-a'][1])
        self.assertGreaterEqual(spans['shared-b'][0], spans['exclusive'][1])

    def test_off_switch(self):
        self.assertFalse(locks.GpuLease.active({'ARS_GPU_LEASE': '0'}))
        self.assertTrue(locks.GpuLease.active({}))


class HeavyList(unittest.TestCase):
    def test_heavy_modules_exist_and_are_read(self):
        test_map = ROOT / 'tests/test_map.toml'
        if not test_map.is_file():
            self.skipTest('tests/test_map.toml is not included in the public release')
        heavy = compare.gpu_heavy(ROOT)
        self.assertEqual(heavy, set(tomllib.loads(test_map.read_text())['gpu']['heavy']))
        for module in heavy:
            self.assertTrue((ROOT / 'tests/integration' / f'{module}.py').is_file(), module)

    def test_inactive_leases_wait_for_nothing(self):
        leases = compare.GpuLeases(enabled=False)
        with leases.hold(None, True) as waited:
            self.assertEqual(waited, 0.0)


if __name__ == '__main__':
    unittest.main()
