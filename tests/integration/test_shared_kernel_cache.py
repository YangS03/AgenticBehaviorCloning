"""Opt-in shared Warp kernel cache and prewarm, end to end on CPU (each run is a fresh process).

Covers: the per-CacheRoot path when the switch is off, the shared path when on, two processes
compiling the same modules into one shared cache at once, prewarm making a later compile warm
(each target in its own interpreter, all of them below normal priority with --background),
and byte-identical CPU results with the switch on and off.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT/'tests'/'fixtures'/'drop.json'
BUILD_DIR = re.compile(r'_p\d+_t\d+$')
# Compile drop.json on CPU, step, and report the Warp cache directory, the cache's modules before and
# after, and a digest of the stepped state.
PROBE = r'''
import hashlib, json, sys
from pathlib import Path
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
import warp as wp
config, _ = load_project(Path(sys.argv[1]))
execution = compile_scene(config, device='cpu', use_cuda_graph=False, cache=Path(sys.argv[2]))
try:
    execution.step(int(sys.argv[3]))
    snapshot = execution.snapshot()
finally:
    execution.close()
state = json.dumps(snapshot, sort_keys=True, separators=(',', ':'))
print('PROBE ' + json.dumps({'kernel_cache_dir': wp.config.kernel_cache_dir,
                             'state_sha256': hashlib.sha256(state.encode()).hexdigest()}))
'''


def modules(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return set()
    return {p.name for p in directory.iterdir() if p.is_dir() and p.name.startswith('wp_') and not BUILD_DIR.search(p.name)}


def strip_prefix(path):
    return Path(path[4:] if path.startswith('\\\\?\\') else path)


class SharedKernelCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix='ars-shared-kernel-cache-', dir=base))
        import newton
        import warp as wp
        from ars.base.records.artifacts import dependency_version, kernel_cache_key
        cls.warp_version = wp.config.version
        cls.warp_build = dependency_version('warp-lang', wp.config.version)
        cls.key = kernel_cache_key(dependency_version('warp-lang', wp.config.version),
                                   dependency_version('newton', newton.__version__))

    def environ(self, shared_root=None):
        env = {k: v for k, v in os.environ.items() if k not in ('ARS_SHARED_KERNEL_CACHE', 'ARS_KERNEL_CACHE_ROOT', 'WARP_CACHE_PATH')}
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        if shared_root is not None:
            env.update(ARS_SHARED_KERNEL_CACHE='1', ARS_KERNEL_CACHE_ROOT=str(shared_root))
        return env

    def start(self, cache, shared_root=None, steps=20):
        return subprocess.Popen([sys.executable, '-B', '-c', PROBE, str(SCENE), str(cache), str(steps)],
                                env=self.environ(shared_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def finish(self, process):
        out, err = process.communicate(timeout=3600)
        self.assertEqual(process.returncode, 0, err[-3000:])
        line = next(l for l in out.splitlines() if l.startswith('PROBE '))
        return json.loads(line[len('PROBE '):]), err

    def probe(self, cache, shared_root=None, steps=20):
        return self.finish(self.start(cache, shared_root, steps))

    def test_off_on_paths_identical_results_and_warm_reuse(self):
        off, off_err = self.probe(self.tmp/'off-cache')
        self.assertEqual(strip_prefix(off['kernel_cache_dir']).resolve(),
                         (self.tmp/'off-cache'/'warp'/self.warp_build).resolve())
        self.assertNotIn('ARS kernel cache', off_err)
        shared = self.tmp/'shared-a'
        key_dir = shared/self.key/self.warp_version
        on, on_err = self.probe(self.tmp/'on-cache', shared)
        self.assertEqual(strip_prefix(on['kernel_cache_dir']).resolve(), key_dir.resolve())
        self.assertIn('ARS kernel cache: shared', on_err)
        self.assertFalse((self.tmp/'on-cache'/'warp').exists())
        compiled = modules(key_dir)
        self.assertTrue(compiled)
        self.assertEqual(compiled, modules(self.tmp/'off-cache'/'warp'/self.warp_build))
        # A fresh CacheRoot on the shared cache compiles nothing new and computes the same state.
        again, _ = self.probe(self.tmp/'fresh-cache', shared)
        self.assertEqual(modules(key_dir), compiled)
        self.assertEqual(on['state_sha256'], off['state_sha256'])
        self.assertEqual(again['state_sha256'], off['state_sha256'])

    def test_concurrent_writers_share_one_cache(self):
        shared = self.tmp/'shared-concurrent'
        first = self.start(self.tmp/'writer-1', shared)
        second = self.start(self.tmp/'writer-2', shared)
        a, _ = self.finish(first)
        b, _ = self.finish(second)
        self.assertEqual(a['state_sha256'], b['state_sha256'])
        key_dir = shared/self.key/self.warp_version
        leftovers = [p.name for p in key_dir.iterdir() if BUILD_DIR.search(p.name)]
        self.assertEqual(leftovers, [])
        for name in modules(key_dir):
            files = [p.name for p in (key_dir/name).iterdir()]
            self.assertTrue(any(f.endswith('.meta') for f in files), name)
            self.assertTrue(any(f.endswith('.o') for f in files), name)
        before = modules(key_dir)
        c, _ = self.probe(self.tmp/'reader', shared)
        self.assertEqual(modules(key_dir), before)
        self.assertEqual(c['state_sha256'], a['state_sha256'])

    def test_prewarm_populates_then_resumes_and_a_later_compile_is_warm(self):
        shared = self.tmp/'shared-prewarm'
        # A second target (same scene, different bytes) checks that every target runs in its own
        # interpreter, like an editor worker, and that --background lowers all of them.
        copy = self.tmp/'drop-copy.json'
        copy.write_bytes(SCENE.read_bytes() + b'\n')
        command = [sys.executable, '-B', '-m', 'ars', 'dev', 'prewarm', '--no-defaults', '--scene', str(SCENE),
                   '--scene', str(copy), '--device', 'cpu', '--no-render', '--background', '--kernel-cache-root', str(shared)]
        done = subprocess.run(command, env=self.environ(), capture_output=True, text=True, timeout=3600)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        result = json.loads(done.stdout[done.stdout.index('{\n'):])
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual([t['status'] for t in result['targets']], ['DONE', 'DONE'])
        self.assertGreater(result['targets'][0]['new_modules'], 0)
        self.assertEqual(result['targets'][1]['new_modules'], 0)
        self.assertIn('ARS_PREWARM', done.stderr)
        pids = [t['pid'] for t in result['targets']]
        self.assertEqual(len(set(pids + [result['pid']])), 3, result)
        self.assertTrue(result['priority']['applied'], result['priority'])
        if os.name == 'nt':
            self.assertEqual(result['priority']['priority'], 'below_normal')
            self.assertEqual([t['priority'] for t in result['targets']], ['below_normal', 'below_normal'])
        state = json.loads((shared/self.key/'prewarm'/'state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['dependency_fingerprint'], result['dependency_fingerprint'])
        key_dir = shared/self.key/self.warp_version
        warm = modules(key_dir)
        rerun = subprocess.run(command, env=self.environ(), capture_output=True, text=True, timeout=3600)
        self.assertEqual(rerun.returncode, 0, rerun.stderr[-3000:])
        self.assertEqual([t['status'] for t in json.loads(rerun.stdout[rerun.stdout.index('{\n'):])['targets']],
                         ['SKIPPED_DONE', 'SKIPPED_DONE'])
        later, _ = self.probe(self.tmp/'after-prewarm', shared)
        self.assertEqual(modules(key_dir), warm)
        reference, _ = self.probe(self.tmp/'reference-off')
        self.assertEqual(later['state_sha256'], reference['state_sha256'])


if __name__ == '__main__':
    unittest.main()
