"""Kernel prewarm process handling: checked priority lowering, one interpreter per target, and the generated
feature scenes (no GPU)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ars.app.runtime import prewarm, prewarm_feature

ROOT = Path(__file__).resolve().parents[2]
# Run in a child so the test runner's own priority is never changed.
LOWER = r'''
import ctypes, json, os
from ars.app.runtime.prewarm import _lower_priority, process_priority
before = process_priority()
outcome = _lower_priority()
untouched = ctypes.windll.kernel32.GetCurrentProcess.restype is ctypes.c_int if os.name == 'nt' else None
print(json.dumps(dict(before=before, outcome=outcome, after=process_priority(), shared_untouched=untouched)))
'''


class PrewarmPriority(unittest.TestCase):
    def run_child(self):
        done = subprocess.run([sys.executable, '-B', '-c', LOWER], capture_output=True, text=True, timeout=120,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_lower_priority_is_applied_and_checked(self):
        report = self.run_child()
        self.assertTrue(report['outcome']['applied'], report)
        self.assertNotIn('error', report['outcome'])
        if os.name == 'nt':
            self.assertIn(report['before']['priority'], prewarm._PRIORITY_CLASSES.values())
            self.assertEqual(report['outcome']['priority'], 'below_normal')
            self.assertEqual(report['after']['priority'], 'below_normal')
            # The explicit prototypes live on a private kernel32 instance, not on ctypes.windll's shared one.
            self.assertTrue(report['shared_untouched'])
        else:
            before = int(report['before']['priority'].split()[1])
            self.assertEqual(int(report['after']['priority'].split()[1]), min(before + 10, 19))

    @unittest.skipUnless(os.name == 'nt', 'Windows priority classes')
    def test_failure_is_reported_not_raised(self):
        # A pseudo-handle passed as a truncated 32-bit int was the original bug (ERROR_INVALID_HANDLE);
        # a failing SetPriorityClass must come back as applied=False with the Windows error.
        ctypes, kernel32 = prewarm._kernel32()

        class Failing:
            GetCurrentProcess = kernel32.GetCurrentProcess
            GetPriorityClass = kernel32.GetPriorityClass

            @staticmethod
            def SetPriorityClass(handle, value):
                ctypes.set_last_error(6)
                return 0

        original = prewarm._kernel32
        prewarm._kernel32 = lambda: (ctypes, Failing)
        try:
            outcome = prewarm._lower_priority()
        finally:
            prewarm._kernel32 = original
        self.assertFalse(outcome['applied'])
        self.assertIn('SetPriorityClass failed: WinError 6', outcome['error'])
        self.assertIn(outcome['priority'], prewarm._PRIORITY_CLASSES.values())


class PrewarmTargetProcess(unittest.TestCase):
    def test_target_command_is_this_interpreter_with_its_flags(self):
        command = prewarm._target_command()
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[-2:], ['-m', 'ars.app.runtime.prewarm'])
        self.assertEqual('-I' in command, bool(sys.flags.isolated))
        self.assertEqual('-B' in command, bool(sys.dont_write_bytecode))

    def test_a_target_failure_comes_back_as_a_result_line(self):
        # The target process reports its own pid and the error as raised there; exit code 1.
        base = Path(os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix='ars-prewarm-target-', dir=base))
        payload = json.dumps(dict(target=dict(scene=str(tmp/'missing.json'), device='cpu', render=False),
                                  cache=str(tmp/'cache'), workdir=str(tmp/'render'), key_dir=str(tmp/'kernels')))
        done = subprocess.run(prewarm._target_command(), input=payload, capture_output=True, text=True, timeout=300,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(done.returncode, 1, done.stderr[-3000:])
        lines = [l for l in done.stdout.splitlines() if l.startswith(prewarm._TARGET_RESULT)]
        self.assertEqual(len(lines), 1, done.stdout)
        result = json.loads(lines[0][len(prewarm._TARGET_RESULT):])
        self.assertIsInstance(result['pid'], int)
        self.assertIn('error', result)
        self.assertIn('priority', result)


def _tmp(prefix):
    base = Path(os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()


def _head(source):
    return subprocess.run(['git', '-c', f'safe.directory={source.as_posix()}', '-C', str(source), 'rev-parse', 'HEAD'],
                          check=True, capture_output=True, text=True).stdout.strip()


class PrewarmFeatureScenes(unittest.TestCase):
    def test_build_is_deterministic_and_idempotent(self):
        tmp = _tmp('ars-prewarm-feature-')
        first, other = prewarm_feature.build(tmp/'a'), prewarm_feature.build(tmp/'b')
        self.assertEqual([p.name for p in first], list(prewarm_feature.SCENE_NAMES))
        # Fixed author/date/message: the same files give the same source revision in any directory.
        self.assertEqual(_head(tmp/'a'/'source'), _head(tmp/'b'/'source'))
        for a, b in zip(first, other):
            self.assertEqual(a.read_bytes().replace(str((tmp/'a').as_posix()).encode(), b''),
                             b.read_bytes().replace(str((tmp/'b').as_posix()).encode(), b''))
        before = {p: p.stat().st_mtime_ns for p in (tmp/'a').rglob('*') if p.is_file() and '.git' not in p.parts}
        head = _head(tmp/'a'/'source')
        again = prewarm_feature.build(tmp/'a')
        self.assertEqual(again, first)
        self.assertEqual(_head(tmp/'a'/'source'), head)
        after = {p: p.stat().st_mtime_ns for p in (tmp/'a').rglob('*') if p.is_file() and '.git' not in p.parts}
        self.assertEqual(after, before)

    def test_scenes_load_with_their_entities(self):
        from ars.base.project.loading import load_project
        features, boxes = prewarm_feature.build(_tmp('ars-prewarm-feature-')/'f')
        config, _ = load_project(features)
        self.assertEqual(config.solver, 'mujoco')
        self.assertEqual(sorted(o.name for o in config.objects),
                         sorted(name for name, _pack, _pos in prewarm_feature.OBJECTS))
        self.assertEqual(sorted(s['kind'] for s in json.loads(features.read_text(encoding='utf-8'))['statics']),
                         ['box', 'cylinder', 'sphere'])
        config, _ = load_project(boxes)
        self.assertEqual((config.solver, len(config.objects)), ('mujoco', 0))

    def test_plan_puts_features_after_the_defaults_on_cuda_only(self):
        features = prewarm_feature.build(_tmp('ars-prewarm-feature-')/'f')
        targets = prewarm.plan(ROOT, devices=('cuda:0', 'cpu'), features=features)
        fixtures = sum(len(on) for _scene, on in prewarm.DEFAULT_TARGETS)
        added = targets[fixtures:]
        self.assertEqual([t['scene'] for t in added], [str(p.resolve()) for p in features])
        self.assertEqual({t['device'] for t in added}, set(prewarm.FEATURE_DEVICES))
        self.assertTrue(all(t['render'] for t in added))
        # --no-defaults drops them with the fixtures.
        scene = ROOT/'tests'/'fixtures'/'drop.json'
        only = prewarm.plan(None, scenes=[scene], devices=('cpu',), defaults=False, features=features)
        self.assertEqual([t['scene'] for t in only], [str(scene.resolve())])


if __name__ == '__main__':
    unittest.main()
