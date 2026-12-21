"""Neighbour prewarm end to end on CUDA, in a fresh shared kernel cache: ``ars dev prewarm --neighbours`` on a MuJoCo
box scene compiles the scene and its +1/+2 free-box variants, a rerun skips them, and a scene edit that adds one free
box finds every kernel compiled (its base target adds no module) while its +1 variant, already prewarmed under the
same sizes, is skipped without a process. Each test has its own cache root. Below 32 DOF one more variant crosses into MuJoCo-Warp's sparse path."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

NUMERICS = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=4, solver_iterations=50, ground_height=0.0,
                contact_gap=0)


def box(index):
    return dict(name=f'box{index}', position=[0.3 * index, 0.0, 0.05], half_extents=[0.04, 0.04, 0.04], density=500.0,
                friction=0.5)


def cuda_available():
    probe = subprocess.run([sys.executable, '-B', '-c', 'import warp as wp; wp.init(); print(wp.get_cuda_device_count())'],
                           capture_output=True, text=True, timeout=600)
    return probe.returncode == 0 and probe.stdout.strip().splitlines()[-1:] != ['0']


@unittest.skipUnless(cuda_available(), 'needs CUDA (MuJoCo-Warp per-nv kernels on the editor device)')
class NeighbourPrewarm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix='ars-prewarm-neighbours-', dir=base))

    def scene(self, name, boxes):
        path = self.tmp / name
        path.write_text(json.dumps(dict(NUMERICS, bodies=[box(i) for i in range(boxes)]), indent=1), encoding='utf-8')
        return path

    def prewarm(self, scene):
        env = {k: v for k, v in os.environ.items() if k not in ('ARS_SHARED_KERNEL_CACHE', 'ARS_KERNEL_CACHE_ROOT', 'WARP_CACHE_PATH')}
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        command = [sys.executable, '-B', '-m', 'ars', 'dev', 'prewarm', '--no-defaults', '--scene', str(scene), '--device', 'cuda:0',
                   '--no-render', '--background', '--neighbours', '--kernel-cache-root', str(self.tmp / self._testMethodName)]
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3600)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        result = json.loads(done.stdout[done.stdout.index('{\n'):])
        self.assertEqual(result['status'], 'PASS', result)
        return result['targets']

    def test_variants_then_an_edit_finds_its_kernels(self):
        # 4 boxes: nv 24 (dense). Neighbours nv 30 (dense) and 36 (sparse), so no extra crossing variant.
        first = self.prewarm(self.scene('four.json', 4))
        self.assertEqual([(t['status'], t.get('boxes', 0)) for t in first], [('DONE', 0), ('DONE', 1), ('DONE', 2)])
        self.assertEqual([t['mujoco_sizes']['nv'] for t in first], [24, 30, 36])
        self.assertEqual([t['mujoco_sizes']['is_sparse'] for t in first], [False, False, True])
        for target in first[1:]:
            self.assertNotIn('signature_mismatch', target)
            self.assertNotEqual(target['pid'], first[0]['pid'])
        self.assertGreater(first[1]['new_modules'], 0)
        rerun = self.prewarm(self.scene('four.json', 4))
        self.assertEqual([t['status'] for t in rerun], ['SKIPPED_DONE'] * 3)
        # The edit: one more free box (nv 30, as the +1 variant). Its scene compiles nothing new; its own +1 (nv 36) was
        # prewarmed as the first scene's +2 and is skipped; its +2 (nv 42) runs.
        edit = self.prewarm(self.scene('five.json', 5))
        self.assertEqual([(t['status'], t.get('boxes', 0)) for t in edit], [('DONE', 0), ('SKIPPED_CACHED', 1), ('DONE', 2)])
        self.assertEqual(edit[0]['new_modules'], 0, edit[0])
        self.assertEqual(edit[1]['cached_by'], first[2]['id'])

    def test_a_small_scene_gets_the_sparse_crossing(self):
        # 1 box: nv 6. Neighbours nv 12, 18; the crossing variant has 5 boxes (nv 36).
        targets = self.prewarm(self.scene('one.json', 1))
        self.assertEqual([t.get('boxes', 0) for t in targets], [0, 1, 2, 5])
        self.assertEqual([t['mujoco_sizes']['nv'] for t in targets], [6, 12, 18, 36])
        self.assertTrue(targets[-1]['mujoco_sizes']['is_sparse'])


if __name__ == '__main__':
    unittest.main()
