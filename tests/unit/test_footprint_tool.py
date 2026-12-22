"""Unit tests for tools/dev/footprint.py: parsing, the summary of one run, medians, the test scene."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('footprint', ROOT/'tools/dev/footprint.py')
footprint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(footprint)


class Parsing(unittest.TestCase):
    def test_stat_with_brackets_in_the_name(self):
        fields = ['S', '7', *['0']*9, '30', '12', '0']
        self.assertEqual(footprint.parse_stat('41 (a (b) c) '+' '.join(fields)), (7, 42))

    def test_rollup(self):
        text = '00-ff ---p 00000000 00:00 0 [rollup]\nRss:  2048 kB\nPss:  1024 kB\nPss_Dirty:  1 kB\n'
        self.assertEqual(footprint.parse_rollup(text), (1024, 2048))

    def test_pmon(self):
        text = ('# gpu  pid  type  fb  ccpm  command\n# Idx  #  C/G  MB  MB  name\n'
                '  0  11  G  12  0  Xorg\n  0  12  C+G  500  0  python\n  1  12  C  30  0  python\n  1  -  -  -  -  -\n')
        self.assertEqual(footprint.parse_pmon(text), {11: 12, 12: 530})


class Summary(unittest.TestCase):
    def setUp(self):
        # time, CPU seconds, PSS, RSS, processes: two cores until t=104, then one
        rows = [(100+i, 2*i if i <= 4 else 4+i, 100+10*min(i, 5), 200, 2) for i in range(11)]
        events = [dict(event='python', t=100.5), dict(event='reset', t=102.5), dict(event='first_step', t=103.),
                  dict(event='first_image', t=103.5, use=dict(renderer='nyx_fast')),
                  dict(event='steady_begin', t=104.), dict(event='steps', t=108., count=240, wall_s=4., control_hz=60),
                  dict(event='images', t=110., count=20, cameras=1, wall_s=2.), dict(event='steady_end', t=110.)]
        self.result = footprint.summarise(100., events, rows, [(101, 900), (105, 700), (106, 700)])

    def test_values(self):
        r = self.result
        self.assertEqual((r['first_step_s'], r['first_image_s'], r['renderer']), (3., 3.5, 'nyx_fast'))
        self.assertEqual(r['python_s'], dict(reset=2., first_image=3.))
        self.assertEqual(r['ram_mib'], dict(peak=150, peak_rss=200, steady=150))
        self.assertEqual(r['gpu_mib'], dict(peak=900, steady=700))
        self.assertEqual(r['cores'], dict(peak=2., steady=1.))
        self.assertEqual((r['step_hz'], r['realtime'], r['image_ms']), (60., 1., 100.))

    def test_median_ignores_failed_runs(self):
        rows = [dict(machine={}), *(dict(self.result, case='a', start='warm', exit=code, first_step_s=s)
                                    for code, s in ((0, 1.), (0, 3.), (0, 2.), (-9, 90.)))]
        found = footprint.medians(rows)[('a', 'warm')]
        self.assertEqual((found['first_step_s'], found['repeats']), (2., 3))
        self.assertIn('| - / - / 2.0 |', footprint.markdown(rows))

    def test_kernels(self):
        text = ("Module a.b 1f load on device 'cuda:0' took 1500.00 ms  (compiled)\n"
                "Module c 2f load on device 'cuda:0' took 500.00 ms  (compiled)\n"
                "Module d 3f load on device 'cpu' took 20.00 ms  (cached)\n")
        self.assertEqual(footprint.kernels(text), dict(compiled=2, compile_s=2., cached=1, load_s=.02,
                                                       slowest=[['a.b', 1.5], ['c', .5]]))

    def test_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('warp/1.0/wp_a_1', 'kernel-cache/k/wp_b_2'):
                (Path(folder)/name).mkdir(parents=True)
            self.assertEqual(footprint.modules(Path(folder)), {'wp_a_1', 'wp_b_2'})


class Scene(unittest.TestCase):
    def test_camera_looks_at_the_target(self):
        for eye in ((1.7, -1.2, 1.2), (-1., .3, .5), (.2, 2., -1.), (.1, -2., .4)):
            pose = footprint.look_at(eye, (.4, 0., .35))
            x, y, z, w = pose['quaternion']
            self.assertAlmostEqual(x*x+y*y+z*z+w*w, 1.)
            forward = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
            want = np.array((.4, 0., .35))-eye
            np.testing.assert_allclose(forward, want/np.linalg.norm(want), atol=1e-9)
            self.assertLess(2*(y*z+w*x), 0)  # image down points to the ground

    def test_scene_and_task_load(self):
        from ars.base.tasks.definition import load_task
        with tempfile.TemporaryDirectory() as folder:
            scene, path = footprint.panda_scene(Path(folder))
            self.assertEqual(json.loads(scene.read_text())['camera_rig']['cameras'][0]['width'], 1280)
            task = load_task(path)
        self.assertEqual([len(task.scene.bodies), len(task.scene.model_robots)], [4, 1])

    def test_every_cache_directory_exists_when_the_command_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = list(footprint.cache_environment(root))
            code = f'import os; assert all(os.path.isdir(os.environ[name]) for name in {names})'
            result = footprint.measure([sys.executable, '-c', code], 'x', 'cold', root/'run', root/'caches', {}, False, 60.)
        self.assertEqual(result['exit'], 0)

    def test_no_cache_outside_the_given_directory(self):
        root = Path('caches')
        self.assertTrue(all(root in path.parents for path in footprint.cache_environment(root).values()))


if __name__ == '__main__':
    unittest.main()
