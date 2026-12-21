"""Opt-in shared Warp kernel cache: switch parsing, paths and the launch-record mirror (stdlib, no GPU)."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ars.base.records.artifacts import (KERNEL_CACHE_ROOT_ENV, KERNEL_CACHE_SEED_ENV, SHARED_KERNEL_CACHE_ENV, dependency_version, kernel_cache_key,
                           kernel_cache_root, seed_kernel_cache, shared_kernel_cache_dir, shared_kernel_cache_enabled)

ROOT = Path(__file__).resolve().parents[2]


def load_launch_tool():
    spec = importlib.util.spec_from_file_location('ars_launch_runtime_kernel_cache', ROOT/'tools'/'launch'/'ars_runtime.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KernelCacheSwitch(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('ARS_TEST_TMP') or tempfile.gettempdir()
        Path(base).mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix='ars-kernel-cache-unit-', dir=base))

    def test_switch_is_off_unless_exactly_one(self):
        for environ in ({}, {SHARED_KERNEL_CACHE_ENV: ''}, {SHARED_KERNEL_CACHE_ENV: '0'}):
            self.assertFalse(shared_kernel_cache_enabled(environ), environ)
        self.assertTrue(shared_kernel_cache_enabled({SHARED_KERNEL_CACHE_ENV: '1'}))
        for value in ('true', 'yes', ' 1', 'on', '2'):
            with self.assertRaises(ValueError):
                shared_kernel_cache_enabled({SHARED_KERNEL_CACHE_ENV: value})

    def test_default_root_is_under_the_artifact_root_and_override_wins(self):
        environ = {'ARS_ARTIFACT_ROOT': str(self.tmp/'root'), 'LOCALAPPDATA': str(self.tmp/'appdata')}
        self.assertEqual(kernel_cache_root(environ), (self.tmp/'root'/'kernel-cache').resolve())
        environ[KERNEL_CACHE_ROOT_ENV] = str(self.tmp/'override')
        self.assertEqual(kernel_cache_root(environ), (self.tmp/'override').resolve())
        self.assertEqual(shared_kernel_cache_dir(warp_version='1.18.0', newton_version='1.7.0', environ=environ),
                         (self.tmp/'override').resolve()/'warp-1.18.0_newton-1.7.0')

    def test_root_must_be_absolute_and_outside_a_checkout(self):
        with self.assertRaises(ValueError):
            kernel_cache_root({KERNEL_CACHE_ROOT_ENV: 'relative/cache'})
        with self.assertRaises(ValueError):
            kernel_cache_root({KERNEL_CACHE_ROOT_ENV: str(ROOT/'build'/'kernels')})

    def test_seed_copies_the_read_only_cache_into_the_own_one(self):
        """An agent's processes read the shared cache (ARS_KERNEL_CACHE_SEED) and compile into their own: finished
        modules are copied once, Warp's unfinished builds are not, a module already there is never overwritten."""
        shared, own = self.tmp/'shared', self.tmp/'own'
        versioned = shared/kernel_cache_key('1.18.0', '1.7.0')/'1.18.0'
        (versioned/'wp_a_1f').mkdir(parents=True)
        (versioned/'wp_a_1f'/'a.o').write_bytes(b'shared')
        (versioned/'wp_b_2e_p12_t34').mkdir()
        environ = {KERNEL_CACHE_ROOT_ENV: str(own), KERNEL_CACHE_SEED_ENV: str(shared)}
        target = shared_kernel_cache_dir(warp_version='1.18.0', newton_version='1.7.0', environ=environ)/'1.18.0'
        self.assertEqual(seed_kernel_cache(target, environ), 1)
        self.assertEqual([p.name for p in target.iterdir()], ['wp_a_1f'])
        (target/'wp_a_1f'/'a.o').write_bytes(b'own')
        self.assertEqual((seed_kernel_cache(target, environ), seed_kernel_cache(target, {KERNEL_CACHE_ROOT_ENV: str(own)})), (0, 0))
        self.assertEqual(((target/'wp_a_1f'/'a.o').read_bytes(), (versioned/'wp_a_1f'/'a.o').read_bytes()), (b'own', b'shared'))

    def test_key_names_dependency_generation_and_rejects_path_syntax(self):
        self.assertEqual(kernel_cache_key('1.18.0', '1.7.0.dev1'), 'warp-1.18.0_newton-1.7.0.dev1')
        for bad in ('', '../x', 'a/b', 'a\\b', None):
            with self.assertRaises(ValueError):
                kernel_cache_key(bad, '1.7.0')

    def test_scene_build_uses_the_cache_root_unless_the_switch_is_on(self):
        import newton
        import warp as wp
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        for name in ('kernel_cache_dir', 'enable_backward'):
            self.addCleanup(setattr, wp.config, name, getattr(wp.config, name))
        config, _ = load_project(ROOT/'tests/fixtures/drop.json')
        cache, shared = (self.tmp/'cache').resolve(), (self.tmp/'shared').resolve()

        class Built(Exception):
            """The build reached its first model step: Warp is set up."""

        def kernel_directory(switch):
            environ = {SHARED_KERNEL_CACHE_ENV: switch, KERNEL_CACHE_ROOT_ENV: str(shared), KERNEL_CACHE_SEED_ENV: ''}
            with patch.dict(os.environ, environ), patch.object(newton, 'ModelBuilder', side_effect=Built):
                with self.assertRaises(Built):
                    compile_scene(config, device='cpu', use_cuda_graph=False, cache=cache)
            return Path(wp.config.kernel_cache_dir)
        self.assertEqual(kernel_directory('0'), cache/'warp'/dependency_version('warp-lang', wp.config.version))
        self.assertIn(shared, kernel_directory('1').parents)

    def test_launch_record_mirrors_the_runtime_rule(self):
        tool = load_launch_tool()
        dependencies = {'worker': {'packages': ['newton-1.7.0.dist-info', 'numpy-2.3.0.dist-info', 'warp_lang-1.18.0.dist-info']},
                        'server': {'packages': ['aiohttp-3.12.0.dist-info']}}
        record, dirs = tool.kernel_cache_record({}, dependencies)
        self.assertEqual(record, {'mode': 'per-cache-root', 'env': None, 'root': None})
        self.assertEqual(dirs, {})
        self.assertEqual(tool.kernel_cache_record({SHARED_KERNEL_CACHE_ENV: '0'}, dependencies)[0]['mode'], 'per-cache-root')
        environ = {SHARED_KERNEL_CACHE_ENV: '1', KERNEL_CACHE_ROOT_ENV: str(self.tmp/'shared'), 'LOCALAPPDATA': str(self.tmp)}
        record, dirs = tool.kernel_cache_record(environ, dependencies)
        self.assertEqual(record, {'mode': 'shared', 'env': '1', 'root': str((self.tmp/'shared').resolve())})
        self.assertEqual(dirs, {'worker': str(shared_kernel_cache_dir(warp_version='1.18.0', newton_version='1.7.0', environ=environ))})
        default = tool.kernel_cache_record({SHARED_KERNEL_CACHE_ENV: '1', 'ARS_ARTIFACT_ROOT': str(self.tmp)}, dependencies)[0]
        self.assertEqual(default['root'], str(kernel_cache_root({'ARS_ARTIFACT_ROOT': str(self.tmp)})))
        for bad in ({SHARED_KERNEL_CACHE_ENV: 'yes'}, {SHARED_KERNEL_CACHE_ENV: '1', KERNEL_CACHE_ROOT_ENV: 'relative'},
                    {SHARED_KERNEL_CACHE_ENV: '1', KERNEL_CACHE_ROOT_ENV: str(ROOT/'kernels')}):
            with self.assertRaises(tool.Failure) as caught:
                tool.kernel_cache_record(bad, dependencies)
            self.assertEqual(caught.exception.code, 1)


if __name__ == '__main__':
    unittest.main()
