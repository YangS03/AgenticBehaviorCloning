"""Windows driver lifetime before Warp initialization (no GPU required)."""
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from ars.world.scene import engine


class WarpDriverLifetime(unittest.TestCase):
    def test_driver_libraries_are_retained_before_init_without_changing_visibility(self):
        driver, helper = Mock(), Mock()
        kernel32 = Mock()
        kernel32.GetModuleHandleW.return_value = 123
        def module_path(module, path, size):
            path.value = str(Path('driver') / 'nvcuda64.dll')
            return len(path.value)
        kernel32.GetModuleFileNameW.side_effect = module_path
        def load(name, **kwargs):
            return {'nvcuda.dll': driver, 'kernel32': kernel32,
                    str(Path('driver') / 'nvdxgdmal64.dll'): helper}[name]
        events = []
        def init():
            self.assertEqual(engine._cuda_libraries, [driver, helper])
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '-1')
            events.append('init')
        warp = SimpleNamespace(config=SimpleNamespace(kernel_cache_dir=None), init=init)
        with patch.object(engine.sys, 'platform', 'win32'), patch.object(engine, '_cuda_libraries', None), \
             patch('ctypes.WinDLL', side_effect=load, create=True) as dll, patch.object(Path, 'is_file', return_value=True), \
             patch.object(engine, 'compile_forward_only'), \
             patch.dict(os.environ, CUDA_VISIBLE_DEVICES='-1', ARS_SHARED_KERNEL_CACHE='0', ARS_ADAPTIVE_BLOCK_DIM='0'), \
             patch.dict('sys.modules', {'warp': warp, 'newton': SimpleNamespace(),
                                       'ars.world.physics.core.execution.execution': SimpleNamespace(device_lock=threading.RLock())}):
            with engine.warp_initialized('cache'):
                events.append('body')
            with engine.warp_initialized('cache'):
                pass
            self.assertEqual(events, ['init', 'body', 'init'])
            self.assertEqual(dll.call_count, 3)
            driver.cuDriverGetVersion.assert_called_once()


if __name__ == '__main__':
    unittest.main()
