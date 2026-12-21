import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

from ars.world.render.nyx import nyx_device


class NyxDeviceTests(unittest.TestCase):
    def test_select_adapter_by_uuid(self):
        first, second, missing = (UUID(int=i) for i in (1, 2, 3))
        with patch.object(nyx_device, '_vulkan_uuids', return_value=[first, second]):
            self.assertEqual(nyx_device.select_adapter(f'GPU-{second}'), 1)
            with self.assertRaises(RuntimeError) as error:
                nyx_device.select_adapter(str(missing))
            self.assertEqual(str(error.exception), f'NYX_GPU_UUID_MISMATCH: CUDA={missing}, Vulkan=[{first}, {second}]')

    @unittest.skipIf(os.name == 'nt', 'the Windows driver does not use these directories')
    def test_the_driver_gets_a_directory_for_its_compiled_shaders(self):
        path = '__GL_SHADER_DISK_CACHE_PATH'
        with tempfile.TemporaryDirectory(prefix='nyx-shader-cache-') as directory:
            root = Path(directory)
            (root / 'file').touch()  # nothing can be created below a file, as in a missing or read-only home
            own = dict(ARS_CACHE_ROOT=str(root / 'ars'))
            for environ, used in ((dict(XDG_CACHE_HOME=str(root / 'xdg')), root / 'xdg'),
                                  (dict(HOME=str(root / 'home')), root / 'home/.cache'),
                                  (dict(HOME=str(root / 'file')), None), ({}, None)):
                with self.subTest(environ=environ), patch.dict(os.environ, {**environ, **own}, clear=True):
                    nyx_device.driver_shader_cache()
                    self.assertEqual(os.environ.get(path), None if used else str(root / 'ars/vulkan-driver'))
                    self.assertTrue((used or root / 'ars/vulkan-driver').is_dir())
            with patch.dict(os.environ, {path: str(root / 'chosen'), **own}, clear=True):
                nyx_device.driver_shader_cache()
                self.assertEqual(os.environ[path], str(root / 'chosen'))
                self.assertTrue((root / 'chosen').is_dir())
