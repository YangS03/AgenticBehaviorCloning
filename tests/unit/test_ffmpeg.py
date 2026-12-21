import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.base.process.ffmpeg import resolve_ffmpeg


class FfmpegTests(unittest.TestCase):
    def test_lookup_order_and_missing_executable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
            bindir = root / ('Library/bin' if os.name == 'nt' else 'bin')
            package = root / 'imageio_ffmpeg'
            paths = [root / 'override' / name, root / 'path' / name, bindir / name,
                     package / 'binaries' / ('ffmpeg-bundled.exe' if os.name == 'nt' else 'ffmpeg-bundled')]
            for path in paths:
                path.parent.mkdir(parents=True)
                path.touch()
                path.chmod(0o755)

            env = {'ARS_FFMPEG': str(paths[0]), 'PATH': str(paths[1].parent)}
            with patch.dict(os.environ, env), patch('sys.prefix', tmp), patch(
                'ars.base.process.ffmpeg.find_spec', return_value=SimpleNamespace(origin=package / '__init__.py')
            ):
                for path in paths:
                    self.assertEqual(resolve_ffmpeg(), str(path))
                    path.unlink()
                with self.assertRaisesRegex(FileNotFoundError, 'Set ARS_FFMPEG'):
                    resolve_ffmpeg()
