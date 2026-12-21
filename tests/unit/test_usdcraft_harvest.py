"""USDCraft catalogue paths and verified per-file resume, without a network."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/asset_library'))
from harvest import transfer, usdcraft_packages


class USDCraftHarvest(unittest.TestCase):
    def test_manifest_and_resume(self):
        data = b'physics layer'
        sha = hashlib.sha256(data).hexdigest()
        manifest = io.StringIO(f'path,title,physx_sha256\r\nrigid/oven,"Oven, small",{sha}\r\n')
        row = usdcraft_packages(manifest)['rigid/oven']
        self.assertEqual(row['title'], 'Oven, small')
        file = dict(size=len(data), sha256=row['physx_sha256'], url='https://example.invalid/model.usdc')
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'model.usdc'
            dest.with_suffix('.usdc.part').write_bytes(data[:4])
            response = io.BytesIO(data[4:])
            response.getcode = lambda: 206
            response.headers = {'Content-Range': f'bytes 4-{len(data)-1}/{len(data)}'}
            with patch('harvest.get', return_value=response) as download:
                transfer(file, dest)
                transfer(file, dest)
                download.assert_called_once_with(file['url'], False, {'Range': 'bytes=4-'})
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                transfer(dict(file, sha256='0' * 64), dest)
            dest.chmod(0o644)
