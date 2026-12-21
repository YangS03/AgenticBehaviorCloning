"""Exercise a verified SimReady harvest archive on the library host."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

LIB=Path(__file__).resolve().parents[2]/'tools/asset_library'


@unittest.skipUnless(os.getenv('ARS_TEST_SIMREADY_PACKAGE'),'requires a completed SimReady harvest package')
class ArchiveProcessing(unittest.TestCase):
    def test_archive_matches_loose_copy(self):
        sys.path.insert(0,str(LIB))
        from packages import open_package
        source=Path(os.environ.get('ARS_ASSET_LIBRARY_ROOT', 'assets'))/'simready'
        key=os.environ['ARS_TEST_SIMREADY_PACKAGE']
        cache=open_package(source,key)
        self.assertEqual(cache,open_package(source,key))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            loose=root/'loose'
            shutil.copytree(cache,loose)
            entry=next(p.relative_to(loose) for p in sorted((loose/'simready_usd').glob('*')) if p.suffix in ('.usd','.usda','.usdc'))
            receipts=[]
            for name,args in [('cached',[str(entry),'--package',str(source),key]),('loose',[str(loose/entry)])]:
                out=root/('processed-'+name)
                subprocess.run([sys.executable,'-I','-B',str(LIB/'run.py'),'process',*args,'--out',str(out),'--blender',os.environ['ARS_TEST_BLENDER']],stdout=subprocess.DEVNULL,check=True)
                data=json.loads((out/'processing.json').read_text())
                self.assertIn(data['status'],('converted','deviation_pending_render'))
                self.assertTrue(data['collision_coverage'])
                receipts.append((data['status'],data['collision_coverage']))
            self.assertEqual(*receipts)

