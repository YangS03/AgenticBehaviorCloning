"""Render an asymmetric GLB in all six labelled catalogue views."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/asset_library'))
from preview import sheet


@unittest.skipUnless(os.environ.get('ARS_TEST_BLENDER'), 'requires the library Blender')
class CataloguePreview(unittest.TestCase):
    def test_six_labelled_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'box.glb'
            trimesh.creation.box(extents=(.1,.2,.3)).export(source)
            png = sheet(source, os.environ['ARS_TEST_BLENDER'])
            with Image.open(png) as im:
                self.assertEqual(im.size, (768,512))
                self.assertEqual(im.info['views'].split(','), ['Front','Back','Left','Right','Top','Three-quarter'])
                names = ['Front','Back','Left','Right','Top','Three-quarter']
                for i,name in enumerate(names):
                    x,y = i%3*256,i//3*256
                    label = Image.new('RGB', (256,19), '#202329')
                    ImageDraw.Draw(label).text((6,2), name+'   Up +Z / Front -Y', fill='white')
                    self.assertEqual(im.crop((x,y,x+256,y+19)).tobytes(), label.tobytes())
                    self.assertGreater(len(im.crop((x+52,y+40,x+204,y+216)).getcolors(65536)), 2)
            stamp = png.stat().st_mtime_ns
            sheet(source, os.environ['ARS_TEST_BLENDER'])
            self.assertEqual(png.stat().st_mtime_ns, stamp)
