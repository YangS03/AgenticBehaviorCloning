"""The README picture of the capability tree is drawn from the shipped tree; every picture carries the shipped font."""
import base64
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = 'capability-tree.svg'


class CapabilityTreeFigureTest(unittest.TestCase):
    def test_picture_matches_tree(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT / 'tools/dev/capability_tree_svg.py'),
                            str(ROOT / 'content/capabilities/tree'), out], check=True)
            self.assertEqual((Path(out) / NAME).read_text('utf-8'), (ROOT / 'docs/images' / NAME).read_text('utf-8'),
                             f'{NAME} is out of date: run tools/dev/capability_tree_svg.py')

    def test_pictures_embed_the_shipped_font(self):
        """GitHub shows an SVG as an image, which loads no outside font: each picture embeds docs/images/fonts."""
        fonts = [base64.b64encode(path.read_bytes()).decode() for path in sorted((ROOT / 'docs/images/fonts').glob('*.woff2'))]
        self.assertEqual(len(fonts), 2)
        pictures = sorted((ROOT / 'docs/images').glob('*.svg')) + sorted((ROOT / 'docs/architecture').rglob('*.svg'))
        self.assertGreaterEqual(len(pictures), 7)
        for picture in pictures:
            text = picture.read_text('utf-8')
            self.assertTrue(all(font in text for font in fonts), f'{picture.name} does not embed the fonts of docs/images/fonts')
            self.assertIn('"Diagram Mono", ui-monospace, monospace', text, picture.name)


if __name__ == '__main__':
    unittest.main()
