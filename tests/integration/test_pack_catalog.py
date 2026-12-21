"""docs/robots/CATALOG.md is the committed output of `ars robots catalog --write docs/robots/CATALOG.md` (moved from unit,
gate audit D9: it prepares every pack); selected when a pack, docs/robots/catalog.json or the catalog code changes."""
from pathlib import Path
import tempfile
import unittest
from ars.world.robots.library.catalog import pack_catalog, render_catalog

REPO = Path(__file__).resolve().parents[2]


class PackCatalogTests(unittest.TestCase):
    def test_committed_catalog_is_generated(self):
        with tempfile.TemporaryDirectory() as cache:
            expected = render_catalog(pack_catalog(REPO, Path(cache)))
        committed = (REPO / 'docs/robots/CATALOG.md').read_text(encoding='utf-8').replace('\r\n', '\n')
        self.assertEqual(committed, expected, 'regenerate: ars robots catalog --write docs/robots/CATALOG.md')


if __name__ == '__main__':
    unittest.main()
