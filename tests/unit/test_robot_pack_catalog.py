"""docs/robots/catalog.json: every whole pack has a robot-index row or a not_provisionable reason (the generated
CATALOG.md check prepares every pack: integration/test_pack_catalog)."""
import json
from pathlib import Path
import unittest
from ars.world.robots.library.catalog import CATALOG_META, index_coverage

REPO = Path(__file__).resolve().parents[2]


class RobotPackCatalogTests(unittest.TestCase):
    def test_whole_packs_have_index_rows_or_reasons(self):
        library, meta = REPO / 'content/robots', json.loads((REPO / CATALOG_META).read_text(encoding='utf-8'))
        covered = index_coverage(library, meta)
        whole = next(n for n in sorted(covered) if meta[n]['kind'] == 'whole robot')
        reasoned = next(n for n in sorted(meta) if 'not_provisionable' in meta[n] and meta[n]['kind'] == 'whole robot')
        for name, change, message in [
                (reasoned, lambda e: e.pop('not_provisionable'), f'{reasoned}: whole robot pack without a robot-index row'),
                (whole, lambda e: e.update(not_provisionable=dict(reason='unvalidated', detail='x')), f'{whole}: index row'),
                (reasoned, lambda e: e['not_provisionable'].update(reason='later'), f'{reasoned}: not_provisionable needs reason'),
                (reasoned, lambda e: e['not_provisionable'].update(detail=' '), f'{reasoned}: not_provisionable needs reason')]:
            broken = json.loads(json.dumps(meta))
            change(broken[name])
            with self.subTest(name=name, message=message), self.assertRaisesRegex(ValueError, message):
                index_coverage(library, broken)
        broken = json.loads(json.dumps(meta))
        del broken[whole]
        with self.assertRaisesRegex(ValueError, f'pack {whole} is not in'):
            index_coverage(library, broken)

if __name__ == '__main__':
    unittest.main()
