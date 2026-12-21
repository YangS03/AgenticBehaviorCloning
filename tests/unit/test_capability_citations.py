"""Citations of capability-tree nodes from outside the tree (knowledge/citations.py, README "Node card and link groups"):
every doc, example, test and code line that cites a node names an id the tree still has."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified.knowledge import store

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / 'content' / 'capabilities'


class CitationTest(unittest.TestCase):
    """Citations of capability nodes from outside the tree (docs, examples, tests, code) name ids the tree still has;
    `ars tree check` fails on one that no longer exists and names the id moves.jsonl forwards it to."""

    def test_checkout_cites_only_current_ids(self):
        from ars.agent_workflows_verified.knowledge import citations
        nodes = store.load(TREE).nodes
        shards = {p.stem for p in (TREE / store.TREE_DIR).glob('*.jsonl')}
        found = citations.scan(ROOT)
        self.assertGreater(len(found), 50)
        self.assertEqual(citations.problems(ROOT, set(nodes), store.read_moves(TREE), shards), [])

    def test_forms_and_dangling_citations(self):
        from ars.agent_workflows_verified.knowledge import citations
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / 'ex').mkdir()
            (repo / 'ex' / 'README.md').write_text(
                '能力树 2.9 和 2.2.10；考点3.6.1.2的；`capabilities:6.4`；zipp 4.1.1；capability 7.7.7.\n'  # fixture tree
                'see content/capabilities/tree/3.3.12.jsonl and content/capabilities/tree/4.1.1.2.jsonl\n'  # fixture tree
                'capabilities 9.1 of the fixture tree\n', encoding='utf-8')
            (repo / 'ex' / 'capabilities.json').write_text('{"capabilities": ["2.2.9", "1.5"]}', encoding='utf-8')
            got = [(r, k, i, w) for r, k, i, w in citations.scan(repo, ['ex/README.md', 'ex/capabilities.json'])]
            self.assertEqual([i for _, _, i, w in got if w == 'node'],
                             ['2.9', '2.2.10', '3.6.1.2', '6.4', '7.7.7', '2.2.9', '1.5'])
            self.assertEqual([i for _, _, i, w in got if w == 'shard'], ['3.3.12', '4.1.1.2'])
            with mock.patch.object(citations, 'files', lambda _repo: ['ex/README.md', 'ex/capabilities.json']):
                ids = {'2.2.9', '2.2.10', '3.6.1.2', '6.4', '2.1.5', '3.3.12', '4.1.1.2'}
                moves = [{'moves': {'2.9': '2.2.9', '1.5': '2.1.5'}}]
                found = '\n'.join(citations.problems(repo, ids, moves, {'3.3.12'}))
        self.assertIn('ex/README.md:1: cites capability node 2.9, which no longer exists; it moved to 2.2.9', found)
        self.assertIn('cites capability node 7.7.7, which no longer exists\n', found + '\n')
        self.assertIn('ex/capabilities.json:1: cites capability node 1.5, which no longer exists; it moved to 2.1.5', found)
        self.assertIn('ex/README.md:2: cites shard 4.1.1.2.jsonl, which does not exist; node 4.1.1.2 is in 4.1.1.jsonl', found)
        self.assertEqual(found.count('\n') + 1, 4)


if __name__ == '__main__':
    unittest.main()
