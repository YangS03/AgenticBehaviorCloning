"""Report agent text overruns using the same catalogues, profiles and limits as the unit checks."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile

from ars.agent_workflows_verified import blocks
from ars.agent_workflows_verified.knowledge import card, index
from ars.base.contracts.agent import docs_index
from ars.front.agent_terminal.tools.docs import DocsTools

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests/unit'))
import test_agent_docs_read as docs
import test_capability_card as cards
import test_capability_tree as tree
import test_tool_schema_budget as schema
sys.path.pop(0)


def report():
    rows = schema.tool_sizes()
    problems = blocks.lint(rows=rows)
    nodes = tree.nodes()
    problems += card.format_problems(nodes, rows=rows)
    for node in nodes:
        rows.extend(tree.node_sizes(node))
    rows.append(tree.overview_size())
    with tempfile.TemporaryDirectory() as tmp:
        with index.open_index(tree.TREE, path=Path(tmp) / 'cap.sqlite') as idx:
            rows.append(cards.card_size(card.card(idx, '3.2.2.2')))
        root = Path(tmp) / 'agent'
        docs.session.Session('video-human-single').start(root, **docs.START)
        refs = [n for n in docs_index.indexed(root) if n.startswith('refs/')]
        for name, size in docs_index.entry_sizes(root, refs).items():
            blocks.measure(name, size + docs_index.WRAP, docs_index.CALL_BYTES, rows)
    tools = DocsTools()
    for spec in sorted({d for n in nodes for d in (n.get('binds') or {}).get('docs', ())}):
        doc, = asyncio.run(tools.ars_docs_read([spec]))['docs']
        rows.append(tree.doc_size(doc))
    print(json.dumps([r for r in rows if r['overrun']], indent=2))
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['report'])
    parser.parse_args()
    sys.exit(report())
