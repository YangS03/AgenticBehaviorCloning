"""ars_docs_read: the calling workflow's instruction docs (refs/*.md and flow texts), each returned whole.

The driver renders them for the session's profile (ars.agent_workflows_verified.assemble: feature blocks resolved, an
index of the readable names) and names the directory in the editor's environment (docs_index.ENV); the tool
reads only the names that index lists (ars.base.contracts.agent.docs_index). The rendered files are the ones a shell would
see, so the agent reads the same text either way. A .md link that ars_capability_get shows in a node's use/see/limits_cost
groups (`path.md#anchor`, a repo doc section: binds.docs, link_groups, known-gap docs) is read too: that section, from the checkout the
tree belongs to. Each call adds a `docs_read` receipt (names and bytes) to the session log (tools.jsonl)."""
import json
import os
from pathlib import Path

from ars.base.contracts.agent import docs_index

from ..session.common import ToolError, obj
from ..session.session_log import CALL_RECORD

DOCS_TOOLS = {
    'ars_docs_read': (
        f'Read docs of your instructions (refs/*.md and flow texts) whole; several names per call, up to '
        f'{docs_index.CALL_BYTES // 1000} KB. No names: list them. Call it alone in its own exec cell and print the '
        'whole result.',
        obj({'names': {'type': 'array', 'items': {'type': 'string'}, 'description': 'paths as linked, e.g. refs/scene.md, '
                       "or a .md link of ars_capability_get (path.md#section: that section)"}})),
}
DOCS_FIELDS = {'docs': 'docs', 'call_bytes': 'meta'}


def bound_docs():
    """{doc link: its file} over the capability tree's nodes (the shard files, read as JSON lines): the .md links an
    agent's ars_capability_get shows (knowledge/card.py): binds.docs and the use/see/limits_cost link_groups, each
    also as its English edition `<name>.en.md` when that exists. Known-gap docs (docs/known-gaps/, which the cards
    show for KG ids) are read by `known_gap`."""
    from .knowledge import capability_root
    tree = capability_root()
    repo = tree.parents[1]
    out = {}
    for shard in sorted((tree / 'tree').glob('*.jsonl')):
        for line in shard.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            node = json.loads(line)
            groups = node.get('link_groups') if isinstance(node.get('link_groups'), dict) else {}
            specs = list((node.get('binds') or {}).get('docs', ())) + [
                s for g in ('use', 'see', 'limits_cost') for s in (groups.get(g) or {}).get('links') or ()]
            for spec in specs:
                path, _, anchor = str(spec).partition('#')
                if path.endswith('.md'):
                    out[spec] = repo / path
                    en = path[:-3] + '.en.md'
                    if (repo / en).is_file():
                        out[en] = out[f'{en}#{anchor}' if anchor else en] = repo / en
    return out


def known_gap(name):
    """The file of a known-gap doc link (docs/known-gaps/<slug>.md, as cards show KG ids), else None."""
    from .knowledge import capability_root
    path, _, _ = name.partition('#')
    folder = capability_root().parents[1] / 'docs' / 'known-gaps'
    file = folder.parent.parent / path
    return file if path.startswith('docs/known-gaps/') and path.endswith('.md') and file.parent == folder \
        and file.is_file() else None


class DocsTools:
    """Mixin of ArsTools: needs nothing from the editor."""

    async def ars_docs_read(self, names=()):
        root = os.environ.get(docs_index.ENV)
        valid = docs_index.indexed(root) if root else []
        if not names:
            if not valid:
                raise ToolError('ars_docs_read: this session has no instruction docs')
            described = docs_index.descriptions(root)
            return {'docs': [{'name': n, **({'description': described[n]} if n in described else
                                            {'title': docs_index.title(root, n)}), 'bytes': b}
                             for n, b in docs_index.sizes(root, valid).items()],
                    'call_bytes': docs_index.CALL_BYTES}
        wanted = list(dict.fromkeys(docs_index.split(n) for n in names))
        bound = bound_docs() if any(n not in valid for n, _ in wanted) else {}
        docs, unknown = [], []
        for name, anchor in wanted:  # an indexed doc (whole or one #section), else a section the tree binds
            full = f'{name}#{anchor}' if anchor else name
            if name in valid:
                text = (Path(root) / name).read_text(encoding='utf-8')
                if anchor and docs_index.text_section(text, anchor) is None:
                    raise ToolError(f'ars_docs_read: {name} has no section #{anchor}; its sections: '
                                    + ', '.join(docs_index.anchors(text)))
                docs.append(docs_index.entry(root, name, anchor))
            elif full in bound and Path(bound[full]).is_file() and (doc := docs_index.section(bound[full], full)):
                docs.append(doc)
            elif (gap := known_gap(full)) and (doc := docs_index.section(gap, full)):
                docs.append(doc)
            else:
                unknown.append(full)
        if unknown:
            listed = ', '.join(valid) or 'none (this session has no instruction docs)'
            raise ToolError(f'ars_docs_read: unknown {unknown}; the docs are: {listed}, and the sections capability '
                            'cards link (ars_capability_get use/see/limits_cost, as written there)')
        size = docs_index.serialized({'docs': docs})
        if size > docs_index.CALL_BYTES and len(docs) > 1:
            split = ' then '.join(str(c) for c in docs_index.calls({d['name']: docs_index.serialized(d) for d in docs}))
            raise ToolError(f'ars_docs_read: {size} bytes is over {docs_index.CALL_BYTES} per call; call with {split}')
        record = CALL_RECORD.get()
        if record is not None:
            record['receipts'].append({'docs_read': [{'name': d['name'], 'bytes': d['bytes']} for d in docs]})
        return {'docs': docs}
