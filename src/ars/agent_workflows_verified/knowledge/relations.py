"""Typed edges between capability-tree nodes, witnessed limits, and the tree lint (README "Relations and witnesses").

A node stores each edge once, on its source: `relations: [{type, to, when}]`. `when` names task features only (when
the edge applies), never a verdict. The index projects the other direction: a symmetric type (composes_with,
alternative, boundary) reads the same from both ends; a directed one reads as its inverse from the target
(requires / required_by, scored_by / scores, superseded_by / supersedes). `ars_capability_get` returns the generated
`related` block (relations.related), so advice about neighbours is never written as prose inside a node.

A limit is `{en, witness?: [...]}`: a witness is the deciding code (`module:Symbol`), a test file that checks it
(`tests/...py`), or an open known gap (`KG-...`, docs/known-gaps/index.json). A limit without one reads as
unverified. `lint` is what `ars knowledge check` adds on a capability tree; tests/unit/test_capability_tree.py runs it
too, with the warning allowlist (<root>/lint-allow.json) and the unverified-limit ratchet."""
import json
import re
from pathlib import Path

from ars.agent_workflows_verified.knowledge import links

TYPES = ('composes_with', 'alternative', 'boundary', 'requires', 'scored_by', 'superseded_by')
SYMMETRIC = ('composes_with', 'alternative', 'boundary')
INVERSE = {'requires': 'required_by', 'scored_by': 'scores', 'superseded_by': 'supersedes'}
WHEN_CHARS = 80
PER_TYPE = 5  # related entries per type in a get reply
ALLOW_FILE = 'lint-allow.json'
GAPS_FILE = 'docs/known-gaps/index.json'
PROSE = ('statement', 'note', 'summary', 'split', 'example', 'cost', 'how_simulated', 'how_to_use',
         'needs')  # prose fields a node id may appear in
_ID = re.compile(r'(?<![\w.\-–])(\d+(?:\.\d+)+)(?![\w.]*\d)')
_UNIT = re.compile(r'\s*(?:%|[-–]\s*\d|x\b|(?:mm|cm|m|km|ml|mL|l|L|s|ms|kg|g|N|Hz|deg|nit|nits|px|MB|GB)\b)')
_VERSION = re.compile(r'(?:MuJoCo|Newton|Python|Warp|Blender|CUDA|version|v)\s*$', re.IGNORECASE)
_RANGE_BEFORE = re.compile(r'\d\s*[-–]\s*$')
_GAP = re.compile(r'\bKG-[A-Z]+-\d+\b')
# Comparative or temporal wording: a node states what it is and does; how it compares with a neighbour is an edge.
VERDICT = re.compile(r"\b(usually enough|is enough|enough for|cheapest|cheaper|prefer\w*|better|instead|only when|"
                     r"use (?:it|them|one|a|an|the|[a-z_]+) (?:for|only|when|instead)|for now|not yet|yet|"
                     r"currently|at the moment|for the moment)\b", re.IGNORECASE)


def limits(node):
    """The node's limits as [{en, witness: [...]}] (a plain string, old or new, has no witness)."""
    raw = node.get('limits')
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    out = []
    for it in items:
        if isinstance(it, str):
            out.append({'en': it, 'witness': []})
        elif isinstance(it, dict):
            out.append({'en': it.get('en', ''), 'witness': list(it.get('witness') or ())})
    return out


def edges(node):
    return [e for e in node.get('relations') or () if isinstance(e, dict)]


def witness_kind(spec):
    return links.witness_kind(spec)


def read_gaps(repo):
    try:
        doc = json.loads((Path(repo) / GAPS_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    gaps = doc.get('gaps') if isinstance(doc, dict) else doc
    if isinstance(gaps, dict):
        return {k: v for k, v in gaps.items() if isinstance(v, dict)}
    return {g['id']: g for g in gaps or () if isinstance(g, dict) and g.get('id')}


def prose_ids(text, ids):
    """Node ids (of `ids`) cited in a prose text; measures (1.5 ml), ranges (1.5-1.7 m) and versions (MuJoCo 4.1)
    are not citations."""
    out = []
    for m in _ID.finditer(text or ''):
        i = m.group(1)
        if i not in ids:
            continue
        after, before = text[m.end():], text[:m.start()]
        if _UNIT.match(after) or _VERSION.search(before) or _RANGE_BEFORE.search(before):
            continue
        out.append(i)
    return out


def texts(node):
    """(field, text) of every prose text of a node, limit texts and edge `when`s included."""
    out = []
    for f in PROSE:
        v = node.get(f)
        if isinstance(v, dict):
            out += [(f, t) for t in v.values() if isinstance(t, str)]
        elif isinstance(v, str):
            out.append((f, v))
    out += [('limits', it['en']) for it in limits(node)]
    out += [('relations', e.get('when') or '') for e in edges(node)]
    out += [('errors', e.get(k) or '') for e in node.get('errors') or () if isinstance(e, dict)
            for k in ('cause', 'fix')]
    return out


def _related(a, b):
    return a == b or a.startswith(b + '.') or b.startswith(a + '.')


def lint(nodes, repo=None, allow=None):
    """(problems, warnings) of a capability tree. Problems fail `ars knowledge check`: a string `limits`, a malformed,
    dangling, self, duplicate or doubly stored edge, an edge to a test point, a `when` over WHEN_CHARS, a node id in prose without an edge
    either way (ancestors and descendants need none), a witness that does not resolve or names a fixed gap, a fixed
    gap cited in prose. Warnings: comparative or temporal wording (VERDICT) not in `allow` ({node id: [phrases]})."""
    repo = repo or links.repo_root()
    by_id = {n['id']: n for n in nodes}
    gaps = read_gaps(repo)
    allow = allow or {}
    problems, warnings = [], []
    linked = set()
    for n in nodes:
        for e in edges(n):
            linked.add((n['id'], e.get('to')))
            linked.add((e.get('to'), n['id']))
    for n in nodes:
        i = n['id']
        if isinstance(n.get('limits'), str):
            problems.append(f'{i}: limits is a string; it is a list of {{en, witness}}')
        elif 'limits' in n and not isinstance(n['limits'], list):
            problems.append(f'{i}: limits is a list of {{en, witness}}')
        seen = set()
        for e in edges(n):
            t, to, when = e.get('type'), e.get('to'), e.get('when', '')
            if t not in TYPES:
                problems.append(f'{i}: relation type {t!r} not in {list(TYPES)}')
            if to not in by_id:
                problems.append(f'{i}: relation {t} to {to!r}: no such node')
            elif by_id[to].get('kind') == 'testpoint':
                problems.append(f'{i}: relation {t} to {to}: a test point is never a relation target')
            if to == i:
                problems.append(f'{i}: relation {t} to itself')
            if (t, to) in seen:
                problems.append(f'{i}: relation {t} to {to} stored twice')
            seen.add((t, to))
            if t in SYMMETRIC and to in by_id and any(r.get('type') == t and r.get('to') == i for r in edges(by_id[to])):
                if i < to:  # report a pair once
                    problems.append(f'{i}: symmetric relation {t} with {to} stored on both nodes (store it once)')
            if not isinstance(when, str) or len(when) > WHEN_CHARS:
                problems.append(f'{i}: relation {t} to {to}: when is a string of at most {WHEN_CHARS} characters')
            if set(e) - {'type', 'to', 'when'}:
                problems.append(f'{i}: relation keys are type, to, when')
        for it in limits(n):
            if not it['en'].strip():
                problems.append(f'{i}: a limit has no text')
            for w in it['witness']:
                kind = witness_kind(w)
                if kind == 'gap':
                    g = gaps.get(w)
                    if g is None:
                        problems.append(f'{i}: witness {w}: no such known gap')
                    elif g.get('status') == 'fixed-in':
                        problems.append(f'{i}: witness {w} is fixed ({g.get("fixed_in", "fixed-in")}): the limit is gone')
                elif kind is None or not links.spans(repo, kind, w):
                    problems.append(f'{i}: witness {w} does not resolve')
        for field, text in texts(n):
            for c in prose_ids(text, by_id):
                if c != i and not _related(i, c) and (i, c) not in linked:
                    problems.append(f'{i}: {field} cites {c} without a relation either way')
            for g in _GAP.findall(text):
                if gaps.get(g, {}).get('status') == 'fixed-in':
                    problems.append(f'{i}: {field} cites {g}, which is fixed')
            for m in VERDICT.finditer(text):
                phrase = m.group(0).lower()
                if phrase not in [p.lower() for p in allow.get(i, ())]:
                    warnings.append(f'{i}: {field}: {phrase!r} in {text[:60]!r}: state what the node does; a '
                                    'comparison is a relation')
    return problems, warnings


def read_allow(root):
    """{node id: [phrases]} from <root>/lint-allow.json."""
    try:
        doc = json.loads((Path(root) / ALLOW_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {r['node']: r.get('phrases', []) for r in doc.get('allow', []) if isinstance(r, dict) and r.get('node')}


def unverified(nodes):
    """['id: limit'] of the limits without a witness (the ratchet in test_capability_tree counts these down)."""
    return [f"{n['id']}: {it['en']}" for n in nodes for it in limits(n) if not it['witness']]


SUFFIXES = ('ings', 'ing', 'ers', 'er', 'ed', 'es', 's', 'e')


def stem(word):
    """A rough English stem for the loose pass (the full-text index itself uses FTS5's porter): wiping, wiped,
    wipes and wipe share one."""
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[:-len(suf)]
    return word


def _usable(index, node_id):
    """A capability is offered as usable when it (or, for a test point, its capability) binds a test."""
    while node_id:
        try:
            n = index.node(node_id)
        except KeyError:
            return False
        if n.get('kind') == 'leaf' or 'binds' in n:
            return bool((n.get('binds') or {}).get('tests'))
        node_id = node_id.rpartition('.')[0]
    return False


def related(index, node_id, *, brief=False, per_type=PER_TYPE):
    """The node's edges read from its side: its own (as stored) and the projections of the edges other nodes store
    toward it (a symmetric type as is, a directed one as its inverse), at most `per_type` per type. Each entry is
    {id, type, when, title, limits [{en, witness: witnessed|unverified}], usage, usable}; `brief` gives {id, type}
    only (search hits). Endpoints that do not exist are skipped (`ars knowledge check` reports them)."""
    conn = index.conn
    rows = [(t, dst, cond) for t, dst, cond in conn.execute(
        'SELECT type, dst, cond FROM relations WHERE src=? ORDER BY rowid', (node_id,))]
    rows += [(t if t in SYMMETRIC else INVERSE.get(t, t), src, cond) for t, src, cond in conn.execute(
        'SELECT type, src, cond FROM relations WHERE dst=? ORDER BY rowid', (node_id,))]
    out, count, seen = [], {}, set()
    for t, other, cond in rows:
        if (t, other) in seen or count.get(t, 0) >= per_type:
            continue
        try:
            n = index.node(other)
        except KeyError:
            continue
        seen.add((t, other))
        count[t] = count.get(t, 0) + 1
        if brief:
            out.append({'id': other, 'type': t})
            continue
        out.append({'id': other, 'type': t, 'when': cond, 'title': n['title'],
                    'limits': [{'en': it['en'], 'witness': 'witnessed' if it['witness'] else 'unverified'}
                               for it in limits(n)],
                    'usage': n.get('usage', {}), 'usable': _usable(index, other)})
    return out


def retarget(nodes, ids, plan):
    """Edges follow their endpoints when kx.relocate renumbers (`ids`: old id -> new id, an absorbed node -> its
    absorber); edges that would point at their own node are dropped. The plan's new nodes and nodes whose relations
    its edit sets already use new ids and are left as written. Returns the node list."""
    written = {n['id'] for n in plan.get('new') or []}
    written |= {j for j, e in (plan.get('edit') or {}).items() if 'relations' in e}
    for j, n in nodes.items():
        if n.get('relations') and j not in written:
            n['relations'] = [dict(e, to=ids.get(e.get('to'), e.get('to'))) for e in n['relations']
                              if ids.get(e.get('to'), e.get('to')) != j]
    return list(nodes.values())
