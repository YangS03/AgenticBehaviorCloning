"""Capability-tree node cards (README "Node format"): what an agent (`ars_capability_get`, `--english`) and a person
(`ars tree view`) read of one node, the same content in both.

Links are grouped by purpose, each group with a one-line `why`:
- `use`: how to author or call it (tools, the doc sections with their full usage, JSON snippets in docs);
- `see`: working examples and videos;
- `limits_cost`: known gaps and cost notes behind its limits;
- `maintainers`: fields, symbols, tests and limit witnesses (for changing the framework); agents get it only with
  details, the viewer folds it.
A node may write `link_groups` ({group: {why?, links?}}); everything else is derived from `binds` (docs/tools -> use,
examples -> see, fields/symbols/tests -> maintainers, docs/known-gaps -> limits_cost) and the limits' witnesses
(KG ids -> limits_cost, code and tests -> maintainers), so nodes without the field read sensibly. A link appears in one
group only. A test point with no use/see links of its own inherits the nearest ancestor's. Optional texts:
`how_to_use` (the tool call or JSON to write) and, on a test point, `param_info` ({param: {unit?, meaning}}) for
its generator `params`. Empty fields, tags, refs, owner, usage counters and related nodes' limits are left out."""
import json
import re
from functools import lru_cache
from pathlib import Path

from ars.agent_workflows_verified.blocks import measure
from ars.agent_workflows_verified.knowledge import links, relations as rel, store
from ars.base.contracts.agent.docs_index import section_span

GROUPS = ('use', 'see', 'limits_cost', 'maintainers')
AGENT_GROUPS = ('use', 'see', 'limits_cost')  # maintainers only with details
INHERITED = ('use', 'see')  # a test point without its own takes the nearest ancestor's
WHY = {
    'use': 'How to author or call it: tools and the doc sections with full usage.',
    'see': 'Working examples to copy or run.',
    'limits_cost': 'Known gaps behind its limits and cost.',
    'maintainers': 'Code and tests that implement it; read them to change the framework, not to use it.',
}
BIND_GROUP = {'docs': 'use', 'tools': 'use', 'examples': 'see', 'fields': 'maintainers', 'symbols': 'maintainers',
              'tests': 'maintainers'}
GAP_DIR = 'docs/known-gaps/'
WHY_CHARS = 120
HOW_CHARS = 300
TESTPOINTS = 20  # test points listed in a card; browse pages the rest
TESTPOINT_BYTES = 1200  # inline leaf summaries; keep run lines whole
ZH_SHARE = 0.15  # a doc section whose non-space characters are this share CJK or more is Chinese-only
_TOOL = re.compile(r'^ars_[a-z0-9_]+$')

# A test point names a dimension task instances vary along (material or property, geometry, target value, ordering);
# the values are task-instance params drawn from ranges or choices with param_info, never written into its text or
# fixed in a Goal (README "The capability tree and the shared core", testpoint). `value_problems` flags both.
_UNIT = r'(?:mm|cm|km|m|kg|mg|g|Nm|N|ms|s|min|Hz|rad|deg|ml|mL|L|°|度|毫米|厘米|米|千克|公斤|克|毫秒|秒|分钟|牛|毫升|升)'
VALUE_TEXT = re.compile(r'百分之|\d[\d.]*\s*(?:[-–~～到至]\s*\d[\d.]*\s*)?(?:%|％|' + _UNIT + r'(?![A-Za-z]))')
BOUNDS = ('lower', 'upper', 'seconds', 'position_tolerance', 'angle_tolerance')
UNIT_PARAM = re.compile(r'_(?:m|mm|n|nm|rad|deg|s|kg|hz)$', re.I)

_GAP = re.compile(r'\bKG-[A-Z]+-\d+\b')

# Every test point says how one instance of it is built (README "Node card and link groups", entry): `entry` =
# {kind, ref, run, goal?, missing?}, its own or inherited from the nearest test-point ancestor.
ENTRY_KINDS = ('generator', 'example', 'test', 'none')
ENTRY_KEYS = ('kind', 'ref', 'run', 'goal', 'missing')
ENTRY_CHARS = 300
PARAMS_RULE = ('a two-number list is a [low, high] range; any other list is a set of choices; <name> in the goal '
               'takes the drawn value of param name')


def spec_kind(spec):
    """'gap' (KG-...), 'tools' (ars_*), 'symbols' (module:attr), 'docs' (a .md path, #anchor optional), 'tests'
    (under tests/) or 'examples' (any other repository path: example folders, videos, scripts)."""
    if links.witness_kind(spec) == 'gap':
        return 'gap'
    if _TOOL.match(spec):
        return 'tools'
    if ':' in spec and '/' not in spec:
        return 'symbols'
    path = spec.partition('#')[0]
    return 'docs' if path.endswith('.md') else 'tests' if path.startswith('tests/') else 'examples'


@lru_cache(maxsize=1)
def _gaps(repo):
    return {k: f'{GAP_DIR}{g["slug"]}.md' for k, g in rel.read_gaps(repo).items() if g.get('slug')}


def gap_doc(spec, repo=None):
    """The known-gap doc of a KG id ('' when the gap index does not list it)."""
    return _gaps(str(repo or links.repo_root())).get(spec, '')


def groups(node):
    """{group: {why, links}} of one node from its own link_groups, binds and limits (no inheritance), in GROUPS order;
    a group without links is left out."""
    own = node.get('link_groups') if isinstance(node.get('link_groups'), dict) else {}
    found = {g: list((own.get(g) or {}).get('links') or ()) for g in GROUPS}
    binds = node.get('binds') or {}
    for kind in links.BINDS:
        for spec in binds.get(kind, ()):
            found['limits_cost' if spec.startswith(GAP_DIR) else BIND_GROUP[kind]].append(spec)
    texts = [it['en'] for it in rel.limits(node)] + [store.text(node.get('cost'))]
    for spec in links.witnesses(node) + [g for t in texts for g in _GAP.findall(t or '')]:
        found['limits_cost' if spec_kind(spec) == 'gap' else 'maintainers'].append(spec)
    out, seen = {}, set()
    for g in GROUPS:
        kept = [s for s in dict.fromkeys(found[g]) if s not in seen]
        seen.update(kept)
        if kept:
            out[g] = {'why': (own.get(g) or {}).get('why') or WHY[g], 'links': kept}
    return out


def inherited_groups(index, node):
    """groups(node), and for a test point the use/see groups it lacks from the nearest ancestor that has them
    (marked `from`)."""
    out = groups(node)
    missing = [g for g in INHERITED if g not in out] if node.get('kind') == 'testpoint' else []
    parent = node.get('parent') or ''
    while missing and parent:
        try:
            up = index.node(parent)
        except KeyError:
            break
        theirs = groups(up)
        for g in list(missing):
            if g in theirs:
                out[g] = dict(theirs[g], **{'from': parent})
                missing.remove(g)
        if up.get('kind') != 'testpoint':
            break
        parent = up.get('parent') or ''
    return {g: out[g] for g in GROUPS if g in out}


@lru_cache(maxsize=512)
def _section(repo, spec):
    path = Path(repo) / spec.partition('#')[0]
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return ''
    anchor = spec.partition('#')[2]
    span = section_span(path, anchor) if anchor else None
    return '\n'.join(text.splitlines()[span[0] - 1:span[1]]) if span else text


def zh_only(spec, repo=None):
    """Whether a doc link's text (its section, or the whole file) is Chinese: ZH_SHARE of its characters are CJK."""
    chars = [c for c in _section(str(repo or links.repo_root()), spec) if not c.isspace()]
    return bool(chars) and sum(1 for c in chars if store.CJK.match(c)) >= ZH_SHARE * len(chars)


def english_doc(spec, repo=None):
    """The English edition of a doc link: `<name>.en.md` beside `<name>.md` (same anchor when it has that
    section), else ''."""
    repo = Path(repo or links.repo_root())
    path, _, anchor = spec.partition('#')
    if not path.endswith('.md') or path.endswith('.en.md'):
        return ''
    en = path[:-3] + '.en.md'
    if not (repo / en).is_file():
        return ''
    return f'{en}#{anchor}' if anchor and section_span(repo / en, anchor) else en


def agent_links(specs, repo=None):
    """(links, zh_only) as an agent reads a group: KG ids as their gap docs, a doc's English edition where one
    exists; zh_only lists the doc links that are Chinese-only."""
    out, zh = [], []
    for spec in specs:
        kind = spec_kind(spec)
        if kind == 'gap':
            spec, kind = gap_doc(spec, repo) or spec, 'docs'
        if kind == 'docs':
            spec = english_doc(spec, repo) or spec
            if zh_only(spec, repo):
                zh.append(spec)
        out.append(spec)
    return list(dict.fromkeys(out)), list(dict.fromkeys(zh))


def resolve(spec, repo=None):
    """(bind kind, repository file) of one link, for the viewer's GitHub links ('' file when it does not resolve)."""
    repo = str(repo or links.repo_root())
    kind = spec_kind(spec)
    if kind == 'gap':
        return 'gap', gap_doc(spec, repo)
    if kind == 'symbols':
        return kind, links.module_file(spec.partition(':')[0], repo)
    if kind == 'tools':
        sites = sorted({f for f, _ in links._tool_sites(repo).get(spec, ())})
        return kind, sites[0] if sites else ''
    rel_path = spec.partition('#')[0].strip('/')
    return kind, rel_path + '/' if (Path(repo) / rel_path).is_dir() else rel_path


def link_targets(node, repo=None):
    """[(kind, spec, file)] of a node's explicit link_groups links (binds and witnesses are links.targets' own)."""
    own = node.get('link_groups') if isinstance(node.get('link_groups'), dict) else {}
    out = []
    for g in GROUPS:
        for spec in (own.get(g) or {}).get('links') or ():
            kind, file = resolve(spec, repo)
            if kind != 'gap' and file:
                out.append((kind, spec, file))
    return out


def params(node):
    """A test point's params, each with its unit and meaning when param_info declares them."""
    info = node.get('param_info') or {}
    return {k: ({'value': v, **info[k]} if isinstance(info.get(k), dict) else v) for k, v in node['params'].items()}


def _entry_of(lookup, node):
    """(entry, source id) of a test point: its own `entry`, else the nearest test-point ancestor's (a group's
    generator builds each of its variants; source is that ancestor's id, '' for its own); (None, '') when no test
    point on the way up has one. `lookup(id)` returns a node or None."""
    if node.get('kind') == 'leaf':  # a capability that carries its testable goal inline (no test-point children)
        return (node['entry'], '') if isinstance(node.get('entry'), dict) else (None, '')
    n, src = node, ''
    while n and n.get('kind') == 'testpoint':
        if isinstance(n.get('entry'), dict):
            return n['entry'], src
        src = n.get('parent') or ''
        n = lookup(src) if src else None
    return None, ''


def _lookup(index):
    def get(node_id):
        try:
            return index.node(node_id)
        except KeyError:
            return None
    return get


def entry_view(index, node, details=False):
    """The entry of a test point's card: 'none' when nothing builds an instance yet (with details: {kind: none,
    missing}, the maintainers' work queue), else {kind, ref, run, goal?, from?} (`from` when inherited)."""
    found, src = _entry_of(_lookup(index), node)
    if (found or {}).get('kind', 'none') == 'none':
        return {'kind': 'none', 'missing': (found or {}).get('missing') or 'no entry recorded yet'} if details else 'none'
    out = {'kind': found.get('kind')}
    out.update({k: found[k] for k in ('ref', 'run', 'goal') if found.get(k)})
    if src:
        out['from'] = src
    return out


def entry_kind(index, node):
    """'generator' | 'example' | 'test' | 'none' of a test point (own or inherited entry)."""
    found, _ = _entry_of(_lookup(index), node)
    return (found or {}).get('kind') or 'none'


def _testpoint_row(index, child, leaf, tx):
    entry, _ = _entry_of(_lookup(index), child)
    row = {'id': child['id'], 'title': tx(child['title']), 'entry': (entry or {}).get('kind', 'none')}
    if leaf:
        goal = (child.get('params') or {}).get('goal')
        if isinstance(goal, dict):
            goal = goal.get('kind')
        row['goal'] = goal or (entry or {}).get('goal') or tx(child.get('tests') or child['title'])
        if row['entry'] != 'none':
            row['run'] = entry['run']
    elif child.get('tests'):
        row['tests'] = tx(child['tests'])
    return row


def card(index, node_id, *, details=False, english=True, repo=None):
    """One node as agents (english) or the viewer read it. What to do comes first: a test point's entry (how one
    instance is built and run), its goal and what it tests; a capability's how_to_use and inline tests. Then the
    layers (layers.py: generator, building blocks, docs, examples), the other texts, params, cost, limits, errors,
    test points (each with its entry kind), the limits_cost (and with details the maintainers) link group with its
    why, and the related nodes (id, type, when, title)."""
    n = index.node(node_id)
    tx = store.english if english else (lambda v: v)
    path = index.path_titles([node_id])[node_id]
    out = {'id': n['id'], 'kind': n['kind'], 'title': tx(n['title']),
           'path': ' > '.join(p['title']['en'] for p in path) if english else path}
    p = params(n) if n.get('params') else {}
    if n['kind'] == 'testpoint' or n.get('entry'):
        out['entry'] = entry_view(index, n, details)
        if 'goal' in p:
            out['goal'] = p.pop('goal')
    first = ('how_to_use', 'tests', 'statement') if n['kind'] == 'leaf' else ('tests', 'statement', 'how_to_use')
    for k in first + ('summary', 'how_simulated', 'example', 'split', 'note', 'flag', 'needs'):
        if n.get(k):
            out[k] = tx(n[k])
    if 'tests' in out and out.get('statement') == out['tests']:
        del out['statement']  # the same sentence twice
    if p:
        out['params'] = p
        out['params_rule'] = PARAMS_RULE
    if n.get('cost'):
        out['cost'] = tx(n['cost'])
    limits = [it['en'] for it in rel.limits(n) if it['en']]
    if limits:
        out['limits'] = limits
    if n.get('errors'):
        out['errors'] = n['errors']
    aliases = [a for a in n.get('aliases') or () if not (english and store.CJK.search(a))]
    if aliases:
        out['aliases'] = aliases
    rows = index.conn.execute("SELECT json FROM nodes WHERE parent=? AND kind='testpoint' ORDER BY skey LIMIT ?",
                              (node_id, TESTPOINTS + 1)).fetchall()
    tps = [json.loads(r[0]) for r in rows]
    if rows:
        listed = []
        for t in tps[:TESTPOINTS]:
            row = _testpoint_row(index, t, n['kind'] == 'leaf', tx)
            if n['kind'] == 'leaf' and len(json.dumps([*listed, row], ensure_ascii=False).encode()) > TESTPOINT_BYTES:
                break
            listed.append(row)
        out['testpoints'] = listed
        if len(tps) > len(listed):
            out['testpoints_more'] = f'{n["children"] - len(listed)} more: browse {node_id}'
    elif n.get('children'):
        out['children'] = n['children']
    found = inherited_groups(index, n)
    out['layers'] = layered(index, n, found, tps if rows else [], english, repo)
    for g, group in found.items():
        if g in INHERITED:
            continue  # in layers: tools as building blocks, docs, examples
        if english and g not in AGENT_GROUPS and not details:
            out['details'] = f'details=true adds {len(group["links"])} maintainer links'
            continue
        entry = {'why': group['why']}
        if english:
            entry['links'], zh = agent_links(group['links'], repo)
            if zh:
                entry['zh_only'] = zh
        else:
            entry['links'] = list(group['links'])
        if group.get('from'):
            entry['from'] = group['from']
        out[g] = entry
    related = [{k: e[k] for k in ('id', 'type', 'when', 'title', 'usable') if e.get(k) not in (None, '')}
               for e in rel.related(index, node_id)]
    if related:
        out['related'] = [dict(e, title=tx(e['title'])) for e in related]
    if not out['layers']:
        del out['layers']
        return out
    head = [k for k in out if k in ('id', 'kind', 'title', 'path', 'entry', 'goal') + first + ('summary',)]
    return {**{k: out[k] for k in head}, 'layers': out['layers'], **{k: v for k, v in out.items() if k not in head}}


def _chain(index, node):
    """The node and its ancestors up to and including its capability (a test point's binds add to its capability's)."""
    out, n = [node], node
    while n.get('kind') == 'testpoint' and n.get('parent'):
        n = _lookup(index)(n['parent'])
        if n is None:
            break
        out.append(n)
    return out


def layered(index, node, found, testpoints, english=True, repo=None):
    """The card's `layers` in their fixed order (layers.py): generator, building_blocks, docs, examples. `found` is
    inherited_groups(node); `testpoints` the listed test-point children (a capability's generators come from them)."""
    from ars.agent_workflows_verified.knowledge import layers as lay
    out = {}
    cache = index.path.with_suffix('.layers-v1')
    own, _ = _entry_of(_lookup(index), node)
    gens = [g for g in [lay.generator(own, repo, cache)] if g] if own else []
    for t in testpoints:
        g = lay.generator(_entry_of(_lookup(index), t)[0], repo, cache)
        if g and all(g['ref'] != x['ref'] for x in gens) and len(gens) < lay.GENERATORS:
            gens.append(g)
    if gens:
        out['generator'] = gens[0] if len(gens) == 1 else gens
    chain = _chain(index, node)
    use = (found.get('use') or {}).get('links') or []
    tools = [s for s in use if spec_kind(s) == 'tools']
    tools += [t for c in chain for t in (c.get('binds') or {}).get('tools') or ()]
    symbols = [s for c in chain for s in (c.get('binds') or {}).get('symbols') or ()]
    blocks = lay.building_blocks(list(dict.fromkeys(tools)), [g['ref'] for g in gens], symbols, repo, cache)
    if blocks:
        out['building_blocks'] = blocks
    for name, g in (('docs', 'use'), ('examples', 'see')):
        group = found.get(g)
        specs = [s for s in (group or {}).get('links') or () if spec_kind(s) != 'tools']
        if not specs:
            continue
        entry = {'why': group['why']}
        if english:
            entry['links'], zh = agent_links(specs, repo)
            if zh:
                entry['zh_only'] = zh
        else:
            entry['links'] = specs
        if group.get('from'):
            entry['from'] = group['from']
        out[name] = entry
    return out


def marks(index, node_id):
    """Short markers of a capability or test point for browse and search rows: its test points, error records and
    whether it has an example ('' for other nodes)."""
    try:
        n = index.node(node_id)
    except KeyError:
        return ''
    if n.get('kind') not in ('leaf', 'testpoint'):
        return ''
    k = n.get('children') or 0
    out = [f'{k} testpoint' + ('s' if k > 1 else '')] if k else []
    if n.get('errors'):
        out.append(f'errors: {len(n["errors"])}')
    if n['kind'] == 'testpoint' and not k:
        out.append(f'entry: {entry_kind(index, n)}')
    see = inherited_groups(index, n).get('see') or {}
    if any(spec_kind(s) == 'examples' for s in see.get('links', ())):  # a runnable example, not only a test
        out.append('example')
    return '; '.join(out)


def format_problems(nodes, repo=None, rows=None):
    """'id: text' for malformed link_groups, how_to_use or param_info (`ars tree check` on a capability tree)."""
    repo = repo or links.repo_root()
    out = []
    for n in nodes:
        i = n.get('id')
        own = n.get('link_groups')
        if own is not None:
            if n.get('kind') not in ('leaf', 'testpoint') or not isinstance(own, dict) or not own \
                    or set(own) - set(GROUPS):
                out.append(f'{i}: link_groups is a non-empty object with keys from {list(GROUPS)} on a capability '
                           'or test point')
            for g, group in (own.items() if isinstance(own, dict) else ()):
                if g not in GROUPS:
                    continue
                if not isinstance(group, dict) or not group or set(group) - {'why', 'links'}:
                    out.append(f'{i}: link_groups.{g} is {{why?, links?}}')
                    continue
                why = group.get('why')
                if why is not None and (not isinstance(why, str) or not why.strip()
                                        or store.CJK.search(why)):
                    out.append(f'{i}: link_groups.{g}.why is one English line')
                elif why is not None:
                    measure(f'node {i} link_groups.{g}.why', len(why), WHY_CHARS, rows, 'chars')
                specs = group.get('links', [])
                if not isinstance(specs, list) or not all(isinstance(s, str) and s for s in specs):
                    out.append(f'{i}: link_groups.{g}.links is a list of non-empty strings')
                    continue
                for spec in specs:
                    kind = spec_kind(spec)
                    ok = gap_doc(spec, repo) if kind == 'gap' else links.spans(repo, kind, spec)
                    if not ok:
                        out.append(f'{i}: link_groups.{g} link {spec} does not resolve')
        how = n.get('how_to_use')
        if how is not None and (not isinstance(how, str) or not how.strip()):
            out.append(f'{i}: how_to_use is a non-empty English text')
        elif how is not None:
            measure(f'node {i} how_to_use', len(how), HOW_CHARS, rows, 'chars')
        info = n.get('param_info')
        if info is not None:
            if not isinstance(info, dict) or not info or set(info) - set(n.get('params') or {}):
                out.append(f'{i}: param_info names params of this node')
            elif not all(isinstance(v, dict) and isinstance(v.get('meaning'), str) and v['meaning'].strip()
                         and set(v) <= {'unit', 'meaning'} and isinstance(v.get('unit', ''), str)
                         for v in info.values()):
                out.append(f'{i}: param_info entries are {{unit?, meaning}}')
    return out + value_problems(nodes) + entry_problems(nodes, repo, rows) + structure_problems(nodes)


def entry_problems(nodes, repo=None, rows=None):
    """'id: text' for a test point that has no entry of its own or from a test-point ancestor, and for malformed
    entries: {kind: generator|example|test|none, ref (resolving link), run (one command), goal?, missing (required
    for none)}, each an English line. A capability may carry an entry only when its testable goal is inline (no
    test-point children)."""
    repo = repo or links.repo_root()
    by_id = {n.get('id'): n for n in nodes}
    kids = {}
    for n in nodes:
        kids.setdefault(n.get('parent'), []).append(n)
    out = []
    for n in nodes:
        i, own = n.get('id'), n.get('entry')
        if n.get('kind') == 'testpoint' and _entry_of(by_id.get, n)[0] is None:
            out.append(f'{i}: a test point says how one instance is built: add entry {{kind, ref, run}} '
                       '(kind none with `missing` when nothing builds it yet)')
        if own is None:
            continue
        if n.get('kind') not in ('leaf', 'testpoint') or (
                n.get('kind') == 'leaf' and any(c.get('kind') == 'testpoint' for c in kids.get(i, ()))):
            out.append(f'{i}: entry belongs on a test point, or on a capability whose testable goal is inline')
        if not isinstance(own, dict) or set(own) - set(ENTRY_KEYS) or own.get('kind') not in ENTRY_KINDS:
            out.append(f'{i}: entry is {{kind: {"|".join(ENTRY_KINDS)}, ref, run, goal?, missing?}}')
            continue
        if not all(isinstance(v, str) and v.strip() and not store.CJK.search(v) for v in own.values()):
            out.append(f'{i}: entry values are non-empty English lines')
            continue
        for k, v in own.items():
            measure(f'node {i} entry.{k}', len(v), ENTRY_CHARS, rows, 'chars')
        if own['kind'] == 'none':
            if not own.get('missing'):
                out.append(f'{i}: entry kind none says in `missing` what would make it instantiable')
            continue
        if not own.get('ref') or not own.get('run'):
            out.append(f'{i}: entry {own["kind"]} names its ref (module:attr or repository path) and one run command')
            continue
        kind = spec_kind(own['ref'])
        if kind in ('gap', 'tools') or not links.spans(repo, kind, own['ref']):
            out.append(f'{i}: entry ref {own["ref"]} does not resolve to code, an example or a test')
    return out


def structure_problems(nodes):
    """'id: text' for empty levels: a test point with exactly one test-point child (merge the two), and a capability
    whose only child is a test-point group (fold the group: its text becomes the capability's `tests`, its children
    move up)."""
    kids = {}
    for n in nodes:
        if n.get('kind') == 'testpoint':
            kids.setdefault(n.get('parent'), []).append(n)
    out = []
    for n in nodes:
        mine = kids.get(n.get('id'), [])
        if len(mine) != 1:
            continue
        only = mine[0]
        if n.get('kind') == 'testpoint':
            out.append(f'{n["id"]}: a test point with one test-point child {only["id"]} is one level too many; '
                       'merge them')
        elif n.get('kind') == 'leaf' and kids.get(only['id']):
            out.append(f'{n["id"]}: its only test point {only["id"]} is a group; fold it into the capability '
                       '(its text becomes `tests`, its children move up)')
    return out


def _fixed(value, path):
    """Paths of fixed numeric bounds (BOUNDS keys holding a plain number) inside one param value."""
    if isinstance(value, dict):
        return [f'{path}.{k}={v}' for k, v in value.items() if k in BOUNDS and _number(v)] + \
            [x for k, v in value.items() for x in _fixed(v, f'{path}.{k}')]
    if isinstance(value, list):
        return [x for j, v in enumerate(value) for x in _fixed(v, f'{path}[{j}]')]
    return []


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def value_problems(nodes):
    """'id: text' for test points that bake a concrete value in: a number with a unit or a percentage in the title,
    statement or tests, or a fixed numeric Goal bound / unit-suffixed param without param_info (`ars tree check`)."""
    out = []
    for n in nodes:
        if n.get('kind') != 'testpoint':
            continue
        i = n.get('id')
        texts = [n.get('statement')] + [t.get(k) for t in (n.get('title'), n.get('tests')) if isinstance(t, dict)
                                        for k in ('zh', 'en')]
        found = sorted({m.group(0).strip() for t in texts if isinstance(t, str) for m in VALUE_TEXT.finditer(t)})
        if found:
            out.append(f'{i}: a test point names how instances vary, not a value: text has {found}; name the param '
                       '(e.g. "a target depth d") and draw it in params')
        info = n.get('param_info') or {}
        params = n.get('params') if isinstance(n.get('params'), dict) else {}
        fixed = [x for k, v in params.items() if k not in info
                 for x in _fixed(v, k) + ([f'{k}={v}'] if UNIT_PARAM.search(k) and _number(v) else [])]
        if fixed:
            out.append(f'{i}: fixed values {fixed}: draw them from ranges or `<name>` params, or explain the param in '
                       'param_info')
    return out
