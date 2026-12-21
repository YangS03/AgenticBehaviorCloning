"""Knowledge tree files (content/knowledge/, ars.ktree.v2): sharded JSON Lines, source cards, validation, owner rules.
Stdlib only. Queries go through index.py; loading the whole tree here is for validation and editing tools."""
import json
import os
import re
from pathlib import Path

from ars.agent_workflows_verified.knowledge import capability

SCHEMA = 'ars.ktree.v2'
UNPLACED_SCHEMA = 'ars.ktree-unplaced.v1'
CHECKOUT_ROOT = Path(__file__).resolve().parents[4] / 'content' / 'knowledge'  # src/ layout only
TREE_DIR = 'tree'
SOURCES = 'sources.jsonl'
MOVES = 'moves.jsonl'  # kx_regroup redirects: one line {session, parent, category, moves: {old: new}}
# Per-root write policy, optional: {"schema": POLICY_SCHEMA, "ladder": table} replaces the default ladder of
# expand/ladder.py, which every root (the main tree too) uses without one.
POLICY = 'policy.json'
# Every kx write, one line {id, t, session, kind, target, before: {id: node | null}, after: {...}, moves?}: what
# `kx undo --change ID` restores (kinds: attach, first_split, regroup, edit_text, change_split, merge_move, flag,
# undo).
CHANGES = 'changes.jsonl'
POLICY_SCHEMA = 'ars.ktree-policy.v1'  # keys: first_split_at_fixed_levels, ladder (expand/ladder.py)
LEAF_DEPTH = 4
MAX_DEPTH = 10
SHARD_DEPTH = 3
KINDS = ('category', 'decompose', 'choice', 'leaf')
USAGE = ('retrieved', 'chosen', 'succeeded')
LANGS = ('zh', 'en')
# Every node text is a {zh, en} object. Title, summary and split always hold both languages; the prose of a node
# (leaf statement and example, a note) needs `en` and holds `zh` when the growth wrote it (expand/config.json
# `leaf_language`). Agents read only `en` (english_view); the Chinese is for the people who review the tree.
PROSE = ('statement', 'example', 'note')
FIELDS =('id', 'parent', 'kind', 'title', 'tags', 'refs', 'owner', 'usage')
OPTIONAL = ('note', 'aliases', 'draft_id', 'origin', 'split', 'flag', 'prior_text', 'example',
            'binds', 'errors')  # flag: awaits review; binds: code/docs (links.py); errors: error records on a leaf
ERROR_FIELDS = ('signature', 'cause', 'fix')
# Node text explains concepts: no concrete values. Allowed: ids of existing nodes, branch references ("第 2 支"),
# and symbolic relations inside backticks with no plugged-in values (`e >= L/(2*mu)`), so they are easy to strip.
TEXT_FIELDS = ('title', 'summary', 'split', 'statement', 'example', 'note', 'aliases')
_FORMULA = re.compile(r'`[^`]*`')
_BRANCH = re.compile(r'第\s*[1-6]\s*支|branch[- ]?[1-6](?![0-9])|分支\s*[1-6]', re.I)
_DOTTED = re.compile(r'(?<![0-9])(?<![0-9]\.)[1-9][0-9]*(?:\.[1-9][0-9]*)*(?![0-9]|\.[0-9])')  # an id if it exists
_UNIT = (r'(?:%|°|×|倍|mm|cm|dm|km|kg|mg|ms|Hz|deg|rad|m|g|N|s|毫米|厘米|分米|公里|千克|公斤|毫秒|分钟|小时|赫兹|'
         r'毫升|升|米|克|牛|秒|度)')
_MEASURE = re.compile(r'[0-9]+(?:\.[0-9]+)?\s*' + _UNIT + r'(?![A-Za-z])|[零一二两三四五六七八九十百千万半几]+\s*' + _UNIT)
_DECIMAL = re.compile(r'[0-9]+\.[0-9]+')
_CN = '零一二两三四五六七八九十百几'
# a count range in Chinese numerals: 两三下, 一两圈, 两到三次 (one numeral, 再试一次, names no range)
_COUNT = '次下圈遍层步个回趟格根只张件块片周'
_RANGE = re.compile(f'[{_CN[:-1]}]{{2,}}[{_COUNT}]|[{_CN[:-1]}]+\\s*(?:到|至|或)\\s*[{_CN[:-1]}]+\\s*[{_COUNT}]')
_FRACTION = re.compile(f'[{_CN}0-9]+分之[{_CN}0-9]+|[{_CN}]分满|(?:约|的|超过|不到|不超过)一半|一半(?:以上|以下|左右|甚至)')

# Typed evidence: kind -> required keys; every ref may add a short paraphrase `gist` (never a long quote).
REF_KINDS = {'paper': ('source', 'locator'), 'video': ('dataset', 'segment'), 'trial': ('run', 'record')}
# a paper ref may add `at`: the numbered paragraphs of its section that support the node (p4, or p4-p6)
_AT = re.compile(r'p[1-9][0-9]*(?:-p[1-9][0-9]*)?')
CARD_FIELDS = ('id', 'title', 'url', 'read_depth', 'sections')
READ_DEPTHS = ('full', 'sections', 'abstract')
_ID = re.compile(r'^[1-9][0-9]*(\.[1-9][0-9]*)*$')


def depth(node_id):
    return node_id.count('.') + 1


def owner_for(node_id):
    """The owner label: `people` for levels 1-4, `agent` below. A record only; every change goes through the
    ladder whatever the owner."""
    return 'agent' if depth(node_id) >= 5 else 'people'


def shard_of(node_id):
    """Shard file stem: a branch's levels 1-2 share `<branch>`; a level-3 node and its subtree share `<a.b.c>`."""
    parts = node_id.split('.')
    return parts[0] if len(parts) < SHARD_DEPTH else '.'.join(parts[:SHARD_DEPTH])


def key(node_id):
    return [int(part) for part in node_id.split('.')]


def read_shard(path):
    """Nodes of one shard file (one JSON object per line)."""
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_line(node):
    return json.dumps({k: v for k, v in node.items() if not k.startswith('_')}, ensure_ascii=False)


def write_shard(path, nodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for n in sorted(nodes, key=lambda n: key(n['id'])):
            f.write(dump_line(n) + '\n')


def write_tree(root, nodes):
    """Rewrite every shard of `root` from `nodes` (stale shard files are removed)."""
    folder = Path(root) / TREE_DIR
    groups = {}
    for n in nodes:
        groups.setdefault(shard_of(n['id']), []).append(n)
    for path in folder.glob('*.jsonl'):
        if path.stem not in groups:
            path.unlink()
    for stem, ns in groups.items():
        write_shard(folder / f'{stem}.jsonl', ns)
    return {stem: len(ns) for stem, ns in groups.items()}


def capability_root():
    """<ARS_CATALOGUE_ROOT>/content/capabilities, else this checkout's: the same rule as the editor's
    front/agent_terminal/tools/knowledge.py capability_root (the editor never imports this package)."""
    catalogue = os.environ.get('ARS_CATALOGUE_ROOT')
    return Path(catalogue) / 'content' / 'capabilities' if catalogue else CHECKOUT_ROOT.parent / 'capabilities'


def default_root():
    """The tree root for every reader: ARS_KNOWLEDGE_ROOT, else <ARS_CATALOGUE_ROOT>/content/knowledge, else this
    checkout's content/knowledge. A launch snapshot (tools/launch, wheel layout) ships only the ars package, so
    launchers set ARS_CATALOGUE_ROOT to the checkout, as they do for the robot catalogue."""
    explicit = os.environ.get('ARS_KNOWLEDGE_ROOT')
    if explicit:
        return Path(explicit)
    catalogue = os.environ.get('ARS_CATALOGUE_ROOT')
    return Path(catalogue) / 'content' / 'knowledge' if catalogue else CHECKOUT_ROOT


def content_paths():
    """Existing knowledge tree roots and index location used by this environment."""
    from ars.agent_workflows_verified.knowledge import index
    checkouts = [CHECKOUT_ROOT.parents[1], *([Path(os.environ['ARS_CATALOGUE_ROOT'])] if os.environ.get('ARS_CATALOGUE_ROOT') else [])]
    found = [default_root(), *(c / 'content/knowledge' for c in checkouts),
             index.default_path() if os.environ.get('ARS_KNOWLEDGE_INDEX') else index.default_path().parent]
    return sorted({p.resolve() for p in found if p.exists()})


def shard_paths(root=None):
    root = root or default_root()
    return sorted((Path(root) / TREE_DIR).glob('*.jsonl'), key=lambda p: key(p.stem))


def check_schema(root=None):
    root = root or default_root()
    doc = json.loads((Path(root) / 'schema.json').read_text(encoding='utf-8'))
    if doc.get('schema') != SCHEMA:
        raise ValueError(f'schema.json: schema {doc.get("schema")!r}, expected {SCHEMA}')
    return doc


def load_sources(root=None):
    """Source cards by id ({id, title, url, read_depth, sections: [{locator, gist}]})."""
    root = root or default_root()
    path = Path(root) / SOURCES
    cards = {}
    if path.exists():
        for card in read_shard(path):
            if card.get('id') in cards:
                raise ValueError(f'{SOURCES}: duplicate source {card.get("id")}')
            cards[card.get('id')] = card
    return cards


class Tree:
    """All shards of one root, by id."""

    def __init__(self, nodes, sources=None):
        self.nodes = {n['id']: n for n in nodes}
        self.sources = sources or {}
        self.moved = frozenset()  # old ids that moves.jsonl redirects (load fills it): text may still cite them
        self._children = {}
        for n in sorted(nodes, key=lambda n: key(n['id'])):
            self._children.setdefault(n['parent'], []).append(n['id'])

    def __contains__(self, node_id):
        return node_id in self.nodes

    def get(self, node_id):
        return self.nodes[node_id]

    def children(self, node_id=''):
        return list(self._children.get(node_id, ()))

    def path(self, node_id):
        out = []
        while node_id:
            out.append(node_id)
            node_id = self.nodes[node_id]['parent']
        return out[::-1]


def read_policy(root=None):
    """The root's write policy ({} when it has none)."""
    path = Path(root or default_root()) / POLICY
    if not path.exists():
        return {}
    policy = json.loads(path.read_text(encoding='utf-8'))
    if policy.get('schema') != POLICY_SCHEMA:
        raise ValueError(f'{path}: schema must be {POLICY_SCHEMA}')
    return policy


def read_moves(root=None):
    """The regroup redirects of a root, oldest first ([] when nothing has moved)."""
    path = Path(root or default_root()) / MOVES
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def read_changes(root=None):
    """The change log of a root, oldest first ([] before the first logged write)."""
    path = Path(root or default_root()) / CHANGES
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def resolve(node_id, moves, exists):
    """Keep a current id, or follow a retired id through the moves in record order. Unknown ids return None."""
    if not node_id or exists(node_id):
        return node_id
    for m in moves:
        node_id = m['moves'].get(node_id, node_id)
    return node_id if exists(node_id) else None


def redirects(root):
    """Retired ids that resolve to current nodes, for folding a batch of logged uses."""
    moves = read_moves(root)
    ids = {n['id'] for path in shard_paths(root) for n in read_shard(path)}
    result = {}
    for old in {i for row in moves for i in row['moves']} - ids:
        current = resolve(old, moves, ids.__contains__)
        if current is not None:
            result[old] = current
    return result


def load(root=None):
    """Read every shard and the source cards. Raises ValueError on a wrong schema or a duplicate id."""
    root = root or default_root()
    check_schema(root)
    nodes, seen = [], set()
    for path in shard_paths(root):
        for n in read_shard(path):
            if n.get('id') in seen:
                raise ValueError(f'{path.name}: duplicate id {n.get("id")}')
            seen.add(n.get('id'))
            nodes.append(dict(n, _shard=path.stem))
    tree = Tree(nodes, load_sources(root))
    tree.moved = frozenset(i for m in read_moves(root) for i in m['moves'])
    return tree


def load_unplaced(root=None):
    root = root or default_root()
    path = Path(root) / 'unplaced.json'
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc.get('schema') != UNPLACED_SCHEMA:
        raise ValueError(f'unplaced.json: schema {doc.get("schema")!r}, expected {UNPLACED_SCHEMA}')
    return doc['items']


def number_problems(text, ids=()):
    """Concrete values in one text: digits or numeral measures outside node ids, branch references and formulas."""
    out = []
    for f in _FORMULA.findall(text):
        if _MEASURE.search(f) or _DECIMAL.search(f):
            out.append(f'formula {f} holds a concrete value')
    rest = _BRANCH.sub(' ', _FORMULA.sub(' ', text))
    value = _MEASURE.search(rest) or _FRACTION.search(rest) or _RANGE.search(rest)
    if value:
        out.append(f'concrete value {value.group(0)!r} in {text[:40]!r}')
    else:
        rest = _DOTTED.sub(lambda m: ' ' if m.group(0) in ids else m.group(0), rest)
        digit = re.search(r'[0-9]', rest)
        if digit:
            out.append(f'number in {text[:40]!r}: node text explains concepts without values')
    return out


def brand_words(text):
    """Capitalised product or instance names as screened on video cards."""
    return re.findall(r'(?<![.!?:;]\s)(?<!^)\b[A-Z][a-z]+\w*', text.strip(), flags=re.ASCII)


def text_problems(n, ids=()):
    """Number problems over every text field of one node."""
    texts = []
    for f in TEXT_FIELDS:
        v = n.get(f)
        texts += list(v.values()) if isinstance(v, dict) else v if isinstance(v, list) else [v] if v else []
    return [p for t in texts if isinstance(t, str) for p in number_problems(t, ids)]


def _norm(text):
    return ''.join(ch for ch in str(text).lower() if ch.isalnum())


def _bilingual(value):
    return (isinstance(value, dict) and sorted(value) == sorted(LANGS)
            and all(isinstance(value[k], str) and value[k].strip() for k in LANGS))


def _prose(value):
    """A prose text: {en} or {zh, en}, every text non-empty."""
    return (isinstance(value, dict) and 'en' in value and set(value) <= set(LANGS)
            and all(isinstance(v, str) and v.strip() for v in value.values()))


def text(value, lang='en'):
    """One language of a node text ({zh, en} object; a plain string is already English, as capability-tree prose
    is). '' when that language is missing."""
    if isinstance(value, dict):
        return value.get(lang) or ''
    return value if isinstance(value, str) and lang == 'en' else ''


CJK = re.compile('[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]')  # Chinese text and punctuation
# superseded wording, kept for review; stored edges (agents read the generated `related` block instead)
AGENT_DROP = ('prior_text', 'relations')
_REF_DROP = ('locator', 'at')  # a source section's name (often the source's own language); the gist says it in English


def english(value):
    """The agent view of node data: every {zh, en} object becomes its English text, at any depth. Agents read the
    trees in English only; the Chinese is for review (README "File format")."""
    if isinstance(value, dict):
        if value and set(value) <= set(LANGS) and 'en' in value and all(isinstance(v, str) for v in value.values()):
            return value['en']
        return {k: english(v) for k, v in value.items()}
    if isinstance(value, list):
        return [english(v) for v in value]
    return value


def english_view(node):
    """One node (or browse/search row) as agents get it: English texts, no review history, refs without the
    source-language section names."""
    out = english({k: v for k, v in node.items() if k not in AGENT_DROP})
    if isinstance(out.get('refs'), list):
        out['refs'] = [{k: v for k, v in r.items() if k not in _REF_DROP} if isinstance(r, dict) else r
                       for r in out['refs']]
    if isinstance(out.get('aliases'), list):
        out['aliases'] = [a for a in out['aliases'] if not (isinstance(a, str) and CJK.search(a))]
    return out


def ref_problems(ref, sources):
    """What is wrong with one typed ref ('' when it is well formed and resolves)."""
    if not isinstance(ref, dict) or ref.get('kind') not in REF_KINDS:
        return f'ref {ref!r}: kind must be one of {sorted(REF_KINDS)}'
    need = REF_KINDS[ref['kind']]
    if ref['kind'] == 'video' and 'source' in ref:
        need = ('source', 'locator')
    extra = set(ref) - set(need) - {'kind', 'gist', 'evidence', 'embodiment'} - ({'at'} if ref['kind'] == 'paper'
                                                                               else set())
    if any(not isinstance(ref.get(k), str) or not ref.get(k) for k in need) or extra:
        return f'{ref["kind"]} ref needs non-empty {list(need)} (optional gist), got {sorted(ref)}'
    if 'at' in ref and not (isinstance(ref['at'], str) and _AT.fullmatch(ref['at'])):
        return f'paper ref: at {ref["at"]!r} must name paragraphs as p4 or p4-p6'
    if capability.evidence_problem(ref):
        return capability.evidence_problem(ref)
    if 'source' in need:
        card = sources.get(ref['source'])
        if card is None:
            return f'{ref["kind"]} ref: unknown source {ref["source"]}'
        if ref['locator'] not in {s['locator'] for s in card.get('sections', [])}:
            return f'{ref["kind"]} ref: locator {ref["locator"]!r} is not a section of source {ref["source"]}'
    return ''


def card_problems(card):
    missing = [f for f in CARD_FIELDS if not card.get(f)]
    if missing:
        return f'source {card.get("id")}: missing {missing}'
    if card['read_depth'] not in READ_DEPTHS:
        return f'source {card["id"]}: read_depth {card["read_depth"]!r} not in {READ_DEPTHS}'
    locators = [s.get('locator') for s in card['sections']]
    if not all(isinstance(s, dict) and s.get('locator') and s.get('gist') for s in card['sections']) \
            or len(locators) != len(set(locators)):
        return f'source {card["id"]}: sections need unique locators and a gist'
    return ''


CODE_BINDS = ('tools', 'symbols', 'fields')  # what a capability must bind (fields are module:Class.field symbols)


def kind_problems(nodes):
    """'id: text' for capability-tree nodes in the wrong role (README "能力树与共用核心"): a capability (`leaf`) sits
    under a category and binds at least one tool, symbol or field, unless its `flag` names the gap; a test point
    (`testpoint`, 考点) sits under a capability or another test point and has only test points below it. A
    capability with no test points is fine."""
    kinds = {n['id']: n.get('kind') for n in nodes}
    out = []
    for n in nodes:
        parent = kinds.get(n.get('parent') or '', '')
        if n.get('kind') == 'leaf':
            if parent != 'category':
                out.append(f"{n['id']}: a capability sits under a category, not under a {parent or 'tree root'}")
            if not any((n.get('binds') or {}).get(k) for k in CODE_BINDS) and not n.get('flag'):
                out.append(f"{n['id']}: a capability binds a tool, symbol or field (or its flag names the gap)")
        elif n.get('kind') == 'testpoint' and parent not in ('leaf', 'testpoint'):
            out.append(f"{n['id']}: a test point sits under a capability or a test point, not under a {parent or 'tree root'}")
        if parent == 'testpoint' and n.get('kind') != 'testpoint':
            out.append(f"{n['id']}: a test point has only test points below it, not a {n.get('kind')}")
        if 'needs' in n and (not isinstance(n['needs'], str) or not n['needs'].strip()):
            out.append(f"{n['id']}: needs, when present, names the missing framework piece (the sampler skips the node)")
        if 'errors' in n:
            errs = n['errors']
            if n.get('kind') != 'leaf':
                out.append(f"{n['id']}: error records belong on a capability (leaf), not a {n.get('kind')}")
            elif not isinstance(errs, list) or not errs:
                out.append(f"{n['id']}: errors must be a non-empty list of {{signature, cause, fix}} records")
            else:
                for idx, e in enumerate(errs):
                    if (not isinstance(e, dict) or set(e) != set(ERROR_FIELDS)
                            or any(not isinstance(e.get(k), str) or not e[k].strip() for k in ERROR_FIELDS)):
                        out.append(f"{n['id']}: errors[{idx}] needs non-empty string keys {list(ERROR_FIELDS)}")
    return out


def validate(tree, ids=None):
    """Problems as 'id: text' strings; empty when the tree and its source cards are well formed. `ids` are the node
    ids that text may cite (default: this tree's, and the old ids its moves redirect: a regroup leaves the texts
    of levels 1-4 as they are)."""
    ids = (set(tree.nodes) | set(getattr(tree, 'moved', ()))) if ids is None else ids
    problems = [p for p in (card_problems(c) for c in tree.sources.values()) if p]
    for node_id, n in tree.nodes.items():
        def bad(text):
            problems.append(f'{node_id}: {text}')
        leaf = n.get('kind') == 'leaf'
        required = FIELDS + (('statement',) if leaf else ('summary',))
        missing = [f for f in required if f not in n]
        extra = [f for f in n if f not in required + OPTIONAL and not f.startswith('_')]
        if missing or extra:
            bad(f'fields missing {missing} extra {extra}')
            continue
        if not _ID.match(node_id):
            bad('id is not dotted positive integers')
            continue
        d = depth(node_id)
        if n['parent'] != node_id.rpartition('.')[0]:
            bad(f'parent {n["parent"]!r} does not prefix the id')
        elif n['parent'] and n['parent'] not in tree:
            bad(f'parent {n["parent"]} does not exist')
        if n.get('_shard', shard_of(node_id)) != shard_of(node_id):
            bad(f'stored in shard {n["_shard"]}, belongs in {shard_of(node_id)}')
        if n['kind'] not in KINDS:
            bad(f'kind {n["kind"]!r} not in {KINDS}')
        elif d > MAX_DEPTH:
            bad(f'depth {d} is over {MAX_DEPTH}')
        elif leaf:
            if d < LEAF_DEPTH:
                bad(f'leaf at depth {d}, leaves sit at depth {LEAF_DEPTH} or deeper')
            if not _prose(n['statement']):
                bad('leaf without a statement: statement must be {en} or {zh, en} with non-empty texts')
            if tree.children(node_id):
                bad('leaf has children')
            if 'aliases' in n and 'binds' not in n:  # a capability (a leaf that binds code) may carry aliases
                bad('aliases belong on category nodes and capabilities')
            if 'split' in n:
                bad('split names how children differ; leaves have none')
        else:
            if d >= MAX_DEPTH:
                bad(f'{n["kind"]} at depth {d}; depth {MAX_DEPTH} holds only leaves')
            if not _bilingual(n['summary']):
                bad('summary must be {zh, en} with both texts')
            if 'split' in n and not _bilingual(n['split']):
                bad('split must be {zh, en}: the one dimension the children differ by')
        if 'example' in n:
            example = n['example']
            if not leaf or not _prose(example):
                bad('example must be a leaf text {en} or {zh, en}')
            elif brand_words('例：' + example['zh'] if 'zh' in example else example['en']):
                bad('brand-like name in example')
        if not _bilingual(n['title']):
            bad('title must be {zh, en} with both texts')
        if 'note' in n and not _prose(n['note']):
            bad('note, when present, is a boundary rule {en} or {zh, en}')
        if 'flag' in n and (not isinstance(n['flag'], str) or not n['flag'].strip()):
            bad('flag, when present, is the non-empty reason the node awaits a review decision')
        if n['owner'] != owner_for(node_id):
            bad(f'owner {n["owner"]!r}, depth {d} is owned by {owner_for(node_id)!r}')
        problems += [f'{node_id}: {p}' for p in text_problems(n, ids)]
        if not isinstance(n['tags'], dict) or not all(isinstance(v, list) for v in n['tags'].values()):
            bad('tags must be {tag: [allowed values]}')
        else:
            problems += [f'{node_id}: {p}' for p in capability.tag_problems(n['tags'])]
        if not isinstance(n['refs'], list):
            bad('refs must be a list')
        else:
            problems += [f'{node_id}: {p}' for p in (ref_problems(r, tree.sources) for r in n['refs']) if p]
        usage = n['usage']
        if sorted(usage) != sorted(USAGE) or any(not isinstance(v, int) or v < 0 for v in usage.values()):
            bad(f'usage must be {USAGE} as non-negative integers')
        if 'aliases' in n and not all(isinstance(a, str) and a for a in n['aliases']):
            bad('aliases must be non-empty strings')
    seen = {}
    for node_id, n in tree.nodes.items():  # C1: siblings do not repeat a title
        title = n.get('title')
        if isinstance(title, dict):
            k = (n.get('parent'), _norm(title.get('zh', '')))
            if k in seen:
                problems.append(f'{node_id}: same title as sibling {seen[k]}')
            seen.setdefault(k, node_id)
    return problems
