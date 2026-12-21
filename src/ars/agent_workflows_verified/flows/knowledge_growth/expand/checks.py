"""Submit checks for proposed nodes (README "Expansion"). Evidence is optional; a node that cites video segments needs
>= min_ref_videos distinct videos. Node text explains concepts without concrete values (store.text_problems). The
vocabulary part of check 1 is not implemented yet."""
import re
from difflib import SequenceMatcher

from ars.agent_workflows_verified.flows.knowledge_growth.expand.session import load_config
from ars.agent_workflows_verified.knowledge.store import LEAF_DEPTH, MAX_DEPTH, Tree, depth, text as lang_text, validate

NUMBER_PROBLEMS = ('number in ', 'concrete value ', 'formula ')
# Defaults of config `limits`, derived from the reviewed levels 1-3 (README "File format"): their summaries are one
# sentence (zh p95 48, max 67 characters; en p95 166, max 237) and their parents have at most 6 children.
# English twins of the reviewed statements  run about 4.4 times their Chinese length (p99 357
# characters for Chinese statements within 80).
LIMITS = {'statement_chars': {'zh': 80, 'en': 360}, 'statement_sentences': 1, 'summary_chars': {'zh': 100, 'en': 340},
          'summary_sentences': 2, 'max_children': 9}
_SENTENCE_END = re.compile(r'[。！？]|[.!?](?=\s+[A-Z]|\s*$)')


# Nodes the tree's template fixes by their role (README): `facet` = the five children of each change class of
# branch 2. They hold a template, not a split of their own: a facet without a split still takes moved children, may
# hold one child or none, and that is reported as info, not rot. config.json `template_roles` overrides this.
TEMPLATE_ROLES = {'facet': {'branch': '2', 'level': 4}}


def role(node_id, config=None):
    """The template role of a node ('facet') or None."""
    roles = (config or {}).get('template_roles') or TEMPLATE_ROLES
    return next((name for name, r in roles.items() if not name.startswith('_') and isinstance(r, dict)
                 and node_id.split('.')[0] == r['branch'] and depth(node_id) == r['level']), None)


def template_info(tree, config=None):
    """Info lines (not rot) for template nodes holding one child or none."""
    return [f'info: {i} is a {role(i, config)} (fixed by the template) with {len(tree.children(i))} children'
            for i in sorted(tree.nodes, key=lambda x: [int(p) for p in x.split('.')])
            if role(i, config) and len(tree.children(i)) <= 1]


def limits(config=None):
    return {**LIMITS, **{k: v for k, v in ((config or {}).get('limits') or {}).items() if not k.startswith('_')}}


def sentences(text):
    return len([s for s in _SENTENCE_END.split(str(text).strip()) if s.strip()])


def length_problems(node, config=None):
    """'length: ...' reasons for over-long text: a leaf statement is one sentence of moderate length in each of its
    languages, a summary at most about two sentences; a longer explanation goes into children, not into one text."""
    lim, out = limits(config), []
    statement = node.get('statement')
    if isinstance(statement, dict):
        for lang, cap in lim['statement_chars'].items():
            text = statement.get(lang) or ''
            if len(text) > cap or sentences(text) > lim['statement_sentences']:
                out.append(f'length: statement.{lang} has {len(text)} characters in {sentences(text)} sentences; '
                           f'a leaf states one rule in one sentence of at most {cap} characters: move conditions, '
                           f'cases or explanations into children')
    summary = node.get('summary')
    if isinstance(summary, dict):
        for lang, cap in lim['summary_chars'].items():
            text = summary.get(lang) or ''
            if len(text) > cap or sentences(text) > lim['summary_sentences']:
                out.append(f'length: summary.{lang} has {len(text)} characters in {sentences(text)} sentences; a '
                           f'summary says what the subtree covers in at most {lim["summary_sentences"]} sentences '
                           f'and {cap} characters: the details belong in the children')
    return out


def _norm(text):
    return ''.join(ch for ch in text.lower() if ch.isalnum())


def _text(n, lang='zh'):
    """Title, summary and statement of a node in one language (duplicate screens)."""
    title, summary, statement = n.get('title') or {}, n.get('summary') or {}, n.get('statement') or {}
    return ''.join(v.get(lang, '') if isinstance(v, dict) else str(v) for v in (title, summary, statement))


def _has_zh(n):
    text = n.get('statement') or n.get('summary')
    return isinstance(text, dict) and 'zh' in text


def similarity(a, b):
    """Text similarity of two nodes: in Chinese when both hold Chinese prose (as the threshold was set on), else in
    English, which every node has."""
    lang = 'zh' if all(_has_zh(n) for n in (a, b)) else 'en'
    return SequenceMatcher(None, _norm(_text(a, lang)), _norm(_text(b, lang))).ratio()


def invariants(tree, ids=None, config=None):
    """Tree-shape rot as {key: 'rot: ...'}: a category with two or more children names its split; no category has a
    single child; a node has at most limits.max_children children; no two siblings are near-duplicates
    (similarity >= duplicate_similarity). `ids` are the parents to check (default: every node). Keys name the rule
    and the node, or the two texts for a duplicate, so the problems of two versions of the tree compare even when a
    change renumbers nodes."""
    config = config or load_config()
    cap, similar = limits(config)['max_children'], config['duplicate_similarity']
    out = {}
    for p in sorted(tree.nodes if ids is None else {i for i in ids if i in tree}, key=lambda i: [int(x) for x in
                                                                                               i.split('.')]):
        node, kids = tree.get(p), tree.children(p)
        if role(p, config):
            pass  # a template node: no split of its own, and one child or none is info (template_info)
        elif node.get('kind') == 'category' and len(kids) == 1:
            out[('single_child', p)] = (f'rot: {p} is a category with one child ({kids[0]}): a level needs two '
                                        f'or more cases')
        elif node.get('kind') == 'category' and len(kids) >= 2 and not node.get('split'):
            out[('split', p)] = (f'rot: {p} has {len(kids)} children but no split: name the one dimension '
                                 f'they differ by')
        if len(kids) > cap:
            out[('fanout', p)] = (f'rot: {p} has {len(kids)} children, more than {cap}: group them with a '
                                  f'regroup first')
        nodes = [(c, tree.get(c)) for c in kids]
        for x, (a, na) in enumerate(nodes):
            for b, nb in nodes[x + 1:]:
                lang = 'zh' if _has_zh(na) and _has_zh(nb) else 'en'
                ta, tb = _norm(_text(na, lang)), _norm(_text(nb, lang))
                m = SequenceMatcher(None, ta, tb)
                if m.real_quick_ratio() >= similar and m.quick_ratio() >= similar and m.ratio() >= similar:
                    out[('duplicate', frozenset((ta, tb)))] = (f'rot: {a} and {b} under {p} are near-duplicates '
                                                               f'(similarity {m.ratio():.2f}): refine one of them')
    return out


def check_node(tree, node, *, parent, segments=None, config=None, earlier=(), new=True):
    """Reasons one proposed node is rejected (empty = accepted), each prefixed by its check: format, numbers, refs,
    duplicate. `earlier` are nodes accepted before it in the same batch; `segments` maps a video ref's segment ->
    {'video': ...}."""
    config = config or load_config()
    reasons = []
    node_id = node.get('id', '')
    if node.get('parent') != parent or parent not in tree:
        reasons.append(f'parent: must be the bundle parent {parent}')
    if node_id in tree:
        reasons.append('format: id already exists')
    if node.get('kind') == 'leaf' and not LEAF_DEPTH <= depth(node_id) <= MAX_DEPTH:
        reasons.append('format: leaves sit at depth %d..%d' % (LEAF_DEPTH, MAX_DEPTH))
    if not reasons:
        chain = [tree.get(i) for i in tree.path(parent)]  # the node's ancestors suffice; no whole-tree pass
        ids = set(tree.nodes) | {n['id'] for n in earlier}
        for p in validate(Tree(chain + [node], tree.sources), ids=ids):
            if p.startswith(node_id + ':'):
                text = p[len(node_id) + 2:]
                reasons.append(('numbers: ' if text.startswith(NUMBER_PROBLEMS) else 'format: ') + text)
    if new and node.get('kind') == 'leaf' and not node.get('example'):
        reasons.append('format: a new leaf needs an example')
    reasons += length_problems(node, config)
    video = [r for r in node.get('refs', []) if isinstance(r, dict) and r.get('kind') == 'video' and 'segment' in r]
    if video:
        segments = segments or {}
        unknown = [r.get('segment') for r in video if r.get('segment') not in segments]
        videos = {segments[r['segment']]['video'] for r in video if r.get('segment') in segments}
        if unknown or len(videos) < config['min_ref_videos']:
            reasons.append(f'refs: {len(videos)} distinct videos, unknown segments {unknown}')
    others = [(i, tree.get(i)) for i in tree.children(parent)] + [(n['id'], n) for n in earlier]
    for other_id, other in others:
        score = similarity(other, node)
        if score >= config['duplicate_similarity']:
            reasons.append(f'duplicate: {other_id} similarity {score:.2f}')
    return reasons


def check_leaf(tree, node, *, parent, segments, config=None):
    """check_node for one proposed leaf."""
    reasons = [] if node.get('kind') == 'leaf' else ['format: only leaves are submitted here']
    return reasons + check_node(tree, node, parent=parent, segments=segments, config=config)


def check_batch(tree, parent, nodes, *, segments=None, config=None):
    """(per-node reasons, batch reasons) for the children proposed for one parent. A parent without children takes
    at least two at once: no single-child layer. A parent holds at most `limits.max_children` children: a flat list
    is not a tree, so a full parent needs intermediate categories instead of another sibling."""
    config = config or load_config()
    per, accepted = [], []
    for node in nodes:
        reasons = check_node(tree, node, parent=parent, segments=segments, config=config, earlier=accepted)
        per.append(reasons)
        if not reasons:
            accepted.append(node)
    batch = []
    if not tree.children(parent) and len(accepted) < 2:
        batch.append(f'single-child: {parent} has no children; propose at least two exclusive children or none')
    cap, have = limits(config)['max_children'], len(tree.children(parent))
    if have + len(nodes) > cap:
        batch.append(f'fanout: {parent} would have {have + len(nodes)} children, at most {cap}: put the case under '
                     f'the existing child it belongs to, or first group some children of {parent} under a new '
                     f'intermediate category with kx_regroup (a new split dimension from the catalogue) and attach '
                     f'there')
    return per, batch


def title_body_finding(node):
    """Screen contrasting actions for a decision present in only one side of a leaf title."""
    if node['kind'] != 'leaf':
        return ''
    title = node['title']['zh']
    parts = re.split(r'否则|反之|不然|相反', lang_text(node['statement'], 'zh'), maxsplit=1)
    if len(parts) != 2:
        return ''
    actions = (('串行', '分步', '依次', '暂放'), ('承托', '稳持', '托住'), ('轻扫', '扫开'),
               ('松手', '释放', '松开'), ('重抓', '换抓'), ('推入', '推进'), ('拉出', '抽出'),
               ('抬起', '提起'), ('旋转', '转动'), ('夹持', '夹紧'), ('退回', '撤回'))
    def named(text):
        return {group for group in actions if any(word in text for word in group)}
    head = named(title)
    left, right = map(named, parts)
    if (head & left and right - head - left) or (head & right and left - head - right):
        return 'Check whether both decisions belong under “' + title + '”: ' + ' / '.join(parts)
    return ''
