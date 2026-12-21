"""What the capability index stores for one node (index.py): its text tokenized into the FTS columns, and the
ancestor context a test point is also found by."""
import re
from pathlib import Path

from ars.agent_workflows_verified.knowledge import relations as rel, store

_CJK = '㐀-䶿一-鿿豈-﫿'
TOKEN = re.compile(f'([{_CJK}]+)|([0-9A-Za-zÀ-ɏ]+)')
LATIN = re.compile(r'^[a-zÀ-ɏ][0-9a-zÀ-ɏ]{2,}$')


def tokens(text):
    out = []
    for cjk, latin in TOKEN.findall(text):
        if cjk:
            out += [cjk[i:i + 2] for i in range(len(cjk) - 1)] + list(cjk)  # bigrams stay adjacent for phrases
        else:
            out.append(latin.lower())
    return out


def _both(value):
    """Both languages of a node text ({zh, en}, {en}, or a plain English string) as one string."""
    return ' '.join(value.values()) if isinstance(value, dict) else value or ''


def _words(value):
    """Every key and string value of a params value (a goal template, choices, pack names), nested."""
    if isinstance(value, dict):
        return [w for k, v in value.items() for w in [str(k), *_words(v)]]
    if isinstance(value, (list, tuple)):
        return [w for v in value for w in _words(v)]
    return [value] if isinstance(value, str) else []


def columns(n, context=()):
    """FTS columns of one node; the last, `context` (a test point's ancestor titles and aliases up to its capability),
    has the lowest weight: "pillow press depth" finds the press test point under the pillow capability, while a node
    whose own text matches still ranks first. The limits column also carries the params' keys and string values
    (goal kinds, pack and asset names: "bodies_in_region", "unitree g1") and the bound tool names ("ars_fk")."""
    head = [n['title']['zh'], n['title']['en']] + n.get('aliases', [])
    extra = ([it['en'] for it in rel.limits(n)] + [_both(n.get('cost'))] + [e.get('when') or '' for e in rel.edges(n)]
             + [e.get(k) or '' for e in n.get('errors') or () if isinstance(e, dict) for k in store.ERROR_FIELDS]
             + _words(n.get('params') or {}) + list((n.get('binds') or {}).get('tools') or ()))
    return [' '.join(tokens(' '.join(head))), ' '.join(tokens(_both(n.get('summary')))),
            ' '.join(tokens(' '.join(_both(n.get(k)) for k in ('statement', 'example', 'tests', 'how_simulated', 'how_to_use')))),
            ' '.join(tokens(_both(n.get('note')))), ' '.join(tokens(' '.join(extra))), ' '.join(tokens(' '.join(context)))]


class Near:
    """Ancestors of the nodes of one shard, read from that shard or (once each) from the shard above it."""

    def __init__(self, root, nodes):
        self.root, self.nodes, self.read = root, {n['id']: n for n in nodes}, set()

    def get(self, node_id):
        if node_id not in self.nodes and store.shard_of(node_id) not in self.read:
            stem = store.shard_of(node_id)
            self.read.add(stem)
            path = Path(self.root) / store.TREE_DIR / f'{stem}.jsonl'
            if path.is_file():
                self.nodes.update({n['id']: n for n in store.read_shard(path)})
        return self.nodes.get(node_id)

    def context(self, n):
        """Titles (both languages) and aliases of a test point's ancestors up to its capability; () for other kinds."""
        out, i = [], n['parent'] if n.get('kind') == 'testpoint' else ''
        while i:
            a = self.get(i)
            if not a:
                break
            out += [a['title']['zh'], a['title']['en']] + list(a.get('aliases') or ())
            if a.get('kind') != 'testpoint':
                break
            i = a['parent']
        return out
