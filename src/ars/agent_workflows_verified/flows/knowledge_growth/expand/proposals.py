"""Independent judgments and persisted change proposals."""
import json
import os
import uuid
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.tree_growth import decide, judge_ok

SCHEMA = 'ars.ktree-proposal.v1'
DIR = 'proposals'
STATUSES = ('queued', 'judged', 'superseded', 'applied', 'rejected', 'stale')


def path(root, pid):
    return Path(root) / DIR / f'{pid}.json'


def save(root, p):
    """Write one proposal atomically (callers hold the root's kx lock)."""
    target = path(root, p['id'])
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.tmp')
    tmp.write_text(json.dumps(p, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, target)
    return p['id']


def new(root, fields):
    """Queue a new proposal and return its id."""
    p = dict(fields, schema=SCHEMA, id='p' + uuid.uuid4().hex[:10], status='queued', judges=[],
             history=[{'t': fields.get('t'), 'status': 'queued', 'by': fields.get('session')}])
    return save(root, p)


def read(root, pid):
    f = path(root, pid)
    if not f.exists():
        raise ValueError(f'no proposal {pid}')
    return json.loads(f.read_text(encoding='utf-8'))


def _line(i, n):
    if n is None:
        return f'- {i}: (none)'
    t = n.get('title') or {}
    text = n.get('statement') or n.get('summary') or {}
    text = {'en': text} if isinstance(text, str) else text  # capability-tree prose is plain English
    body, en = text.get('zh') or text.get('en', ''), text.get('en', '') if text.get('zh') else ''
    extra = ''.join(f' | {k}: {v.get("en") if isinstance(v, dict) else v}' for k, v in
                    (('example', n.get('example')), ('split', n.get('split')), ('note', n.get('note'))) if v)
    return f'- {i} [{n.get("kind")}{", flagged" if "flag" in n else ""}] {t.get("zh", "")} / {t.get("en", "")}: {body}' + \
        (f' / {en}' if en else '') + extra


def brief(p):
    """What a judge is shown: the change, its rationale and assignment, the place in the
    tree, the nodes before and after, and the evidence records with their gists; never the proposer's transcript."""
    a = p.get('args') or {}
    out = ['Change: ' + '; '.join(f'{x["kind"].replace("_", " ")} at level {x["depth"]} ({x["node"]})'
                                  for x in p.get('parts') or []), f'Tool: {p.get("tool")}',
           'Rationale: ' + (p.get('rationale') or '(none given)')]
    if p.get('tool') == 'kx_resplit':
        out.append(f'New split of {a.get("node")}: {(a.get("split") or {}).get("en")}')
        out += [f'  value {(g.get("title") or {}).get("en")}: members {g.get("members") or "(none yet)"}'
                for g in a.get('groups') or []] + [f'  stays as its own value: {s}' for s in a.get('stay') or []]
    elif p.get('tool') == 'kx_regroup':
        out.append(f'Regroup under {a.get("parent")}: members {a.get("members")} into a new category split by '
                   f'{((a.get("category") or {}).get("split") or {}).get("en")}')
    elif p.get('tool') == 'kx_move':
        out.append(f'Move {a.get("nodes")} under {a.get("to")}')
    ctx = p.get('context') or {}
    out.append('Place in the tree (top down):')
    out += [f'- {c["id"]} {(c.get("title") or {}).get("en", "")}' + (f' | split: {c["split"].get("en")}'
                                                                     if isinstance(c.get('split'), dict) else '')
            for c in ctx.get('path') or []] or ['- (the top level)']
    out.append('Its children now: ' + ', '.join(f'{c["id"]} {(c.get("title") or {}).get("en", "")}'
                                                + (' [flagged]' if c.get('flag') else '')
                                                for c in ctx.get('siblings') or []))
    out.append('Before:')
    out += [_line(i, n) for i, n in sorted((p.get('before') or {}).items())]
    out.append('After:')
    out += [_line(i, n) for i, n in sorted((p.get('after') or {}).items())]
    out.append(f'Evidence: {len(p.get("records") or [])} records from {p.get("sources")} sources; nodes named: '
               f'{", ".join(p.get("evidence") or []) or "none"}')
    out += [f'- {g["node"]} {g["record"][1]} {g["record"][2]}: {g["gist"]}' for g in p.get('gists') or []]
    return '\n'.join(out)


def listing(root, statuses=None):
    """Every proposal of a root, oldest first, optionally only those in `statuses`."""
    folder = Path(root) / DIR
    out = [read(root, f.stem) for f in sorted(folder.glob('p*.json'))] if folder.exists() else []
    out = [p for p in out if not statuses or p.get('status') in statuses]
    return sorted(out, key=lambda p: (p.get('t') or '', p['id']))
