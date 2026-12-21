"""Citations of capability-tree nodes from outside the tree: docs, READMEs, examples, tests, code comments and
strings that name a node id ("capability 3.1.1", "考点 3.6.1.2", "能力树 2.2.9 和 2.2.10", `capabilities:6.4`), the
`capabilities` lists of example capabilities.json files, and shard paths (content/capabilities/tree/<id>.jsonl).

`ars tree check` fails on a citation of an id the tree no longer has; when the move ledger (moves.jsonl) forwards the
id, the problem names the current id, so a restructure updates its citations with the same ledger it writes. A line
that cites a test's own fixture tree says "fixture tree" and is skipped."""
import json
import re
import subprocess
from pathlib import Path

from ars.base.contracts.scene.repo import git_command

ID = r'[1-9]\d*(?:\.\d+)+'
JOIN = r'\s*(?:,|、|，|/|和|与|及|and|or)\s*'
CITE = re.compile(r'(?:capabilit(?:y|ies)|captree|test[ -]?points?|考点|能力树?)(?::|\W{0,3})'
                  r'(' + ID + r'(?:' + JOIN + ID + r')*)(?!\.?[0-9A-Za-z_])', re.I)
SHARD = re.compile(r'content/capabilities/tree/(' + ID + r')\.jsonl')
SUFFIXES = ('.md', '.py', '.toml', '.json', '.txt', '.yaml', '.yml', '.mjs', '.js', '.sh', '.ps1')
SKIP = ('content/capabilities/', 'tests/records/', 'third_party/')
MAX_BYTES = 1 << 20
FIXTURE = 'fixture tree'  # a line that cites a test's own fixture tree, not content/capabilities, says so


def files(repo):
    """Tracked and untracked (not ignored) text files of the checkout that may cite a node."""
    run = subprocess.run([*git_command(repo), 'ls-files', '--cached', '--others', '--exclude-standard'],
                         capture_output=True, text=True)
    names = run.stdout.split('\n') if run.returncode == 0 else []
    return sorted({f for f in names if f.endswith(SUFFIXES) and not f.startswith(SKIP)})


def scan(repo, paths=None):
    """[(path, line, id, what)] of every citation in `paths` (default: `files(repo)`); `what` is 'node' or 'shard'."""
    repo, out = Path(repo), []
    for rel in paths if paths is not None else files(repo):
        p = repo / rel
        try:
            if p.stat().st_size > MAX_BYTES:
                continue
            text = p.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            continue
        lines = text.splitlines()
        if Path(rel).name == 'capabilities.json':
            try:
                listed = json.loads(text).get('capabilities') or []
            except (ValueError, AttributeError):
                listed = []
            for i in map(str, listed):
                out.append((rel, next((k for k, l in enumerate(lines, 1) if f'"{i}"' in l), 1), i, 'node'))
            continue
        for k, line in enumerate(lines, 1):
            if FIXTURE in line:
                continue
            for m in CITE.finditer(line):
                out += [(rel, k, i, 'node') for i in re.findall(ID, m.group(1))]
            out += [(rel, k, m.group(1), 'shard') for m in SHARD.finditer(line)]
    return out


def moved_to(node_id, moves, ids):
    """The current id a stale citation means: followed through the moves from the last one that moved `node_id` on
    (an id freed by an early reorganisation may name another node later, so the older moves do not apply); None
    when no move names it or the chain ends at an id the tree does not have."""
    last = max((k for k, m in enumerate(moves) if node_id in m['moves']), default=None)
    if last is None:
        return None
    for m in moves[last:]:
        node_id = m['moves'].get(node_id, node_id)
    return node_id if node_id in ids else None


def problems(repo, ids, moves, shards):
    """One line per citation of a node id not in `ids` (the tree's ids), naming the id moves.jsonl forwards it to
    when there is one, and per shard path whose stem is not in `shards`."""
    from ars.agent_workflows_verified.knowledge import store
    out = []
    for rel, line, i, what in scan(repo):
        if what == 'shard':
            if i not in shards:
                out.append(f'{rel}:{line}: cites shard {i}.jsonl, which does not exist'
                           + (f'; node {i} is in {store.shard_of(i)}.jsonl' if i in ids else ''))
        elif i not in ids:
            now = moved_to(i, moves, ids)
            out.append(f'{rel}:{line}: cites capability node {i}, which no longer exists'
                       + (f'; it moved to {now}' if now else ''))
    return out
