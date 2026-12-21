"""Links between tree nodes and the repository (any ars.ktree.v2 tree; README "Code links").

Forward links are a node's `binds` {fields, symbols, tools, examples, tests, docs}: `module:Class.attr` for fields
and symbols, agent tool names, repository paths for examples and tests, and `path.md#anchor` for docs. Reverse
links (code -> nodes) are never written next to the code: the derived index (index.py, `links` table) computes them
from the binds, and `ars tree links` / `ars tree impact` query them. Stdlib only: symbols resolve by reading the
source with `ast`, never by importing it."""
import ast
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from ars.base.contracts.agent.docs_index import section_span

BINDS = ('fields', 'symbols', 'tools', 'examples', 'tests', 'docs')
PATH_BINDS = ('examples', 'tests', 'docs')
CODE_BINDS = ('fields', 'symbols')
TOOL_DIR = 'src/ars/front/agent_terminal'  # where agent tools are registered and implemented
_GAP_ID = re.compile(r'^KG-[A-Z]+-\d+$')


def witness_kind(spec):
    """How a limit's witness resolves (relations.py): 'gap' (KG-...), 'tests' (a repository path), 'symbols'
    (module:Symbol), else None."""
    if not isinstance(spec, str) or not spec:
        return None
    if _GAP_ID.match(spec):
        return 'gap'
    if '/' in spec and ':' not in spec:
        return 'tests'
    return 'symbols' if ':' in spec else None


def witnesses(node):
    """The witness specs of a node's limits ([{en, witness}] items; plain-string limits have none)."""
    raw = node.get('limits')
    return [w for it in (raw if isinstance(raw, list) else ()) if isinstance(it, dict)
            for w in it.get('witness') or () if isinstance(w, str)]


def repo_root():
    """The checkout code links resolve against: ARS_CATALOGUE_ROOT, else the checkout holding this package."""
    explicit = os.environ.get('ARS_CATALOGUE_ROOT')
    return Path(explicit) if explicit else Path(__file__).resolve().parents[4]


def module_file(module, repo=None):
    """Repository path of a dotted module under src/ ('' when neither x.py nor x/__init__.py exists)."""
    repo = Path(repo or repo_root())
    base = 'src/' + module.replace('.', '/')
    for rel in (base + '.py', base + '/__init__.py'):
        if (repo / rel).is_file():
            return rel
    return ''


def _path_file(spec, repo):
    rel = spec.partition('#')[0].strip('/')
    return rel + '/' if (Path(repo) / rel).is_dir() else rel


@lru_cache(maxsize=4)
def _tool_sites(repo):
    """{tool name: [(file, (first line, last line))]}: its registry entries and its method in TOOL_DIR."""
    out = {}
    folder = Path(repo) / TOOL_DIR
    key = re.compile(r"""^(\s*)['"](ars_[a-z0-9_]+)['"]\s*:""")
    for path in sorted(folder.rglob('*.py')):
        rel = path.relative_to(repo).as_posix()
        text = path.read_text(encoding='utf-8')
        lines = text.splitlines()
        starts = [(i + 1, m.group(1), m.group(2)) for i, line in enumerate(lines) for m in [key.match(line)] if m]
        for line, indent, name in starts:
            end = len(lines)
            for k in range(line, len(lines)):  # lines[k] is line k + 1: the entry ends before the next line that
                stripped = lines[k].lstrip()   # is not indented deeper than the key
                if stripped and len(lines[k]) - len(stripped) <= len(indent):
                    end = k
                    break
            out.setdefault(name, []).append((rel, (line, max(line, end))))
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('ars_'):
                out.setdefault(node.name, []).append((rel, (node.lineno, node.end_lineno)))
    return out


def targets(node, repo=None):
    """[(bind kind, target as written, repository file)] of one node; a directory binding's file ends with /."""
    repo = str(repo or repo_root())
    out = []
    for kind in BINDS:
        for spec in (node.get('binds') or {}).get(kind, ()):
            if kind in PATH_BINDS:
                out.append((kind, spec, _path_file(spec, repo)))
            elif kind in CODE_BINDS:
                out.append((kind, spec, module_file(spec.partition(':')[0], repo)))
            else:
                files = sorted({f for f, _ in _tool_sites(repo).get(spec, ())})
                out += [(kind, spec, f) for f in files] or [(kind, spec, '')]
    for spec in witnesses(node):  # a change to a limit's deciding code or test may void the limit (ars tree impact)
        kind = witness_kind(spec)
        if kind == 'tests':
            out.append(('witness', spec, _path_file(spec, repo)))
        elif kind == 'symbols':
            out.append(('witness', spec, module_file(spec.partition(':')[0], repo)))
    from ars.agent_workflows_verified.knowledge import card  # a capability's explicit link_groups (card.py)
    return out + card.link_targets(node, repo)


# ------------------------------------------------------------------ resolving
@lru_cache(maxsize=256)
def _parsed(path):
    return ast.parse(Path(path).read_text(encoding='utf-8'))


def _defined(body, name):
    """The statement in `body` that defines `name` (def, class, assignment, import), else None."""
    for st in body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and st.name == name:
            return st
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == name:
            return st
        if isinstance(st, ast.Assign):
            for t in st.targets:
                names = [e for e in ast.walk(t) if isinstance(e, ast.Name)]
                if any(e.id == name for e in names):
                    return st
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split('.')[0]) == name for a in st.names):
                return st
        if isinstance(st, (ast.If, ast.Try)):  # guarded definitions
            inner = [*st.body, *getattr(st, 'orelse', ()), *getattr(st, 'finalbody', ()),
                     *(s for h in getattr(st, 'handlers', ()) for s in h.body)]
            found = _defined(inner, name)
            if found is not None:
                return found
    return None


def symbol_span(repo, spec):
    """(file, (first, last line)) of `module:attr.sub` (the whole module when there is no attr), or (file, None)
    when the module exists but the attribute is not defined statically, or ('', None) for a missing module."""
    module, _, chain = spec.partition(':')
    rel = module_file(module, repo)
    if not rel:
        return '', None
    tree = _parsed(str(Path(repo) / rel))
    if not chain:
        return rel, (1, max(1, len(Path(repo, rel).read_text(encoding='utf-8').splitlines())))
    body, st = tree.body, None
    for part in chain.split('.'):
        st = _defined(body, part)
        if st is None:
            return rel, None
        body = st.body if isinstance(st, ast.ClassDef) else []
    return rel, (st.lineno, st.end_lineno)


def spans(repo, kind, spec):
    """[(file, span or None for the whole file)] that a binding covers; [] when it does not resolve."""
    repo = str(repo)
    if kind == 'witness':
        kind = witness_kind(spec)
        if kind not in ('tests', 'symbols'):
            return []
    if kind in CODE_BINDS:
        rel, span = symbol_span(repo, spec)
        return [(rel, span)] if rel and span else []
    if kind == 'tools':
        return list(_tool_sites(repo).get(spec, ()))
    rel, _, anchor = spec.partition('#')
    path = Path(repo) / rel
    if not path.exists():
        return []
    if anchor:
        span = section_span(path, anchor) if path.is_file() else None
        return [(rel, span)] if span else []
    return [(_path_file(rel, repo), None)]


def problems(nodes, repo=None):
    """'id: text' for every binding that does not resolve (missing file, symbol, field, tool or doc anchor)."""
    repo = repo or repo_root()
    out = []
    for n in nodes:
        binds = n.get('binds') or {}
        if not isinstance(binds, dict) or set(binds) - set(BINDS):
            out.append(f"{n['id']}: binds must be an object with keys from {list(BINDS)}")
            continue
        for kind in BINDS:
            for spec in binds.get(kind, ()):
                if not isinstance(spec, str) or not spec:
                    out.append(f"{n['id']}: {kind} entries are non-empty strings")
                elif kind == 'fields' and ':' not in spec:
                    out.append(f"{n['id']}: field {spec} is module:Class.field")
                elif not spans(repo, kind, spec):
                    out.append(f"{n['id']}: {kind} {spec} does not resolve")
    return out


# ------------------------------------------------------------------ impact
def changed_lines(repo, revs=(), files=()):
    """{repository path: set of changed lines of the new side, or None for the whole file}. `files` are taken whole;
    `revs` go to `git diff -U0` as given (default: the merge base with origin/main, so the branch's commits and the
    uncommitted edits); untracked files count whole."""
    repo = str(repo)
    out = {Path(f).as_posix().strip('/'): None for f in files}
    if files and not revs:
        return out
    worktree = len(revs) <= 1 and not any('..' in r for r in revs)  # diffing against the working tree
    if not revs:
        base = subprocess.run(['git', '-C', repo, 'merge-base', 'origin/main', 'HEAD'], capture_output=True, text=True)
        revs = [base.stdout.strip() or 'HEAD']
    diff = subprocess.run(['git', '-C', repo, 'diff', '-U0', '--no-color', '--no-renames', *revs, '--'],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', check=True).stdout
    old = current = None
    for line in diff.splitlines():
        if line.startswith('--- '):
            name = line[4:].strip()
            old = name[2:] if name.startswith('a/') else None
        elif line.startswith('+++ '):
            name = line[4:].strip()
            current = None if name == '/dev/null' else name[2:] if name.startswith('b/') else name
            if current:
                out.setdefault(current, set())
            elif old:
                out[old] = None  # deleted: every binding into it is gone
        elif line.startswith('@@') and current is not None and out.get(current) is not None:
            m = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', line)
            start, count = int(m.group(1)), int(m.group(2) or 1)
            out[current].update(range(start, start + count) if count else (start, start + 1))
    if worktree:
        extra = subprocess.run(['git', '-C', repo, 'ls-files', '--others', '--exclude-standard'], capture_output=True,
                               text=True).stdout.split()
        out.update({f: None for f in extra})
    return out


def impact(repo, rows, changes):
    """Nodes whose bound code, files or doc sections changed: {node id: [(bind kind, target, why)]}. `rows` are
    (node id, kind, target, file) from the index; a binding that no longer resolves is reported as gone."""
    hits = {}
    for node_id, kind, target, file in rows:
        if file.endswith('/'):
            if any(f.startswith(file) for f in changes):
                hits.setdefault(node_id, []).append((kind, target, 'files below it changed'))
            continue
        if file not in changes:
            continue
        covered = [s for s in spans(repo, kind, target) if s[0] == file]
        lines = changes[file]
        if not covered:
            hits.setdefault(node_id, []).append((kind, target, 'gone: no longer resolves'))
        elif lines is None or any(span is None or any(span[0] <= x <= span[1] for x in lines) for _, span in covered):
            hits.setdefault(node_id, []).append((kind, target, 'changed'))
    return hits


_LINK_SQL = ('SELECT n.id, n.title_zh, n.title_en, n.kind, l.kind, l.target, l.file FROM links l '
             'JOIN nodes n ON n.rowid=l.node WHERE ')


def linked(index, file='', target='', below=False):
    """Reverse links: nodes whose binds point at `file` (a repository path; with `below`, every path under that
    directory) or at `target` (a bound symbol, field, tool or path as written, or a symbol inside it):
    [{id, title, kind, bind, target, file}] in tree order."""
    conn = index.conn
    if target:
        rows = conn.execute(_LINK_SQL + 'l.target=? OR l.target LIKE ? ORDER BY n.skey', (target, target + '.%'))
    elif below:
        rows = conn.execute(_LINK_SQL + 'l.file>=? AND l.file<? ORDER BY n.skey', (file, file + '\uffff'))
    else:
        rows = conn.execute(_LINK_SQL + 'l.file=? ORDER BY n.skey', (file,))
    return [{'id': r[0], 'title': {'zh': r[1], 'en': r[2]}, 'kind': r[3], 'bind': r[4], 'target': r[5], 'file': r[6]}
            for r in rows.fetchall()]


ACK = re.compile(r'^Tree-ack:\s*(.+)$', re.MULTILINE)


def acks(repo, changes):
    """Node ids acknowledged in the commit messages of the given revision range (`Tree-ack: 3.1, 3.4`, or
    `tree:id`): the PR author checked that their text still holds although their bound code changed."""
    rng = [r if '..' in r else f'{r}..HEAD' for r in changes if not (Path(repo) / r).exists()]
    if not rng:  # only an explicit revision range (the gate passes base..head) has commit messages to read
        return set()
    log = subprocess.run(['git', '-C', str(repo), 'log', '--format=%B', *rng, '--'], capture_output=True, text=True,
                         encoding='utf-8', errors='replace').stdout
    return {i.strip() for m in ACK.findall(log) for i in m.split(',') if i.strip()}
