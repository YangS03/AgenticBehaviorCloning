"""Relative links in every tracked Markdown file: which ones point at nothing.

  python tools/dev/check_doc_links.py [--repo <checkout>] [--allowlist tests/unit/docs_layout_allowlist.json] [--json <out>]

A link is broken when its path (anchor and query dropped) is neither a tracked file nor a directory of tracked files
(paths inside a submodule count as present). Links inside fenced code blocks and inline code are not links.
Link anchors are not checked. Without --allowlist it lists every broken link and exits 1 if there is any; with it,
only links not in the allowlist's "broken_links" fail, and allowlist entries that are no longer broken are reported
as stale (the allowlist may only shrink: tests/unit/test_docs_layout.py enforces both).
Run it before pushing a PR that moves, renames or deletes files. Standard library only.

It also checks every capability-tree doc binding (`binds.docs` in content/capabilities/tree/*.jsonl, `path.md#anchor`)
with the checkout's own section resolver (src/ars/base/contracts/agent/docs_index.py, the rule ars_docs_read and
`ars tree check` use): a renamed heading or moved file is reported as shard:line, node and binding, with the closest
current heading slug as a hint. Unresolved bindings always fail; they are never allowlisted (fix the binding or the
heading in the same PR).

--facts checks current-state docs (src/**/README.md, every INTERFACES.md and the README.md version table) instead:
a Newton/Warp/MuJoCo/mujoco-warp version that is not a prefix of the installed one ("1.8+" means at least 1.8), an
`ars.<package>...` (or `world.physics...`-style) dotted path that names no tracked module or no top-level name of that
module, and a `dir/file.py` path that is no tracked file's suffix (link targets are left to the link check).
Version-specific facts are allowlisted as "version_facts" ({source, match[, count]}), old paths kept on purpose as
"stale_paths" ({source, target[, count]}); both lists may only shrink (tests/unit/test_docs_layout.py).
"""
import argparse
import ast
import difflib
import importlib.metadata
import importlib.util
import json
import posixpath
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

INLINE = re.compile(r'\]\(\s*(<[^>\n]*>|[^)\s]+)(?:\s+"[^"\n]*")?\s*\)')
REFDEF = re.compile(r'^[ ]{0,3}\[[^\]\n]+\]:[ \t]*(<[^>\n]*>|\S+)', re.M)
HTML = re.compile(r'(?:href|src)="([^"\n]+)"')
SCHEME = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*:')
INLINE_CODE = re.compile(r'(`+)(?:(?!\1).)+?\1')


def mask_code(text):
    """Blank out fenced code blocks and inline code spans, keeping offsets."""
    out, fence, pos = list(text), None, 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        opening = fence is None and stripped.startswith(('```', '~~~'))
        if opening or fence is not None:
            for i in range(pos, pos + len(line)):
                if out[i] not in '\r\n':
                    out[i] = ' '
            if opening:
                fence = stripped[:3]
            elif stripped.startswith(fence):
                fence = None
        pos += len(line)
    return INLINE_CODE.sub(lambda m: ' ' * len(m.group(0)), ''.join(out))


def links(text):
    """(offset, target) of every link target in a Markdown text."""
    masked = mask_code(text)
    for rx in (INLINE, REFDEF, HTML):
        for m in rx.finditer(masked):
            target = text[m.start(1):m.end(1)]
            if target.startswith('<') and target.endswith('>'):
                target = target[1:-1]
            yield m.start(1), target


# The verified agent text (assemble.write_docs) links its docs by their package-relative names.
VERIFIED = 'src/ars/agent_workflows_verified/'


def resolve(source, target):
    """Repo-relative path a relative link in `source` points to, or None for URLs and same-page anchors."""
    if not target or target.startswith(('#', '//')) or SCHEME.match(target):
        return None
    path = unquote(target.split('#', 1)[0].split('?', 1)[0])
    if not path:
        return None
    if path.startswith('/'):
        return posixpath.normpath(path.lstrip('/'))
    if source.startswith(VERIFIED) and not path.startswith('.'):
        return posixpath.normpath(posixpath.join(VERIFIED, path))  # agent text links name docs by package name
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), path))


def tracked(repo):
    """(files, directories, submodule paths) tracked by git in `repo`."""
    rows = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '-s', '-z'], text=True, encoding='utf-8').split('\0')
    files, gitlinks = set(), []
    for row in filter(None, rows):
        meta, path = row.split('\t', 1)
        files.add(path)
        if meta.startswith('160000 '):
            gitlinks.append(path)
    dirs = set()
    for f in files:
        d = posixpath.dirname(f)
        while d and d not in dirs:
            dirs.add(d)
            d = posixpath.dirname(d)
    return files, dirs, gitlinks


def broken_links(repo):
    """Sorted list of {source, line, target, resolved} for every broken relative link."""
    repo = Path(repo)
    files, dirs, gitlinks = tracked(repo)
    rows = []
    for name in sorted(f for f in files if f.endswith('.md')):
        try:
            text = (repo / name).read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            continue
        for offset, target in links(text):
            path = resolve(name, target)
            if path is None or path in files or path in dirs or path == '.' \
                    or any(path.startswith(g + '/') for g in gitlinks):
                continue
            rows.append({'source': name, 'line': text.count('\n', 0, offset) + 1, 'target': target, 'resolved': path})
    return rows


TREE = 'content/capabilities/tree'
RESOLVER = 'src/ars/base/contracts/agent/docs_index.py'


def section_resolver(repo):
    """The checkout's docs_index module (standard library only): its section_span/headings are the runtime rules."""
    spec = importlib.util.spec_from_file_location('ars_docs_index_checked', Path(repo) / RESOLVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def broken_bindings(repo):
    """[{source, line, node, target, problem, hint}] for every capability-tree binds.docs entry whose file is missing or
    whose #anchor names no heading under docs_index.section_span; hint is the closest current heading slug or ''."""
    repo = Path(repo)
    index = section_resolver(repo)
    rows = []
    for shard in sorted((repo / TREE).glob('*.jsonl')):
        for number, line in enumerate(shard.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            node = json.loads(line)
            for spec in (node.get('binds') or {}).get('docs', ()):
                rel, _, anchor = str(spec).partition('#')
                path, problem, hint = repo / rel, '', ''
                if not path.is_file():
                    problem = 'no such file'
                elif anchor and index.section_span(path, anchor) is None:
                    problem = 'no heading with this anchor'
                    hint = next(iter(difflib.get_close_matches(anchor, [a for _, _, a in index.headings(path)], 1, 0.3)), '')
                if problem:
                    rows.append({'source': f'{TREE}/{shard.name}', 'line': number, 'node': node.get('id', '?'),
                                 'target': spec, 'problem': problem, 'hint': hint})
    return rows


def binding_lines(rows):
    return [f"{r['source']}:{r['line']}: node {r['node']} binds.docs {r['target']}: {r['problem']}"
            + (f" (closest heading now: #{r['hint']})" if r['hint'] else '') for r in rows]


VERSION = re.compile(r'\b(MuJoCo[- ]Warp|mujoco[-_]warp|warp-lang|Warp|Newton|MuJoCo)(?:==|\s+)v?(\d+(?:\.\d+){0,2})(\+?)', re.I)
PACKAGES = {'mujoco-warp': 'mujoco-warp', 'mujoco_warp': 'mujoco-warp', 'mujoco warp': 'mujoco-warp',
            'warp-lang': 'warp-lang', 'warp': 'warp-lang', 'newton': 'newton', 'mujoco': 'mujoco'}
TABLE_ROW = re.compile(r'^\|\s*(newton|warp-lang|mujoco|mujoco-warp)\s*\|\s*([^|\s]+)\s*\|')  # README.md Dependency versions
SLASH_PY = re.compile(r'(?<![\w./-])((?:[\w-]+/)+[\w-]+\.py)\b')
LINK_TARGET = re.compile(r'\]\([^)\s]*\)')


def current_docs(files):
    """Current-state docs the facts check covers (history/ folders are frozen records)."""
    return sorted(f for f in files if '/history/' not in f and (f == 'README.md' or f.endswith('/INTERFACES.md')
                  or f == 'INTERFACES.md' or (f.startswith('src/') and f.endswith('/README.md'))))


def installed_versions():
    """{package: version string} of the installed physics stack (packages not installed are skipped)."""
    out = {}
    for name in set(PACKAGES.values()):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def release(version):
    return tuple(int(x) for x in re.match(r'\d+(?:\.\d+)*', version).group(0).split('.'))


def _top_names(path, cache={}):
    if path not in cache:
        try:
            body = ast.parse(path.read_text(encoding='utf-8')).body
        except (OSError, SyntaxError, UnicodeDecodeError):
            body = []
        names = set()
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split('.')[0] for a in node.names)
        cache[path] = names
    return cache[path]


def module_problem(repo, files, dirs, token):
    """Why a dotted ars path does not resolve, or None (also None when it is not a module path, e.g. a schema id)."""
    parts = token.split('.')
    if parts[0] == 'ars':
        parts = parts[1:]
    path, resolved = 'src/ars', 0
    for i, part in enumerate(parts):
        if f'{path}/{part}' in dirs:
            path, resolved = f'{path}/{part}', resolved + 1
            continue
        if f'{path}/{part}.py' in files:
            rest = parts[i + 1:]
            if rest and rest[0] not in _top_names(repo / f'{path}/{part}.py'):
                return f'{rest[0]} is not defined in {path}/{part}.py'
            return None
        if resolved and f'{path}/__init__.py' in files and part in _top_names(repo / f'{path}/__init__.py'):
            return None
        return None if resolved < 2 and not token.startswith('ars.') or resolved < 1 else f'no module {path}/{part}'
    return None


def stale_facts(repo, versions=None):
    """[{source, line, kind, target}] for current-state docs: wrong versions, dotted paths and file paths."""
    repo = Path(repo)
    files, dirs, _ = tracked(repo)
    versions = installed_versions() if versions is None else versions
    tops = sorted({d.split('/')[2] for d in dirs if d.count('/') >= 2 and d.startswith('src/ars/')})
    dotted = re.compile(r'(?<![\w./-])((?:ars\.)?(?:' + '|'.join(tops) + r')(?:\.[A-Za-z_]\w*)+)')
    rows = []
    for name in current_docs(files):
        for number, line in enumerate((repo / name).read_text(encoding='utf-8').split('\n'), 1):
            bare = LINK_TARGET.sub(' ', line)
            row = TABLE_ROW.match(line) if name == 'README.md' else None
            if row and row.group(1) in versions and row.group(2) != versions[row.group(1)]:
                rows.append({'source': name, 'line': number, 'kind': 'version', 'target': f'{row.group(1)} {row.group(2)}'})
            for m in VERSION.finditer(bare):
                have = versions.get(PACKAGES[re.sub(r'\s+', ' ', m.group(1).lower())])
                said = tuple(int(x) for x in m.group(2).split('.'))
                have = have and release(have)[:len(said)]
                if have and (have < said if m.group(3) else have != said):
                    rows.append({'source': name, 'line': number, 'kind': 'version', 'target': m.group(0)})
            for m in dotted.finditer(bare):
                token = m.group(1)
                if not token.endswith(('.py', '.md', '.json', '.js', '.mjs')) and module_problem(repo, files, dirs, token):
                    rows.append({'source': name, 'line': number, 'kind': 'module', 'target': token})
            for m in SLASH_PY.finditer(bare):
                token = m.group(1)
                if token not in files and not any(f.endswith('/' + token) for f in files):
                    rows.append({'source': name, 'line': number, 'kind': 'path', 'target': token})
    return rows


def facts_against(rows, allow):
    """(new, stale) against allowlist "version_facts" ({source, match}) and "stale_paths" ({source, target})."""
    allowed = [dict(e, target=e['match']) for e in allow.get('version_facts', [])] + allow.get('stale_paths', [])
    return against(rows, allowed)


def against(rows, allowed):
    """(new, stale): broken links beyond the allowlist's counts, and allowlist entries with fewer occurrences now."""
    have = Counter((r['source'], r['target']) for r in rows)
    want = Counter({(e['source'], e['target']): e.get('count', 1) for e in allowed})
    new = [r for r in rows if have[(r['source'], r['target'])] > want[(r['source'], r['target'])]]
    stale = sorted(k for k in want if have[k] < want[k])
    return new, stale


def allowlist_entries(rows):
    counts = Counter((r['source'], r['target']) for r in rows)
    return [{'source': s, 'target': t, 'count': n} for (s, t), n in sorted(counts.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--allowlist', type=Path, help='JSON with a "broken_links" list (tests/unit/docs_layout_allowlist.json)')
    parser.add_argument('--json', type=Path, help='also write every broken link here')
    parser.add_argument('--print-allowlist', action='store_true', help='print the current broken links as allowlist entries')
    parser.add_argument('--facts', action='store_true', help='check versions and module paths in current-state docs')
    args = parser.parse_args()
    if args.facts:
        rows = stale_facts(args.repo)
        new, stale = facts_against(rows, json.loads(args.allowlist.read_text(encoding='utf-8')) if args.allowlist else {})
        for r in new:
            print(f"NEW    {r['source']}:{r['line']}: {r['kind']} {r['target']}")
        for s, t in stale:
            print(f'STALE  {s}: {t} (fixed: remove it from the allowlist)')
        print(f'{len(rows)} stale facts; {len(new)} new, {len(stale)} stale allowlist entries')
        return 1 if new or stale else 0
    bindings = binding_lines(broken_bindings(args.repo))
    for text in bindings:
        print(f'BINDING {text}')
    if bindings:
        print(f'{len(bindings)} capability-tree doc bindings do not resolve: fix the binding or the heading')
    rows = broken_links(args.repo)
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    if args.print_allowlist:
        print(json.dumps(allowlist_entries(rows), ensure_ascii=False, indent=1))
        return 0
    if args.allowlist:
        allowed = json.loads(args.allowlist.read_text(encoding='utf-8'))['broken_links']
        new, stale = against(rows, allowed)
        for r in new:
            print(f"NEW    {r['source']}:{r['line']}: {r['target']}")
        for s, t in stale:
            print(f'STALE  {s}: {t} (fixed: remove it from the allowlist)')
        print(f'{len(rows)} broken links ({sum(e.get("count", 1) for e in allowed)} allowed); {len(new)} new, {len(stale)} stale')
        return 1 if new or stale or bindings else 0
    for r in rows:
        print(f"{r['source']}:{r['line']}: {r['target']}")
    print(f'{len(rows)} broken links')
    return 1 if rows or bindings else 0


if __name__ == '__main__':
    sys.exit(main())
