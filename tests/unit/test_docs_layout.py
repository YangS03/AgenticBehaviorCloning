"""1. Markdown under the code directories is README.md, an exempt file, or listed in the allowlist (to be merged);
2. every doc under docs/ has a status line under its title;
3. no new broken relative link in any tracked .md: existing ones are allowlisted and may only go down (stale entries
   fail, like the seam ratchet); tools/dev/check_doc_links.py lists them;
4. every docs/ directory appears in docs/README.md;
5. every anchor the links of agent workflow docs (docs/architecture/agent-workflows, offline-render.md) use names a heading of the target
   file (the verified agent text's size budgets are test_verified_blocks' lint);
6. current-state docs (src/**/README.md, INTERFACES.md, the README.md dependency-versions table) name the installed
   Newton/Warp/MuJoCo versions and existing module paths (check_doc_links.stale_facts); version-specific facts and
   kept old paths are allowlisted (version_facts, stale_paths) and may only shrink;
7. every capability-tree doc binding (binds.docs `path.md#anchor`) resolves under the runtime section rules
   (check_doc_links.broken_bindings), so renaming a bound heading fails here, not first in the agent; no allowlist.
The allowlists live in tests/unit/docs_layout_allowlist.json; shrink them when a PR fixes an entry."""
import importlib.util
import json
import posixpath
import re
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST = Path(__file__).resolve().parent / 'docs_layout_allowlist.json'
CODE_DIRS = ('src/', 'tools/', 'tests/', 'examples/', 'content/')
AGENT_DOCS = ('docs/architecture/agent-workflows/', 'docs/specs/offline-render.md')  # agent workflow developer docs
LINK = re.compile(r'\]\(([^)\s]+)\)')
COMMENT = re.compile(r'<!--.*?-->')


def slugs(text):
    """GitHub heading anchors of a Markdown text (headings in code fences skipped)."""
    found, fenced = set(), False
    for line in text.split('\n'):
        if line.startswith('```'):
            fenced = not fenced
        elif not fenced and line.startswith('#'):
            heading = COMMENT.sub('', line.lstrip('#'))
            found.add(re.sub(r'[^\w\- ]', '', heading.strip().lower()).replace(' ', '-'))
    return found


def _load(name, path):
    if not path.is_file():
        raise unittest.SkipTest("Documentation audit tools are unavailable")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


links = _load('ars_check_doc_links', ROOT / 'tools' / 'dev' / 'check_doc_links.py')


class DocsLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.allow = json.loads(ALLOWLIST.read_text(encoding='utf-8'))
        cls.files, cls.dirs, _ = links.tracked(ROOT)
        cls.md = sorted(f for f in cls.files if f.endswith('.md'))
        cls.docs_map = (ROOT / 'docs' / 'README.md').read_text(encoding='utf-8')

    def exempt(self, path):
        name = posixpath.basename(path)
        return name in self.allow['exempt_names'] or any(path.startswith(p) for p in self.allow['exempt_prefixes'])

    def test_code_directories_hold_one_readme(self):
        dev_only = ('tests/records/', 'tools/asset_library/', 'tools/dev/runtime/')
        found = {f for f in self.md if f.startswith(CODE_DIRS) and not f.startswith(dev_only) and posixpath.basename(f) != 'README.md' and not self.exempt(f)}
        allowed = set(self.allow['code_dir_md'])
        self.assertEqual(sorted(found - allowed), [], 'Markdown in a code directory must go into its README.md '
                         '(or be exempt: docs/README.md, exemption table)')
        self.assertEqual(sorted(allowed - found), [], 'merged or removed: delete these from code_dir_md')

    def test_exemptions_are_listed_in_the_docs_map(self):
        for entry in self.allow['exempt_names'] + self.allow['exempt_prefixes']:
            self.assertIn(entry.rstrip('/'), self.docs_map, f'exemption {entry} missing from the exemption table of docs/README.md')

    def test_docs_have_a_title(self):
        missing = []
        for f in self.md:
            if not f.startswith('docs/'):
                continue
            lines = (ROOT / f).read_text(encoding='utf-8').split('\n')
            if not any(line.startswith('# ') for line in lines):
                missing.append(f)
        self.assertEqual(missing, [], 'add a top-level "# Title" heading to every doc under docs/')

    def test_no_new_broken_links(self):
        new, stale = links.against(links.broken_links(ROOT), self.allow['broken_links'])
        self.assertEqual([f"{r['source']}:{r['line']}: {r['target']}" for r in new], [],
                         'new broken relative links (python tools/dev/check_doc_links.py)')
        self.assertEqual(stale, [], 'fixed links: lower or delete these broken_links entries')

    def test_current_docs_match_versions_and_modules(self):
        new, stale = links.facts_against(links.stale_facts(ROOT), self.allow)
        self.assertEqual([f"{r['source']}:{r['line']}: {r['kind']} {r['target']}" for r in new], [],
                         'stale version or module path in a current-state doc: fix it, link README.md#dependency-versions, or '
                         'allowlist a version-specific fact (python tools/dev/check_doc_links.py --facts)')
        self.assertEqual(stale, [], 'fixed: lower or delete these version_facts/stale_paths entries')

    def test_allowlists_are_sorted_and_unique(self):
        keys = [(e['source'], e['target']) for e in self.allow['broken_links']]
        self.assertEqual(keys, sorted(set(keys)))
        for name, field in (('version_facts', 'match'), ('stale_paths', 'target')):
            keys = [(e['source'], e[field]) for e in self.allow[name]]
            self.assertEqual(keys, sorted(set(keys)), name)
        self.assertEqual(self.allow['code_dir_md'], sorted(set(self.allow['code_dir_md'])))

    def test_every_docs_directory_is_on_the_map(self):
        docs = {d for d in self.dirs if d.startswith('docs/')}
        missing = []
        for d in sorted(docs):
            if d == 'docs/known-gaps':
                continue
            parts = d.split('/')[1:]
            if len(parts) == 1 and parts[0] + '/' not in self.docs_map:
                missing.append(d)
        self.assertEqual(missing, [], 'register these directories in docs/README.md')

    def test_guide_anchors_resolve(self):
        missing = []
        for f in self.md:
            if not f.startswith(AGENT_DOCS):
                continue
            for target in LINK.findall((ROOT / f).read_text(encoding='utf-8')):
                path, _, anchor = target.partition('#')
                if not anchor or '://' in path:
                    continue
                doc = (ROOT / f).parent / path if path else ROOT / f
                if doc.suffix == '.md' and doc.is_file() and anchor not in slugs(doc.read_text(encoding='utf-8')):
                    missing.append(f'{f}: {target}')
        self.assertEqual(missing, [], 'link anchors must name a heading of the target')


    def test_capability_doc_bindings_resolve(self):
        self.assertEqual(links.binding_lines(links.broken_bindings(ROOT)), [],
                         'a capability-tree binds.docs anchor names no heading: rename the binding together with the '
                         'heading (python tools/dev/check_doc_links.py)')

    def test_renamed_bound_heading_fails(self):
        # a copy of the tree, the resolver and the docs it binds; renaming one bound heading must name node and binding
        bound = sorted({d.partition('#')[0] for f in (ROOT / links.TREE).glob('*.jsonl')
                        for line in f.read_text(encoding='utf-8').splitlines() if line.strip()
                        for d in (json.loads(line).get('binds') or {}).get('docs', ())})
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / links.TREE, Path(tmp) / links.TREE)
            for rel in [links.RESOLVER, *bound]:
                (Path(tmp) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / rel, Path(tmp) / rel)
            self.assertEqual(links.broken_bindings(tmp), [])
            doc = Path(tmp) / 'docs/specs/agent-tools.md'
            text = doc.read_text(encoding='utf-8')
            heading = '\n### ars_ik\n'
            self.assertIn(heading, text)
            doc.write_text(text.replace(heading, '\n### ars_ik2\n'), encoding='utf-8')
            rows = links.broken_bindings(tmp)
        self.assertEqual([(r['node'], r['target'], r['hint']) for r in rows],
                         [('5.2', 'docs/specs/agent-tools.md#ars_ik', 'ars_ik2')])
        self.assertRegex(links.binding_lines(rows)[0], r'^content/capabilities/tree/5\.jsonl:\d+: node 5\.2 ')


if __name__ == '__main__':
    unittest.main()
