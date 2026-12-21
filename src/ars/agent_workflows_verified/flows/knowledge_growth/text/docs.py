"""Text sources -> reading units for the text-attach sessions. Stdlib only; PDFs go through the system `pdftotext`.

A unit is one section of a document (wiki page, HTML, Markdown) or a run of PDF pages, packed up to UNIT_CHARS.
Its locator ("§ heading", "§ first / § last", "pp. a-b", "page") becomes the section of the source card that every
node attached from it cites. Documents are data: nothing in them is executed or followed.

Writes <out>/units/<n>.jsonl (one file per document: its units with text), <out>/docs.jsonl (one digest line per
document: title, kind, size, headings, lead) and <out>/units.jsonl (one digest line per unit, without text).

ARS's own code and documents are a corpus too (--repo CHECKOUT): the files listed in ars-corpus.json, one source card
per file (`ars:<path>`, url = the file at the checkout's commit), Markdown by heading and Python by top-level
definition (docstring and code), packed up to REPO_UNIT_CHARS. They say what a scene, a Goal kind, a check or a
measured state is and how ARS computes it: the vocabulary of branch 1, with a distinct source for every file.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.text.docs --out DIR [--sources DIR] [--sites a,b] [--no-files]
       [--no-wiki] [--repo CHECKOUT] [--min-chars N]"""
import argparse
import ast
import gzip
import hashlib
import html
import json
import os
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

from ars.base.contracts.scene.repo import git_command

UNIT_CHARS = 9000
REPO_UNIT_CHARS = 4000  # one definition or a few headings: code is dense, and the corpus match favours focused units
REPO_LIST = Path(__file__).resolve().parent / 'ars-corpus.json'
REPO_URL = os.environ.get('ARS_REPO_URL', '').rstrip('/')
LEAD_CHARS = 300
MIN_DOC_CHARS = 1500
SKIP_HEADINGS = re.compile(
    r'^(references?|see also|external links?|further reading|notes?|bibliography|sources|citations?|footnotes|'
    r'gallery|参考(文献|资料)?|參考(文獻|資料)?|外部(链接|連結)|参见|參見|注释|註釋|延伸阅读|延伸閱讀|相关条目|相關條目|脚注|腳註|图集)$', re.I)


# -- wiki --------------------------------------------------------------------------------------------------------
def _strip_nested(text, open_, close):
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith(open_, i):
            depth += 1
            i += len(open_)
        elif depth and text.startswith(close, i):
            depth -= 1
            i += len(close)
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return ''.join(out)


_FILE_LINK = re.compile(r'\[\[(?:file|image|文件|檔案|图像|圖像|category|分类|分類|media):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]',
                        re.I)


def wiki_plain(text):
    """Readable plain text of wikitext: templates, tables, refs, files, categories and markup removed."""
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'<ref[^>/]*/>', '', text)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.S)
    text = re.sub(r'<(math|chem|score|gallery|timeline|syntaxhighlight|source)[^>]*>.*?</\1>', '', text, flags=re.S)
    text = _strip_nested(text, '{{', '}}')
    text = _strip_nested(text, '{|', '|}')
    text = _FILE_LINK.sub('', text)
    text = re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[https?://[^\s\]]+\s*([^\]]*)\]', r'\1', text)
    text = re.sub(r"'{2,}", '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = html.unescape(text)
    text = re.sub(r'(?m)^[ \t]*[:;]+[ \t]*', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


_HEAD = re.compile(r'(?m)^(={2,6})\s*(.*?)\s*\1\s*$')


def wiki_sections(wikitext):
    """[(heading, plain text)]: the lead ('lead') and every section; reference-type sections dropped."""
    parts, last, heading = [], 0, 'lead'
    for m in _HEAD.finditer(wikitext):
        parts.append((heading, wikitext[last:m.start()]))
        heading, last = wiki_plain(m.group(2)) or 'section', m.end()
    parts.append((heading, wikitext[last:]))
    out = []
    for h, body in parts:
        if SKIP_HEADINGS.match(h.strip()):
            continue
        plain = wiki_plain(body)
        if plain:
            out.append((h, plain))
    return out


# -- html, markdown, pdf -----------------------------------------------------------------------------------------
class _Html(HTMLParser):
    SKIP = {'script', 'style', 'nav', 'header', 'footer', 'noscript', 'svg', 'form', 'aside'}
    HEADS = {'h1', 'h2', 'h3', 'h4'}
    BLOCK = {'p', 'div', 'li', 'br', 'tr', 'section', 'article', 'table', 'ul', 'ol', 'dd', 'dt', 'pre'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections, self.heading, self.buf, self.skip, self.inhead, self.title = [], 'start', [], 0, None, ''
        self.intitle = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.HEADS and not self.skip:
            self._flush()
            self.inhead = []
        elif tag == 'title':
            self.intitle = True
        elif tag in self.BLOCK:
            self.buf.append('\n')

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.HEADS and self.inhead is not None:
            self.heading = re.sub(r'\s+', ' ', ''.join(self.inhead)).strip() or 'section'
            self.inhead = None
        elif tag == 'title':
            self.intitle = False
        elif tag in self.BLOCK:
            self.buf.append('\n')

    def handle_data(self, data):
        if self.intitle:
            self.title += data
        elif self.skip:
            return
        elif self.inhead is not None:
            self.inhead.append(data)
        else:
            self.buf.append(data)

    def _flush(self):
        text = re.sub(r'\n\s*\n+', '\n\n', re.sub(r'[ \t\r]+', ' ', ''.join(self.buf))).strip()
        if text and not SKIP_HEADINGS.match(self.heading):
            self.sections.append((self.heading, text))
        self.buf = []

    def close(self):
        super().close()
        self._flush()


def html_sections(raw):
    p = _Html()
    p.feed(raw)
    p.close()
    return p.sections


def md_sections(raw):
    parts, heading, buf = [], 'start', []
    for line in raw.splitlines():
        m = re.match(r'^#{1,4}\s+(.*)', line)
        if m:
            parts.append((heading, '\n'.join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    parts.append((heading, '\n'.join(buf).strip()))
    return [(h, t) for h, t in parts if t and not SKIP_HEADINGS.match(h)]


def pdf_pages(path, timeout=300):
    """Plain text per page via pdftotext (a system tool that only parses the file)."""
    r = subprocess.run(['pdftotext', '-enc', 'UTF-8', '-q', str(path), '-'], capture_output=True, timeout=timeout)
    text = r.stdout.decode('utf-8', 'replace')
    return [re.sub(r'[ \t]+', ' ', p).strip() for p in text.split('\f')]


# -- paragraphs: what the `at` of a paper ref points to ------------------------------------------------------------
def paragraphs(text):
    """The non-empty lines of a unit's text, in order: paragraph k (from 1) is what `at` p<k> names."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def numbered(text):
    """The unit text as an attach session reads it: each paragraph prefixed by its [p<k>]."""
    return '\n'.join(f'[p{k}] {p}' for k, p in enumerate(paragraphs(text), 1))


def numbered_best(text, terms, keep=12):
    """numbered(text) cut to the `keep` paragraphs holding most of `terms` (with their neighbours' numbers kept,
    so `at` still names the unit's own paragraphs); `[...]` marks what is left out. The whole text when it is short."""
    paras = paragraphs(text)
    if len(paras) <= keep:
        return numbered(text)
    low = [p.lower() for p in paras]
    score = {k: sum(min(q.count(t.lower()), 3) for t in terms) for k, q in enumerate(low, 1)}
    shown = sorted(sorted(score, key=lambda k: (-score[k], k))[:keep])
    out, last = [], 0
    for k in shown:
        if k > last + 1:
            out.append('[...]')
        out.append(f'[p{k}] {paras[k - 1]}')
        last = k
    return '\n'.join(out + (['[...]'] if last < len(paras) else []))


def excerpt(text, at):
    """The paragraphs `at` names (p4 or p4-p6), numbered, for a reviewer or judge checking a ref."""
    first, _, last = at.partition('-')
    a, b = int(first[1:]), int((last or first)[1:])
    return '\n'.join(f'[p{k}] {p}' for k, p in enumerate(paragraphs(text), 1) if a <= k <= b)


# -- units -------------------------------------------------------------------------------------------------------
def pack_sections(sections, limit=UNIT_CHARS):
    """[(locator, heading, text)]: consecutive sections packed up to `limit`; a longer section is cut into parts."""
    units, cur = [], []

    def close():
        if cur:
            heads = [h for h, _ in cur]
            loc = '§ ' + heads[0] if len(heads) == 1 else f'§ {heads[0]} / § {heads[-1]}'
            units.append((loc, ' / '.join(heads), '\n\n'.join(f'## {h}\n{t}' for h, t in cur)))
            cur.clear()

    for h, t in sections:
        if len(t) > limit:
            close()
            pieces = [t[i:i + limit] for i in range(0, len(t), limit)]
            for k, piece in enumerate(pieces):
                units.append((f'§ {h} (part {k + 1} of {len(pieces)})', h, f'## {h}\n{piece}'))
            continue
        if cur and sum(len(x) for _, x in cur) + len(t) > limit:
            close()
        cur.append((h, t))
    close()
    seen = {}
    out = []
    for loc, h, t in units:  # locators must be unique within a card
        seen[loc] = seen.get(loc, 0) + 1
        out.append((loc if seen[loc] == 1 else f'{loc} [{seen[loc]}]', h, t))
    return out


def pack_pages(pages, limit=UNIT_CHARS):
    units, start, buf = [], None, []
    for i, p in enumerate(pages, 1):
        if not p:
            continue
        if buf and sum(len(x) for x in buf) + len(p) > limit:
            units.append((start, i - 1, buf))
            start, buf = None, []
        start = start or i
        buf.append(p[:limit])
    if buf:
        units.append((start, len(pages), buf))
    return [(f'p. {a}' if a == b else f'pp. {a}-{b}', f'pages {a}-{b}', '\n\n'.join(t)) for a, b, t in units]


def _digest(sections):
    return [h for h, _ in sections][:30]


def wiki_docs(root, sites=None):
    for site_dir in sorted(Path(root).iterdir()):
        if not site_dir.is_dir() or (sites and site_dir.name not in sites):
            continue
        for shard in sorted(site_dir.glob('pages-*.jsonl.gz')):
            for page in _gz_lines(shard):
                if page.get('ns', 0) != 0 or not page.get('wikitext'):
                    continue
                if page['wikitext'].lstrip().lower().startswith(('#redirect', '#重定向')):
                    continue
                sections = wiki_sections(page['wikitext'])
                yield {'source': f'wiki:{site_dir.name}:{page["pageid"]}', 'title': page['title'],
                       'url': f'https://{site_dir.name}/?curid={page["pageid"]}', 'kind': 'wiki',
                       'site': site_dir.name, 'subjects': page.get('subjects', []),
                       'licence': 'CC BY-SA (site default)'}, sections


def _gz_lines(path):
    """Pages of one shard; a shard still being written ends early instead of failing."""
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    return
    except (EOFError, OSError):
        return


def file_docs(root):
    manifest = Path(root) / 'manifest.jsonl'
    for line in manifest.read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        path = Path(root) / rec.get('file', '') if rec.get('file') else None
        if not path or not path.is_file():
            continue
        doc = {'source': rec['id'], 'title': rec.get('title', ''), 'url': rec.get('url') or rec.get('landing', ''),
               'site': '', 'subjects': [rec.get('subject_dir', '')[:3]], 'licence': rec.get('licence', ''),
               'file': rec['file']}
        suffix = path.suffix.lower()
        try:
            if suffix == '.pdf':
                yield dict(doc, kind='pdf'), pdf_pages(path)
            elif suffix in ('.html', '.htm'):
                yield dict(doc, kind='html'), html_sections(path.read_text(encoding='utf-8', errors='replace'))
            elif suffix in ('.md', '.txt'):
                yield dict(doc, kind='md'), md_sections(path.read_text(encoding='utf-8', errors='replace'))
        except (subprocess.TimeoutExpired, OSError, ValueError) as e:
            print(json.dumps({'skip': rec['id'], 'error': str(e)[:200]}))


def py_sections(raw):
    """[(heading, text)] of a Python module: its docstring, then each top-level definition or constant with its
    code (the docstring is part of it). Code is data here: it is parsed, never run."""
    tree = ast.parse(raw)
    out = [('module', ast.get_docstring(tree) or '')] if ast.get_docstring(tree) else []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            head = f'{"class" if isinstance(node, ast.ClassDef) else "def"} {node.name}'
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names = [t.id for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
                     if isinstance(t, ast.Name)]
            if not names or not all(n.isupper() for n in names):
                continue
            head = ', '.join(names)
        else:
            continue
        code = ast.get_source_segment(raw, node) or ''
        out.append((head, f'```python\n{code}\n```'))
    return out


def repo_docs(repo, listing=None):
    """(doc, sections) for each file of the ARS corpus list that exists in the checkout `repo`."""
    repo = Path(repo)
    entries = json.loads(Path(listing or REPO_LIST).read_text(encoding='utf-8'))['files']
    sha = subprocess.run([*git_command(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    for e in entries:
        path = repo / e['path']
        if not path.is_file():
            print(json.dumps({'skip': e['path'], 'error': 'not in the checkout'}))
            continue
        raw = path.read_text(encoding='utf-8', errors='replace')
        kind = 'code' if path.suffix == '.py' else 'md'
        try:
            sections = py_sections(raw) if kind == 'code' else md_sections(raw)
        except (SyntaxError, ValueError) as err:
            print(json.dumps({'skip': e['path'], 'error': str(err)[:200]}))
            continue
        yield {'source': f'ars:{e["path"]}', 'title': f'ARS {e["path"]}: {e["about"]}',
               'url': (f"{REPO_URL}/blob/{sha or 'main'}/{e['path']}" if REPO_URL else 'ars:' + e['path']), 'kind': kind, 'site': 'ars-repo',
               'subjects': ['ars'], 'licence': 'project-internal', 'file': e['path']}, sections


def build(sources, out, *, sites=None, wiki=True, files=True, repo=None, min_chars=MIN_DOC_CHARS):
    out = Path(out)
    (out / 'units').mkdir(parents=True, exist_ok=True)
    counts = {'docs': 0, 'units': 0, 'skipped_short': 0}
    gens = ([wiki_docs(Path(sources) / 'wiki', sites)] if wiki and sources else []) +         ([file_docs(sources)] if files and sources else []) + ([repo_docs(repo)] if repo else [])
    with open(out / 'docs.jsonl', 'w', encoding='utf-8') as fd, open(out / 'units.jsonl', 'w', encoding='utf-8') as fu:
        for gen in gens:
            for doc, body in gen:
                if doc['kind'] == 'pdf':
                    total = sum(len(p) for p in body)
                    units, heads, lead = pack_pages(body), [], next((p for p in body if p), '')
                else:
                    total = sum(len(t) for _, t in body)
                    limit = REPO_UNIT_CHARS if doc['site'] == 'ars-repo' else UNIT_CHARS
                    units, heads, lead = pack_sections(body, limit), _digest(body), (body[0][1] if body else '')
                if total < min_chars and doc['site'] != 'ars-repo' or not units:
                    counts['skipped_short'] += 1
                    continue
                n = hashlib.sha1(doc['source'].encode('utf-8')).hexdigest()[:16]
                rows = [dict(doc, unit=f'{doc["source"]}#{k + 1}', locator=loc, heading=h, chars=len(t), text=t)
                        for k, (loc, h, t) in enumerate(units)]
                with open(out / 'units' / f'{n}.jsonl', 'w', encoding='utf-8') as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + '\n')
                fd.write(json.dumps(dict(doc, file_key=n, chars=total, units=len(rows), headings=heads,
                                         lead=re.sub(r'\s+', ' ', lead)[:LEAD_CHARS]), ensure_ascii=False) + '\n')
                for r in rows:
                    fu.write(json.dumps({k: v for k, v in r.items() if k != 'text'} | {
                        'file_key': n, 'lead': re.sub(r'\s+', ' ', r['text'])[:LEAD_CHARS]}, ensure_ascii=False)
                             + '\n')
                counts['docs'] += 1
                counts['units'] += len(rows)
    (out / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n', encoding='utf-8')
    return counts


def load_unit(out, unit_id):
    """The unit with its text, from <out>/units/<file key>.jsonl."""
    source = unit_id.rsplit('#', 1)[0]
    n = hashlib.sha1(source.encode('utf-8')).hexdigest()[:16]
    with open(Path(out) / 'units' / f'{n}.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['unit'] == unit_id:
                return r
    raise KeyError(unit_id)


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.docs', description=__doc__.splitlines()[0])
    p.add_argument('--sources', help='the source store (wiki/ and manifest.jsonl); optional with --repo')
    p.add_argument('--out', required=True)
    p.add_argument('--sites', help='comma-separated wiki site folders (default all)')
    p.add_argument('--no-wiki', action='store_true')
    p.add_argument('--no-files', action='store_true')
    p.add_argument('--repo', help='an ARS checkout: add the files of ars-corpus.json, one source card each')
    p.add_argument('--min-chars', type=int, default=MIN_DOC_CHARS)
    a = p.parse_args(argv)
    if not a.sources and not a.repo:
        p.error('give --sources, --repo or both')
    print(json.dumps(build(a.sources, a.out, sites=set(a.sites.split(',')) if a.sites else None,
                           wiki=not a.no_wiki, files=not a.no_files, repo=a.repo, min_chars=a.min_chars)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
