"""The instruction docs an agent workflow renders into one directory (agent_workflows_verified/assemble.write_docs) and its agent
reads whole with the ars_docs_read tool (front/agent_terminal/tools/docs.py; the call returns
whole files, not shell line ranges). The directory holds an index of the readable names; the driver names the
directory in the editor's environment (ENV). Only names the index lists, inside the directory, can be read, and the
doc sections the capability tree binds (`path.md#anchor` in a node's binds.docs, read from the checkout: `section`).
Markdown sections here are the tree's (agent_workflows_verified/knowledge/links.py uses these)."""
import json
from pathlib import Path
import re

ENV = 'ARS_AGENT_DOCS_ROOT'
INDEX = '.docs.json'
SCHEMA = 'ars.agent-docs.v1'
# UTF-8 bytes of one ars_docs_read result as serialized (compact JSON, as tools.compact writes it); a larger request
# is refused with a split. Codex code mode shows the model at most 10,000 tokens (about 40,000 bytes) of what one exec
# cell prints, shared by every result printed there (measured on Codex 0.170.0).
CALL_BYTES = 36000
WRAP = len('{"docs":[]}')


def write_index(root, names, descriptions=None):
    """Index `names` (POSIX paths under `root`) as readable, with their one-line {name: description} (ars_docs_read
    lists them), keeping the names and descriptions already indexed (a root rendered again, e.g. once per route
    choice, keeps both)."""
    names = set(names) | set(indexed(root))
    described = dict(_read(root).get('descriptions') or {}, **{n: d for n, d in (descriptions or {}).items() if d})
    data = {'schema': SCHEMA, 'names': sorted(names)}
    if described:
        data['descriptions'] = dict(sorted(described.items()))
    path = Path(root) / INDEX
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')


def _read(root):
    path = Path(root) / INDEX
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def descriptions(root):
    """{indexed name: its one-line description} ({} for docs without one)."""
    return {n: d for n, d in (_read(root).get('descriptions') or {}).items() if isinstance(d, str)}


def indexed(root):
    """The indexed names that are files inside `root` (resolved: no entry or link leads out of it); [] without an index."""
    root = Path(root).resolve()
    path = root / INDEX
    if not path.is_file():
        return []
    names = json.loads(path.read_text(encoding='utf-8')).get('names') or []
    return [n for n in names if isinstance(n, str) and (root / n).resolve().is_relative_to(root) and (root / n).is_file()]


def normal(name):
    """A doc name as the index writes it: `/` separators, no leading `./` or `../` (a link as a rendered guide has it)."""
    parts = [p for p in str(name).replace('\\', '/').split('/') if p not in ('', '.')]
    while parts and parts[0] == '..':
        parts.pop(0)
    return '/'.join(parts)


def split(name):
    """(doc name, anchor) of a requested name: `path#anchor` (a capability's binds.docs entry) names one section."""
    path, _, anchor = str(name).partition('#')
    return normal(path), anchor


def anchors(text):
    """{GitHub heading anchor: line index} of the `#` headings of a Markdown text (headings in code fences skipped)."""
    found, fenced = {}, False
    for number, line in enumerate(text.split('\n')):
        if line.startswith('```'):
            fenced = not fenced
        elif not fenced and line.startswith('#'):
            heading = re.sub(r'<!--.*?-->', '', line.lstrip('#')).strip().lower()
            found.setdefault(re.sub(r'[^\w\- ]', '', heading).replace(' ', '-'), number)
    return found


def text_section(text, anchor):
    """The section of `anchor`: its heading line up to the next heading of the same or a higher level; None when no
    heading has that anchor."""
    found = anchors(text)
    if anchor not in found:
        return None
    lines, at = text.split('\n'), found[anchor]
    level = len(lines[at]) - len(lines[at].lstrip('#'))
    end = min((i for i in found.values() if i > at and len(lines[i]) - len(lines[i].lstrip('#')) <= level),
              default=len(lines))
    return '\n'.join(lines[at:end]).rstrip('\n') + '\n'


def sizes(root, names):
    """{name: bytes} of indexed docs, in the order given."""
    return {name: (Path(root) / name).stat().st_size for name in names}


def title(root, name):
    """The `# ` title on a doc's first line, or ''."""
    with open(Path(root) / name, encoding='utf-8') as handle:
        first = handle.readline().strip()
    return first[2:].strip() if first.startswith('# ') else ''


def entry(root, name, anchor=''):
    """One doc as ars_docs_read returns it: whole, or the section of `anchor` (named `name#anchor`)."""
    path = Path(root) / name
    if not anchor:
        return {'name': name, 'bytes': path.stat().st_size, 'text': path.read_text(encoding='utf-8')}
    text = text_section(path.read_text(encoding='utf-8'), anchor)
    return {'name': f'{name}#{anchor}', 'bytes': len(text.encode('utf-8')), 'text': text}


def slug(heading):
    """GitHub anchor of a Markdown heading: lower case; letters, digits (CJK too), spaces, - and _ kept; spaces -> -."""
    text = ''.join(c for c in heading.strip().lower() if c.isalnum() or c in ' -_')
    return text.replace(' ', '-')


def headings(path):
    """[(line, level, anchor)] of a Markdown file (fenced code skipped; an HTML comment in a heading, such as a
    feature tag, is no part of its anchor, as in `anchors`)."""
    out, fenced = [], False
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if line.lstrip().startswith('```'):
            fenced = not fenced
        m = None if fenced else re.match(r'^(#{1,6})\s+(.*?)\s*#*\s*$', line)
        if m:
            out.append((i, len(m.group(1)), slug(re.sub(r'<!--.*?-->', '', m.group(2)))))
    return out


def section_span(path, anchor):
    """(first, last line) of the section under heading `anchor`, or None when no heading has that anchor."""
    marks = headings(path)
    total = len(Path(path).read_text(encoding='utf-8').splitlines())
    for j, (line, level, a) in enumerate(marks):
        if a == anchor:
            end = next((l2 - 1 for l2, lv2, _ in marks[j + 1:] if lv2 <= level), total)
            return line, end
    return None


def section(path, name):
    """The tree doc binding `name` (`<file>.md#<anchor>`, its file at `path`) as ars_docs_read returns it: the section
    under that heading, or the whole file without an anchor; None when no heading has the anchor."""
    text = Path(path).read_text(encoding='utf-8')
    anchor = name.partition('#')[2]
    if anchor:
        span = section_span(path, anchor)
        if span is None:
            return None
        text = '\n'.join(text.splitlines()[span[0] - 1:span[1]]) + '\n'
    return {'name': name, 'bytes': len(text.encode('utf-8')), 'text': text}


def serialized(value):
    """UTF-8 bytes of `value` as compact JSON (tools.compact)."""
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False, default=str).encode('utf-8'))


def entry_sizes(root, names):
    """{name: serialized bytes of its entry}, in the order given."""
    return {name: serialized(entry(root, name)) for name in names}


def calls(sizes, budget=CALL_BYTES):
    """Names of {name: serialized entry bytes}, in order, grouped into calls whose result ({"docs": [...]}) is at most
    `budget` bytes (a larger doc goes alone)."""
    out, size = [], 0
    for name, n in sizes.items():
        if out and size + 1 + n <= budget:
            out[-1].append(name)
            size += 1 + n
        else:
            out.append([name])
            size = WRAP + n
    return out
