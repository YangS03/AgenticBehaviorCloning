"""The agent text of agent_workflows_verified: parse it, render it for a profile, derive which session reads which
file, lint it, index it, and count how often runs read it.

One unit per file, and the path says the kind (blocks.kind):
- `flows/<flow>/FLOW.md`: a flow's main logic, resident in its build session (and an on-demand doc);
- `flows/<flow>/sessions/<name>.md`: one session's opening text, or one extra resident part of it;
- `events/<name>.md`: one event the driver sends (the file name is the event name);
- `refs/<name>.md`: an on-demand reference the agent reads with ars_docs_read.
Each file opens with frontmatter (flat `key: value` lines between `---` lines; a list is `[a, b]`) that says who reads
it, at which stage, how and why (SCHEMA below). The agent never sees it, and it counts toward no budget. Which files a
session of a flow variant gets is derived from it (`manifest`); there is no per-variant list.

After the frontmatter a file starts with `# <Title>`; every `## ` section (and a non-empty preamble before the first
one) opens with a need comment `<!-- need: <goal|contract|failure|decision>: <why the agent needs it> -->`, which the
agent never sees. Line-end feature tags (`<!-- f -->`, `<!-- !f -->`, `<!-- a !b -->`) keep a line only for profiles
whose features satisfy them; a tag on a `##` heading keeps or drops its whole section; frontmatter `features` gates a
whole file. `{{name}}` placeholders are filled by `fill`. Links are package-relative (`refs/scene.md#layers`), which is
also the name `ars_docs_read` reads. A session or event file is rendered without its title (the agent gets the body).
The budgets and rules `lint` enforces are in the verified-build CONTRACTS (section 4 and 5) and in LIMITS below.

`python -m ars.agent_workflows_verified.blocks lint | sizes | map [<flow>] [--check] | show <profile> <session|event>
| usage <run dir>...`; `map` also writes INDEX.md.
"""
from dataclasses import dataclass, field
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
INDEX = 'INDEX.md'
# The rubric's data (rubric/loader.py validates it), read as files like registered_tools reads the tool sources: the
# loader imports this module (tests/unit/structure_ratchets.json dir_cycles).
RUBRIC_DIR = ROOT / 'rubric'
FLOW_RUBRIC_DIRS = (ROOT / 'flows' / 'human2sim' / 'rubric',)  # rubric/loader.py FLOW_DIRS
RUBRIC_DATA = ('selectors.json', 'thresholds.json', 'glossary.json', 'requirements.json', 'retired.json')
NEED_KINDS = ('goal', 'contract', 'failure', 'decision')
NEED = re.compile(r'<!--\s*need:(.*?)-->', re.S)
NEED_LINE = re.compile(r'^[ \t]*<!--\s*need:.*?-->[ \t]*\r?\n?', re.S | re.M)
PLACEHOLDER = re.compile(r'\{\{(\w+)\}\}')
# A line ending in `<!-- f -->` is for profiles with feature f, one ending in `<!-- !f -->` for the others; with
# several literals every one must hold.
# The tag follows text on its line: a comment alone on a line is a plain comment, kept as written.
FEATURE_TAG = re.compile(r'(?<=\S)[ \t]*<!-- (!?\w+(?: !?\w+)*) -->[ \t]*$')
LINK = re.compile(r'\]\((?![a-z]+:)([^)\s]+)\)')
ARS = '<ARS>'
TOOL_NAME = re.compile(r'\bars_[a-z][a-z0-9_]*\b')
RUBRIC_ID = re.compile(r'\b[A-Z]{2,4}-\d{2}[a-z]?\b')
VERSIONED_NAME = re.compile(r'-(?:v\d+|old|new)\b', re.I)
KB = 1024
FRONTMATTER = re.compile(r'\A---\r?\n(.*?)\r?\n---\r?\n', re.S)
MANIFEST_SCHEMA = 'ars.agent-flow.v1'  # the shape of a derived manifest (assemble reads it)
MODES = ('resident', 'on_demand', 'event')
STAGES = ('video', 'build', 'trial', 'seal', 'episode', 'review', 'any')
# Frontmatter per kind of file: (required fields, optional fields), and the mode each kind has.
#   reader: the session(s) that get the file resident, or the event's recipient; readers: the sessions that can read
#   it on demand (ars_docs_read); stage: when (STAGES); order: its place among a session's resident parts, docs or
#   events (lower first); variants: `all`, or the flow variants that use it (a FLOW.md lists its flow's variants);
#   flows: the flows an event belongs to; values: the placeholders the driver fills (the session's or the event's
#   values: a FLOW.md or ref is filled with the values of every session that reads it); sent_by: the code that sends
#   an event; name: a ref's name (its file stem); description: one line, why the file exists (ars_docs_read lists a
#   doc's); features: the file is for profiles with all of these features.
SCHEMA = {
    'flow': ({'reader', 'mode', 'stage', 'order', 'variants', 'description'}, {'readers', 'features'}),
    'session': ({'reader', 'mode', 'stage', 'order', 'variants', 'values', 'description'}, {'features'}),
    'event': ({'mode', 'reader', 'stage', 'order', 'flows', 'variants', 'sent_by', 'values', 'description'}, {'features'}),
    'ref': ({'name', 'description', 'mode', 'readers', 'stage', 'order'}, {'features'}),
}
KIND_MODE = {'flow': 'resident', 'session': 'resident', 'event': 'event', 'ref': 'on_demand'}
LIST_FIELDS = ('readers', 'values', 'flows', 'features')  # always lists; variants: a list or `all`
BODY_KINDS = ('session', 'event')  # rendered without their title: the agent gets the body
DESCRIPTION_CHARS = 200
# Budgets (rendered bytes, worst case) and counts per kind of file. Frontmatter and need comments count toward none.
LIMITS = dict(flow=8 * KB, ref=6 * KB, event=int(1.5 * KB), resident=12 * KB, flow_total=40 * KB, refs=6,
              sessions=10, events=16, tags_per_section=3)
FLOW_TOTAL = {'human2sim': 51 * KB}
REF_LIMITS = {'refs/look.md': int(7.5 * KB), 'refs/scene.md': int(6.5 * KB)}

def fill(template, **values):
    """Replace every {{key}} in one pass; a placeholder without a value is an error."""
    missing = sorted(set(PLACEHOLDER.findall(template)) - set(values))
    if missing:
        raise KeyError(f'template needs {missing}')
    return PLACEHOLDER.sub(lambda m: str(values[m[1]]), template)


def slug(heading):
    """GitHub anchor of a heading (as docs_index.slug, which ars_docs_read uses)."""
    from ars.base.contracts.agent.docs_index import slug as _slug
    return _slug(FEATURE_TAG.sub('', heading))


def keep(tag, feature):
    """Whether a feature tag's literals all hold; `feature(name) -> bool`, or None for the worst case (lint budgets):
    every tagged line kept, `<!-- f -->` and `<!-- !f -->` alike."""
    return feature is None or all(feature(lit.removeprefix('!')) != lit.startswith('!') for lit in tag.split())



@dataclass
class Section:
    heading: str            # heading text without `## ` (feature tag included)
    anchor: str
    need: str | None        # the need comment's text, None without one
    lines: list = field(default_factory=list)  # the section's lines, heading first, need comment included
    line: int = 0           # 1-based line of the heading in the file

    @property
    def text(self):
        return ''.join(self.lines)


@dataclass
class Doc:
    name: str               # package-relative path
    title: str
    preamble: Section       # lines before the first `##` (title included); heading ''
    sections: list
    meta: dict = field(default_factory=dict)  # the frontmatter ({} without one)
    body: str = ''          # the text after the frontmatter

    @property
    def kind(self):
        return kind(self.name)

    def section(self, anchor):
        found = [s for s in self.sections if s.anchor == anchor]
        if not found:
            raise KeyError(f'{self.name} has no section #{anchor}; it has: {", ".join(s.anchor for s in self.sections)}')
        return found[0]


def kind(name):
    """The kind of a package text file by its path ('flow', 'session', 'event', 'ref'), or None."""
    parts = name.split('/')
    if parts[0] == 'refs' and len(parts) == 2:
        return 'ref'
    if parts[0] == 'events' and len(parts) == 2:
        return 'event'
    if parts[0] == 'flows' and len(parts) == 3 and parts[2] == 'FLOW.md':
        return 'flow'
    if parts[0] == 'flows' and len(parts) == 4 and parts[2] == 'sessions':
        return 'session'
    return None


def as_list(value):
    return value if isinstance(value, list) else [] if value in (None, '') else [value]


def frontmatter(text):
    """(fields, body, lines it takes) of a file's text: flat `key: value` lines between `---` lines, a value `[a, b]`
    a list, digits an int, anything else a string; ({}, text, 0) without frontmatter."""
    match = FRONTMATTER.match(text)
    if not match:
        return {}, text, 0
    fields = {}
    for line in match[1].splitlines():
        key, _, value = line.partition(':')
        value = value.strip()
        if value.startswith('[') and value.endswith(']'):
            value = [v.strip() for v in value[1:-1].split(',') if v.strip()]
        elif re.fullmatch(r'-?\d+', value):
            value = int(value)
        fields[key.strip()] = value
    return fields, text[match.end():], match[0].count('\n')


def _need(lines):
    """The need comment that opens `lines` (after blank lines), or None."""
    text = ''.join(lines).lstrip()
    match = NEED.match(text) if text.startswith('<!--') else None
    return match[1].strip() if match else None


def parse(name, root=ROOT):
    """A package text file as a Doc: its frontmatter, title, preamble and `##` sections (headings in code fences
    ignored; line numbers are the file's)."""
    meta, text, offset = frontmatter((Path(root) / name).read_text(encoding='utf-8'))
    lines = text.splitlines(keepends=True)
    preamble = Section('', '', None, [], 1 + offset)
    current, sections, fenced = preamble, [], False
    for number, line in enumerate(lines, 1 + offset):
        if line.lstrip().startswith(('```', '~~~')):
            fenced = not fenced
        if not fenced and line.startswith('## '):
            heading = line[3:].strip()
            current = Section(heading, slug(heading), None, [line], number)
            sections.append(current)
        else:
            current.lines.append(line)
    for s in sections:
        s.need = _need(s.lines[1:])
    body = [l for l in preamble.lines if not l.startswith('# ')]
    preamble.need = _need(body)
    title = next((l[2:].strip() for l in preamble.lines if l.startswith('# ')), '')
    return Doc(name, title, preamble, sections, meta, text)


def need_problem(need):
    """Why a need comment's text is invalid, or None."""
    if need is None:
        return 'no need comment'
    kind, _, why = need.partition(':')
    if kind.strip() not in NEED_KINDS:
        return f'need type {kind.strip()!r} is not one of {"/".join(NEED_KINDS)}'
    why, bar, evidence = why.partition('|')
    if len(why.strip()) < 10:
        return 'need has no reason'
    if not bar or not evidence.strip().startswith('evidence:') or len(evidence.strip()) <= len('evidence:'):
        return 'need has no `| evidence: ...`'
    return None


def strip_needs(text):
    return NEED_LINE.sub('', text)


def filtered(text, feature):
    """`text` with its feature-tagged lines resolved: a failing line is dropped, a passing one loses its tag."""
    out = []
    for line in text.splitlines(keepends=True):
        tag = FEATURE_TAG.search(line)
        if tag and not keep(tag[1], feature):
            continue
        out.append(line[:tag.start()] + line[len(line.rstrip('\r\n')):] if tag else line)
    return ''.join(out)


def _section_kept(section, feature):
    tag = FEATURE_TAG.search(section.lines[0])
    return not tag or keep(tag[1], feature)


def render(name, feature=lambda _: True, root=ROOT):
    """A file (`name`) or one section's body (`name#anchor`) as the agent reads it: frontmatter and needs stripped,
    features resolved. A FLOW.md or ref keeps its title and headings; a session or event file, like a section, gives
    its body only. A file whose frontmatter `features` or title line's tag fails renders as '' (the whole file is for
    other profiles). `feature=None`: the worst case, every tagged line and section kept (what lint measures)."""
    path, _, anchor = name.partition('#')
    doc = parse(path, root)
    if not all(keep(f, feature) for f in as_list(doc.meta.get('features'))):
        return ''
    title = next((l for l in doc.preamble.lines if l.startswith('# ')), '')
    if (tag := FEATURE_TAG.search(title)) and not keep(tag[1], feature):
        return ''
    if anchor:
        section = doc.section(anchor)
        if not _section_kept(section, feature):
            return ''
        return filtered(strip_needs(''.join(section.lines[1:])), feature).strip('\n') + '\n'
    if doc.kind in BODY_KINDS:
        lines = list(doc.preamble.lines)
        if title:
            lines.remove(title)
        parts = [''.join(lines)] + [s.text for s in doc.sections if _section_kept(s, feature)]
        return filtered(strip_needs(''.join(parts)), feature).strip('\n') + '\n'
    parts = [doc.preamble.text] + [s.text for s in doc.sections if _section_kept(s, feature)]
    text = filtered(strip_needs(''.join(parts)), feature)
    while '\n\n\n' in text:
        text = text.replace('\n\n\n', '\n\n')
    return text.strip('\n') + '\n'


def description(name, root=ROOT):
    """A file's frontmatter description ('' without one)."""
    return str(parse(name, root).meta.get('description') or '')


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def size(text):
    return len(text.encode('utf-8'))


# ---- derived manifests ------------------------------------------------------------------------------------------------

def text_files(root=ROOT):
    """Package-relative names of every agent-visible text file (refs/, events/, flows/; nested ones too)."""
    root = Path(root)
    found = [*root.glob('refs/**/*.md'), *root.glob('events/**/*.md'), *root.glob('flows/**/*.md')]
    names = (p.relative_to(root).as_posix() for p in found)
    # Not agent text: developer READMEs, and the knowledge-growth prompts (moved in V6; their block headers are a
    # later text pass, VERIFIED-DESIGN 2.2).
    return sorted(n for n in names if not n.endswith('README.md') and not n.startswith('flows/knowledge_growth/'))


def metas(root=ROOT):
    """{text file: its frontmatter}."""
    return {name: frontmatter((Path(root) / name).read_text(encoding='utf-8'))[0] for name in text_files(root)}


def flow_variants(root=ROOT, meta=None):
    """{flow: [variant, ...]} as each flows/<flow>/FLOW.md declares them."""
    meta = metas(root) if meta is None else meta
    return {name.split('/')[1]: as_list(m.get('variants')) for name, m in meta.items() if kind(name) == 'flow'}


def _for_variant(m, variant):
    return m.get('variants', 'all') == 'all' or variant in as_list(m.get('variants'))


def manifest(flow, variant, root=ROOT, meta=None):
    """What a variant gives each session, derived from the frontmatter: {"schema", "flow", "variant", "sessions":
    {<session>: {"resident": [file, ...], "docs": [file, ...]}}, "events": [event, ...]}. A session exists in the variant
    when one of the variant's files names it as its only `reader` (its entry file, e.g. sessions/builder.md); a file
    whose `reader` lists several sessions is a shared part (sessions/line.md) and joins those of them that exist. A
    session's resident files are the flow's FLOW.md and session files whose `reader` names it, its docs the flow's
    FLOW.md and the refs whose `readers` name it, its events those whose `flows` and `variants` hold; each list in
    `order`. ValueError for a variant its FLOW.md does not declare."""
    meta = metas(root) if meta is None else meta
    declared = flow_variants(root, meta)
    if variant not in declared.get(flow, ()):
        raise ValueError(f'no variant {flow}/{variant}; flows/{flow}/FLOW.md declares {declared.get(flow, [])}')
    resident, entries = {}, set()
    for name, m in meta.items():
        if kind(name) in ('flow', 'session') and name.split('/')[1] == flow and _for_variant(m, variant):
            readers = as_list(m.get('reader'))
            entries.update(readers if len(readers) == 1 else ())
            for reader in readers:
                resident.setdefault(reader, []).append((m.get('order', 0), name))
    sessions = {}
    for session in sorted(set(resident) & entries, key=lambda s: (min(resident[s])[0], s)):
        docs = sorted((m.get('order', 0), name) for name, m in meta.items()
                      if (kind(name) == 'ref' or (kind(name) == 'flow' and name.split('/')[1] == flow))
                      and session in as_list(m.get('readers')))
        sessions[session] = {'resident': [n for _, n in sorted(resident[session])], 'docs': [n for _, n in docs]}
    events = sorted((m.get('order', 0), Path(name).stem) for name, m in meta.items()
                    if kind(name) == 'event' and flow in as_list(m.get('flows')) and _for_variant(m, variant))
    return {'schema': MANIFEST_SCHEMA, 'flow': flow, 'variant': variant, 'sessions': sessions,
            'events': [e for _, e in events]}


def manifests(root=ROOT):
    """{`flows/<flow>/<variant>`: its derived manifest} of every declared variant."""
    meta = metas(root)
    return {f'flows/{flow}/{variant}': manifest(flow, variant, root, meta)
            for flow, variants in sorted(flow_variants(root, meta).items()) for variant in variants}


def event_file(name):
    return f'events/{name}.md'


def shared(name):
    return name.startswith(('refs/', 'events/'))


def flow_files(manifest):
    """Distinct package files a manifest uses (resident entries, docs, event files)."""
    names = []
    for spec in manifest['sessions'].values():
        names += [e.partition('#')[0] for e in spec.get('resident', ())] + list(spec.get('docs', ()))
    names += [event_file(e) for e in manifest.get('events', ())]
    return list(dict.fromkeys(names))


def session_values(flow, session, root=ROOT, meta=None):
    """The values the driver passes to `session` of `flow`: those its session files declare."""
    meta = metas(root) if meta is None else meta
    return {v for name, m in meta.items() if kind(name) == 'session' and name.split('/')[1] == flow
            and session in as_list(m.get('reader')) for v in as_list(m.get('values'))}


def event_values(root=ROOT):
    """{event: the values the driver passes it} from events/*.md."""
    return {Path(name).stem: set(as_list(m.get('values'))) for name, m in metas(root).items() if kind(name) == 'event'}


def task_words(root=ROOT):
    path = Path(root) / 'task-words.txt'
    words = [w.strip().lower() for w in path.read_text(encoding='utf-8').splitlines()] if path.is_file() else []
    return [w for w in words if w and not w.startswith('#')]


def registered_tools():
    """The agent tool names, read from the source of front/agent_terminal/tools (every `ars_*` dict key there: the
    registry entries and TOOL_NODES) so this package never imports the front layer (ars dev check);
    test_verified_blocks pins it to TOOLS."""
    names = set()
    for path in sorted((ROOT.parent / 'front/agent_terminal/tools').rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Dict):
                names.update(k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
                             and re.fullmatch(r'ars_[a-z0-9_]+', k.value))
    return names


def rubric_ids():
    return {item['id'] for directory in (RUBRIC_DIR, *FLOW_RUBRIC_DIRS) for path in directory.glob('*.json')
            if path.name not in RUBRIC_DATA
            for item in json.loads(path.read_text(encoding='utf-8'))['items']}


def feature_defaults():
    """{feature: its default} from the rubric's selectors.json."""
    features = json.loads((RUBRIC_DIR / 'selectors.json').read_text(encoding='utf-8'))['features']
    return {name: bool(meaning.get('default', False)) for name, meaning in features.items()}


def known_features():
    return set(feature_defaults())


def checkout_root():
    """The checkout `<ARS>/` links name: ARS_CATALOGUE_ROOT (launch snapshots), else the one holding this package."""
    import os
    explicit = os.environ.get('ARS_CATALOGUE_ROOT')
    return Path(explicit) if explicit else ROOT.parents[2]




def doc_sessions(root=ROOT):
    """{file: set of (flow, session) whose text or docs include it}: a file's placeholders are filled with the
    values of each of those sessions."""
    out = {}
    for manifest in manifests(root).values():
        for session, spec in manifest.get('sessions', {}).items():
            for entry in [*spec.get('resident', ()), *spec.get('docs', ())]:
                out.setdefault(entry.partition('#')[0], set()).add((manifest['flow'], session))
    return out


# profiles/<id>.json: the agent part (assemble.load) and the run part (profiles/__init__.py RUN).
PROFILE_KEYS = frozenset({'id', 'flow', 'variant', 'base', 'features', 'behaviour_scripts',
                          'requires', 'stages', 'trial', 'plan', 'checks', 'pre_trial'})


def profile_problems(root=ROOT, features=None):
    """Problems of profiles/*.json: keys, a declared variant, known features (assemble.load checks values too)."""
    root, problems = Path(root), []
    keys = PROFILE_KEYS
    variants = flow_variants(root)
    for path in sorted(root.glob('profiles/*.json')):
        at = path.relative_to(root).as_posix()
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            problems.append(f'{at}: unreadable: {error}')
            continue
        if not isinstance(data, dict) or set(data) != keys or data.get('id') != path.stem:
            problems.append(f'{at}: needs exactly {sorted(keys)} with id {path.stem!r}')
            continue
        if data['variant'] not in variants.get(data['flow'], ()):
            problems.append(f'{at}: no variant {data["flow"]}/{data["variant"]} (flows/{data["flow"]}/FLOW.md variants)')
        if features is not None and (unknown := set(data['features'] or {}) - features):
            problems.append(f'{at}: unknown features {sorted(unknown)}')
    return problems


def meta_problems(name, meta, features, variants, root=ROOT):
    """Why a file's frontmatter breaks SCHEMA ([] when it does not)."""
    k = kind(name)
    if k is None:
        return ['not a kind of agent text (flows/<flow>/FLOW.md, flows/<flow>/sessions/<name>.md, events/<name>.md, '
                'refs/<name>.md)']
    if not meta:
        return ['no frontmatter']
    required, optional = SCHEMA[k]
    problems = []
    if missing := required - set(meta):
        problems.append(f'frontmatter misses {sorted(missing)}')
    if unknown := set(meta) - required - optional:
        problems.append(f'frontmatter has unknown fields {sorted(unknown)}')
    if meta.get('mode') != KIND_MODE[k]:
        problems.append(f'mode {meta.get("mode")!r}: a {k} file is {KIND_MODE[k]!r} (one of {"/".join(MODES)})')
    if 'stage' in meta and meta['stage'] not in STAGES:
        problems.append(f'stage {meta["stage"]!r} is not one of {"/".join(STAGES)}')
    if 'order' in meta and type(meta['order']) is not int:
        problems.append(f'order {meta["order"]!r} is not an integer')
    for key in LIST_FIELDS:
        if key in meta and not isinstance(meta[key], list):
            problems.append(f'{key} must be a list [a, b]')
    description = str(meta.get('description') or '')
    if 'description' in meta and len(description) < 10:
        problems.append('description must be at least 10 characters')
    if unknown := set(as_list(meta.get('features'))) - features:
        problems.append(f'unknown features {sorted(unknown)} in frontmatter')
    flows = [name.split('/')[1]] if k in ('flow', 'session') else as_list(meta.get('flows'))
    if k == 'event' and (unknown := set(flows) - set(variants)):
        problems.append(f'unknown flows {sorted(unknown)}')
    if k == 'flow':
        if not as_list(meta.get('variants')) or meta.get('variants') == 'all':
            problems.append('a FLOW.md lists its flow\'s variants')
    elif k in ('session', 'event') and meta.get('variants', 'all') != 'all':
        known = {v for f in flows for v in variants.get(f, ())}
        if unknown := set(as_list(meta['variants'])) - known:
            problems.append(f'variants {sorted(unknown)} are not variants of {flows}')
    if k in ('flow', 'session') and not as_list(meta.get('reader')):
        problems.append('reader names no session')
    if k == 'ref' and meta.get('name') != Path(name).stem:
        problems.append(f'name {meta.get("name")!r} is not the file name {Path(name).stem!r}')
    if k == 'event' and not (Path(root) / str(meta.get('sent_by', '')).split(' ')[0]).is_file():
        problems.append(f'sent_by {meta.get("sent_by")!r} does not start with a package file')
    return problems


def measure(name, size, cap, rows=None, unit='bytes', *, exclusive=False):
    overrun = max(0, size - cap + int(exclusive))
    row = dict(name=name, size=size, cap=cap, unit=unit, overrun=overrun)
    if exclusive:
        row['exclusive'] = True
    if rows is not None:
        rows.append(row)
    if overrun:
        print(f'WARNING {name}: {size} {unit}, cap {"<" if exclusive else ""}{cap}, overrun {overrun}', file=sys.stderr)
    return row


def lint(root=ROOT, checkout=None, tools=None, rubric=None, features=None, rows=None):
    """Every rule the package text breaks, as `<file>: <problem>` lines ([] when clean). `tools`, `rubric` and
    `features` default to the registered agent tools, the rubric ids and the rubric features; `checkout` (for `<ARS>/`
    links) to the repo the package is in."""
    root = Path(root)
    checkout = Path(checkout) if checkout else ROOT.parents[2]
    tools = registered_tools() if tools is None else set(tools)
    rubric = rubric_ids() if rubric is None else set(rubric)
    features = known_features() if features is None else set(features)
    words = task_words(root)
    problems, docs = [], {}
    names = text_files(root)
    for name in names:
        try:
            docs[name] = parse(name, root)
        except (OSError, UnicodeDecodeError) as error:
            problems.append(f'{name}: unreadable: {error}')
    meta = {name: doc.meta for name, doc in docs.items()}
    variants = flow_variants(root, meta)
    by_manifest = {}
    for flow, names_ in sorted(variants.items()):
        for variant in names_:
            try:
                by_manifest[f'flows/{flow}/{variant}'] = manifest(flow, variant, root, meta)
            except ValueError as error:
                problems.append(f'flows/{flow}/{variant}: {error}')
    sessions = {}
    for m in by_manifest.values():
        for session, spec in m['sessions'].items():
            for entry in [*spec['resident'], *spec['docs']]:
                sessions.setdefault(entry, set()).add((m['flow'], session))

    def resolve(name, at):
        path, _, anchor = name.partition('#')
        if path.startswith(ARS + '/'):
            if not (checkout / path[len(ARS) + 1:]).exists():
                problems.append(f'{at}: link {name} is not in the checkout')
            return
        if path not in docs:
            problems.append(f'{at}: {name} is not a package text file')
        elif anchor and anchor not in {s.anchor for s in docs[path].sections}:
            problems.append(f'{at}: {path} has no section #{anchor}')

    for name, doc in docs.items():
        problems += [f'{name}: {p}' for p in meta_problems(name, doc.meta, features, variants, root)]
        k = doc.kind
        if VERSIONED_NAME.search(Path(name).stem):
            problems.append(f'{name}: versioned file name')
        if not doc.title:
            problems.append(f'{name}: no `# ` title')
        if ''.join(l for l in doc.preamble.lines if not l.startswith('# ')).strip():
            if problem := need_problem(doc.preamble.need):
                problems.append(f'{name}: preamble: {problem}')
        for s in doc.sections:
            if problem := need_problem(s.need):
                problems.append(f'{name}:{s.line} ## {s.heading}: {problem}')
        for s in [doc.preamble, *doc.sections]:
            tagged = [m[1] for line in s.lines if (m := FEATURE_TAG.search(line))]
            if len(tagged) > LIMITS['tags_per_section']:
                problems.append(f'{name}:{s.line} ## {s.heading}: {len(tagged)} feature-tagged lines (max {LIMITS["tags_per_section"]})')
        raw = doc.body
        for line in raw.splitlines():
            if (m := FEATURE_TAG.search(line)) and (unknown := {l.removeprefix('!') for l in m[1].split()} - features):
                problems.append(f'{name}: unknown feature {sorted(unknown)} in a tag')
        text = strip_needs(raw)
        for target in LINK.findall(text):
            resolve(target, name)
        # Placeholders ({{ars_root}}) and name prefixes (`ars_scene_*`) are not tool names.
        for tool in sorted({t for t in TOOL_NAME.findall(PLACEHOLDER.sub('', text)) if not t.endswith('_')} - tools):
            problems.append(f'{name}: {tool} is not a registered agent tool')
        for item in sorted(set(RUBRIC_ID.findall(text)) - rubric):
            problems.append(f'{name}: {item} is not a rubric item')
        if shared(name):
            low = text.lower()
            for word in words:
                if re.search(rf'\b{re.escape(word)}s?\b', low):
                    problems.append(f'{name}: task word {word!r} in a shared file')
        if k in BODY_KINDS:
            allowed = set(as_list(doc.meta.get('values')))
        else:
            # A file is filled with the values of every session that includes it: their intersection.
            sets = [session_values(flow, session, root, meta) for flow, session in sessions.get(name, ())]
            allowed = set.intersection(*sets) if sets else set()
        for s in [doc.preamble, *doc.sections]:
            if extra := set(PLACEHOLDER.findall(strip_needs(s.text))) - allowed - {'profile_id'}:
                where = f'## {s.heading}' if s.heading else 'preamble'
                problems.append(f'{name} {where}: placeholders {sorted(extra)} have no value there')
        measure(f'{name} description', len(str(doc.meta.get('description') or '')), DESCRIPTION_CHARS, rows, 'chars')
        limit = dict(flow=LIMITS['flow'], ref=REF_LIMITS.get(name, LIMITS['ref']), event=LIMITS['event']).get(k)
        if limit:
            measure(name, size(render(name, None, root)), limit, rows)

    by_kind = {}
    for name in names:
        by_kind.setdefault((kind(name), name.split('/')[1] if kind(name) == 'session' else ''), []).append(name)
    for (k, flow), files in sorted(by_kind.items(), key=str):
        limit = {'ref': LIMITS['refs'], 'event': LIMITS['events'], 'session': LIMITS['sessions']}.get(k)
        if limit and len(files) > limit:
            problems.append(f'{k} files{" of " + flow if flow else ""}: {len(files)}, over {limit}')

    used = set()
    by_flow = {}
    for at, m in by_manifest.items():
        for session, spec in m['sessions'].items():
            n = sum(size(render(e, None, root)) for e in spec['resident'])
            measure(f'{at}: session {session} resident', n, LIMITS['resident'], rows)
        files = flow_files(m)
        used.update(files)
        by_flow.setdefault(m['flow'], set()).update(files)
    for flow, files in by_flow.items():
        total = sum(size(render(f, None, root)) for f in files if f in docs)
        limit = FLOW_TOTAL.get(flow, LIMITS['flow_total'])
        measure(f'flow {flow}', total, limit, rows)
    for name in names:
        if name not in used:
            problems.append(f'{name}: no variant uses it')
    # Every session a shared part (several readers) names must have an entry file (one reader) in some variant.
    entries = {s for m in by_manifest.values() for s in m['sessions']}
    for name, doc in docs.items():
        readers = as_list(doc.meta.get('reader'))
        if doc.kind in ('flow', 'session') and len(readers) > 1 and (missing := set(readers) - entries):
            problems.append(f'{name}: reader {sorted(missing)} has no entry file (a session file with it as only reader)')
    return problems + profile_problems(root, features)


def report(root=ROOT):
    """{file: rendered bytes, worst case (every tagged line kept)} and per-variant totals, for status reports."""
    out = {name: size(render(name, None, root)) for name in text_files(root)}
    for manifest in manifests(root).values():
        files = flow_files(manifest)
        out[f'[{manifest["flow"]}/{manifest["variant"]}] files'] = len(files)
        out[f'[{manifest["flow"]}/{manifest["variant"]}] bytes'] = sum(out.get(f, 0) for f in files)
        for session, spec in manifest['sessions'].items():
            out[f'[{manifest["flow"]}/{manifest["variant"]}] {session} resident'] = sum(
                size(render(e, None, root)) for e in spec.get('resident', ()))
    return out


# ---- map and show -----------------------------------------------------------------------------------------------------

def map_rows(root=ROOT, flow=None):
    """One row per text file (those `flow` uses, or all): file, reader, stage, mode, variants, bytes, description."""
    meta = metas(root)
    by_manifest = manifests(root)
    used = None if flow is None else {f for m in by_manifest.values() if m['flow'] == flow for f in flow_files(m)}
    rows = []
    for name, m in meta.items():
        if used is not None and name not in used:
            continue
        k = kind(name)
        reader, mode = ', '.join(as_list(m.get('reader'))), str(m.get('mode', ''))
        if as_list(m.get('readers')):
            on_demand = ', '.join(as_list(m['readers']))
            reader = f'{reader}; on demand: {on_demand}' if reader else on_demand
            mode = mode if mode == 'on_demand' else f'{mode} + on_demand'
        variants = m.get('variants', 'all')
        variants = ', '.join(as_list(variants)) if variants != 'all' else 'all'
        if k == 'event':
            variants = f'{", ".join(as_list(m.get("flows")))}: {variants}'
        if m.get('features'):
            variants += f' (with {", ".join(as_list(m["features"]))})'
        rows.append(dict(file=name, reader=reader, stage=str(m.get('stage', '')), mode=mode, variants=variants,
                         bytes=size(render(name, None, root)), why=str(m.get('description', ''))))
    return rows


def map_table(rows):
    cols = ('file', 'reader', 'stage', 'mode', 'variants', 'bytes', 'why')
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join('---:' if c == 'bytes' else '---' for c in cols) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(f'`{r[c]}`' if c == 'file' else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out) + '\n'


def index_text(root=ROOT):
    """INDEX.md: the map of every file, then what each variant's sessions get."""
    lines = ['# Agent text index', '',
             'Generated by `python -m ars.agent_workflows_verified.blocks map` from the files\' frontmatter; do not edit. '
             '`blocks map --check` fails when it is stale.', '',
             'Mode: `resident` is in the session\'s opening text, `on_demand` is read with ars_docs_read, `event` is '
             'sent by the driver (`sent_by` in the file). Bytes: rendered worst case (every feature-tagged line kept), '
             'without frontmatter and need comments.', '',
             map_table(map_rows(root)), '## Sessions per variant', '',
             'Resident parts and docs in the order the agent gets them; `blocks show <profile> <session|event>` prints '
             'the exact text.', '']
    for at, m in manifests(root).items():
        lines.append(f'- `{m["flow"]}/{m["variant"]}`')
        for session, spec in m['sessions'].items():
            docs = ', '.join(f'`{d}`' for d in spec['docs']) or 'none'
            lines.append(f'  - {session}: resident {" + ".join(f"`{e}`" for e in spec["resident"])}; docs {docs}')
        lines.append(f'  - events: {", ".join(m["events"]) or "none"}')
    return '\n'.join(lines) + '\n'


def show(target, name, root=ROOT):
    """The exact text a session or event of profile `target` (or `<flow>/<variant>` for a flow without profiles) gets,
    placeholders left as `{{name}}`."""
    from . import assemble
    values = {v: '{{%s}}' % v for path in text_files(root)
              for v in PLACEHOLDER.findall((Path(root) / path).read_text(encoding='utf-8'))}
    values.pop('profile_id', None)
    found = manifest(*target.split('/', 1), root) if '/' in target else assemble.load(target).manifest
    if name in found['sessions']:
        if '/' in target:
            return assemble.flow_session(*target.split('/', 1), name, values).text
        return assemble.session(target, name, values).text
    if name not in found['events']:
        raise ValueError(f'{target} has no session or event {name!r}; sessions {list(found["sessions"])}, '
                         f'events {found["events"]}')
    if '/' in target:
        return fill(render(event_file(name), lambda f: assemble.feature({}, f), root), profile_id=target, **values)
    return assemble.event(target, name, values)


# ---- usage ------------------------------------------------------------------------------------------------------------

def usage(runs):
    """{doc name: number of runs that read it (whole or a #section of it)} over run directories: every `ars_docs_read`
    receipt in their tools.jsonl, plus every doc a bundle.json offered with 0 when no run read it."""
    from ars.base.contracts.agent.log_codec import records
    counts = {}
    for run in map(Path, runs):
        offered, read = set(), set()
        for bundle in run.glob('**/bundle.json'):
            for spec in json.loads(bundle.read_text(encoding='utf-8')).get('sessions', {}).values():
                offered.update(d['name'] for d in spec.get('docs', ()))
        for path in run.glob('**/tools.jsonl'):
            for row in records(path):
                for receipt in row.get('receipts') or ():
                    if isinstance(receipt, dict):
                        read.update(d['name'].partition('#')[0] for d in receipt.get('docs_read') or () if isinstance(d, dict))
        for name in offered | read:
            counts[name] = counts.get(name, 0) + (name in read)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))



def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['usage'] and len(argv) > 1:
        for name, n in usage(argv[1:]).items():
            print(f'{n:4d}  {name}')
        return 0
    if argv[:1] == ['lint']:
        found = lint()
        print('\n'.join(found) or 'clean')
        return 1 if found else 0
    if argv[:1] == ['sizes']:
        for name, n in report().items():
            print(f'{n:7d}  {name}')
        return 0
    if argv[:1] == ['map'] and len(argv) <= 2:
        path, text = ROOT / INDEX, index_text()
        if argv[1:] == ['--check']:
            stale = not path.is_file() or path.read_text(encoding='utf-8') != text
            print(f'{INDEX} is stale: run python -m ars.agent_workflows_verified.blocks map' if stale else f'{INDEX} is current')
            return 1 if stale else 0
        if argv[1:]:
            print(map_table(map_rows(flow=argv[1])), end='')
            return 0
        print(map_table(map_rows()), end='')
        path.write_text(text, encoding='utf-8')
        return 0
    if argv[:1] == ['show'] and len(argv) == 3:
        try:
            print(show(argv[1], argv[2]), end='')
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        return 0
    print('usage: python -m ars.agent_workflows_verified.blocks lint | sizes | map [<flow> | --check] '
          '| show <profile or flow/variant> <session or event> | usage <run dir>...', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
