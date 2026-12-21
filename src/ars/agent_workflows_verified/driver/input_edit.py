"""Input directory variants: check an input, derive an edited copy of it, diff two inputs (`ars inputs check|derive|diff`).

task.md is parsed into a TaskFile: the `profile:` first line, the statement (free lines up to the first keyed line) and
the keyed lines (Robots / 机器人, Robot requirements, Source, legacy Labels), each at most once. Rendering an unedited
TaskFile gives the bytes it was parsed from. `derive` builds DST.partial (unedited files hard-linked, else copied), writes
task.md as UTF-8 without a BOM with LF line ends, writes the manifest, checks the result and renames it to DST; the
provenance goes to the sibling DST.derive.json, outside the input, so neither the agent nor the input identity sees it.
A tool for the operator and the launchers, not an agent tool.
"""
import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

SCHEMA = 'ars.input-derivation.v1'
REPO = Path(__file__).resolve().parents[4]
BOM = b'\xef\xbb\xbf'
PROFILE = re.compile(r'profile:\s*(\S+)\s*')  # session.select
KEYED = re.compile(r'\s*(Robots|机器人|Robot requirements|Source|Labels)\s*[:：]\s*(.*)', re.I)
SINGULAR = re.compile(r'\s*Robot\s*[:：]', re.I)  # profiles.route reads it as a robot line, provision.resolve does not
KEYS = {'robots': 'Robots', '机器人': 'Robots', 'robot requirements': 'Robot requirements', 'source': 'Source',
        'labels': 'Labels'}
ORDER = ('Robots', 'Robot requirements', 'Source', 'Labels')
NONE_ROBOTS = 'none given.'
VIDEO_SUFFIXES = ('.mp4', '.mov', '.mkv')
# The one task-independent start prompt of a human2sim input (an input is the task media plus
# this text; no task sentence, Robots or Source line). driver/inputs.py write_input and `ars inputs template` write it.
START_PROMPT = ('A person in the video does a task; robots will reach the same outcome in simulation. Work out the task '
                'from the video: which objects change, where each one starts and where it ends.',
                "Hand motions, grasp style, number of hands and the person's body need not be imitated.",
                'Success = everything the person achieves by the end of the video (cover the whole video, not just its first part): '
                'the end states that matter and visible quality conditions (kept level while carrying, the working end in the '
                'container, scraps discarded). Incidental details are not success: exact counts, exact resting spots, objects '
                'bumped by accident, or a state the clip merely cut off in.')
DEFAULT_PROFILE = 'video-human-single'
ROBOTS_LINE = re.compile(r'^\s*(?:机器人|Robots)\s*[:：]', re.I | re.M)


def start_text(profile=DEFAULT_PROFILE):
    """task.md of a media-only input: the `profile:` line (the run mode) and START_PROMPT."""
    return '\n'.join([f'profile: {profile}', *START_PROMPT, ''])
LABEL_STEPS = re.compile(r'as the person does in the video:\s*\S', re.I)
EDIT_KEYS = ('profile', 'robots', 'robots_none', 'robot_ee', 'robot_requirements', 'statement_lines', 'at',
             'replace_statement', 'drop_labels')


class InputError(ValueError):
    """A refused input or edit; the CLI reports it with exit code 2."""


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=1) + '\n'


def manifest_entries(root):
    """{posix path: sha256} of every file under root except the root manifest.json, sorted by the posix path string."""
    from ars.agent_workflows_verified.scene_tools.lib import sha256_file
    root = Path(root)
    files = {p.relative_to(root).as_posix(): p for p in root.rglob('*') if p.is_file()}
    files.pop('manifest.json', None)
    return {path: sha256_file(files[path]) for path in sorted(files)}


def write_manifest(root):
    """Write root/manifest.json ({"files": [{path, sha256}]}, the one canonical form); returns the number of files."""
    entries = manifest_entries(root)
    (Path(root) / 'manifest.json').write_text(
        _json_text(dict(files=[dict(path=p, sha256=s) for p, s in entries.items()])), encoding='utf-8', newline='\n')
    return len(entries)


def verify_manifest(root):
    """Problems of root/manifest.json against the files on disk (empty when it lists exactly them with their hashes).
    A CRLF or differently indented manifest is valid; its order is not checked."""
    path = Path(root) / 'manifest.json'
    if not path.is_file():
        return ['no manifest.json']
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        listed = [(f['path'], f['sha256']) for f in data['files']]
    except (ValueError, TypeError, KeyError) as error:
        return [f'manifest.json is not {{"files": [{{path, sha256}}]}}: {error}']
    problems = [f'manifest.json lists {p!r} twice' for p in sorted({p for p, _ in listed if [q for q, _ in listed].count(p) > 1})]
    problems += [f'manifest.json path {p!r} is not a posix relative path' for p, _ in listed if '\\' in p or p.startswith('/')]
    actual, listed = manifest_entries(root), dict(listed)
    problems += [f'manifest.json lists missing file {p}' for p in sorted(set(listed) - set(actual))]
    problems += [f'manifest.json does not list {p}' for p in sorted(set(actual) - set(listed))]
    problems += [f'manifest.json sha256 of {p} is stale' for p in sorted(set(actual) & set(listed)) if actual[p] != listed[p]]
    return problems


class TaskFile:
    """task.md as profile line, statement lines and keyed lines; `render()` of an unedited one gives the parsed bytes."""

    def __init__(self, profile_line, statement, fields, bom=False, newline='\n', final_newline=True):
        self.profile_line, self.statement, self.fields = profile_line, list(statement), [list(f) for f in fields]
        self.bom, self.newline, self.final_newline = bom, newline, final_newline

    @classmethod
    def parse(cls, data):
        bom = data.startswith(BOM)
        try:
            text = data[len(BOM) if bom else 0:].decode('utf-8')
        except UnicodeDecodeError as error:
            raise InputError(f'task.md is not UTF-8: {error}') from None
        if not text:
            raise InputError('task.md is empty')
        final_newline = text.endswith('\n')
        lines = (text[:-1] if final_newline else text).split('\n')
        crlf = [line.endswith('\r') for line in lines[:len(lines) if final_newline else -1]]
        newline = '\r\n' if crlf and all(crlf) else '\n'
        if any(crlf) and not all(crlf):
            raise InputError('task.md mixes CRLF and LF line ends')
        if newline == '\r\n':
            lines = [line.removesuffix('\r') for line in lines]
        if not PROFILE.fullmatch(lines[0]):
            raise InputError(f'task.md line 1 must be `profile: <id>`, not {lines[0][:80]!r}')
        statement, fields = [], []
        for number, line in enumerate(lines[1:], 2):
            if SINGULAR.match(line):
                raise InputError(f'task.md line {number}: singular `Robot:`; write `Robots:` (the pipeline router and the '
                                 'robot library read the singular form differently)')
            keyed = KEYED.fullmatch(line)
            if keyed:
                key = KEYS[keyed[1].lower()]
                if any(k == key for k, _ in fields):
                    raise InputError(f'task.md line {number}: a second {key} line')
                fields.append([key, line])
            elif fields and line.strip():
                raise InputError(f'task.md line {number}: free text after the keyed lines: {line[:80]!r}')
            elif fields:
                fields.append([None, line])
            else:
                statement.append(line)
        return cls(lines[0], statement, fields, bom, newline, final_newline)

    @property
    def profile(self):
        return PROFILE.fullmatch(self.profile_line)[1]

    @profile.setter
    def profile(self, value):
        self.profile_line = f'profile: {value}'

    def get(self, key):
        """The text after `<key>:` (None when there is no such line)."""
        line = next((line for k, line in self.fields if k == key), None)
        return None if line is None else KEYED.fullmatch(line)[2]

    def set(self, key, value):
        """Set (`Key: value`) or remove (value None) a keyed line; a new one goes in the rendering order."""
        index = next((i for i, (k, _) in enumerate(self.fields) if k == key), None)
        if value is None:
            if index is not None:
                del self.fields[index]
            return
        if index is not None:
            self.fields[index][1] = f'{key}: {value}'
            return
        later = [i for i, (k, _) in enumerate(self.fields) if k in ORDER[ORDER.index(key) + 1:]]
        self.fields.insert(later[0] if later else len(self.fields), [key, f'{key}: {value}'])

    def requirements(self):
        """The Robot requirements line as JSON (None without one); InputError when it is not JSON."""
        text = self.get('Robot requirements')
        if text is None:
            return None
        try:
            return json.loads(text)
        except ValueError as error:
            raise InputError(f'Robot requirements is not one-line JSON: {error}') from None

    def set_requirements(self, value):
        self.set('Robot requirements', json.dumps(value, ensure_ascii=False) if value else None)

    def robots_none(self):
        """No robot given: no Robots line, or `Robots: none given.` (the agent chooses the robot; driver/run.py)."""
        robots = self.get('Robots')
        return robots is None or bool(re.match(r'none\b', robots.strip(), re.I))  # provision.resolve

    def canonical(self):
        self.bom, self.newline, self.final_newline = False, '\n', True
        return self

    def render(self):
        lines = [self.profile_line, *self.statement, *(line for _, line in self.fields)]
        text = self.newline.join(lines) + (self.newline if self.final_newline else '')
        return (BOM if self.bom else b'') + text.encode('utf-8')


def read_task(root):
    path = Path(root) / 'task.md'
    if not path.is_file():
        raise InputError(f'no task.md in {Path(root).as_posix()}')
    return TaskFile.parse(path.read_bytes())


def _profiles():
    """{id: base} of the agent profiles (session.profile_ids), and the real2sim recon profile ids."""
    from ars.agent_workflows_verified import assemble
    from . import session
    agent = {p: assemble.load(p).base for p in session.profile_ids()}
    return agent, session.real2sim_ids(), session.HUMAN2SIM_BASE


def _taxonomy():
    from ars.base.contracts.scene.repo import FRAMEWORK_ROOT  # a launch snapshot holds the package only, not content/
    root = Path(os.environ.get(FRAMEWORK_ROOT) or REPO)
    data = json.loads((root / 'content/robots/taxonomy.json').read_text(encoding='utf-8'))
    return {facet: {n['id'] for n in data[tree]} | {n['alias_of'] for n in data[tree] if n.get('alias_of')}
            for facet, tree in (('class', 'kind'), ('product', 'product'))}


def requirement_problems(wanted):
    """Problems of a Robot requirements value: draw.requirements' keys and types, and every class/product an exact
    taxonomy id (what taxonomy_values returns unchanged), with close ids for the others."""
    from ars.base.contracts.robots.draw import ROLES
    if not isinstance(wanted, dict) or set(wanted) - {'schema', *ROLES, 'arms'}:
        return [f'Robot requirements take schema, {", ".join(ROLES)} and arms']
    problems, ids = [], _taxonomy()
    for role in ROLES:
        if not wanted.get(role):
            continue
        if not isinstance(wanted[role], dict) or set(wanted[role]) - {'class', 'product'}:
            problems.append(f'Robot requirements {role} takes class and product')
            continue
        for key, value in wanted[role].items():
            if not isinstance(value, str) or value not in ids[key]:
                close = difflib.get_close_matches(str(value).lower(), sorted(ids[key]), n=8, cutoff=.4)
                problems.append(f'Robot requirements {role} {key} {value!r} is no exact taxonomy id; close: {close}')
    arms = wanted.get('arms')
    if arms is not None and (type(arms) is not int or arms < 1):
        problems.append('Robot requirements arms is a positive integer')
    return problems


def task_problems(task, h2s=False):
    """Problems of a parsed task.md: its profile, and its robot lines."""
    agent, real2sim, base = _profiles()
    problems, profile = [], task.profile
    if profile == base:
        problems.append(f'profile {base} is the human2sim base profile; name one of {", ".join(p for p, b in agent.items() if b == base)}')
    elif profile not in agent and profile not in real2sim:
        close = difflib.get_close_matches(profile, [*agent, *real2sim], n=4, cutoff=.5)
        problems.append(f'unknown profile {profile!r}; close: {close}')
    elif h2s and agent.get(profile) != base:
        problems.append(f'profile {profile} is not a human2sim profile ({", ".join(p for p, b in agent.items() if b == base)})')
    try:
        wanted = task.requirements()
    except InputError as error:
        return problems + [str(error)]
    if wanted is not None:
        if not task.robots_none():
            problems.append('Robot requirements need `Robots: none given.` (the run draws a robot only when no robot is named)')
        problems += requirement_problems(wanted)
    return problems


def human2sim(task):
    agent, _, base = _profiles()
    return agent.get(task.profile) == base


def route_problems(root, text):
    """Why a human2sim input would not route to its base profile at run start (driver/run.py), as the driver routes it."""
    import warnings as _warnings
    from ars.agent_workflows_verified import profiles
    from . import session
    agent = session.from_task(text)
    with _warnings.catch_warnings(record=True):
        _warnings.simplefilter('always')
        allowed, override = profiles.route(root, agent.route_text(text))
    routed = override or next((p for p in profiles.PRIORITY if p in allowed), None)
    base = agent.profile['base']
    return [] if routed == base else [f'the inputs route to {routed}, not {base} (the run would refuse to start)']


def check(root, h2s=False):
    """{ok, problems, warnings, profile} of an input directory: task.md (no BOM, LF, TaskFile rules, profile, robot
    requirements), a video in videos/ for human2sim, cameras.json frame files, and the manifest."""
    root = Path(root)
    if not root.is_dir():
        return dict(dir=root.as_posix(), ok=False, problems=[f'no directory {root.as_posix()}'], warnings=[], profile=None)
    data = (root / 'task.md').read_bytes() if (root / 'task.md').is_file() else None
    result = _check_content(root, data, h2s)
    result['problems'] += verify_manifest(root)
    return dict(result, ok=not result['problems'])


def _check_content(root, data, h2s):
    """check() without the manifest, with `data` as the bytes of task.md (None: there is none)."""
    problems, warnings, profile = [], [], None
    if data is None:
        problems.append('no task.md')
    else:
        if data.startswith(BOM):
            problems.append('task.md starts with a UTF-8 BOM (save it as UTF-8 without BOM)')
        if b'\r\n' in data:
            problems.append('task.md has CRLF line ends (save it with LF)')
        try:
            task = TaskFile.parse(data)
        except InputError as error:
            problems.append(str(error))
        else:
            profile = task.profile
            problems += task_problems(task, h2s)
            if task.get('Labels') is not None or (root / 'labels').is_dir():
                warnings.append('legacy Labels: line or labels/ (no reader; `derive --drop-labels` removes them)')
            if human2sim(task) and not any(p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES for p in (root / 'videos').glob('*')):
                problems.append(f"no .mp4/.mov/.mkv video in videos/; put it into {(root / 'videos').as_posix()}")
            elif human2sim(task):
                problems += route_problems(root, data.decode('utf-8', 'replace'))
                if task.get('Robots') is None:
                    warnings.append('no Robots line: the agent chooses the robot (as with `Robots: none given.`)')
    cameras = root / 'cameras.json'
    if cameras.is_file():
        try:
            frames = json.loads(cameras.read_text(encoding='utf-8-sig')).get('frames') or []
            problems += [f"cameras.json frame file {f['file']} is missing" for f in frames
                         if isinstance(f, dict) and f.get('file') and not (root / f['file']).is_file()]
        except (ValueError, AttributeError) as error:
            problems.append(f'cameras.json does not parse: {error}')
    return dict(dir=root.as_posix(), ok=not problems, problems=problems, warnings=warnings, profile=profile)


def template(root, profile=DEFAULT_PROFILE):
    """Write the generic task.md (start_text) and the manifest into `root` (the task media); returns check(root).
    The media are checked first: with a problem, that result is returned and nothing is written.
    Refuses a directory that already has a task.md."""
    root = Path(root)
    if (root / 'task.md').exists():
        raise InputError(f'{root.as_posix()} already has a task.md')
    data = start_text(profile).encode('utf-8')
    if not root.is_dir():
        return check(root, h2s=True)
    result = _check_content(root, data, h2s=True)
    if not result['ok']:
        return result
    (root / 'task.md').write_bytes(data)
    write_manifest(root)
    return check(root, h2s=True)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def sidecar(dst):
    dst = Path(dst)
    return dst.with_name(dst.name + '.derive.json')


def _head():
    if not (REPO / '.git').exists():
        return None
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _change(changes, op, old, new):
    if old != new:
        changes.append(dict(op=op, **{'from': old, 'to': new}))


def apply_edits(task, edits):
    """Apply edits (EDIT_KEYS) to a TaskFile in place; returns (changes, warnings)."""
    unknown = set(edits) - set(EDIT_KEYS)
    if unknown:
        raise InputError(f'unknown edits {sorted(unknown)}; known: {", ".join(EDIT_KEYS)}')
    changes, warnings = [], []
    if edits.get('profile'):
        old = task.profile
        task.profile = edits['profile']
        _change(changes, 'profile', old, task.profile)
    if edits.get('replace_statement') is not None:
        old = list(task.statement)
        task.statement = edits['replace_statement'].replace('\r\n', '\n').rstrip('\n').split('\n')
        _change(changes, 'statement', old, task.statement)
    if edits.get('statement_lines'):
        at = len(task.statement) if edits.get('at') is None else edits['at']
        if type(at) is not int or not 0 <= at <= len(task.statement):
            raise InputError(f'statement line index {at!r} is outside 0..{len(task.statement)}')
        lines = [line for text in edits['statement_lines'] for line in str(text).replace('\r\n', '\n').split('\n')]
        task.statement[at:at] = lines
        changes.append(dict(op='statement-insert', at=at, to=lines))
    if edits.get('drop_labels'):
        old = task.get('Labels')
        task.set('Labels', None)
        changes.append(dict(op='drop-labels', **{'from': old}))
        if any(LABEL_STEPS.search(line) for line in task.statement):
            warnings.append('the statement still lists steps after "as the person does in the video:" (label-style); '
                            'rewrite it with --replace-statement if they came from labels')
    if edits.get('robots') and edits.get('robots_none'):
        raise InputError('give --robots or --robots-none, not both')
    old_robots, old_wanted = task.get('Robots'), task.requirements()
    if edits.get('robots_none'):
        task.set('Robots', NONE_ROBOTS)
    elif edits.get('robots'):
        task.set('Robots', edits['robots'].strip())
        if not task.robots_none():
            if edits.get('robot_ee') or edits.get('robot_requirements'):
                raise InputError('Robot requirements need `Robots: none given.`; a named robot takes none')
            task.set_requirements(None)
    _change(changes, 'robots', old_robots, task.get('Robots'))
    wanted = old_wanted
    if edits.get('robot_requirements') is not None:
        wanted = edits['robot_requirements']
        if isinstance(wanted, str):
            try:
                wanted = json.loads(wanted)
            except ValueError as error:
                raise InputError(f'robot requirements are not JSON: {error}') from None
    if edits.get('robot_ee'):
        wanted = dict(wanted or {})
        wanted['ee'] = {**(wanted.get('ee') or {}), 'class': edits['robot_ee']}
    if wanted != old_wanted and (edits.get('robot_ee') or edits.get('robot_requirements') is not None):
        if not task.robots_none():
            raise InputError('Robot requirements need `Robots: none given.` (add --robots-none)')
        problems = requirement_problems(wanted)
        if problems:
            raise InputError('; '.join(problems))
        task.set_requirements(wanted)
    _change(changes, 'robot-requirements', old_wanted, task.requirements())
    old_ee = ((old_wanted or {}).get('ee') or {}).get('class')
    new_ee = ((task.requirements() or {}).get('ee') or {}).get('class')
    if old_ee and new_ee and old_ee.split('.')[0] != new_ee.split('.')[0]:
        word = re.compile(rf'\b{re.escape(old_ee.split(".")[0])}s?\b', re.I)
        if any(word.search(line) for line in task.statement if line not in START_PROMPT):
            warnings.append(f'the statement still says "{old_ee.split(".")[0]}" after the end effector became {new_ee}')
    return changes, warnings


def _place(src, target):
    """Hard-link src at target, else copy it; returns 'linked' or 'copied'."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, target)
        return 'linked'
    except OSError:
        shutil.copy2(src, target)
        return 'copied'


def derive(src, dst, edits=None, *, allow_stale_source=False, h2s=False):
    """Build DST from SRC with edits: DST.partial first (files linked, else copied; task.md and manifest.json new),
    checked, then renamed; provenance in DST.derive.json. Never overwrites."""
    src, dst = Path(src).resolve(), Path(dst).resolve()
    partial, record = dst.with_name(dst.name + '.partial'), sidecar(dst)
    if dst == src or src in dst.parents:
        raise InputError(f"{dst.as_posix()} is inside the source input")
    for path in (dst, partial, record):
        if path.exists():
            raise InputError(f'{path.as_posix()} exists; derive never overwrites')
    stale = verify_manifest(src)
    if stale and not allow_stale_source:
        raise InputError('source manifest: ' + '; '.join(stale) + ' (--allow-stale-source records it and goes on)')
    data = (src / 'task.md').read_bytes() if (src / 'task.md').is_file() else None
    if data is None:
        raise InputError(f'no task.md in {src.as_posix()}')
    task = TaskFile.parse(data)
    encoding = [name for name, bad in (('bom', task.bom), ('crlf', task.newline != '\n'),
                                       ('final-newline', not task.final_newline)) if bad]
    changes, warnings = apply_edits(task, dict(edits or {}))
    if encoding:
        changes.insert(0, dict(op='encoding', **{'from': encoding, 'to': 'utf-8, LF'}))
    drop = (edits or {}).get('drop_labels')
    counts, keep = dict(linked=0, copied=0), False
    partial.mkdir(parents=True)
    try:
        for path in sorted(src.rglob('*')):
            relative = path.relative_to(src).as_posix()
            if not path.is_file() or relative in ('task.md', 'manifest.json') or (drop and relative.split('/')[0] == 'labels'):
                continue
            counts[_place(path, partial / relative)] += 1
        (partial / 'task.md').write_bytes(task.canonical().render())
        write_manifest(partial)
        report = check(partial, h2s=h2s)
        if not report['ok']:
            raise InputError('derived input fails check: ' + '; '.join(report['problems']))
        for attempt in (0, 1):
            try:
                os.replace(partial, dst)
                break
            except OSError as error:
                if attempt:
                    keep = True
                    raise InputError(f'could not rename {partial.as_posix()} to {dst.as_posix()} ({error}); '
                                     'it is left in place: close what holds it and rename it by hand') from None
                time.sleep(1)
    except BaseException:
        if not keep and partial.exists():
            shutil.rmtree(partial, ignore_errors=True)
        raise
    parent = sidecar(src)
    provenance = dict(schema=SCHEMA, source=dict(path=src.as_posix(), manifest_sha256=_sha(src / 'manifest.json'),
                                                 task_sha256=_sha(src / 'task.md'), manifest_problems=stale,
                                                 derivation=json.loads(parent.read_text(encoding='utf-8')) if parent.is_file() else None),
                      changes=changes, output=dict(manifest_sha256=_sha(dst / 'manifest.json'), **counts),
                      ars_head=_head(), created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    record.write_text(_json_text(provenance), encoding='utf-8', newline='\n')
    warnings += report['warnings']
    if counts['copied']:
        warnings.append(f"{counts['copied']} files were copied, not hard-linked (another volume or no link support)")
    return dict(out=dst.as_posix(), provenance=record.as_posix(), changes=changes, warnings=warnings, **counts)


def _fields(task):
    values = {'profile': task.profile, **{k: task.get(k) for k in ORDER}}
    try:
        wanted = task.requirements()
        values['Robot requirements'] = None if wanted is None else json.dumps(wanted, sort_keys=True, ensure_ascii=False)
    except InputError:
        pass
    return values


def diff(a, b):
    """Differences of two input directories: profile and keyed fields (old -> new), the statement as a unified diff,
    encoding-only task.md differences, files added/removed/changed by sha256, manifest validity, derivation changes."""
    a, b = Path(a), Path(b)
    out = dict(a=a.as_posix(), b=b.as_posix(), fields={}, statement=[], encoding=[], files={}, manifests={}, derivations={})
    tasks = {}
    for name, root in (('a', a), ('b', b)):
        try:
            tasks[name] = read_task(root)
        except InputError as error:
            out.setdefault('task_errors', {})[name] = str(error)
    if len(tasks) == 2:
        old, new = (_fields(tasks[n]) for n in 'ab')
        out['fields'] = {k: {'from': old[k], 'to': new[k]} for k in old if old[k] != new[k]}
        out['statement'] = list(difflib.unified_diff(tasks['a'].statement, tasks['b'].statement, 'a/statement',
                                                     'b/statement', lineterm=''))
        for attr, label in (('bom', 'BOM'), ('newline', 'line ends'), ('final_newline', 'final newline')):
            x, y = getattr(tasks['a'], attr), getattr(tasks['b'], attr)
            if x != y:
                out['encoding'].append(f'{label}: {x!r} -> {y!r}')
    files = {n: manifest_entries(r) if r.is_dir() else {} for n, r in (('a', a), ('b', b))}
    out['files'] = dict(added=sorted(set(files['b']) - set(files['a'])), removed=sorted(set(files['a']) - set(files['b'])),
                        changed=sorted(p for p in set(files['a']) & set(files['b']) if files['a'][p] != files['b'][p]))
    out['manifests'] = {n: verify_manifest(r) or 'valid' for n, r in (('a', a), ('b', b))}
    out['derivations'] = {n: json.loads(sidecar(r).read_text(encoding='utf-8'))['changes']
                          for n, r in (('a', a), ('b', b)) if sidecar(r).is_file()}
    out['encoding_only'] = bool(out['encoding']) and not out['fields'] and not out['statement']
    out['same'] = (not out['fields'] and not out['statement'] and not out['encoding'] and not any(out['files'].values())
                   and 'task_errors' not in out)
    return out


def _text_or_file(value):
    if value is None or not value.startswith('@'):
        return value
    return Path(value[1:]).read_text(encoding='utf-8-sig')


def edits_from_args(args):
    edits = json.loads(Path(args.spec).read_text(encoding='utf-8-sig')) if args.spec else {}
    if not isinstance(edits, dict):
        raise InputError('--spec holds a JSON object of edits')
    flags = dict(profile=args.profile, robots=args.robots, robots_none=args.robots_none or None, robot_ee=args.robot_ee,
                 robot_requirements=_text_or_file(args.robot_requirements), statement_lines=args.statement_line or None,
                 at=args.at, replace_statement=_text_or_file(args.replace_statement), drop_labels=args.drop_labels or None)
    edits.update({k: v for k, v in flags.items() if v is not None})
    return edits


def add_parsers(input_ops):
    """`ars inputs derive|diff|check` under the `inputs` subparsers (front/cli/main.py)."""
    derive_ = input_ops.add_parser('derive', help='an edited copy of an input directory (DST.partial checked, then renamed; '
                                   'provenance in DST.derive.json)')
    derive_.add_argument('src', type=Path)
    derive_.add_argument('dst', type=Path)
    derive_.add_argument('--spec', type=Path, help='edits as JSON (the flag names with _), recommended from PowerShell or ssh')
    derive_.add_argument('--profile', help='task.md profile id (profiles/*.json)')
    robots = derive_.add_mutually_exclusive_group()
    robots.add_argument('--robots', help='Robots line text naming a robot (drops Robot requirements)')
    robots.add_argument('--robots-none', action='store_true', help='Robots: none given. (the run draws the robot)')
    derive_.add_argument('--robot-ee', help='set Robot requirements ee.class to this exact taxonomy id')
    derive_.add_argument('--robot-requirements', help='replace Robot requirements: JSON or @file')
    derive_.add_argument('--statement-line', action='append', help='insert a statement line (repeatable)')
    derive_.add_argument('--at', type=int, help='statement index for --statement-line (default: end of the statement)')
    derive_.add_argument('--replace-statement', help='the whole statement: @file or text')
    derive_.add_argument('--drop-labels', action='store_true', help='drop labels/ and the Labels: line')
    derive_.add_argument('--allow-stale-source', action='store_true', help='go on when SRC manifest is stale (recorded)')
    derive_.add_argument('--h2s', action='store_true', help='require a human2sim profile in the result')
    diff_ = input_ops.add_parser('diff', help='differences of two input directories (exit 0 same, 1 differ)')
    diff_.add_argument('a', type=Path)
    diff_.add_argument('b', type=Path)
    diff_.add_argument('--json', action='store_true')
    template_ = input_ops.add_parser('template', help='write the generic task.md (START_PROMPT) and the manifest into a '
                                     'directory that holds the task media (videos in DIR/videos/)')
    template_.add_argument('dir', type=Path)
    template_.add_argument('--profile', default=DEFAULT_PROFILE, help=f'task.md profile id (default {DEFAULT_PROFILE})')
    check_ = input_ops.add_parser('check', help='check an input directory (exit 0 ok, 2 problems)')
    check_.add_argument('dir', type=Path)
    check_.add_argument('--h2s', action='store_true', help='require a human2sim profile (video-human-single/multi)')
    check_.add_argument('--json', action='store_true')


def cli(args):
    """Run one `ars inputs` operation; returns the exit code."""
    if args.operation == 'derive':
        result = derive(args.src, args.dst, edits_from_args(args), allow_stale_source=args.allow_stale_source, h2s=args.h2s)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.operation == 'template':
        result = template(args.dir, args.profile)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['ok'] else 2
    if args.operation == 'check':
        result = check(args.dir, h2s=args.h2s)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(('ok ' if result['ok'] else 'problems in ') + result['dir'])
            print(''.join(f'  problem: {p}\n' for p in result['problems']) + ''.join(f'  warning: {w}\n' for w in result['warnings']), end='')
        return 0 if result['ok'] else 2
    result = diff(args.a, args.b)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('same' if result['same'] else f"differ: {result['a']} -> {result['b']}")
        for name, error in result.get('task_errors', {}).items():
            print(f'  task.md {name}: {error}')
        for key, change in result['fields'].items():
            print(f"  {key}: {change['from']!r} -> {change['to']!r}")
        print(''.join(f'  {line}\n' for line in result['statement']), end='')
        if result['encoding']:
            print(f"  task.md {'encoding only' if result['encoding_only'] else 'encoding'}: {'; '.join(result['encoding'])}")
        for kind, paths in result['files'].items():
            print(''.join(f'  {kind}: {p}\n' for p in paths), end='')
        for name, state in result['manifests'].items():
            print(f"  manifest {name}: {'valid' if state == 'valid' else '; '.join(state)}")
        for name, changes in result['derivations'].items():
            print(f'  derivation {name}: ' + ', '.join(c['op'] for c in changes))
    return 0 if result['same'] else 1
