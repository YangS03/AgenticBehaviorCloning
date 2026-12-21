"""Load the rubric records and answer: which items apply to a profile, and which of them are checkable now.

  python -m ars.agent_workflows_verified.rubric.loader [--profile video-human-single] [--now build|trial|seal]
                                                              [--area PHY] [--id PHY-01]

rubric/<AREA>.json (shared) and flows/human2sim/rubric/<AREA>.json (HUM) hold one record per item: id, level
(warning/hint/report), unit, when (any/trial/seal), applies (a selector), task_relevant_only, thresholds, checker, text
(the positive property), domain (the closed set of targets), measure, threshold_source (unit and source of the numbers),
impact (evaluation/physics/appearance/record), rework_cost (record/recheck/retrial/rerender), evidence, optional note and
pending, and optional fix, doc and knowledge (how to repair a fail or an unknown; doc is a section
`<file>.md#<anchor>`: a doc of agent_workflows_verified as ars_docs_read names it (`refs/trial.md#running-a-trial`);
knowledge lists related knowledge-tree node ids, shown only to profiles with the tree); selectors.json maps a record's `applies` to
profile features; thresholds.json holds the numbers a record's `thresholds` keys name (a null one is listed under
`unmeasured`: reported, not judged); requirements.json groups the items into requirements, each citing the items that
judge it; retired.json lists ids that left the rubric and are never used again.
No item blocks the flow: a warning or hint goes to the agent as a warning card and the agent decides
whether to rework; a report is a number. There is no version and no hash: an item is what its record says.
"""
import argparse
import json
import re
from pathlib import Path

from ars.agent_workflows_verified import blocks

RUBRIC_DIR = Path(__file__).resolve().parent
# human2sim's own items (HUM.json) and the requirements list its AGENT.md starts with (requirements.json).
FLOW_DIRS = (RUBRIC_DIR.parent / 'flows' / 'human2sim' / 'rubric',)
DATA_FILES = ('selectors.json', 'thresholds.json', 'glossary.json', 'requirements.json', 'retired.json')
FIELDS = ('id', 'level', 'unit', 'when', 'applies', 'task_relevant_only', 'thresholds', 'checker', 'text', 'domain', 'measure',
          'threshold_source', 'impact', 'rework_cost', 'evidence')
OPTIONAL = ('note', 'pending', 'fix', 'doc', 'knowledge')
# A record's `doc` (`<file>#<anchor>`) is a section of a verified-package doc, which the agent reads with ars_docs_read
# by that name.
# warning: the property fails and that affects evaluation trust or physics; hint: a smaller effect; report: a measured
# number with no threshold. None blocks anything.
LEVELS = ('warning', 'hint', 'report')
MARK = {'warning': '', 'hint': '?', 'report': '(r)'}
IMPACTS = ('evaluation', 'physics', 'appearance', 'record')
REWORK = ('record', 'recheck', 'retrial', 'rerender')
UNITS = ('per scene', 'per object', 'per link', 'per joint', 'per revision', 'per parameter', 'per run', 'per trial')
# when: any = any time; trial = needs a trial's records; seal = only at delivery. `now` -> the `when` values it admits.
WHEN = ('any', 'trial', 'seal')
NOW = {'build': ('any',), 'trial': ('any', 'trial'), 'seal': WHEN}


class RubricError(ValueError):
    pass


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Rubric:
    def __init__(self, directory=RUBRIC_DIR, flow_dirs=FLOW_DIRS):
        self.dir = Path(directory)
        files = {}  # file name -> path; `directory` wins over the flow directories (tests pass an edited copy)
        for folder in reversed([self.dir, *map(Path, flow_dirs)]):
            files.update((p.name, p) for p in folder.glob('*.json'))
        self.selectors = _read(files.get('selectors.json', self.dir / 'selectors.json'))
        self.thresholds = _read(files.get('thresholds.json', self.dir / 'thresholds.json'))
        self.glossary = _read(files.get('glossary.json', self.dir / 'glossary.json'))
        retired = files.get('retired.json', self.dir / 'retired.json')
        self.retired = _read(retired)['items'] if retired.is_file() else {}
        self.items, self.areas = [], {}
        for path in (files[name] for name in sorted(files) if name not in DATA_FILES):
            data = _read(path)
            if data.get('area') != path.stem or set(data) != {'area', 'title', 'items'}:
                raise RubricError(f'{path.name}: needs area={path.stem!r}, title and items')
            self.areas[path.stem] = data['title']
            for item in data['items']:
                self._validate(path.stem, item)
                self.items.append(item)
        ids = [i['id'] for i in self.items]
        if len(ids) != len(set(ids)):
            raise RubricError('duplicate item ids')
        if reused := sorted(set(ids) & set(self.retired)):
            raise RubricError(f'retired ids are never reused: {reused}')
        self.by_id = {i['id']: i for i in self.items}
        self.requirements = _read(files.get('requirements.json', self.dir / 'requirements.json'))
        self._validate_requirements()
        for key, selector in self.thresholds['unmeasured'].items():
            item, _, name = key.partition('.')
            if self.thresholds.get(item, {}).get(name, 0) is not None or selector not in self.selectors['selectors']:
                raise RubricError(f'thresholds.json unmeasured {key}: needs a null threshold and a selector')
        nulls = {f'{item}.{name}' for item, values in self.thresholds.items() if item not in ('notes', 'unmeasured')
                 and isinstance(values, dict) for name, value in values.items() if value is None}
        if unlisted := sorted(nulls - set(self.thresholds['unmeasured'])):
            raise RubricError(f'thresholds.json: null thresholds must be listed under unmeasured: {unlisted}')

    def _validate_requirements(self):
        """Every cited or exempt id is an item; exempt items (engineering only) are never cited."""
        req = self.requirements
        cited = {c for group in req['groups'] for r in group['items'] for c in r['checks']}
        problems = [f'unknown item {c}' for c in sorted((cited | set(req['exempt'])) - set(self.by_id))]
        problems += [f"{r['id']} cites no item" for group in req['groups'] for r in group['items'] if not r['checks']]
        problems += [f'exempt {c} is cited' for c in sorted(cited & set(req['exempt']))]
        if problems:
            raise RubricError('requirements.json: ' + '; '.join(problems))

    def _validate(self, area, item):
        where = f"{area}.json {item.get('id')}"
        if not set(FIELDS) <= set(item) <= set(FIELDS + OPTIONAL):
            raise RubricError(f'{where}: fields must be {FIELDS} plus optional {OPTIONAL}')
        checks = [(item['id'].split('-')[0] == area, 'id prefix is not the area'), (item['level'] in LEVELS, 'level'),
                  (item['unit'] in UNITS, 'unit'), (item['when'] in WHEN, 'when'),
                  (item['applies'] in self.selectors['selectors'], 'unknown selector'),
                  (type(item['task_relevant_only']) is bool, 'flags'),
                  (all(k in self.thresholds for k in item['thresholds']), 'unknown threshold key'),
                  # every item has a real checker (an item without one is not in the rubric)
                  (isinstance(item['checker'], (str, list)) and bool(item['checker']), 'checker'),
                  (item['impact'] in IMPACTS, 'impact'), (item['rework_cost'] in REWORK, 'rework_cost'),
                  (all(isinstance(item[k], str) and item[k].strip() for k in ('text', 'domain', 'measure', 'threshold_source')),
                   'text, domain, measure and threshold_source must be non-empty')]
        problem = doc_problem(item['doc']) if 'doc' in item else None
        checks += [('fix' not in item or (isinstance(item['fix'], str) and item['fix'].strip()), 'fix must be a non-empty string'),
                   (problem is None, f'doc: {problem}'),
                   ('knowledge' not in item or (isinstance(item['knowledge'], list) and item['knowledge'] and all(
                       isinstance(k, str) and re.fullmatch(r'\d+(\.\d+)*', k) for k in item['knowledge'])), 'knowledge must list node ids')]
        for good, what in checks:
            if not good:
                raise RubricError(f'{where}: {what}')

    def feature(self, features, name):
        """A profile's feature: listed, else the feature's default (selectors.json), else false."""
        return bool(features.get(name, self.selectors['features'][name].get('default', False)))

    def applies(self, item, features):
        """(True, None) or (False, n/a reason) for one item and a profile's features."""
        for literal in self.selectors['selectors'][item['applies']]['all']:
            name = literal.removeprefix('!')
            if self.feature(features, name) == literal.startswith('!'):
                meaning = self.selectors['features'][name]
                return False, meaning['absent'] if not literal.startswith('!') else 'not when: ' + meaning['means']
        return True, None

    def applicable(self, features, now='seal'):
        """Items that apply to a profile with these features and are checkable at `now` (build, trial or seal)."""
        return [i for i in self.items if self.applies(i, features)[0] and i['when'] in NOW[now]]

    def not_applicable(self, features):
        """{item id: n/a reason} for a profile with these features."""
        out = {}
        for item in self.items:
            good, reason = self.applies(item, features)
            if not good:
                out[item['id']] = reason
        return out

    def checkers(self, items):
        """Checker names of these items, without pending ones (their checker is not on main yet)."""
        names = set()
        for item in items:
            if item['checker'] and 'pending' not in item:
                names.update([item['checker']] if isinstance(item['checker'], str) else item['checker'])
        return sorted(names)


def slug(heading):
    """The GitHub anchor of a Markdown heading's text."""
    return re.sub(r'[^\w\- ]', '', heading.strip().lower()).replace(' ', '-')


def anchors(path):
    """The anchors of a Markdown file's headings (outside code fences, feature tags left out); a repeated one as
    `<anchor>-<n>`."""
    found, seen, fence = set(), {}, False
    for line in path.read_text(encoding='utf-8').splitlines():
        fence ^= line.lstrip().startswith('```')
        heading = None if fence else re.match(r'#{1,6} (.+?)\s*#*\s*$', line)
        if heading:
            name = slug(re.sub(r'<!--.*?-->', '', heading[1]))
            found.add(f'{name}-{seen[name]}' if name in seen else name)
            seen[name] = seen.get(name, 0) + 1
    return found


def doc_problem(doc):
    """None when `doc` (`<file>#<anchor>`) names a section of a verified-package doc (refs/, flows/)."""
    name, _, anchor = str(doc).partition('#')
    if not (isinstance(doc, str) and name.endswith('.md') and anchor):
        return f'{doc!r} is not <file>.md#<anchor>'
    if not name.startswith(('refs/', 'flows/')) or not (blocks.ROOT / name).is_file():
        return f'{name} is not a verified doc (refs/, flows/)'
    if anchor not in {s.anchor for s in blocks.parse(name).sections}:
        return f'{name} has no section #{anchor}'
    return None


def hint(item, knowledge=True):
    """{fix, doc, knowledge} of a record, with only the fields it has (knowledge only for a profile with the tree). doc
    is the ars_docs_read name of a verified doc's section; knowledge is the node ids as one line."""
    out = {k: item[k] for k in ('fix', 'doc') if k in item}
    if knowledge and 'knowledge' in item:
        out['knowledge'] = ', '.join(item['knowledge'])
    return out


class ForChecks:
    """This rubric as the shared checkers and scorecard read it (checks.common.Context, scorecard.build:
    items, not_applicable, thresholds) for one profile's features."""

    def __init__(self, rubric, features):
        self.rubric, self.features = rubric, features

    def items(self):
        return [dict(id=i['id'], level=i['level'], scope=i['unit'].removeprefix('per '), text=i['text'],
                     chapter=i['id'].split('-')[0], impact=i['impact'], rework_cost=i['rework_cost'],
                     threshold_source=i['threshold_source'],
                     **hint(i, self.rubric.feature(self.features, 'knowledge_tree'))) for i in self.rubric.items]

    def not_applicable(self, profile=None):
        """The profile's features decide, not the base recon profile id the workspace records."""
        return self.rubric.not_applicable(self.features)

    def thresholds(self):
        return self.rubric.thresholds

    def unmeasured(self):
        """`ITEM.key` of the null thresholds that do not apply to this profile until a value is measured."""
        return {key for key, selector in self.rubric.thresholds['unmeasured'].items()
                if self.rubric.applies(dict(applies=selector), self.features)[0]}


def check_features(rubric, features):
    unknown = set(features) - set(rubric.selectors['features'])
    if unknown or not all(type(v) is bool for v in features.values()):
        raise RubricError(f'profile features must be booleans of {sorted(rubric.selectors["features"])}; got {sorted(unknown)}')
    return features


def line(item, full=False, knowledge=True):
    head = f"{item['id']} [{item['level']}] [{item['unit']}] [{item['when']}]"
    if not full:
        return head
    tail = [item['text'], f"  domain: {item['domain']}", f"  measure: {item['measure']}",
            f"  thresholds: {item['threshold_source']}"] + ([f"  pending: {item['pending']}"] if 'pending' in item else [])
    tail += [f'  {k}: {v}' for k, v in hint(item, knowledge).items()]
    return head + ' ' + '\n'.join(tail)


def main(argv=None):
    from ars.agent_workflows_verified.driver.session import load_profile
    parser = argparse.ArgumentParser(prog='rubric_loader', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', default='video-human-single')
    parser.add_argument('--now', choices=tuple(NOW), default='seal')
    parser.add_argument('--area')
    parser.add_argument('--id')
    args = parser.parse_args(argv)
    rubric = Rubric()
    features = load_profile(args.profile)['features']
    items, tree = rubric.applicable(features, args.now), rubric.feature(features, 'knowledge_tree')
    if args.id:
        item = next((i for i in items if i['id'] == args.id), None)
        if item is None:
            print(f'{args.id}: not applicable to {args.profile}, or not checkable at {args.now}')
        else:
            print(line(item, True, tree) + f"\n  evidence: {item['evidence']}\n  thresholds: "
                  + json.dumps({k: rubric.thresholds[k] for k in item['thresholds']}))
    elif args.area:
        print('\n'.join(line(i, True, tree) for i in items if i['id'].startswith(args.area + '-')))
    else:
        areas = {}
        for item in items:
            areas.setdefault(item['id'].split('-')[0], []).append(item['id'] + MARK[item['level']])
        print(f'{args.profile} at {args.now}: {len(items)} items (unmarked = warning, ? = hint, (r) = reported number; '
              'none blocks). --area or --id for text.')
        print('\n'.join(f'{area} ({rubric.areas[area]}): ' + ' '.join(ids) for area, ids in areas.items()))


if __name__ == '__main__':
    main()
