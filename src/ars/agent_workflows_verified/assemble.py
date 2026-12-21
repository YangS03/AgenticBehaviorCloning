"""What an agent session of a verified profile is given: its resident text, its on-demand docs, the events it may be
sent, and a record of all three (bundle.json).

A profile (profiles/<id>.json: id, flow, variant, base, features, behaviour_scripts, and the run part that
profiles/__init__.py reads: requires, stages, trial, plan, checks, pre_trial) names a flow variant. Its manifest is
derived from the text files' frontmatter (blocks.manifest):

    {"schema": "ars.agent-flow.v1", "flow": ..., "variant": ...,
     "sessions": {<session>: {"resident": [<file>, ...], "docs": [<file>, ...]}},
     "events": [<event: events/<event>.md>, ...]}

A session's text is its resident entries rendered for the profile's features (blocks.render) and joined by a blank
line, then filled with the run's values (blocks.fill). Its docs are written under the docs directory at their package
names, which are the names the text links and ars_docs_read reads, with the index ars_docs_read lists
(ars.base.contracts.agent.docs_index) and each doc's frontmatter description. There is no template language, include
or inheritance. A doc that renders empty for the profile (a file for other features) is not written or listed.
`<ARS>/path` links become the checkout's absolute path (the agent reads those files from the checkout).
"""
from dataclasses import dataclass
import json
from pathlib import Path

from ars.base.contracts.agent import docs_index

from . import blocks

ROOT = blocks.ROOT
PROFILES = ROOT / 'profiles'
SCHEMA = blocks.MANIFEST_SCHEMA
BUNDLE = 'bundle.json'
BUNDLE_SCHEMA = 'ars.agent-bundle.v1'
# The agent tools' full usage in the checkout, which capability-tree binds.docs name: a session with the knowledge
# tree gets it in its docs under this name.
TOOL_DOC = 'docs/specs/agent-tools.md'


@dataclass(frozen=True)
class Profile:
    id: str
    flow: str
    variant: str
    base: str
    features: dict
    behaviour_scripts: bool
    requires: dict
    stages: list
    trial: str
    plan: bool
    checks: list
    pre_trial: list
    manifest: dict

    def feature(self, name):
        """The profile's feature, else its rubric default (selectors.json); KeyError for an unknown feature."""
        return feature(self.features, name)


@dataclass
class Bundle:
    text: str               # the resident text, filled
    docs: dict              # {doc name: rendered text}
    events: tuple           # event names this session's variant may be sent
    record: dict            # this session's bundle.json entry


_DEFAULTS = {}


def feature(features, name):
    """features[name], else the rubric default of feature `name` (blocks.feature_defaults)."""
    if not _DEFAULTS:
        _DEFAULTS.update(blocks.feature_defaults())
    return bool(features.get(name, _DEFAULTS[name]))


def profile_ids():
    return sorted(p.stem for p in PROFILES.glob('*.json'))


def is_verified(profile_id):
    return (PROFILES / f'{profile_id}.json').is_file()


def load(profile_id):
    """The profile and its variant manifest; ValueError for an unknown id or a malformed file."""
    path = PROFILES / f'{profile_id}.json'
    if not path.is_file():
        raise ValueError(f'unknown verified profile {profile_id!r}; known: {", ".join(profile_ids())}')
    data = json.loads(path.read_text(encoding='utf-8'))
    keys = blocks.PROFILE_KEYS
    if set(data) != keys or data['id'] != profile_id or type(data['behaviour_scripts']) is not bool:
        raise ValueError(f'{path.name}: needs exactly {sorted(keys)} with id {profile_id!r} and boolean behaviour_scripts')
    known = blocks.known_features()
    if set(data['features']) - known or not all(type(v) is bool for v in data['features'].values()):
        raise ValueError(f'{path.name}: features must be booleans of {sorted(known)}; got {sorted(data["features"])}')
    return Profile(manifest=manifest_of(data['flow'], data['variant']), **data)


def _block(name, text):
    return {'block': name, 'sha256': blocks.sha256(text), 'bytes': blocks.size(text)}


def session(profile_id, name, values, docs=None, bundle=None):
    """The bundle of session `name` (a key of the manifest's sessions) for this profile, filled with `values`.

    With `docs` (a directory), its docs are written there with the ars_docs_read index. Its record is merged into
    `bundle` (a bundle.json path; default `<docs>/../bundle.json`, none without docs). A placeholder without a value
    raises KeyError."""
    profile = load(profile_id)
    return _session(profile.manifest, profile.feature, dict(values, profile_id=profile.id), name, docs, bundle,
                    dict(profile=profile.id))


def flow_session(flow, variant, name, values, features=None, docs=None, bundle=None):
    """As `session`, for a flow run without a profile (teacher_student): the manifest of `flow`/`variant`,
    `features` (default: the rubric defaults)."""
    manifest = manifest_of(flow, variant)
    return _session(manifest, lambda f: feature(features or {}, f), dict(values, profile_id=f'{flow}/{variant}'),
                    name, docs, bundle, {})


def manifest_of(flow, variant):
    """The variant's manifest, derived from the frontmatter (blocks.manifest); ValueError for an undeclared variant."""
    return blocks.manifest(flow, variant)


def checkout_links(text):
    """`<ARS>/path` links as the checkout's absolute path."""
    if blocks.ARS not in text:
        return text
    return text.replace(f']({blocks.ARS}/', f']({blocks.checkout_root().as_posix()}/')


def _session(manifest, feature, values, name, docs, bundle, record):
    spec = manifest['sessions'].get(name)
    if spec is None:
        raise ValueError(f'{manifest["flow"]}/{manifest["variant"]} has no session {name!r}; it has {sorted(manifest["sessions"])}')
    parts = [blocks.render(entry, feature) for entry in spec.get('resident', ())]
    text = checkout_links(blocks.fill('\n'.join(p for p in parts if p.strip()), **values))
    rendered = {doc: blocks.render(doc, feature) for doc in spec.get('docs', ())}
    rendered = {doc: checkout_links(blocks.fill(t, **values)) for doc, t in rendered.items() if t.strip()}
    if feature('knowledge_tree') and spec.get('docs'):
        tool_doc = blocks.checkout_root() / TOOL_DOC
        if tool_doc.is_file():
            rendered[TOOL_DOC] = tool_doc.read_text(encoding='utf-8')
    record = dict(record, flow=manifest['flow'], variant=manifest['variant'],
                  resident=[_block(e, p) for e, p in zip(spec.get('resident', ()), parts)],
                  resident_bytes=blocks.size(text),
                  docs=[dict(name=n, sha256=blocks.sha256(t), bytes=blocks.size(t)) for n, t in rendered.items()],
                  events=list(manifest.get('events', ())))
    result = Bundle(text, rendered, tuple(manifest.get('events', ())), record)
    if docs is not None:
        write_docs(docs, rendered, {n: blocks.description(n) for n in rendered if n != TOOL_DOC})
    if bundle is not None or docs is not None:
        write_bundle(bundle or Path(docs).parent / BUNDLE, name, record)
    return result


def write_docs(root, rendered, descriptions=None):
    """Write {name: text} under `root` and index them, with their {name: description}, for ars_docs_read (earlier
    names stay indexed)."""
    root = Path(root)
    for name, text in rendered.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.chmod(0o644)
        path.write_text(text, encoding='utf-8')
        path.chmod(0o444)
    docs_index.write_index(root, list(rendered), descriptions)


def write_bundle(path, session_name, record):
    """Merge one session's record into bundle.json at `path`."""
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'schema': BUNDLE_SCHEMA, 'sessions': {}}
    data['sessions'][session_name] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')
    return path


def event(profile_id, name, values):
    """The text of event `name` (events/<name>.md, one the variant sends) for this profile, filled with `values`."""
    profile = load(profile_id)
    if name not in profile.manifest.get('events', ()):
        raise ValueError(f'{profile.flow}/{profile.variant} sends no event {name!r}')
    return checkout_links(blocks.fill(blocks.render(blocks.event_file(name), profile.feature), **dict(values, profile_id=profile.id)))

