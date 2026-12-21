"""Capability tags: the conditions on the executing body under which a node holds (README, `tags`).

Values are classes or relations, never numbers (capability.json). A node lists per tag the values it allows; a node
without the tag holds for any body. A body's facts give one value per exclusive tag and a set for the others (a body
may have several kinds of touch at once); a node passes when its allowed values meet the body's. Facts come from a
profile: a fixed one in capability.json (the human executor is one of them, with no special status) or one read from
a robot pack's part.json, plus the relations (opening, force) worked out against the object at hand."""
import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name('capability.json').read_text(encoding='utf-8'))
TAGS = {k: tuple(v) for k, v in SPEC['tags'].items()}
EXCLUSIVE = tuple(SPEC['exclusive'])
EVIDENCE = tuple(SPEC['evidence'])
EMBODIED = ('robot_demo_video', 'sim_verified')  # evidence that names its embodiment (sim_verified must)


def tag_problems(tags):
    """Problems of a node's capability tags (other tags, e.g. signal, are not checked here)."""
    return [f'tag {k}: values {list(v)} must be a non-empty list from {list(TAGS[k])}'
            for k, v in tags.items() if k in TAGS and (not v or any(x not in TAGS[k] for x in v))]


def evidence_problem(ref):
    """What is wrong with a ref's `evidence` / `embodiment` ('' when fine or absent)."""
    ev, body = ref.get('evidence'), ref.get('embodiment')
    if ev is None:
        return 'ref: embodiment needs evidence robot_demo_video or sim_verified' if body is not None else ''
    if ev not in EVIDENCE:
        return f'ref: evidence {ev!r} not in {list(EVIDENCE)}'
    if body is not None and (ev not in EMBODIED or not isinstance(body, str) or not body):
        return f'ref: embodiment is a non-empty pack id, only with evidence {list(EMBODIED)}'
    if ev == 'sim_verified' and not body:
        return 'ref: sim_verified evidence names its embodiment (the robot pack id)'
    return ''


def facts(values):
    """{tag: set of values} from {tag: value or [values]}; capability tags are checked against the vocabulary and
    an exclusive one holds one value. Other tags pass through."""
    out = {}
    for k, v in values.items():
        vals = {v} if isinstance(v, str) else set(v)
        if k in TAGS:
            if vals - set(TAGS[k]):
                raise ValueError(f'fact {k}: {sorted(vals - set(TAGS[k]))} not in {list(TAGS[k])}')
            if k in EXCLUSIVE and len(vals) > 1:
                raise ValueError(f'fact {k}: an exclusive tag holds one value, got {sorted(vals)}')
        out[k] = vals
    return out


def _value(x):
    return x.get('value') if isinstance(x, dict) else x


def pack_profile(pack):
    """{'tags', 'limits'} from a robot pack's part.json: only what the pack states (gripper type, morphology, base,
    actuation, payload); a capability it says nothing about is left out, and left out never excludes."""
    part = json.loads((Path(pack) / 'part.json').read_text(encoding='utf-8'))
    t, props, roles = part.get('tags') or {}, part.get('properties') or {}, part.get('roles') or []
    grip, morph, base = (str(_value(t.get(k)) or '') for k in ('ars:gripper.type', 'ars:morphology', 'ars:base.type'))
    tags = {}
    if grip.startswith('parallel'):
        tags.update(contacts=['three_plus' if 'three' in grip else 'two_opposed'], adhesion=['none'])
    elif grip.startswith('hand'):
        tags.update(contacts=['independent_fingers'], adhesion=['none'])
    elif grip.startswith('suction'):
        tags['adhesion'] = ['suction']
    if 'arm' in roles:
        tags['arms'] = ['two_plus' if morph.startswith('bimanual') else 'one']
    if base or morph:
        mobile = base in ('wheeled', 'legged', 'planar3') or morph in ('biped', 'wheeled-diff')
        tags['mobility'] = ['mobile_base' if mobile else 'fixed_base']
    act = _value(props.get('actuation')) or []
    if act:
        tags['compliance'] = ['force_controlled' if any('torque' in a or 'motor' in a for a in act) else 'rigid']
    limits = {k: _value(props[k]) for k in ('payload_kg', 'max_opening_m') if k in props}
    return {'tags': tags, 'limits': limits}


def relations(limits, obj):
    """The relational facts against the object at hand ({width_m, mass_kg}; what is missing is left out)."""
    out = {}
    w, o = obj.get('width_m'), limits.get('max_opening_m')
    if w and o:
        out['opening'] = 'wider_than_object' if o > 1.2 * w else 'about_object' if o >= w else 'narrower_than_object'
    m, p = obj.get('mass_kg'), limits.get('payload_kg')
    if m and p:
        out['force'] = 'ample' if p >= 2 * m else 'marginal' if p >= m else 'insufficient'
    return out


def profile(name, packs=None):
    """A fixed profile of capability.json (e.g. human) or the profile of robot pack `name` under `packs` (default:
    content/robots beside the knowledge root)."""
    if name in SPEC['profiles']:
        return {k: v for k, v in SPEC['profiles'][name].items() if not k.startswith('_')}
    if packs is None:
        from ars.agent_workflows_verified.knowledge import store
        packs = store.default_root().parent / 'robots'
    direct = Path(packs) / name
    if (direct / 'part.json').is_file():
        return pack_profile(direct)
    found = next((p.parent for p in sorted(Path(packs).rglob('part.json')) if p.parent.name == name), None)
    return pack_profile(found if found is not None else direct)


def body_facts(name, obj=None, packs=None):
    """The facts of a body for `applicable`, with the relations to `obj` when it is given."""
    p = profile(name, packs)
    return facts(dict(p['tags'], **relations(p.get('limits') or {}, obj or {})))
