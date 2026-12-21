"""Declarative axial constraints and one-shot release rules (build tier)."""
from dataclasses import dataclass
import math
from ars.base.contracts.world_frame import UP


@dataclass(frozen=True)
class AxialConstraint:
    id: str
    joint: str
    parent: str
    anchor: tuple[float, float, float]
    axis: tuple[float, float, float] = UP

    def __post_init__(self):
        from ars.base.contracts.validate import vector
        if not all(isinstance(s, str) and s for s in (self.id, self.joint, self.parent)):
            raise ValueError('constraint id, joint and parent required')
        object.__setattr__(self, 'anchor', vector(self.anchor, 3, 'constraint anchor'))
        object.__setattr__(self, 'axis', vector(self.axis, 3, 'constraint axis'))
        if abs(sum(x*x for x in self.axis)-1) > 1e-6:raise ValueError('constraint axis must be normalized')


@dataclass(frozen=True)
class ReleaseRule:
    id: str
    joint: str
    gte: float
    release: str

    def __post_init__(self):
        if not all(isinstance(s, str) and s for s in (self.id, self.joint, self.release)):
            raise ValueError('rule id, joint and release required')
        if isinstance(self.gte, bool) or not isinstance(self.gte, (int, float)) or not math.isfinite(self.gte):
            raise ValueError('rule gte must be finite radians')

    @classmethod
    def from_dict(cls, value):
        from ars.base.contracts.validate import object_fields
        object_fields(value, {'id', 'when', 'then'}, 'rule')
        object_fields(value.get('when'), {'joint', 'gte'}, 'rule when')
        object_fields(value.get('then'), {'release'}, 'rule then')
        try:return cls(value['id'], value['when']['joint'], value['when']['gte'], value['then']['release'])
        except KeyError as exc:raise ValueError('rule requires id, when.joint/gte and then.release') from exc

    def to_dict(self):
        return dict(id=self.id, when=dict(joint=self.joint, gte=self.gte), then=dict(release=self.release))


def validate_rules(constraints, rules):
    if not all(isinstance(c, AxialConstraint) for c in constraints):raise ValueError('invalid constraints')
    if not all(isinstance(r, ReleaseRule) for r in rules):raise ValueError('invalid rules')
    for values in (constraints, rules):
        if len({v.id for v in values}) != len(values):raise ValueError('duplicate constraint/rule id')
    if len({c.joint for c in constraints}) != len(constraints):raise ValueError('duplicate axial joint')
    by_id = {c.id:c for c in constraints}
    for rule in rules:
        if rule.release not in by_id:raise ValueError('unknown release constraint: '+rule.release)
        if rule.joint != by_id[rule.release].joint:raise ValueError('unknown rule joint: '+rule.joint)


def resolve(labels, name):
    """Index of `name` in model labels: exact, or `instance/leaf` for '<instance>/.../<leaf>'."""
    matches = [i for i, label in enumerate(labels) if label == name]
    if not matches and name.count('/') == 1:
        instance, leaf = name.split('/')
        matches = [i for i, label in enumerate(labels) if label.startswith(instance+'/') and label.endswith('/'+leaf)]
    if len(matches) != 1:
        prefix = name.split('/', 1)[0]+'/'
        raise ValueError(f'unknown or ambiguous joint/body: {name}; labels under {prefix}: '
                         f'{[str(v) for v in labels if str(v).startswith(prefix)][:20]}')
    return matches[0]


NAMES_SHOWN = 40  # names an unknown-name error lists


def short_names(labels, prefix):
    """The labels under `prefix` ('<instance>/') as `<instance>/<leaf>` where that names one label, else the label."""
    under = [str(v) for v in labels if str(v).startswith(prefix)]
    out = []
    for label in under:
        short = prefix + label.rsplit('/', 1)[-1]
        out.append(short if sum(x == short or x.endswith('/' + short.split('/', 1)[1]) for x in under) == 1 else label)
    return out


def listing(names, limit=NAMES_SHOWN):
    """`names` joined for an error message, at most `limit` of them and how many more."""
    names = list(names)
    return ', '.join(names[:limit]) + (f' (+{len(names) - limit} more)' if len(names) > limit else '')


def body_index(labels, name):
    """Index of the body `name` names: a label, the first label under an entity name (`name/...`), or
    `<instance>/<leaf>` for a nested label (resolve). Unknown: the error lists the bodies under its first segment."""
    labels = [str(v) for v in labels]
    index = next((i for i, label in enumerate(labels) if label == name or label.startswith(name + '/')), None)
    if index is not None:
        return index
    try:
        return resolve(labels, name)
    except ValueError:
        prefix = name.split('/', 1)[0] + '/'
        known = short_names(labels, prefix)
        raise ValueError(f'unknown body or entity: {name}' +
                         (f'; bodies under {prefix}: {listing(known)}' if known else '')) from None


def unwrap_delta(current, previous):
    return (current-previous+math.pi) % (2*math.pi)-math.pi
