"""Justification tiers and independent judge decisions shared by growing trees."""
from dataclasses import dataclass

KINDS = ('attach', 'first_split', 'regroup', 'edit_text', 'change_split', 'merge_move')
TIERS = ('T0', 'T1', 'T2', 'T3', 'T4', 'T5')
COLUMNS = ('1', '2', '3', '4', '5+')
BUMPED = ('edit_text', 'change_split', 'merge_move')  # one tier more on a reviewed node, at least T3
DEFAULT = {
    'attach': ['T5', 'T5', 'T3', 'T1', 'T0'],
    'first_split': ['T5', 'T5', 'T3', 'T1', 'T0'],
    'regroup': [None, 'T5', 'T4', 'T2', 'T1'],
    'edit_text': ['T5', 'T5', 'T3', 'T2', 'T0'],
    'change_split': ['T5', 'T5', 'T4', 'T3', 'T2'],
    'merge_move': ['T5', 'T5', 'T4', 'T2', 'T1'],
}
MIN_RATIONALE = 40  # characters


@dataclass(frozen=True)
class Burden:
    rationale: bool = False
    records: int = 0
    sources: int = 0
    structural: bool = False
    judges: int = 0
    unanimous: bool = False
    max_rot: int = 1  # a judge's rot_risk above this rejects

    @property
    def queued(self):
        return self.judges > 0


BURDEN = {
    'T0': Burden(),
    'T1': Burden(rationale=True),
    'T2': Burden(rationale=True, records=2, sources=2, structural=True),
    'T3': Burden(rationale=True, records=2, sources=2, structural=True, judges=1),
    'T4': Burden(rationale=True, records=3, sources=3, structural=True, judges=2),
    'T5': Burden(rationale=True, records=6, sources=4, structural=True, judges=3, unanimous=True, max_rot=0),
}


class LadderError(ValueError):
    pass


def rank(tier):
    return TIERS.index(tier)


def check_table(table):
    """The table, validated: every kind, one known tier (or None) per column."""
    if not isinstance(table, dict) or set(table) != set(KINDS):
        raise LadderError(f'ladder: give a row for exactly the kinds {list(KINDS)}')
    out = {}
    for kind in KINDS:
        row = table[kind]
        if isinstance(row, list):
            row = ['T5' if t == 'TU' else t for t in row]
        if not isinstance(row, list) or len(row) != len(COLUMNS) or any(t is not None and t not in TIERS for t in row):
            raise LadderError(f'ladder: {kind} needs {len(COLUMNS)} cells (levels {", ".join(COLUMNS)}), each one of '
                              f'{list(TIERS)} or null')
        out[kind] = list(row)
    return out


def from_policy(policy):
    """The validated table of a root's policy, with the default for existing trees (LadderError when it is malformed)."""
    table = (policy or {}).get('ladder', 'default')
    return check_table(DEFAULT if table == 'default' else table)


def tier(table, kind, depth, reviewed=False):
    """The tier of one change, or None when the table does not allow it at that depth."""
    t = table[kind][min(depth, len(COLUMNS)) - 1]
    if t is None or not (reviewed and kind in BUMPED):
        return t
    return TIERS[min(max(rank(t) + 1, rank('T3')), rank('T5'))]


def highest(tiers):
    return max(tiers, key=rank)


def burden_problems(t, *, rationale, records, sources, anchor):
    """What a change of tier t still lacks, phrased for the agent (no tier names)."""
    b, out = BURDEN[t], []
    if b.rationale and len(' '.join(str(rationale or '').split())) < MIN_RATIONALE:
        out.append(f'rationale: a change this high in the tree needs a `rationale` (at least {MIN_RATIONALE} '
                   f'characters): what the current structure fails to express, and why a change deeper in the tree '
                   f'cannot do it')
    if len(records) < b.records or len(sources) < b.sources:
        out.append(f'evidence: a change this high in the tree needs at least {b.records} cited records from '
                   f'{b.sources} distinct sources; it has {len(records)} from {len(sources)}: name in `evidence` '
                   f'existing nodes under {anchor or "the tree"} whose refs support it (their refs count, not the '
                   f'claim)')
    return out


def describe(t):
    """The burden of tier t in plain words, from BURDEN (what the judge prompt states; prompts never copy the numbers)."""
    b = BURDEN[t]
    need = []
    if b.rationale:
        need.append(f'a rationale of at least {MIN_RATIONALE} characters (what the current structure fails to express, '
                    f'and why a change deeper in the tree cannot do it)')
    if b.records:
        need.append(f'at least {b.records} cited records from {b.sources} distinct sources')
    if b.structural:
        need.append('the structural checks')
    text = 'this change needs ' + (', '.join(need) if need else 'no justification')
    if b.judges:  # decide(): one failing verdict rejects, at every tier
        who = 'one independent judge must accept' if b.judges == 1 else f'{b.judges} independent judges must all accept'
        text += f'; {who}, and a rot risk above {b.max_rot} rejects it'
    return text + '.'


def judge_ok(j, burden):
    """One verdict passes: accept, a rot risk within the tier's limit, and no child marked not exclusive."""
    rot = j.get('rot_risk')
    return (j.get('verdict') == 'accept' and isinstance(rot, int) and not isinstance(rot, bool)
            and 0 <= rot <= burden.max_rot and all(v is not False for v in (j.get('exclusive') or {}).values()))


def decide(p):
    """The status after the verdicts so far: rejected as soon as one fails; queued until the tier's judges have all
    spoken; then judged for automatic application."""
    b = BURDEN[p['tier']]
    if any(not judge_ok(j, b) for j in p['judges']):
        return 'rejected'
    if len(p['judges']) < b.judges:
        return 'queued'
    return 'judged'
