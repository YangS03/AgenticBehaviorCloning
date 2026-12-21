"""Knowledge evidence identities for the shared tree-growth ladder."""
from ars.agent_workflows_verified.flows.knowledge_growth.tree_growth import (
    BUMPED, BURDEN, COLUMNS, DEFAULT, KINDS, MIN_RATIONALE, TIERS, Burden, LadderError,
    burden_problems, check_table, describe, from_policy, highest, rank, tier,
)


def record_key(ref):
    """(kind, source, locator) of one typed ref: what counts as one record; its source is the second item."""
    kind = ref.get('kind')
    a, b = {'paper': ('source', 'locator'), 'video': ('dataset', 'segment'), 'trial': ('run', 'record')}.get(
        kind, ('source', 'locator'))
    if kind == 'video' and 'source' in ref:
        a, b = 'source', 'locator'
    return kind, str(ref.get(a, '')), str(ref.get(b, ''))


def evidence(refs):
    """(records, sources): the distinct records and distinct sources among refs."""
    records = {record_key(r) for r in refs if isinstance(r, dict)}
    return records, {(k, s) for k, s, _ in records}
