"""Strict JSON schema (for `codex exec --output-schema`) of the trace-labelling reply, ars.trace-cards.v1. The
cluster, judge and attach replies use the video pipeline's schemas (video/schema.py)."""
import json
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.video.schema import A, E, LEVELS, O, S

CATEGORIES = ('manipulation', 'perception', 'task_organisation', 'modelling', 'rendering')
STRENGTHS = ('fail_fix_success', 'repeated', 'single')
REJECTS = ('framework', 'sim_only', 'not_transferable', 'weak')


def cards():
    card = O(id=S, title=S, statement=S, example=S, depends_on=S, mechanism=S, applies_when=S,
             branch={'type': 'integer', 'enum': [1, 2, 3, 4, 5, 6]}, proposed_parent=S, level=E(*LEVELS),
             category=E(*CATEGORIES), strength=E(*STRENGTHS), evidence=A(O(unit=S, what=S)))
    return O(schema=E('ars.trace-cards.v1'), run=S, cards=A(card),
             rejected=A(O(lesson=S, reason=E(*REJECTS), units=A(S))))


ALL = {'trace_cards': cards}


def write(folder):
    """Write every schema to <folder>/<name>.schema.json; returns {name: path}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, f in ALL.items():
        p = folder / f'{name}.schema.json'
        p.write_text(json.dumps(f(), indent=1), encoding='utf-8')
        out[name] = p
    return out
