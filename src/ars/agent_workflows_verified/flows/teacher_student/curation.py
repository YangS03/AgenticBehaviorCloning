"""Immutable sample ranges and curator audit records."""
import json
from pathlib import Path


def select(samples, outcome, actions, start, end):
    """Check a full segment against the evaluator's terminal coordinate."""
    selected = [(i, s) for i, s in enumerate(samples) if start <= s['step'] <= end]
    errors = []
    if not selected or selected[0][1]['step'] != start or selected[-1][1]['step'] != end:
        errors.append('range endpoints must be recorded samples')
    if outcome is None or outcome['state'] != 'succeeded' or outcome['coord']['step'] != end:
        errors.append('full segment must end at the F1 success coordinate')
    if not selected:
        return [], dict(errors=errors, warnings=[], max_gap_s=0.)
    states = [s for _, s in selected]
    duration = states[-1]['time_s'] - states[0]['time_s']
    if duration < 1.:errors.append('segment needs at least one simulation second')
    if sum(start <= a['step'] <= end for a in actions) < 2:
        errors.append('segment needs at least two completed actor actions')
    if any(not s.get('health', {}).get('valid', True) for s in states):  # published states omit health when valid (base/contracts/protocol/bus.py)
        errors.append('every sample must have valid health')
    gap = max((b['time_s']-a['time_s'] for a, b in zip(states, states[1:])), default=0.)
    return selected, dict(errors=errors, warnings=['sample gap exceeds 0.1 s'] if gap > .1 else [], max_gap_s=gap)


class Curation:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.segments = {}

    def put(self, attempt, *, segment_id, step_start, step_end, reason, curator,
            verdict='accept', kind='full', label=None):
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
            raise ValueError('reason must contain 1-500 characters')
        if kind != 'full':raise ValueError('S1 supports full segments only')
        if verdict not in {'accept', 'reject'}:raise ValueError('verdict must be accept or reject')
        if segment_id not in self.segments and len(self.segments) >= 64:
            raise ValueError('at most 64 segments per episode')
        if step_end == 'now':step_end = attempt['samples'][-1]['step']
        selected, checks = select(attempt['samples'], attempt['outcome'], attempt['actions'], step_start, step_end)
        accepted = verdict == 'accept' and not checks['errors']
        row = dict(schema='ars.segment-put.v1', segment_id=segment_id, attempt_id=attempt['id'],
                   step_start=step_start, step_end=step_end, kind=kind, reason=reason,
                   label=label or dict(phase='', text=''), curator=curator,
                   verdict=verdict, accepted=accepted, checks=checks)
        with (self.directory/'segments.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        self.segments[segment_id] = row
        return row


def agent_log(events, start, end):
    return [e for e in events if start <= e['step'] <= end]
