"""Run feedback on the capability tree (README "Use counts"): what a finished run read, used and achieved, and what
the tree may have missed. The driver calls `run_feedback` once at the end of a run; nothing here edits the tree.

From the run's agent session logs (`**/agent/session-*/tools.jsonl`):
- retrieved: the nodes the agent read in full (`ars_capability_get`);
- chosen: retrieved nodes whose bound tools the agent then called;
- succeeded: the chosen nodes of a run whose state is `succeeded`.
These go to the usage log of the capability tree's index at the caller's cache root (`usage.record`), which
`ars knowledge usage --fold` folds into the shards. The run's own index (its per-run cache root) logs the tool
calls' reads separately, so nothing is counted twice in one log.

Candidates for review (never applied): searches that found nothing, and steering incidents. A steering incident is
the desk pattern: the agent read a node, a `warning` item failed without blocking the run, and a neighbour the node
relates to as `alternative` or `composes_with` was never chosen. They go to `<run>/capability-feedback.json` and are
appended to `<index>.candidates.jsonl` for the people who grow the tree."""
import json
import time
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store, usage

SCHEMA = 'ars.captree-feedback.v1'
PREFIX = 'ars_capability_'
STEERING = ('alternative', 'composes_with')


def candidates_path(index_path):
    return Path(str(index_path) + '.candidates.jsonl')


def calls(paths):
    """(tool, arguments, result) of every logged call in these session logs, in order."""
    from ars.base.contracts.agent.log_codec import records
    for path in paths:
        try:
            for row in records(path):
                if row.get('tool'):
                    yield row['tool'], row.get('arguments') or {}, row.get('result')
        except (OSError, ValueError):
            continue


def _output(result):
    return result.get('output', '') if isinstance(result, dict) else str(result or '')


def analyse(index, rows, succeeded, fails):
    """The feedback record of one run from its calls `rows` [(tool, arguments, result)]: retrieved, chosen and
    succeeded ids, zero-hit searches and steering incidents (`fails`: the warning items that failed; nothing blocks)."""
    from ars.agent_workflows_verified.knowledge import relations
    retrieved, searches, called = [], [], set()
    for tool, args, result in rows:
        called.add(tool)
        if tool == PREFIX + 'get' and args.get('id') and args['id'] not in retrieved:
            retrieved.append(args['id'])
        elif tool == PREFIX + 'search' and _output(result).startswith('no hits'):
            searches.append(args.get('text', ''))

    def tools_of(node_id):
        try:
            return set((index.node(node_id).get('binds') or {}).get('tools') or ())
        except KeyError:
            return set()
    chosen = [i for i in retrieved if tools_of(i) & called]
    incidents = []
    if fails:
        for i in retrieved:
            for e in relations.related(index, i):
                if e['type'] in STEERING and e['id'] not in chosen and tools_of(e['id']):
                    incidents.append({'node': i, 'neighbour': e['id'], 'type': e['type'], 'when': e['when'],
                                      'neighbour_retrieved': e['id'] in retrieved, 'fails': list(fails)})
    return {'schema': SCHEMA, 'retrieved': retrieved, 'chosen': chosen, 'succeeded': chosen if succeeded else [],
            'zero_hit': list(dict.fromkeys(searches)), 'incidents': incidents}


def _fails(summary):
    """The rubric warning items that failed (seal warning cards with verdict fail), anywhere in the run summary's stage
    results."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k == 'warnings' and isinstance(x, list):
                    out.extend(str(i['id']) for i in x if isinstance(i, dict) and i.get('verdict') == 'fail' and 'id' in i)
                else:
                    walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(summary)
    return list(dict.fromkeys(out))


def run_feedback(out, summary, root=None):
    """Record the run's usage and write its review candidates; returns a short summary for the run summary. Never
    raises: feedback never changes a run's result."""
    try:
        from ars.agent_workflows_verified.knowledge import index as ix
        out = Path(out)
        logs = sorted(out.glob('**/agent/session-*/tools.jsonl'))
        if not logs:
            return {'sessions': 0}
        root = Path(root or store.capability_root())
        with ix.open_index(root) as index:
            record = analyse(index, list(calls(logs)), summary.get('state') == 'succeeded', _fails(summary))
            for counter in store.USAGE:
                usage.record(index.path, 'run', counter, record.get(counter, []))
            record.update(run=str(out), state=summary.get('state'), index=str(index.path))
            (out / 'capability-feedback.json').write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                                          encoding='utf-8')
            now = round(time.time(), 3)
            lines = [{'t': now, 'run': str(out), 'kind': 'zero_hit', 'text': t} for t in record['zero_hit']]
            lines += [dict(i, t=now, run=str(out), kind='steering') for i in record['incidents']]
            if lines:
                with open(candidates_path(index.path), 'a', encoding='utf-8', newline='\n') as f:
                    f.writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in lines)
        return {'sessions': len(logs), 'retrieved': len(record['retrieved']), 'chosen': len(record['chosen']),
                'succeeded': len(record['succeeded']), 'zero_hit': len(record['zero_hit']),
                'incidents': len(record['incidents'])}
    except Exception as error:  # noqa: BLE001 - optional bookkeeping
        return {'error': f'{type(error).__name__}: {error}'}
