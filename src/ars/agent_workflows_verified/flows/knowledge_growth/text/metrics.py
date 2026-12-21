"""Growth metrics of a text-attach run, from the kx logs (tree host), results.jsonl and passes.jsonl (credits).

Per session, per document and per wave (prompt sha): nodes added (kx_submit), refined (text changed) and cited
(kx_refine without text); useful nodes = added and refined ones not flagged off-scope (kx_flag on them or an
ancestor, ids followed through the regroup moves); nodes and useful nodes per credit; depth distribution and branch
coverage of added nodes; kx_submit / kx_refine rejection reasons by check (format, length, fanout, ...); reports by
kind (off_scope among them); the credits of the rank and the passes; the growth curve. With --sample N, N random
nodes added since --since (a session name) with their paths and texts, for spot checks.
The audits of passes.py audit (<local>/audit.jsonl) by label: mean coherence (0-3) overall, of the uniform
and of the growth-weighted samples, with their credits.
Writes <local>/metrics.json and <local>/curve.tsv.

usage: python metrics.py --run run.json [--sample N --since s0062]"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from ars.agent_workflows_verified.flows.knowledge_growth.text import common  # noqa: E402

HOST = 'ars.agent_workflows_verified.flows.knowledge_growth.text.host'


def reason_key(text):
    """The check a rejection came from: the prefix before the first colon (format, numbers, length, fanout, ...)."""
    head = text.split(':', 1)[0].strip()
    return head if head and len(head) < 24 else 'other'


def _under(node_id, flagged):
    return any(node_id == f or node_id.startswith(f + '.') for f in flagged)


def summarise(log_lines, results, redirects, passes=()):
    per = defaultdict(lambda: {'added': 0, 'refined': 0, 'cited': 0, 'useful': 0, 'rejected_submits': 0,
                               'rejected_refines': 0, 'reports': Counter(), 'calls': 0})
    written, added_ids, reasons, reports, flagged = defaultdict(list), [], Counter(), Counter(), set()
    for e in log_lines:
        r = e.get('result') or {}
        if e.get('tool') == 'kx_flag' and r.get('ok'):
            flagged.add(redirects.get(r['node'], r['node']))
        if not str(e.get('session', '')).startswith('s'):
            continue  # passes are counted by their own credits
        s = per[e.get('session')]
        s['calls'] += 1
        if e.get('tool') == 'kx_submit':
            if r.get('ok') and not r.get('review'):
                s['added'] += len(r.get('ids', []))
                ids = [redirects.get(i, i) for i in r.get('ids', [])]
                added_ids += ids
                written[e['session']] += ids
            elif not r.get('ok'):
                s['rejected_submits'] += 1
                for b in r.get('batch', []):
                    reasons['submit ' + reason_key(b)] += 1
                for child in r.get('children', []):
                    for c in child:
                        reasons['submit ' + reason_key(c)] += 1
        elif e.get('tool') == 'kx_refine':
            if r.get('ok'):
                s['refined' if r.get('fields') else 'cited'] += 1
                if r.get('fields'):
                    written[e['session']].append(redirects.get(r['node'], r['node']))
            else:
                s['rejected_refines'] += 1
                for c in r.get('problems', []):
                    reasons['refine ' + reason_key(c)] += 1
        elif e.get('tool') == 'kx_report':
            kind = (e.get('args') or {}).get('kind', '?')
            s['reports'][kind] += 1
            reports[kind] += 1
    for name, ids in written.items():
        per[name]['useful'] = sum(1 for i in ids if not _under(i, flagged))
    sessions, docs, waves = [], defaultdict(Counter), defaultdict(Counter)
    for r in results:
        s = per[r['session']]
        row = {'session': r['session'], 'unit': r['unit'], 'source': r.get('source'), 'title': r.get('title'),
               'exit': r.get('exit'), 'credits': r.get('credits') or 0, 'wall_s': r.get('wall_s'), 'end': r.get('end'),
               'prompt_sha': r.get('prompt_sha'),
               **{k: s[k] for k in ('added', 'refined', 'cited', 'useful', 'rejected_submits', 'rejected_refines',
                                    'calls')}, 'reports': dict(s['reports'])}
        sessions.append(row)
        d = docs[r.get('source') or r['unit']]
        w = waves[r.get('prompt_sha') or '?']
        for k in ('added', 'refined', 'cited', 'useful', 'credits'):
            d[k] += row[k]
            w[k] += row[k]
        d['sessions'] += 1
        w['sessions'] += 1
        d['title'] = r.get('title')
        w['first'] = w['first'] or r['session']
        w['last'] = r['session']
    for w in waves.values():
        w['useful_per_credit'] = round(w['useful'] / w['credits'], 3) if w['credits'] else None
        w['credits'] = round(w['credits'], 2)
    total_credits = sum(s['credits'] for s in sessions)
    nodes = sum(s['added'] + s['refined'] for s in sessions)
    useful = sum(s['useful'] for s in sessions)
    curve, acc = [], [0, 0.0, 0]
    for s in sorted(sessions, key=lambda s: s.get('end') or ''):
        acc[0] += s['added'] + s['refined']
        acc[1] += s['credits']
        acc[2] += s['useful']
        curve.append((s.get('end'), s['session'], round(acc[1], 3), acc[0], acc[2], s['added'], s['refined'],
                      s['cited']))
    pass_credits = Counter()
    for p in passes:
        pass_credits[p.get('pass', '?')] += p.get('credits') or 0
    return {
        'sessions': len(sessions), 'failed_sessions': sum(1 for s in sessions if s['exit'] != 0),
        'documents': len(docs), 'credits': round(total_credits, 3),
        'pass_credits': {k: round(v, 2) for k, v in pass_credits.items()},
        'added': sum(s['added'] for s in sessions), 'refined': sum(s['refined'] for s in sessions),
        'cited': sum(s['cited'] for s in sessions), 'useful': useful, 'flagged': len(flagged),
        'nodes_per_credit': round(nodes / total_credits, 3) if total_credits else None,
        'useful_per_credit': round(useful / total_credits, 3) if total_credits else None,
        'nodes_per_document': round(nodes / len(docs), 3) if docs else None,
        'depth': dict(sorted(Counter(i.count('.') + 1 for i in added_ids).items())),
        'branches': dict(sorted(Counter(i.split('.')[0] for i in added_ids).items())),
        'level3_subtrees': len(Counter('.'.join(i.split('.')[:3]) for i in added_ids)),
        'top_level3': Counter('.'.join(i.split('.')[:3]) for i in added_ids).most_common(15),
        'rejections': dict(reasons.most_common()), 'reports': dict(reports),
        'waves': {k: dict(v) for k, v in waves.items()},
        'per_document': {k: dict(v) for k, v in docs.items()}, 'per_session': sessions,
    }, curve


def audit_summary(lines):
    """{label: {n, failed, mean, credits, uniform: {n, mean, scores}, growth: {...}}} from audit.jsonl lines."""
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    out = {}
    for label in sorted({l.get('label') or '' for l in lines}):
        mine = [l for l in lines if (l.get('label') or '') == label]
        rated = [l for l in mine if l.get('coherence') is not None]
        row = {'n': len(rated), 'failed': len(mine) - len(rated), 'mean': mean([l['coherence'] for l in rated]),
               'credits': round(sum(l.get('credits') or 0 for l in mine), 2)}
        for how in ('uniform', 'growth', 'paired'):
            xs = [l['coherence'] for l in rated if l.get('weighting') == how]
            row[how] = {'n': len(xs), 'mean': mean(xs), 'scores': {str(k): v for k, v in sorted(Counter(xs).items())}}
        out[label] = row
    return out


def _jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()] \
        if Path(path).exists() else []


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.metrics', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    p.add_argument('--sample', type=int, default=0)
    p.add_argument('--since', default='s0000')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    run = common.Run(a.run)
    logs = [json.loads(l) for l in run.py(HOST, 'logs', '--work', run.work, timeout=600).splitlines() if l.strip()]
    redirects = dict(map(json.loads, run.py(HOST, 'redirects', '--root', run.root).splitlines()))
    summary, curve = summarise(logs, _jsonl(run.local / 'results.jsonl'), redirects, _jsonl(run.local / 'passes.jsonl'))
    summary['rank_credits'] = round(sum(u.get('credits') or 0 for stage in ('doc', 'unit')
                                        for u in _jsonl(run.local / f'rank-{stage}' / 'usage.jsonl')), 2)
    summary['census'] = json.loads(run.py(HOST, 'census', '--root', run.root))
    summary['audit'] = audit_summary(_jsonl(run.local / 'audit.jsonl'))
    if a.sample:
        new = [redirects.get(i, i) for e in logs
               if str(e.get('session', '')) > a.since and str(e.get('session', '')).startswith('s')
               and e.get('tool') == 'kx_submit' and (e.get('result') or {}).get('ok')
               for i in (e['result'].get('ids') or [])]
        pick = random.Random(a.seed).sample(new, min(a.sample, len(new)))
        summary['sample'] = [json.loads(l) for l in
                             run.py(HOST, 'show', '--root', run.root, '--ids', ','.join(pick)).splitlines() if l]
    (run.local / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n',
                                            encoding='utf-8')
    with open(run.local / 'curve.tsv', 'w', encoding='utf-8') as f:
        f.write('end\tsession\tcredits\tnodes\tuseful\tadded\trefined\tcited\n')
        for row in curve:
            f.write('\t'.join(str(x) for x in row) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('per_document', 'per_session', 'sample')},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
