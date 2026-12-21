"""The cross-model pre-pass of the text pipeline: a cheap model (config `models.rank`) ranks documents, then the units
of the chosen long documents, by density, novelty and relevance to everyday manipulation, so the attach model reads the densest relevant
sections first.

Each batch is one `codex exec` session in files mode (items.tsv + outline.md in, out/rank.jsonl out; no network, no
web search). Results: <local>/rank-<stage>/ranked.jsonl (id, d, n, r, k, b, batch) and usage.jsonl (tokens, credits).

usage: python rank.py --run run.json --stage doc|unit [--sources-from ranked.jsonl --min-score S --top N]
       [--only ids.txt --out NAME] [--parallel P] [--batch N] [--limit-batches K]
--only ranks just the listed documents (one id per line) into <local>/<NAME>/, e.g. to re-rank the documents still
in the queue after a change to the ranking prompt."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from ars.agent_workflows_verified.flows.knowledge_growth.text import common  # noqa: E402

TIMEOUT_S = 40 * 60
STAGES = {
    'doc': ('documents', 'id, site or kind, title, characters, section headings, lead',
            ''),
    'unit': ('sections of long documents', 'id, document title, section locator, characters, headings, lead',
             'Judge each section on its own: front matter, contents, prefaces, indexes, exercises and reference lists '
             'have density 0.\n'),
}


def score(r):
    """Order of reading: density first, then novelty; mechanism, procedure and failure-mode items before others.
    Relevance to everyday manipulation (r, 0-3; rows ranked before it existed have none) moves an item up or down by
    two points per step from 2, so a narrow trade manual or an algorithm paper (r 1) falls below an everyday text of
    the same density."""
    relevance = 2 * (r['r'] - 2) if isinstance(r.get('r'), int) else 0
    return r['d'] * 2 + r['n'] + (1 if set(r.get('k', '')) & set('mpf') else 0) + relevance


def run_batch(run, cfg, stage, outline, lines, work):
    work.mkdir(parents=True, exist_ok=True)
    (work / 'out').mkdir(exist_ok=True)
    (work / 'items.tsv').write_text(''.join(l + '\n' for l in lines), encoding='utf-8')
    (work / 'outline.md').write_text(outline, encoding='utf-8')
    what, columns, extra = STAGES[stage]
    prompt = common.render('rank', what=what, columns=columns, extra=extra)
    model = cfg['models']['rank']
    argv = common.codex_argv(run, model, work, effort=cfg['effort']['rank'], codex_cfg=cfg['codex'])
    events, err, code, wall = common.run_codex(run, argv, prompt, work, TIMEOUT_S)
    (work / 'events.jsonl').write_text(events, encoding='utf-8')
    (work / 'stderr.txt').write_text(err, encoding='utf-8')
    tokens, reply, _ = common.usage(events)
    rows, ids = [], {l.split('\t', 1)[0] for l in lines}
    out = work / 'out' / 'rank.jsonl'
    for line in (out.read_text(encoding='utf-8').splitlines() if out.exists() else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get('id') in ids and r.get('d') in (2, 3) and isinstance(r.get('n'), int):
            row = {'id': r['id'], 'd': r['d'], 'n': max(0, min(3, r['n'])), 'k': str(r.get('k', '')),
                   'b': [b for b in r.get('b', []) if isinstance(b, int)], 'batch': work.name}
            if isinstance(r.get('r'), int):
                row['r'] = max(0, min(3, r['r']))
            rows.append(row)
    return rows, {'batch': work.name, 'items': len(lines), 'written': len(rows), 'exit': code,
                  'wall_s': round(wall, 1), 'model': model, 'tokens': tokens,
                  'credits': common.credits(model, tokens, cfg), 'reply': reply[-300:]}


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.rank', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    p.add_argument('--stage', choices=sorted(STAGES), required=True)
    p.add_argument('--sources-from', help='unit stage: ranked doc file; its long documents are ranked by unit')
    p.add_argument('--min-score', type=int, default=6)
    p.add_argument('--top', type=int, default=60)
    p.add_argument('--min-units', type=int, default=4, help='unit stage: documents with fewer units are read whole')
    p.add_argument('--parallel', type=int, default=3)
    p.add_argument('--batch', type=int)
    p.add_argument('--limit-batches', type=int)
    p.add_argument('--only', help='doc stage: file of document ids (one per line) to rank instead of all')
    p.add_argument('--out', help='result folder under <local> (default rank-<stage>)')
    a = p.parse_args(argv)
    run, cfg = common.Run(a.run), common.load_config()
    base = run.local / (a.out or f'rank-{a.stage}')
    base.mkdir(parents=True, exist_ok=True)
    outline = run.py('ars.agent_workflows_verified.flows.knowledge_growth.text.host', 'outline', '--root', run.root)
    if a.stage == 'doc':
        only = Path(a.only).read_text(encoding='utf-8').split() if a.only else []
        text = run.py('ars.agent_workflows_verified.flows.knowledge_growth.text.host', 'items', '--units', run.units, '--stage', 'doc',
                      *(['--from-stdin'] if only else []), stdin='\n'.join(only) + '\n' if only else None)
    else:
        docs = [json.loads(l) for l in Path(a.sources_from).read_text(encoding='utf-8').splitlines() if l.strip()]
        docs = [d for d in docs if score(d) >= a.min_score and d.get('units', 0) >= a.min_units][:a.top]
        text = run.py('ars.agent_workflows_verified.flows.knowledge_growth.text.host', 'items', '--units', run.units, '--stage', 'unit',
                      stdin='\n'.join(d['id'] for d in docs) + '\n', timeout=900)
    lines = [l for l in text.splitlines() if l.strip()]
    size = a.batch or cfg['rank_batch']
    batches = [lines[i:i + size] for i in range(0, len(lines), size)][:a.limit_batches]
    done = {json.loads(l)['batch'] for l in (base / 'usage.jsonl').read_text(encoding='utf-8').splitlines()} \
        if (base / 'usage.jsonl').exists() else set()
    todo = [(f'b{k + 1:03d}', b) for k, b in enumerate(batches) if f'b{k + 1:03d}' not in done]
    print(json.dumps({'items': len(lines), 'batches': len(batches), 'todo': len(todo)}), flush=True)

    def one(job):
        name, b = job
        rows, use = run_batch(run, cfg, a.stage, outline, b, base / name)
        with open(base / 'rows.jsonl', 'a', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        with open(base / 'usage.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(use, ensure_ascii=False) + '\n')
        print(json.dumps({k: use[k] for k in ('batch', 'items', 'written', 'exit', 'wall_s', 'credits')}), flush=True)

    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        list(pool.map(one, todo))
    meta = {}
    if a.stage == 'doc':
        for line in text.splitlines():
            parts = line.split('\t')
            if len(parts) >= 4:
                meta[parts[0]] = {'title': parts[2], 'site': parts[1], 'chars': int(parts[3])}
    rows = [json.loads(l) for l in (base / 'rows.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()] \
        if (base / 'rows.jsonl').exists() else []
    best = {}
    for r in rows:
        if r['id'] not in best or score(r) > score(best[r['id']]):
            best[r['id']] = r
    ranked = sorted(best.values(), key=lambda r: -score(r))
    if a.stage == 'doc':
        units = json.loads(run.py('ars.agent_workflows_verified.flows.knowledge_growth.text.host', 'counts', '--units', run.units))
        for r in ranked:
            r.update(meta.get(r['id'], {}), units=units.get(r['id'], 0))
    with open(base / 'ranked.jsonl', 'w', encoding='utf-8') as f:
        for r in ranked:
            f.write(json.dumps(dict(r, score=score(r)), ensure_ascii=False) + '\n')
    print(json.dumps({'ranked': len(ranked), 'density3': sum(r['d'] == 3 for r in ranked)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
