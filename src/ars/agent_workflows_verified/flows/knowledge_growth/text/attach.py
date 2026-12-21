"""Attach driver: one `codex exec` session (config `models.attach`, effort `effort.attach`) per reading unit, with the
kx tools served on the tree host over ssh. The session reads the unit, finds each concept's place top-down and
writes or refines nodes through kx_submit / kx_refine, which cite the unit's source section on every node.
All strategy is in prompts/attach.md; this file only queues units, starts sessions and records their cost.

  queue: python attach.py --run run.json queue --docs rank-doc/ranked.jsonl [--units rank-unit/ranked.jsonl]
         [--top-docs N] [--min-score S] [--min-units K] [--min-unit-score U] [--seed R]
         -> <local>/queue.jsonl (units already in results.jsonl with exit 0 are skipped when run)
  run:   python attach.py --run run.json run --prompt-sha SHA [--parallel P] [--max-sessions N] [--max-credits C]
         --max-credits caps the run (checked before each session starts); config session_max_credits stops
         a running session (exit CAPPED, its writes stand); the passes use the same session cap.

Results: <local>/results.jsonl (one line per session: unit, tokens, credits, wall time, exit) and
<local>/sessions/<s>/ (prompt, events, reply). The kx log of each session is on the tree host under
<work>/sessions/<s>/log.jsonl."""
import argparse
import datetime
import itertools
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx_service, session as expand_session  # noqa: E402
from ars.agent_workflows_verified.flows.knowledge_growth.text import common, docs  # noqa: E402
from ars.agent_workflows_verified.flows.knowledge_growth.text.rank import score  # noqa: E402

TIMEOUT_S = 40 * 60
BOOT = ('import sys; sys.path.insert(0, sys.argv.pop(1)); '
        'from ars.agent_workflows_verified.flows.knowledge_growth.expand.kx import main; sys.exit(main(sys.argv[1:]))')
_LOCK = threading.Lock()


def _jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] if path.exists() else []


def build_queue(docs, units, *, top_docs, min_score, min_units, min_unit_score=None, seed=0):
    """Units in reading order. Documents by score, equal scores in a seeded random order (not alphabetical); a short
    document is read whole, a long one by its ranked units scoring at least `min_unit_score`. Wiki pages and the
    other text sources alternate, and the units of different text sources take turns, so one book does not fill
    the head of the queue."""
    min_unit_score = min_score if min_unit_score is None else min_unit_score
    by_doc = {}
    for u in units:
        by_doc.setdefault(u['id'].rsplit('#', 1)[0], []).append(u)
    chosen = [d for d in docs if score(d) >= min_score]
    random.Random(seed).shuffle(chosen)
    chosen = sorted(chosen, key=lambda d: -score(d))[:top_docs]
    groups = {True: [], False: []}  # wiki page or not
    for d in chosen:
        if d.get('units', 0) < min_units:
            items = [{'unit': f'{d["id"]}#{k + 1}', 'doc_score': score(d), 'unit_score': None,
                      'title': d.get('title')} for k in range(d.get('units', 1))]
        else:
            items = [{'unit': u['id'], 'doc_score': score(d), 'unit_score': score(u), 'title': d.get('title')}
                     for u in sorted(by_doc.get(d['id'], []), key=lambda u: -score(u))
                     if score(u) >= min_unit_score]
        if items:
            groups[d['id'].startswith('wiki:')].append(items)
    texts = [x for turn in itertools.zip_longest(*groups[False]) for x in turn if x]
    wikis = [x for items in groups[True] for x in items]
    return [x for pair in itertools.zip_longest(texts, wikis) for x in pair if x]


def prompt_for(unit, budget):
    common_part = expand_session.render('common', interface=common.render('interface', web=common.WEB[False]))
    return common_part + '\n' + common.render('attach', budget=budget, title=unit['title'], url=unit['url'],
                                              locator=unit['locator'], kind=unit['kind'],
                                              text=docs.numbered(unit['text']))


def kx_server(run, name, prompt_sha, budget, *, unit=None, sub='sessions', scope=(), allow=()):
    """argv of the kx server of one session, on the tree host (over ssh, or through the kx_service tunnel when the
    run's kx_route says so); an attach session cites its unit."""
    s = f'{run.work}/{sub}/{name}'
    cfg = f'{run.src}/ars/agent_workflows_verified/flows/knowledge_growth/text/config.json'
    argv = [run.python, '-I', '-B', '-c', BOOT, run.src, '--root', run.root, '--index', f'{s}/index.sqlite',
            '--log', f'{s}/log.jsonl', '--session', name, '--prompt-sha', prompt_sha, '--budget', str(budget),
            '--config', cfg]
    if unit:
        argv += ['--source', unit['source'], '--locator', unit['locator']]
    for x in scope:
        argv += ['--scope', x]
    if allow:
        argv += ['--allow', ','.join(allow)]
    if run.kx_route == 'tunnel':
        return kx_service.client_argv(kx_service.kx_args(argv), run.kx_port)
    return run.remote_argv(argv)


def one_session(run, cfg, item, name, prompt_sha, budget):
    local = run.local / 'sessions' / name
    local.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    unit = json.loads(run.py('ars.agent_workflows_verified.flows.knowledge_growth.text.host', 'prepare', '--root', run.root,
                             '--units', run.units, '--unit', item['unit'], '--work', run.work, '--session', name))
    prompt = prompt_for(unit, budget)
    (local / 'prompt.md').write_text(prompt, encoding='utf-8')
    model = cfg['models']['attach']
    argv = common.codex_argv(run, model, local, effort=cfg['effort']['attach'], codex_cfg=cfg['codex'],
                             server=kx_server(run, name, prompt_sha, budget, unit=unit))
    events, err, code, wall = common.run_codex(run, argv, prompt, local, TIMEOUT_S, cap=cfg['session_max_credits'],
                                               price=lambda t: common.credits(model, t, cfg))
    (local / 'events.jsonl').write_text(events, encoding='utf-8')
    (local / 'stderr.txt').write_text(err, encoding='utf-8')
    tokens, reply, calls = common.usage(events)
    (local / 'reply.txt').write_text(reply, encoding='utf-8')
    return {'session': name, 'unit': item['unit'], 'source': unit['source'], 'locator': unit['locator'],
            'title': unit['title'], 'kind': unit['kind'], 'chars': unit['chars'], 'model': model,
            'effort': cfg['effort']['attach'], 'prompt_sha': prompt_sha, 'budget': budget, 'start': start,
            'end': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'wall_s': round(wall, 1), 'exit': code, 'tokens': tokens, 'credits': common.credits(model, tokens, cfg),
            'calls': calls, 'reply_tail': reply[-400:]}


def run_queue(run, cfg, prompt_sha, *, parallel, max_sessions, max_credits, budget):
    queue = _jsonl(run.local / 'queue.jsonl')
    results_path = run.local / 'results.jsonl'
    done = {r['unit'] for r in _jsonl(results_path) if common.placed(r)}
    todo = [q for q in queue if q['unit'] not in done][:max_sessions]
    rows = _jsonl(results_path)
    spend = common.Budget(max_credits, spent=sum(r.get('credits') or 0 for r in rows),
                           seed=[r.get('credits') for r in rows])
    first = len(rows)
    print(json.dumps({'queue': len(queue), 'done': len(done), 'todo': len(todo), 'spent': round(spend.spent, 2)}),
          flush=True)

    def job(k_item):
        k, item = k_item
        if not spend.start():
            return
        name = f's{first + k + 1:04d}'
        try:
            r = one_session(run, cfg, item, name, prompt_sha, budget)
        except Exception as e:  # a failed prepare or ssh: record it, go on with the queue
            r = {'session': name, 'unit': item['unit'], 'exit': -2, 'error': str(e)[-600:], 'credits': 0,
                 'end': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
        spend.finish(r.get('credits'))
        with _LOCK:
            with open(results_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(json.dumps({k: r.get(k) for k in ('session', 'unit', 'exit', 'wall_s', 'credits')}), flush=True)

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, enumerate(todo)))


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.attach', description=__doc__.splitlines()[0])
    p.add_argument('--run', required=True)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('queue')
    q.add_argument('--docs', required=True)
    q.add_argument('--units')
    q.add_argument('--top-docs', type=int, default=200)
    q.add_argument('--min-score', type=int, default=6)
    q.add_argument('--min-units', type=int, default=4)
    q.add_argument('--min-unit-score', type=int)
    q.add_argument('--seed', type=int, default=0)
    r = sub.add_parser('run')
    r.add_argument('--prompt-sha', required=True)
    r.add_argument('--parallel', type=int, default=2)
    r.add_argument('--max-sessions', type=int, default=10)
    r.add_argument('--max-credits', type=float)
    r.add_argument('--budget', type=int)
    a = p.parse_args(argv)
    run, cfg = common.Run(a.run), common.load_config()
    run.local.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'queue':
        queue = build_queue(_jsonl(a.docs), _jsonl(a.units) if a.units else [], top_docs=a.top_docs,
                            min_score=a.min_score, min_units=a.min_units, min_unit_score=a.min_unit_score,
                            seed=a.seed)
        with open(run.local / 'queue.jsonl', 'w', encoding='utf-8') as f:
            for item in queue:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(json.dumps({'queue': len(queue)}))
    else:
        run_queue(run, cfg, a.prompt_sha, parallel=a.parallel, max_sessions=a.max_sessions,
                  max_credits=a.max_credits, budget=a.budget or cfg['budget'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
