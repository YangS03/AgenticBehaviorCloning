"""Durable ego-video analyses and card-to-node assignments on the data host."""
import argparse
import json
import os
import sys
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
from ars.agent_workflows_verified.flows.knowledge_growth.video import ledger


DEFAULT = Path(os.environ.get('ARS_VIDEO_LABELS', Path.home() / '.ars' / 'video' / 'labels'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def record(clip, candidate, window, triage, analysis, run, sha, status):
    origin = candidate.get('origin', 0)
    episode = candidate.get('episode_index')
    return dict(source='vid-' + clip, dataset=candidate['source'], file=window['video'], episode=episode,
                episode_range_s=[origin, origin + candidate['duration_s']] if episode is not None else None,
                window_s=[window['origin'], window['origin'] + window['duration_s']], annotation=window['annotation'],
                triage=triage, analysis=analysis, analysis_status=status, run=run, code_sha=sha, clusters={})


def assignments(details):
    by_source = {}
    for cluster in details:
        for uid in cluster['cards']:
            clip, card = uid.rsplit(':', 1)
            links = by_source.setdefault('vid-' + clip, {})
            entry = links.setdefault(cluster['id'], dict(cards=[], written=cluster['written'], refined=cluster['refined']))
            entry['cards'].append(card)
    return by_source


def write(folder, records=(), links=None, seed=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with kx._Lock(folder / '.lock'):
        index = folder / 'index.jsonl'
        latest = {r['source']: r for r in store.read_shard(index)} if index.exists() else {}
        incoming = {r['source']: r for r in records}
        for source in sorted(incoming.keys() | (links or {}).keys()):
            path = folder / (source + '.json')
            old = read(path) if path.exists() else {}
            row = dict(old if seed and old else incoming.get(source, old))
            if old and source in incoming and any(old[k] != incoming[source][k]
                                                  for k in ('file', 'episode', 'window_s', 'run')):
                raise ValueError(f'{source} already labels a different clip or run')
            clusters = dict(old.get('clusters', {}))
            for cid, update in (links or {}).get(source, {}).items():
                previous = clusters.get(cid, {})
                clusters[cid] = {k: sorted(set(previous.get(k, [])) | set(v)) for k, v in update.items()}
            row['clusters'] = clusters
            row['node_ids'] = sorted({n for c in clusters.values() for k in ('written', 'refined') for n in c[k]},
                                     key=store.key)
            if row != old:
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
                tmp.replace(path)
            summary = {k: row[k] for k in ('source', 'dataset', 'file', 'episode', 'window_s', 'node_ids')}
            if summary != latest.get(source):
                with index.open('a', encoding='utf-8') as out:
                    out.write(json.dumps(summary, ensure_ascii=False) + '\n')


def lookup(root, folder=DEFAULT, *, video=None, episode=None, source=None):
    folder = Path(folder)
    index = folder / 'index.jsonl'
    rows = {r['source']: r for r in store.read_shard(index)} if index.exists() else {}
    if source is not None:
        keys = [source] if source in rows else []
    else:
        keys = [k for k, r in rows.items() if r['file'] == video and (episode is None or r['episode'] == episode)]
    found = {k: dict(read(folder / (k + '.json')), cited_nodes=[]) for k in keys}
    if found:
        for node in store.load(root).nodes.values():
            for key in {r.get('source') for r in node.get('refs', [])} & found.keys():
                found[key]['cited_nodes'].append({k: v for k, v in node.items() if k != '_shard'})
    return list(found.values())


def recover(run, clips, sha):
    unmatched = []
    wanted = {r['cand'] for r in clips.values()}
    candidates = {c['id']: c for c in store.read_shard(run / 'cands.jsonl') if c['id'] in wanted}
    triage = read(run / 'triage.json')
    records = []
    for clip, r in clips.items():
        rdir = run / 'rounds' / f"r{r['round']:02d}"
        analysis = rdir / 'analysis' / r.get('session', '') / (clip + '.analysis.json')
        window = read(rdir / 'clips.json').get(clip)
        if not analysis.exists() or not window or r['cand'] not in candidates:
            unmatched.append(f'{run.name}/{clip}')
            continue
        records.append(record(clip, candidates[r['cand']], window, triage.get(r['cand']), read(analysis),
                              run.name, r.get('code_sha') or sha,
                              r['status']))
    return records, unmatched


def backfill(runs, folder, root, code_shas=None):
    sources = store.load_sources(root)
    unmatched, missing_sources, counts = [], [], {}
    for manifest in sorted(Path(runs).rglob('manifest.json')):
        m = read(manifest)
        if not m.get('clips') or m.get('schema') != 'ars.video-pipeline-run.v1':
            continue
        run = manifest.parent
        records, missing = recover(run, m['clips'], (code_shas or {}).get(run.name, m['code_sha']))
        unmatched.extend(missing)
        links = assignments(c for rnd in m['rounds'] for c in rnd.get('cluster_detail', []))
        write(folder, records, {r['source']: links[r['source']] for r in records if r['source'] in links})
        missing_sources.extend(r['source'] for r in records if r['source'] not in sources)
        counts[run.name] = len(records)
    return dict(runs=counts, records=sum(counts.values()), unmatched=unmatched, missing_sources=missing_sources)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['write', 'backfill', 'migrate-refs'])
    p.add_argument('--labels', type=Path, default=DEFAULT)
    p.add_argument('--derived', type=Path)
    p.add_argument('--runs', type=Path)
    p.add_argument('--code-sha', action='append', default=[], metavar='RUN=SHA',
                   help='analysis checkout for a historical run whose manifest records an earlier launch')
    p.add_argument('--root', type=Path, default=store.default_root())
    a = p.parse_args(argv)
    if a.command == 'write':
        payload = json.load(sys.stdin)
        write(a.labels, **payload)
        finals = [ledger.entry(r['file'], r['dataset'], r['window_s'], r['run']) for r in payload.get('records', ())
                  if r['analysis_status'] == 'final']
        if a.derived and finals:
            ledger.access(a.derived, finals)
    elif a.command == 'backfill':
        if not a.runs:
            p.error('backfill requires --runs')
        print(json.dumps(backfill(a.runs, a.labels, a.root, dict(x.split('=', 1) for x in a.code_sha))))
    else:
        print(json.dumps(kx.migrate_video_refs(a.root)))


if __name__ == '__main__':
    main()
