"""Independent analysis and tree-growth entry points."""
import argparse
import json
from pathlib import Path
import time
import threading

from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
from ars.agent_workflows_verified.flows.knowledge_growth.video import label_io, ledger


def label(run, args, analyse):
    run.label_only = True
    run.outline = args.outline.read_text(encoding='utf-8-sig')
    rdir = run.dir / 'rounds' / 'r01'
    rdir.mkdir(parents=True, exist_ok=True)
    remote_root = None if run.host == 'local' else run.cfg['sources']
    chosen = list(label_io.label_list(args.videos, remote_root))
    for clip, candidate, t, _ in chosen:
        existing = candidate['existing_analysis']
        if existing and run.m['clips'].get(clip, {}).get('status') != 'final':
            folder = rdir / 'analysis' / 'imported'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (clip + '.analysis.json')
            path.write_text(json.dumps(existing, ensure_ascii=False), encoding='utf-8')
            run.m['clips'][clip] = dict(round=1, session='imported', status='final', analysis=str(path),
                                        t=t, source=candidate['source'], url=candidate['url'], licence=candidate['licence'],
                                        domain=candidate['domain'], activity=existing['hierarchy']['activity'])
    run.save()
    # Replay final checkpoints, including imports and a previous interrupted ledger write.
    finals = [ledger.entry(rec['url'], rec['source'], rec['t'], str(run.dir))
              for rec in run.m['clips'].values() if rec['status'] == 'final']
    if finals:
        run.window_ledger(finals)
    run.load_labelled(args.allow_relabel)
    pending = [item for item in chosen if run.m['clips'].get(item[0], {}).get('status') not in ('final', 'skipped')]
    if run.labelled is not None:
        pending = [(clip, c, t, why) for clip, c, t, why in pending
                   if not run.labelled.matches(dict(c, video=c['url']), t)]
    def checkpoint():
        with index_lock:
            write_index(run, rdir)

    index_lock = threading.Lock()
    run.label_checkpoint = checkpoint
    try:
        if pending:
            analyse(run, 1, pending, {})
    finally:
        checkpoint()
    return int(any(r['status'] == 'failed' for r in run.m['clips'].values()))


def write_index(run, rdir):
    index = run.dir / 'labels.jsonl'
    with index.with_suffix('.tmp').open('w', encoding='utf-8') as f:
        for clip, rec in run.m['clips'].items():
            path = rdir / 'analysis' / rec['session'] / (clip + '.analysis.json') if rec.get('analysis') else None
            row = dict(clip=clip, video=rec['url'], t=rec['t'], source=rec['source'], licence=rec['licence'],
                       domain=rec.get('domain'), status=rec['status'],
                       analysis=path.relative_to(run.dir).as_posix() if path and path.exists() else None)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    index.with_suffix('.tmp').replace(index)


def grow(run, folders, finish_round):
    run.from_labels = True
    run.m['mode'] = 'grow'
    rows = {label_io.identity(r['video'], r['source'], r['t']): r for r in label_io.indexed_labels(folders)}
    owner = str(run.dir)
    for rnd in run.m['rounds']:
        keys = [run.m['clips'][c]['label_key'] for c in rnd['clips']]
        run.treeops('label-ledger', dict(action='done', owner=owner, keys=keys))
    run.outline = run.treeops('outline', extra=['--depth', str(run.cfg['outline_depth'])])
    run.ssh(f'mkdir -p {run.hdir}/idx {run.hdir}/kxlog')
    size = run.cfg['rounds']['clips_per_round']
    ordered = list(rows)
    for start in range(0, len(ordered), size):
        batch = ordered[start:start + size]
        keys = run.treeops('label-ledger', dict(action='claim', owner=owner, keys=batch))
        if not keys:
            continue
        rnd = max((r['round'] for r in run.m['rounds']), default=0) + 1
        clips = []
        for key in keys:
            row = rows[key]
            clip = row['clip']
            if clip in run.m['clips'] and run.m['clips'][clip]['label_key'] != key:
                clip = key
            clips.append(clip)
            run.m['clips'][clip] = dict(status='final', round=rnd, label_key=key, analysis=row['analysis'],
                                        source=row['source'], licence=row['licence'], url=row.get('url', row['video']),
                                        prior_cards=row.get('prior_cards', []) if row.get('prior_tree') == run.tree['root'] else [],
                                        name=label_io.video_key(row['video'], row['source']), t=row['t'])
        run.grow_keys = keys
        (run.dir / 'rounds' / f'r{rnd:02d}').mkdir(parents=True, exist_ok=True)
        run.save()
        finish_round(run, rnd, clips, time.time())
        run.treeops('label-ledger', dict(action='done', owner=owner, keys=keys))
    return 0


def main(argv, run_type, analyse, finish_round):
    p = argparse.ArgumentParser(prog='video-pipeline ' + argv[0])
    p.add_argument('--config', type=Path, default=Path('config.json'), help='pipeline configuration (default: config.json in the working directory)')
    if argv[0] == 'clips':
        p.add_argument('--labels', nargs='+', type=Path, required=True)
        p.add_argument('--catalogue', type=Path, required=True)
        p.add_argument('--sources', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--location', required=True)
        p.add_argument('--only', nargs='+')
    elif argv[0] == 'label':
        p.add_argument('--videos', required=True, type=Path, help='LIST JSONL from the coverage planner')
        p.add_argument('--out', required=True, type=Path, help='output directory for labels.jsonl and analyses; rerun here to resume')
        p.add_argument('--outline', required=True, type=Path, help='tree outline snapshot for the analysis prompt')
        p.add_argument('--frame-host', help="'local' decodes in the MCP process; otherwise the SSH host holding the videos")
        p.add_argument('--allow-relabel', action='store_true', help='include previously labelled windows')
    else:
        p.add_argument('--labels', nargs='+', required=True, help='label directories or legacy run directories to grow from')
        p.add_argument('--run', dest='out', metavar='RUN', type=Path, required=True, help='grow run directory')
    a = p.parse_args(argv[1:])
    cfg = json.loads(a.config.read_text(encoding='utf-8-sig'))
    a.out.mkdir(parents=True, exist_ok=True)
    with kx._Lock(a.out / '.stage.lock'):
        if argv[0] == 'clips':
            from . import clips
            return clips.stage(run_type(a.out / '_run', dict(cfg, frame_host='local')), a)
        if argv[0] == 'label':
            ledger_host = cfg['frame_host']
            if a.frame_host == 'local':
                cfg['frame_host'] = 'local'
            elif a.frame_host:
                cfg['frame_host'] = dict(ledger_host, ssh=a.frame_host)
            run = run_type(a.out, cfg)
            run.ledger_host = ledger_host
            try:
                return label(run, a, analyse)
            finally:
                if run.frame_worker is not None:
                    run.frame_worker.close()
        return grow(run_type(a.out, cfg), a.labels, finish_round)
