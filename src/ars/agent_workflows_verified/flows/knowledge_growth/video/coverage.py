"""Plan leaf coverage from the offline catalogue and final labels."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from . import label_io

def leaves(root):
    nodes = [node for shard in (root / 'tree').glob('*.jsonl') for node in label_io.rows(shard)]
    return {n['id'] for n in nodes} - {n.get('parent') for n in nodes}


def gaps(start, end, used):
    for a, b in sorted(used):
        if a >= end:
            break
        if a > start:
            yield start, a
        start = max(start, b)
    if end > start:
        yield start, end


def tiles(a, b):
    count = math.ceil((b - a) / 60)
    for i in range(count):
        yield [round(a + (b - a) * i / count, 6), round(a + (b - a) * (i + 1) / count, 6)]


def clip_options(r, used, target):
    start = r.get('origin', 0)
    end = start + r['duration_s']
    tri = r.get('triage') or {}
    activity = tri.get('activity') or r.get('task_text', '')
    spans = []
    for w in tri.get('windows', []):
        a, b = w['t'] if isinstance(w, dict) else w
        why = w.get('why') if isinstance(w, dict) else None
        spans.append((start+a, start+b, why or activity, True))
    spans.append((start, end, activity, False))
    free = list(gaps(start, end, used))
    remaining = min(target, sum(int((b-a) // 15) for a, b in free))
    activities = Counter()
    while remaining:
        capacity = sum(int((b-a) // 15) for a, b in free)
        options = []
        for i, (lo, hi) in enumerate(free):
            for a, b, what, triaged in spans:
                left = max(lo, a)
                # Keep 15 s for each remaining clip.
                reserve = max(0, remaining - 1 - capacity + int((hi-lo) // 15) - int((left-lo) // 15))
                right = min(b, hi - reserve*15, left+60)
                if right-left >= 15:
                    rank = (not triaged, activities[what], left, -(right-left))
                    options.append((rank, i, left, right, what, triaged))
        _, i, a, b, what, triaged = min(options)
        lo, hi = free.pop(i)
        free.extend([(lo, a), (b, hi)])
        activities[what] += 1
        remaining -= 1
        yield [a, b], what, triaged


def h2s_recordings(files, used, count, max_s):
    from .clips import eligible
    cfg = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))['clips']
    options = {}
    for name, row in files.items():
        if row['duration_s'] > max_s or not eligible(row, cfg):
            continue
        start = row.get('origin', 0)
        missing = sum(b-a for a, b in gaps(start, start+row['duration_s'], used[name]))
        if missing:
            options[name] = row['duration_s'] - missing
    picked = []
    per_dataset = Counter()
    while options and len(picked) < count:
        name = min(options, key=lambda f: (-options[f], per_dataset[files[f]['dataset']], f))
        picked.append(name)
        per_dataset[files[name]['dataset']] += 1
        del options[name]
    return picked


def plan(domains, catalogue, labels, target=3, required=(), h2s_share=None, h2s_max_s=None):
    files = {r['file']: r for r in catalogue if r.get('duration_s') and not r.get('aux') and r.get('cls') != 'lab'}
    by_video = {label_io.video_key(r['file'], r['dataset']): r for r in files.values()}
    used, reusable = defaultdict(set), defaultdict(dict)
    counts, recordings, sources, settings, activities = (Counter() for _ in range(5))
    choices = defaultdict(list)
    selected = {}

    def credit(d, r, activity):
        counts[d] += 1
        recordings[d, r['recording']] += 1
        sources[d, r['dataset']] += 1
        settings[d, (r.get('triage') or {}).get('setting')] += 1
        activities[d, activity] += 1

    def add(d, r, t):
        key = (r['file'], tuple(t))
        if key not in selected:
            annotation = (r.get('annotation') or r.get('task_text'), (r.get('triage') or {}).get('activity'))
            selected[key] = dict(video=r['file'], t=list(t), domain=d, source=r['dataset'], licence=r['licence'],
                                 annotation='\n'.join(filter(None, annotation)), bytes=r['bytes'], sha256=r.get('sha256'))
        return selected[key]

    for label in labels:
        r = by_video.get(label_io.video_key(label['video'], label['source']))
        if not r:
            continue
        name, t = r['file'], tuple(label['t'])
        if name in required or h2s_share:
            reusable[name][t] = label
        if t in used[name]:
            continue
        used[name].add(t)
        if 15 <= t[1]-t[0] <= 60:
            for d in domains.intersection(r['domains']):
                credit(d, r, (r.get('triage') or {}).get('activity') or r.get('task_text', ''))

    h2s = h2s_recordings(files, used, h2s_share, h2s_max_s) if h2s_share else []
    required = dict.fromkeys([*required, *h2s])
    whole = []
    for name in required:
        r = files[name]
        start = r.get('origin', 0)
        end = start + r['duration_s']
        for t, label in reusable[name].items():
            row = add(r['domains'][0], r, t)
            row['existing_analysis'] = label.get('existing_analysis') or json.loads(
                Path(label['analysis']).read_text(encoding='utf-8'))
        for lo, hi in gaps(start, end, used[name]):
            if hi-lo < 15:
                lo = max(start, hi-15)
                hi = min(end, lo+15)
            whole.extend((r, t) for t in tiles(lo, hi))

    for r in files.values():
        tri = r.get('triage') or {}
        if tri.get('decision') == 'drop':
            continue
        if r['file'] in required:
            windows = [(t, tri.get('activity', ''), False) for rec, t in whole if rec is r]
        else:
            windows = list(clip_options(r, used[r['file']], target))
        for d in domains.intersection(r['domains']):
            choices[d].extend((r, t, activity, triaged) for t, activity, triaged in windows)

    for d in sorted(domains, key=lambda d: (len(choices[d]), d)):
        def rank(option):
            r, t, activity, triaged = option
            setting = (r.get('triage') or {}).get('setting')
            return (recordings[d, r['recording']], sources[d, r['dataset']],
                    settings[d, setting] if setting else target, activities[d, activity] if activity else target,
                    not triaged, r.get('view') != 'ego', (r['file'], tuple(t)) not in selected, r['file'], t)

        while counts[d] < target and choices[d]:
            best = min(choices[d], key=rank)
            choices[d].remove(best)
            r, t, activity, _ = best
            add(d, r, t)
            credit(d, r, activity)
    for r, t in whole:
        add(r['domains'][0], r, t)
    for row in selected.values():
        if row['video'] in h2s:
            row['h2s'] = True
    return list(selected.values()), [dict(domain=d, clips=counts[d], shortfall=target-counts[d])
                                     for d in sorted(domains) if counts[d] < target]


def triage_windows(folders):
    for folder in folders:
        for path in folder.rglob('triage.json'):
            cands = path.with_name('cands.jsonl')
            if not cands.is_file():
                continue
            triage = json.loads(path.read_text(encoding='utf-8'))
            for c in label_io.rows(cands):
                t = triage.get(c['id']) or {}
                if t.get('windows'):
                    yield dict(file=label_io.video_key(c['video'], c['source']), windows=t['windows'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domains', required=True, type=Path, help='DOMAINS directory containing tree/*.jsonl')
    p.add_argument('--catalogue', required=True, type=Path, help='video catalogue files.jsonl')
    p.add_argument('--out', required=True, type=Path, help='LIST JSONL of clips to label')
    p.add_argument('--shortfall', required=True, type=Path, help='JSONL of leaves with fewer than three eligible clips')
    p.add_argument('--labels', nargs='*', type=Path, default=[],
                   help='old run directories or final-label JSONL files counted toward each leaf target')
    whole_task = Path(__file__).with_name('whole-task.json')
    p.add_argument('--whole-task', type=Path, default=whole_task,
                   help='JSON array of catalogue paths to tile in full. Bundled whole-task.json: '
                        + ', '.join(json.loads(whole_task.read_text(encoding='utf-8'))))
    p.add_argument('--manifest', type=Path, nargs='+', default=[], help='dataset manifest JSONL files supplying SHA-256 and public source URLs')
    p.add_argument('--triage', type=Path, help='optional JSONL of file/windows exported from legacy runs')
    p.add_argument('--h2s-share', type=int)
    p.add_argument('--h2s-max-s', type=float)
    a = p.parse_args(argv)
    if (a.h2s_share is None) != (a.h2s_max_s is None):
        p.error('--h2s-share and --h2s-max-s must be supplied together')
    catalogue = list(label_io.rows(a.catalogue))
    windows = {r['file']: r['windows'] for r in triage_windows(p for p in a.labels if p.is_dir())}
    if a.triage:
        windows.update((r['file'], r['windows']) for r in label_io.rows(a.triage))
    for row in catalogue:
        key = label_io.video_key(row['file'], row['dataset']) if 'file' in row else None
        if key in windows:
            row['triage'] = dict(row.get('triage') or {}, windows=windows[key])
    existing = (row for path in a.labels for row in
                (label_io.rows(path) if path.is_file() else label_io.indexed_labels([path]))
                if row.get('status', 'final') == 'final')
    rows, shortfall = plan(leaves(a.domains), catalogue, existing, required=json.loads(a.whole_task.read_text(encoding='utf-8')),
                           h2s_share=a.h2s_share, h2s_max_s=a.h2s_max_s)
    metadata = {(m['dataset'], m['file']): m for path in a.manifest for m in label_io.rows(path)}
    for row in rows:
        m = metadata.get((row['source'], row['video'].removeprefix(row['source'] + '/')))
        if m:
            row['sha256'] = m.get('sha256') or row['sha256']
            url = m.get('url', '')
            if row['source'] != 'hubego-100k' and url.startswith('https://huggingface.co/') and '/resolve/' in url:
                row['download_url'] = url
    for path, records in ((a.out, rows), (a.shortfall, shortfall)):
        with path.open('w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
