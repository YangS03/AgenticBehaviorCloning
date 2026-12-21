"""Select human2sim inputs from final first-person video analyses, in file seconds."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import av
import numpy as np

from ars.agent_workflows_verified.driver.inputs import write_input
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from . import label_io
from .pipeline import render

LOCO = re.compile(r'\b(walk\w*|stride|cross(es|ing)? the room|go(es)? to|head(s|ing)? to|move[sd]? (between|to the)|'
                  r'carr(y|ies|ied) (it |the \w+ )?(to|toward|across)|sweep\w*|mop\w*|vacuum\w*|doorway|aisle|stairs?|'
                  r'floor (lane|strip|area|patch)|room)\b', re.I)
BIG = re.compile(r'\b(chair|door|cabinet|desk|appliance|bin|cooler|sofa|bed|curtain|cart|trolley|mat|rug|ladder|bucket|pail)s?\b', re.I)
WEAK = re.compile(r'successive|repeated|recurring|changed angular|blur|rotational|appears rotat|slightly', re.I)
OCCL = re.compile(r'occlu|obscur|hidden|cover(s|ed)? the|out of (the )?(frame|view)|above the (frame|image)|leaves the view|'
                  r'blur|glare|off-screen|edge of (the )?(frame|image)', re.I)
STOP = set('the a an of to and in on at with from by for its it into onto off near beside below above toward towards then '
           'while both left right hand hands first next last small large other piece part side end top front rear upper lower'.split())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)


def slug(text):
    return re.sub(r'[^\w.-]+', '-', text).strip('.-').lower()


def eligible(row, cfg):
    return (row.get('view') == 'ego' and row.get('embodiment') in (None, 'human')
            and row['dataset'] not in cfg['exclude_sources']
            and all(re.search('ego|first', v, re.I) for v in row.get('label_views', ())))


def names_id(text, name):
    return re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])', text)


def timeline(labels):
    chains = []
    views = []
    for lab in sorted(labels, key=lambda l: l['t']):
        a = read(lab['analysis'])
        views.append(a['clip']['view'])
        lo, hi = lab['t']
        if not chains or lo > end + 2:
            chains.append([])
            end = hi
        end = max(end, hi)
        chains[-1].append((dict(t=[lo, hi], path=lab['analysis'], **a['clip']), a))
    chain = max(chains, key=lambda c: max(w['t'][1] for w, _ in c) - c[0][0]['t'][0])
    tl = dict(views=views, bounds=[chain[0][0]['t'][0], max(w['t'][1] for w, _ in chain)],
              windows=[], steps=[], tasks=[], changes=[], contacts=[], roles=[])
    for w, a in chain:
        def timed(x):
            return [w['t'][0] + t for t in x['t']]

        w['occlusion'] = sum(bool(OCCL.search(n['what'] + ' ' + n['why'])) for n in a.get('cannot_judge', []))
        tl['windows'].append(w)
        for task in a['hierarchy']['tasks']:
            tl['tasks'].append(dict(t=timed(task), label=task['label']))
            tl['steps'].extend(dict(t=timed(s), label=s['label']) for s in task['steps'])
        for key, target, field in [('state_changes', 'changes', 'object'), ('contacts', 'contacts', 'b')]:
            for x in a[key]:
                ids = [o for o in a['scene']['objects'] if names_id(x[field], o['id'])]
                tl[target].append(dict(x, t=timed(x), classes=[o['structural_class'] for o in ids],
                                       obj=' '.join([o['name'] for o in ids] + [x[field]])))
        tl['roles'].extend(dict(x, t=timed(x)) for x in a['role_timeline'])
    return tl


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def inside(rows, span):
    return [x for x in rows if overlap(x['t'], span) >= max(1e-6, (x['t'][1]-x['t'][0]) / 2)]


def candidates(tl, limits):
    entries = tl['tasks'] + tl['steps']
    ends = sorted({x['t'][1] for x in entries})
    for a in sorted({x['t'][0] for x in entries}):
        for b in ends[bisect_left(ends, a+limits['min_s']):bisect_right(ends, a+limits['max_s'])]:
            if len(inside(tl['steps'], (a, b))) <= limits['max_steps']:
                yield [a, b]


def gates(tl, span, view, cuts, cfg):
    a, b = span
    failed = []
    if not view:
        failed.append('view')
    intervals = sorted((max(a, x['t'][0]), min(b, x['t'][1])) for x in tl['steps'] + tl['tasks']
                       if overlap(x['t'], span) and LOCO.search(x['label']))
    covered, end = 0, a
    for lo, hi in intervals:
        covered += max(0, hi - max(lo, end))
        end = max(end, hi)
    if covered > cfg['locomotion_share'] * (b-a):
        failed.append('locomotion')
    if any(x['t'][0] < b and x['t'][1] > a and set(x['classes']).intersection(cfg['hard_classes'])
           for x in tl['changes']):
        failed.append('material')
    if any(a < cut < b for cut in cuts):
        failed.append('shot_cut')
    return failed


def motion_track(media, bounds, threshold):
    times, shifts, sharp, distances = [], [], [], []
    previous = None
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        first = next(container.decode(stream)).pts
        lo = max(0, bounds[0]-5)
        container.seek(first + int(lo / stream.time_base), stream=stream)
        next_sample = lo
        for frame in container.decode(stream):
            t = float((frame.pts-first) * stream.time_base)
            if t > bounds[1]+5:
                break
            if t + 1e-6 < next_sample:
                continue
            next_sample += (int((t + 1e-6 - next_sample) * 5) + 1) / 5
            height = max(2, 2 * round(frame.height * 96 / frame.width))
            gray = frame.reformat(width=192, height=height, format='gray').to_ndarray()
            hist = np.bincount((gray // 4).ravel(), minlength=64) / gray.size
            g = gray.astype(np.float32)
            fft = np.fft.fft2(g - g.mean())
            lap = 4*g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
            shift = distance = 0.0
            if previous is not None:
                cross = previous * fft.conj()
                corr = np.abs(np.fft.ifft2(cross / (np.abs(cross) + 1e-6)))
                y, x = np.unravel_index(corr.argmax(), corr.shape)
                shift = float(np.hypot(min(y, height-y), min(x, 192-x))) * 5
                distance = float(np.abs(hist - prev_hist).sum())
            previous, prev_hist = fft, hist
            times.append(t)
            distances.append(distance)
            shifts.append(shift)
            sharp.append(float(lap.var()))
    cuts = []
    for i, (t, d) in enumerate(zip(times, distances)):
        if d > threshold:
            neighbours = distances[max(1, bisect_left(times, t-5)):i] + distances[i+1:bisect_right(times, t+5)]
            if neighbours and d > 6 * np.median(neighbours):
                cuts.append(t)
    return dict(fps=5, width=192, t=times, shift_px_s=shifts, sharpness=sharp, histogram_l1=distances, cuts=cuts)


def features(tl, span, motion, shake_ref):
    a, b = span
    changes = inside(tl['changes'], span)
    contacts = inside(tl['contacts'], span)
    tasks = [x for x in tl['tasks'] if overlap(x['t'], span) > 0.5]
    strengths, definite = {}, []
    def tokens(x):
        return set(re.findall('[a-z]{4,}', x['obj'].lower())) - STOP

    for x in changes:
        key = (tuple(sorted(tokens(x))[:3]), x['kind'])
        confidence = {'high': 1, 'medium': 0.6, 'low': 0.3}[x['confidence']]
        weak = WEAK.search(x['to']) or x['kind'] == 'device'
        strengths[key] = max(strengths.get(key, 0), confidence * (0.35 if weak else 1))
        if not weak and confidence >= 0.6:
            definite.append(x['t'][1])
    objects = [set().union(*(tokens(x) for x in contacts + changes if overlap(x['t'], task['t']) > 0.3)) for task in tasks]
    roles = [(overlap(x['t'], span), x) for x in tl['roles'] if overlap(x['t'], span)]
    total = sum(w for w, x in roles) or 1
    def active(role):
        return any(word in role for word in ('manipulating', 'holding', 'assisting'))

    shifts = motion['shift_px_s'][bisect_left(motion['t'], a):bisect_right(motion['t'], b)]
    return dict(outcome=sum(sorted(strengths.values(), reverse=True)[:8]), first_contact=min((x['t'][0] for x in contacts), default=None),
                last_change=max(definite, default=None), steps=inside(tl['steps'], span), changes=changes,
                task_bounds=sum(any(x['t'][i] == span[i] for x in tl['tasks']) for i in (0, 1)),
                manipulation=sum(w for w, x in roles if any('manipulating' in x[k] for k in ('left', 'right'))) / total,
                bimanual=sum(w for w, x in roles if active(x['left']) and active(x['right'])) / total,
                out_of_view=sum(w for w, x in roles if all('out_of_view' in x[k] for k in ('left', 'right'))) / total,
                big_objects=sum(bool(BIG.search(x['obj'])) for x in changes if x['kind'] == 'pose') / max(1, len(changes)),
                many_tasks=max(0, len(tasks)-2), coherence=sum(bool(l and r and l.isdisjoint(r)) for l, r in zip(objects, objects[1:])),
                repetition=min(1, sum(overlap(x['t'], span) for x in changes if x['kind'] == 'articulation' and
                                      x['t'][1]-x['t'][0] > 8) / (b-a)),
                occlusion=min(2, sum(w['occlusion'] * overlap(w['t'], span) / (w['t'][1]-w['t'][0]) for w in tl['windows'])),
                shake=max(0, float(np.percentile(shifts, 75)) / shake_ref - 1) if shifts else 0)


def label_score(span, f, cfg):
    d = span[1] - span[0]
    values = dict(f, outcome=min(f['outcome'], 5) * 3 / 5, outcome_density=min(1, f['outcome'] / max(1, d / 12)),
                  duration=1 if d <= 90 else (cfg['limits']['max_s']-d) / (cfg['limits']['max_s']-90),
                  end_visible=-1 if f['last_change'] is None else int(span[1]-f['last_change'] >= 0.3))
    terms = {k: v * values[k] for k, v in cfg['score'].items()}
    return round(sum(terms.values()), 3), {k: round(v, 3) for k, v in terms.items()}


def robots_line(features, cfg):
    """Hook for later sampling by required capability."""
    robots = cfg['robots']
    if robots['fixed'] is not None:
        return robots['fixed']
    return robots['bimanual'] if features['bimanual'] >= robots['bimanual_share'] else robots['single']


def shortlist(tl, motion, view, cfg):
    audit, passed = [], []
    for span in candidates(tl, cfg['limits']):
        failed = gates(tl, span, view, motion['cuts'], cfg['gates'])
        audit.append(dict(span=span, failed=failed))
        if not failed:
            f = features(tl, span, motion, cfg['shake_ref_px_s'])
            score, terms = label_score(span, f, cfg)
            passed.append(dict(span=span, features=f, score=score, terms=terms))
    picks = []
    for p in sorted(passed, key=lambda p: -p['score']):
        a, b = p['span']
        if all(overlap((a, b), (x, y)) < 0.5 * (max(b, y)-min(a, x)) for x, y in (p['span'] for p in picks)):
            picks.append(dict(p, rank=len(picks)+1))
            if len(picks) == cfg['shortlist']:
                break
    return audit, picks


def strips(media, picks, bounds, cfg, folder):
    folder.mkdir(exist_ok=True)
    images = []
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        first = next(container.decode(stream)).pts
        width = cfg['strip_width']
        height = round(stream.height * width / stream.width)
        for p in picks:
            a, b = p['span']
            samples = np.linspace(max(bounds[0], a-2), min(bounds[1], b+2), cfg['strip_frames'])
            frames = []
            for t in samples:
                target = first + int(t / stream.time_base)
                container.seek(target, stream=stream)
                for frame in container.decode(stream):
                    if frame.pts >= target:
                        break
                frames.append(frame.reformat(width=width, height=height, format='rgb24').to_ndarray())
            path = folder / f'r{p["rank"]:02d}.jpg'
            sheet = av.VideoFrame.from_ndarray(np.concatenate(frames, axis=1), format='rgb24')
            sheet.to_image().save(path, quality=75)
            images.append(str(path.resolve()))
    return images


def validate(entries, picks, tl, cfg, cuts):
    limits = cfg['limits']
    by_rank = {p['rank']: p for p in picks}
    kept, dropped = [], []
    for entry in entries:
        a, b = entry['start_s'], entry['end_s']
        rank = entry['rank']
        reason = None
        if rank not in by_rank:
            reason = 'unknown_rank'
        elif not (tl['bounds'][0] <= a and b <= tl['bounds'][1]):
            reason = 'outside_chain'
        elif not limits['min_s'] <= b-a <= limits['max_s']:
            reason = 'duration'
        elif len(inside(tl['steps'], (a, b))) > limits['max_steps']:
            reason = 'max_steps'
        elif overlap((a, b), by_rank[rank]['span']) < (b-a) / 2:
            reason = 'candidate_overlap'
        elif any(entry['scores'][k] < v for k, v in cfg['accept'].items()):
            reason = 'scores'
        elif any(overlap((a, b), (k['start_s'], k['end_s'])) for k in kept):
            reason = 'overlap'
        else:
            reason = ','.join(gates(tl, (a, b), True, cuts, cfg['gates']))
        if reason:
            dropped.append(dict(entry=entry, reason=reason))
        else:
            kept.append(entry)
    return kept, dropped


def brief(pick):
    """A shortlisted span as the judge sees it: times to 0.1 s, state changes as object, kind and end state."""
    def r(x):
        return None if x is None else round(x, 1)

    f = pick['features']
    return dict(rank=pick['rank'], span=[r(x) for x in pick['span']], first_contact=r(f['first_contact']),
                last_change=r(f['last_change']), steps=[dict(t=[r(x) for x in s['t']], label=s['label']) for s in f['steps']],
                changes=[dict(t=[r(x) for x in c['t']], object=c['obj'], kind=c['kind'], to=c['to']) for c in f['changes']])


def judge_recording(run, folder, row, tl, media, cfg):
    view = eligible(dict(row, label_views=tl['views']), cfg)
    motion = dict(cuts=[], t=[], shift_px_s=[])
    if view:
        path = folder / 'motion.json'
        if not path.exists():
            save(path, motion_track(media, tl['bounds'], cfg['gates']['cut_l1']))
        motion = read(path)
    audit, picks = shortlist(tl, motion, view, cfg)
    call, reply = None, None
    kept, dropped = [], []
    if picks:
        images = strips(media, picks, tl['bounds'], cfg, folder / 'strips')
        limits = dict(cfg['limits'], labelled_chain=[round(x, 1) for x in tl['bounds']])
        prompt = render('clips', recording=row['file'], source=row['dataset'], duration=row['duration_s'],
                        annotation=row.get('annotation') or row.get('task_text') or '', limits=json.dumps(limits), accept=json.dumps(cfg['accept']),
                        candidates=json.dumps([brief(p) for p in picks], ensure_ascii=False))
        call, reply = run.codex('clips', folder / 'judge', prompt, run.cfg['models']['clips'], 'clips',
                                images=images, timeout=run.cfg['timeouts']['clips'])
        if reply:
            kept, dropped = validate(reply['clips'], picks, tl, cfg, motion['cuts'])
    selected = []
    for entry in kept:
        cut = [entry['start_s'], entry['end_s']]
        selected.append(dict(entry, robots=robots_line(features(tl, cut, motion, cfg['shake_ref_px_s']), cfg)))
    return dict(video=row['file'], eligible=view, candidates=audit, shortlist=picks, call=call, reply=reply,
                kept=selected, dropped=dropped, windows=tl['windows'])


def process(run, args, row, labels, folder):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = run.cfg['clips']
    media = args.sources / row['file']
    checkpoint = folder / 'judge.json'
    if checkpoint.exists():
        result = read(checkpoint)
        if result['video'] != row['file']:
            raise ValueError(f"recording directory collision: {row['file']} and {result['video']}")
    else:
        tl = timeline(labels)
        result = judge_recording(run, folder, row, tl, media, cfg)
        if result['call'] is None or result['reply'] is not None:
            save(checkpoint, result)

    for entry in result['kept']:
        cut = [entry['start_s'], entry['end_s']]
        name = '-'.join(part for part in Path(row['file']).with_suffix('').parts[-2:] if part != row['dataset'])
        clip_id = slug(f"{row['dataset']}-{name}-{cut[0]:.0f}")
        root = args.out / clip_id
        selection = root / 'selection.json'
        if selection.exists():
            if read(selection)['video'] != row['file']:
                raise ValueError(f'clip id collision: {clip_id}')
            continue
        windows = [w for w in result['windows'] if overlap(w['t'], cut) > 0]
        win = max(windows, key=lambda w: overlap(w['t'], cut))
        p = result['shortlist'][entry['rank']-1]
        staging = folder / clip_id
        write_input(staging / 'input', media, cut, win['view'])
        save(staging / 'selection.json', dict(schema='ars.h2s-clip-selection.v1', dataset=row['dataset'], video=row['file'],
                             media_sha256=row['sha256'], licence=row['licence'], span=p['span'], cut=cut,
                             label_score=p['score'], terms=p['terms'], gates=dict.fromkeys(
                                 ('view', 'locomotion', 'material', 'shot_cut'), True),
                             judge={k: v for k, v in entry.items() if k != 'robots'}, call=result['call'],
                             label_dirs=sorted({str(Path(w['path']).parent) for w in windows}), robots=entry['robots']))
        staging.rename(root)


def outputs(out, location):
    counts = Counter(dict.fromkeys(('view', 'locomotion', 'material', 'shot_cut'), 0))
    recordings = eligible_count = calls = credits = failures = 0
    for path in sorted(out.glob('_rec/*/judge.json')):
        r = read(path)
        recordings += 1
        eligible_count += r['eligible']
        counts.update(g for c in r['candidates'] for g in c['failed'])
        if r['call'] is not None:
            calls += 1
            credits += r['call']['credits']
            failures += r['reply'] is None
    sources, queue = [], []
    for path in sorted(out.glob('*/selection.json')):
        s = read(path)
        clip_id = path.parent.name
        a, b = s['cut']
        sources.append(f"{s['dataset']} {s['video']} {a}-{b} s")
        queue.append(dict(clip_id=clip_id, path=f'{clip_id}/input/', task=s['judge']['task'], scores=s['judge']['scores'],
                          licence=s['licence'], duration=b-a))
    (out / 'queue.jsonl').write_text(''.join(json.dumps(q, ensure_ascii=False)+'\n' for q in queue), encoding='utf-8')
    save(out / 'summary.json', dict(recordings_seen=recordings, eligible=eligible_count, gate_counts=counts,
                                    judge_calls=calls, credits=round(credits, 4), judge_failures=failures, clips_written=len(queue)))
    registry, sums = out / 'registry-entry.json', out / 'SHA256SUMS'
    files = sorted(p for p in out.rglob('*') if p.is_file() and p not in (sums, registry, out / '.stage.lock'))
    save(registry, dict(id='h2s-clips-'+out.name, kind='video', status='complete', source=sources,
                        license=', '.join(sorted({q['licence'] for q in queue})), files=len(files),
                        bytes=sum(p.stat().st_size for p in files), raw=[], derived=[q['clip_id']+'/' for q in queue],
                        mirrors=[], location=location, note='Human2sim inputs. File and byte counts exclude registry-entry.json and SHA256SUMS.'))
    with sums.open('w', encoding='utf-8', newline='\n') as f:
        for path in sorted([*files, registry]):
            f.write(f'{sha256_file(path)}  {path.relative_to(out).as_posix()}\n')
    return int(bool(failures))


def stage(run, args):
    args.out = args.out.resolve()
    groups = defaultdict(dict)
    for r in label_io.indexed_labels(args.labels):
        key = (r['source'], label_io.video_key(r['video'], r['source']))
        groups[key][tuple(r['t'])] = r
    jobs = {}
    for row in label_io.rows(args.catalogue):
        if 'file' not in row:  # the ars.video-files.v1 header line
            continue
        key = (row['dataset'], label_io.video_key(row['file'], row['dataset']))
        if key not in groups or (args.only and row['file'] not in args.only):
            continue
        folder = args.out / '_rec' / slug(row['dataset'] + '-' + row['file'])
        if folder in jobs:
            raise ValueError(f"duplicate recording directory: {folder}")
        jobs[folder] = row, groups[key].values()
    def work(folder):
        row, labels = jobs[folder]
        process(run, args, row, labels, folder)

    with ThreadPoolExecutor(run.cfg['clips']['workers']) as pool:
        list(pool.map(work, jobs))
    return outputs(args.out, args.location)
