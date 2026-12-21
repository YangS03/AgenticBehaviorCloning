"""Final fine-label windows on the configured data host."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys

from . import label_io, transport


def recording_key(video, source):
    path = label_io.video_key(video, source)
    return path if path.startswith(source + '/') else f'{source}/{path}'


def entry(video, source, span, run, timestamp=None):
    return (recording_key(video, source), *span, run,
            datetime.fromtimestamp(timestamp, timezone.utc).isoformat() if timestamp is not None
            else datetime.now(timezone.utc).isoformat())


def access(derived, records=None, tree=None, since=0):
    folder = Path(derived)
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / 'labelled-windows.sqlite', timeout=60)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS windows (video TEXT, start REAL, end REAL, run TEXT, '
                   'labelled_at TEXT, PRIMARY KEY(video, start, end, run))')
        if records is not None:
            db.executemany('INSERT OR IGNORE INTO windows VALUES (?, ?, ?, ?, ?)', records)
            return db.total_changes
        spans = []
        for since, video, start, end in db.execute('SELECT rowid, video, start, end FROM windows '
                                                   'WHERE rowid > ? ORDER BY rowid', (since,)):
            spans.append((video, start, end))
    cards = Path(tree) / 'sources.jsonl' if tree else None
    if cards and cards.exists():
        for card in label_io.rows(cards):
            if 'window_s' in card:
                source = card['title'].partition(':')[0]
                for field in ('file', 'url'):
                    video = card.get(field, '')
                    if source in video.replace('\\', '/').split('/'):
                        spans.append((label_io.video_key(video, source), *card['window_s']))
                        break
                # Legacy source cards can have a public URL and only a basename.
                cid, sep, suffix = card['id'].removeprefix('vid-').rpartition('-w')
                if sep and suffix.isdigit():
                    spans.append(('candidate:' + cid, *card['window_s']))
    return since, spans


def request(host, derived, records=None, tree=None, since=0, event=lambda **e: None):
    if host == 'local':
        return access(derived, records, tree, since)
    cmd = transport.module_command(host, 'ledger', ['host', derived])
    result = transport.ssh(host['ssh'], cmd, event, data=json.dumps([records, tree, since]).encode(), timeout=900)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', 'replace'))
    return json.loads(result.stdout)


class WindowIndex:
    def __init__(self):
        self.groups = {}

    def update(self, rows):
        groups = defaultdict(list)
        for key, start, end in rows:
            groups[key].append((start, end))
        for key, spans in groups.items():
            if key in self.groups:
                spans.extend(self.groups[key][2])
            spans = sorted(set(spans))
            starts, max_ends = [], []
            for start, end in spans:
                starts.append(start)
                max_ends.append(max(end, max_ends[-1]) if max_ends else end)
            self.groups[key] = starts, max_ends, spans

    def matches(self, c, span, *, whole=False):
        start, end = (x + c.get('origin', 0) for x in span)
        for key in (recording_key(c['video'], c['source']), 'candidate:' + c['id']):
            if key in self.groups:
                starts, max_ends, spans = self.groups[key]
                covered = start
                for i in range(bisect_right(max_ends, start), bisect_left(starts, end)):
                    a, b = spans[i]
                    if whole:
                        if a > covered:
                            break
                        covered = max(covered, b)
                        if covered >= end:
                            return True
                    elif 2 * (min(b, end) - max(a, start)) > min(b - a, end - start):
                        return True
        return False


def covered(host, derived, tree, cands, *, min_s=None):
    """Return covered candidate ids. Triage windows are in file seconds."""
    if min_s is None:
        min_s = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))['clip']['min_s']
    index = WindowIndex()
    _, rows = request(host, derived, tree=tree)
    index.update(rows)
    ids = []
    for c in cands:
        duration = c['duration_s']
        if index.matches(c, [0, duration], whole=duration > min_s):
            ids.append(c['id'])
            continue
        windows = c.get('windows')
        file = dict(c, origin=0)
        if windows and all(index.matches(file, w['t'] if isinstance(w, dict) else w) for w in windows):
            ids.append(c['id'])
    return ids


def historical(folders):
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for index in folder.rglob('labels.jsonl'):
            for row in label_io.rows(index):
                if row['status'] == 'final':
                    path = index.parent / row['analysis'] if row.get('analysis') else index
                    if not path.is_file():
                        path = index
                    yield entry(row['video'], row['source'], row['t'], str(index.parent.resolve()), path.stat().st_mtime)
        for manifest in folder.rglob('manifest.json'):
            run = manifest.parent
            if (run / 'labels.jsonl').exists():
                continue
            m = json.loads(manifest.read_text(encoding='utf-8-sig'))
            if not isinstance(m, dict) or m.get('schema') != 'ars.video-pipeline-run.v1' or m.get('mode') == 'grow':
                continue
            windows = {}
            for clip, rec in m['clips'].items():
                if rec['status'] != 'final':
                    continue
                rnd = rec['round']
                if rnd not in windows:
                    path = run / 'rounds' / f'r{rnd:02d}' / 'clips.json'
                    windows[rnd] = json.loads(path.read_text(encoding='utf-8'))
                w = windows[rnd][clip]
                analysis = run / 'rounds' / f'r{rnd:02d}' / 'analysis' / rec.get('session', '') / (clip + '.analysis.json')
                yield entry(w['video'], rec['source'], [w['origin'], w['origin'] + w['duration_s']],
                            m.get('run', run.name), (analysis if analysis.exists() else manifest).stat().st_mtime)
        for path in folder.rglob('vid-*.json'):
            row = json.loads(path.read_text(encoding='utf-8'))
            if row.get('analysis_status') == 'final':
                yield entry(row['file'], row['dataset'], row['window_s'], row['run'], path.stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('host').add_argument('derived')
    backfill = subs.add_parser('backfill')
    query = subs.add_parser('covered')
    for sub in (backfill, query):
        sub.add_argument('--config', type=Path, default=Path(os.environ.get('ARS_KNOWLEDGE_VIDEO_CONFIG', Path(__file__).with_name('config.json'))))
    backfill.add_argument('dirs', nargs='+', type=Path)
    args = parser.parse_args()
    if args.command == 'host':
        result = access(args.derived, *json.load(sys.stdin))
    else:
        cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
        if args.command == 'covered':
            result = covered(cfg['frame_host'], cfg['derived'], cfg['tree']['root'], json.load(sys.stdin),
                             min_s=cfg['clip']['min_s'])
        else:
            result = request(cfg['frame_host'], cfg['derived'], list(historical(args.dirs)))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
