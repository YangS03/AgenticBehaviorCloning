"""Find the recordings of video source folders and read what each dataset says about them (run on the frame host).

Generic: every video file of a source folder (top level, or inside a zip, unpacked once into the derived folder) is
one recording, minus auxiliary renderings (tracking overlays, depth maps, previews, captioned copies, wrist cameras;
`AUX`). The licence comes from the folder's manifest.jsonl (per file) or its README front matter. The annotation is
everything the dataset keeps about that recording, as text with timed lines `a-b text` in recording seconds:
table rows (csv/jsonl/parquet) that name the recording, and sidecar files whose name contains the recording key
(subtitles srt/vtt/ass, json/jsonl/csv records with start and end fields). Small per-source readers cover datasets
that keep all labels in shared tables (`READERS`). Lab sets and annotation-only folders are skipped by the caller's
`--exclude`.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.video.adapters discover --sources DIR --derived DIR --out FILE
         [--only NAME ...] [--exclude NAME ...]
       python -m ars.agent_workflows_verified.flows.knowledge_growth.video.adapters sheets --cands FILE --ids ID ... --out DIR
         [--short-s S --short-tiles N --short-width W --scan-interval S --scan-max-tiles N --scan-width W] [--jobs N]
discover writes one JSON candidate per line: {id, source, video, duration_s, rotate, licence, url, meta, annotation}.
sheets writes the stage-0 triage sheets <id>_NN.jpg (whole frames over the whole recording) and <id>.json."""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

VIDEO = ('.mp4', '.webm', '.mkv', '.mov', '.avi', '.m4v')
SIDE = ('.srt', '.vtt', '.ass', '.json', '.jsonl', '.csv')
AUX = ('hand_tracking', 'head_tracking', 'depth', 'tracking--', 'preview', 'captioned', 'wrist', 'mask', 'overlay')
UUID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')


def _sec(v):
    """Seconds from a number or a clock string (SS, MM:SS.s, HH:MM:SS,ms)."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(',', '.')
    try:
        parts = [float(x) for x in s.split(':')]
    except ValueError:
        return None
    t = 0.0
    for x in parts:
        t = t * 60 + x
    return t


def _fmt(a, b, text):
    return f'{a:.1f}-{b:.1f} {" ".join(str(text).split())}'


def subtitles(path, offset=0.0):
    """(start, end, text) cues of an srt, vtt or ass file, in seconds minus `offset`."""
    raw = Path(path).read_text(encoding='utf-8', errors='replace')
    out = []
    if path.suffix.lower() == '.ass':
        for line in raw.splitlines():
            if line.startswith('Dialogue:'):
                f = line.split(',', 9)
                if len(f) == 10:
                    text = re.sub(r'\{[^}]*\}', '', f[9]).replace('\\N', ' ')
                    out.append((_sec(f[1]) - offset, _sec(f[2]) - offset, text.strip()))
        return out
    clock = r'(\d+:)?\d+:\d+[.,]\d+'
    for blk in re.split(r'\n\s*\n', raw.replace('\r', '')):
        m = re.search(rf'({clock})\s*-->\s*({clock})[^\n]*\n(.*)', blk, re.S)
        if m:
            text = re.sub(r'<[^>]+>', '', m.group(5)).strip()
            out.append((_sec(m.group(1)) - offset, _sec(m.group(3)) - offset, text))
    return out


_START = ('start_s', 'start', 'start_time', 'segment_start_time', 'begin', 't0', 'start_sec', 'start_seconds', 'timestamp_start')
_END = ('end_s', 'end', 'end_time', 'segment_end_time', 'stop', 't1', 'end_sec', 'end_seconds', 'timestamp_end')
_TEXT = ('caption', 'instruction', 'description', 'narration', 'text', 'label', 'action', 'verb', 'task', 'step')


def _records(obj):
    """Every dict record of a json document (top-level list, or lists inside a dict)."""
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                out += [dict(x) for x in v]
        return out
    return []


def timed(records, fps=30.0):
    """(start, end, text) of records with start/end fields (or a frame_interval); others are ignored."""
    out = []
    for r in records:
        a = next((_sec(r[k]) for k in _START if k in r), None)
        b = next((_sec(r[k]) for k in _END if k in r), None)
        if a is None and isinstance(r.get('frame_interval'), list) and len(r['frame_interval']) == 2:
            a, b = r['frame_interval'][0] / fps, r['frame_interval'][1] / fps
        if a is None or b is None:
            continue
        text = [str(r[k]) for k in _TEXT if r.get(k) is not None and str(r[k]).strip()]
        text += [f'{k}={v}' for k, v in r.items() if k not in _START + _END + _TEXT + ('frame_interval',)
                 and v is not None and v != '']
        out.append((a, b, ' | '.join(text)))
    return out


def _read_table(path):
    try:
        suffix = path.suffix.lower()
        if suffix == '.parquet':
            import pyarrow.parquet as pq
            table = pq.ParquetFile(path)
            # Read annotation fields without loading embedded media.
            columns = [col.path for col in (table.schema.column(i) for i in range(len(table.schema)))
                       if col.physical_type not in ('BYTE_ARRAY', 'FIXED_LEN_BYTE_ARRAY') or col.logical_type.type != 'NONE']
            return table.read(columns=columns).to_pylist()
        if suffix == '.csv':
            csv.field_size_limit(2**31 - 1)
            with open(path, newline='', encoding='utf-8', errors='replace') as f:
                return list(csv.DictReader(f))
        if suffix == '.jsonl':
            rows = []
            with open(path, encoding='utf-8', errors='replace') as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
            return [r for r in rows if isinstance(r, dict)]
        return _records(json.loads(path.read_text(encoding='utf-8', errors='replace')))
    except (OSError, ValueError, csv.Error):
        return []


def _keys(name):
    """Recording keys of a video file name: uuid, stem, stem parts around `--`, minus common suffixes."""
    stem = Path(name).stem
    parts = stem.split('--')
    keys = set(UUID.findall(stem)) | {stem, parts[-1]}
    if len(parts) > 1 and not re.search(r'\d', parts[-1]):  # camera or role name: the recording is the prefix
        keys.add('--'.join(parts[:-1]))
        keys.discard(parts[-1])
    keys |= {re.sub(r'_(raw|video|rgb|main)$', '', k) for k in list(keys)}
    return sorted((k for k in keys if len(k) >= 4), key=len, reverse=True)


def _names(text, key):
    """Does `text` contain `key` as a whole token (no letter or digit right before or after it)?"""
    i = text.find(key)
    while i >= 0:
        before = text[i - 1] if i else ''
        after = text[i + len(key)] if i + len(key) < len(text) else ''
        if not (before.isalnum()) and not after.isalnum():
            return True
        i = text.find(key, i + 1)
    return False


def licence_of(folder, metadata=None):
    """Per-file licences from manifest.jsonl, and the folder licence from the README front matter."""
    per = {}
    for r in _read_table(folder / 'manifest.jsonl'):
        if r.get('file') and r.get('licence'):
            per[r['file']] = r['licence']
    default = ''
    readme = folder / 'README.md'
    if metadata and not readme.exists():
        readme = next((p / 'README.md' for p in (metadata, *metadata.parents) if folder in p.parents
                       and (p / 'README.md').is_file()), readme)
    if readme.exists():
        text = readme.read_text(encoding='utf-8', errors='replace')
        m = re.search(r'^licen[sc]e:\s*(\S+)', text, re.M | re.I)
        if m:
            default = m.group(1)
    if not default and per:
        default = collections.Counter(per.values()).most_common(1)[0][0]
    return per, default


def _manifest(folder):
    return {r['file']: r for r in _read_table(folder / 'manifest.jsonl') if r.get('file')}


# --- per-source readers: datasets that keep their labels in shared tables (return text lines or None) ---

def _caryx(folder, video):
    cid = video.stem
    idx = {r.get('clip_id'): r for r in _read_table(folder / 'index.csv')}
    m = idx.get(cid)
    if not m:
        return None
    head = [f"task: {m.get('task_phrase', '')}; scene: {m.get('scene', '')}; objects: {m.get('primary_objects', '')}"]
    lines = [_fmt(float(r['start_s']), float(r['end_s']), f"{r['label']} [{r.get('object', '')}]")
             for r in _read_table(folder / 'spans.csv') if r.get('clip_id') == cid]
    lines += [_fmt(float(r['start_s']), float(r['end_s']), 'window: ' + r.get('description', ''))
              for r in _read_table(folder / 'windows.csv') if r.get('clip_id') == cid]
    return head, lines, int(float(m.get('rotation') or 0))


def _weply(folder, video):
    f = video.name
    meta = [r for r in _read_table(folder / 'videos-metadata.jsonl') if r.get('file_name') == f]
    head = [f"setting: {m.get('setting')}; activity: {m.get('activity')}; summary: {m.get('argus_summary')}" for m in meta]
    lines = [_fmt(float(t['start_s']), float(t['end_s']), f"task {t.get('task')} (outcome {t.get('outcome')})")
             for t in _read_table(folder / 'annotations-tasks.jsonl') if t.get('file_name') == f]
    for s in _read_table(folder / 'annotations-segments.jsonl'):
        if s.get('file_name') == f:
            dest = f" -> {s['destination']}" if s.get('destination') else ''
            lines.append(_fmt(float(s['start_s']), float(s['end_s']),
                              f"[{s.get('arm')}] {s.get('action')} | {s.get('object')}{dest}"))
    return head, lines, 0


def _egolife(folder, video):
    m = re.match(r'(A\d_\w+)--(DAY\d)--DAY\d_A\d_\w+_(\d{2})(\d{2})(\d{2})(\d{2})', video.stem)
    if not m:
        return None
    who, day, hh, mm, ss = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
    cap = folder / f'DenseCaption--{who}_{day}_{hh:02d}000000.srt'
    lines = [_fmt(a, b, t) for a, b, t in (subtitles(cap, mm * 60 + ss) if cap.exists() else []) if b > 0 and a < 60]
    return [f'wearer {who}, {day}; shared house, daily life; dense captions are first-person Chinese'], lines, 0


READERS = {'caryx-everyday-ego': _caryx, 'weply-handwork-sample': _weply, 'egolife': _egolife}


def _sidecars(folder, video, files):
    keys = _keys(video.name)
    out = []
    for p in files:
        if p == video or p.suffix.lower() not in SIDE or p.name in ('manifest.jsonl', 'SHA256SUMS'):
            continue
        if any(_names(p.name, k) for k in keys):
            out.append(p)
    return out


def _table_rows(folder, videos):
    by_name = collections.defaultdict(set)
    for video in videos:
        # Dataset paths can be flattened into filenames with "--" separators.
        basename = video.name.rsplit('--', 1)[-1]
        for key in (video.name, video.stem, basename, Path(basename).stem):
            by_name[key].add(video)
    rows = collections.defaultdict(list)
    for path in sorted(folder.rglob('*')):
        if path.suffix.lower() in ('.csv', '.jsonl', '.parquet') and path.is_file():
            for row in _read_table(path):
                matches = {v for x in row.values() if isinstance(x, str) for v in by_name.get(x, ())}
                for video in matches:
                    rows[video].append((path, row))
    return rows


def _lerobot(meta, videos):
    """Join downloaded video shards to episode rows, then enrich those episodes by index."""
    import pyarrow.parquet as pq
    by_path = {Path(*v.parts[-4:]): v for v in videos}
    clips = []
    rows = collections.defaultdict(list)
    episode_tables = sorted((meta / 'episodes').rglob('*.parquet'))
    for path in episode_tables:
        table = pq.ParquetFile(path)
        cameras = [k.rsplit('/', 1)[0] for k in table.schema_arrow.names
                   if k.startswith('videos/') and k.endswith('/chunk_index')]
        for camera in cameras:
            keys = [f'{camera}/{k}' for k in ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp')]
            for row in table.read(columns=['episode_index', *keys]).to_pylist():
                chunk, file, start, end = (row[k] for k in keys)
                video = by_path.get(Path(camera) / f'chunk-{chunk:03d}' / f'file-{file:03d}.mp4')
                if video:
                    clips.append((video, row['episode_index'], start, end))
    ids = sorted({episode for _, episode, _, _ in clips})
    if not ids:
        return
    labels = {}
    for field in ('task', 'subtask'):
        path = meta / f'{field}s.parquet'
        if path.exists():
            labels[field] = {r[field + '_index']: r.get(field, r.get('__index_level_0__'))
                             for r in _read_table(path)}
    paths = episode_tables + sorted(meta.glob('*.parquet'))
    for path in paths + sorted(meta.parent.glob('catalog.parquet')):
        if 'episode_index' in pq.read_schema(path).names:
            for row in pq.read_table(path, filters=[('episode_index', 'in', ids)]).to_pylist():
                for field, lookup in labels.items():
                    index = row.get(field + '_index')
                    if index in lookup:
                        row.setdefault(field, lookup[index])
                rows[row['episode_index']].append((path, row))
    for video, episode, start, end in clips:
        yield video, dict(episode_index=episode, origin=start, duration_s=end - start), rows[episode]


def duration(video):
    import av
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        rot = 0
        d = float(st.duration * st.time_base) if st.duration else float((c.duration or 0) / 1e6)
        fps = float(st.average_rate or 30)
    return d, fps, rot


def _unzip(zpath, derived, source):
    """Video members of a zip, unpacked once to <derived>/unpacked/<source>/ (the source folder stays read-only)."""
    out = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.filename.lower().endswith(VIDEO) and not info.is_dir():
                dest = Path(derived) / 'unpacked' / source / info.filename
                if not dest.exists() or dest.stat().st_size != info.file_size:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_name(dest.name + f'.{os.getpid()}.part')
                    with open(tmp, 'wb') as dst:
                        try:
                            with z.open(info) as src:
                                while True:
                                    b = src.read(1 << 22)
                                    if not b:
                                        break
                                    dst.write(b)
                        except NotImplementedError:  # e.g. Deflate64: the system unzip reads it
                            dst.seek(0)
                            dst.truncate()
                            subprocess.run(['unzip', '-p', str(zpath), info.filename], stdout=dst, check=True)
                    tmp.replace(dest)
                out.append(dest)
    return out


def _abbr(source):
    return ''.join(w[0] for w in re.split(r'[-_]', source) if w)[:4]


def discover(sources, derived, only=(), exclude=()):
    sources = Path(sources)
    cands = []
    for folder in sorted(p for p in sources.iterdir() if p.is_dir()):
        src = folder.name
        if (only and src not in only) or src in exclude:
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file())
        now = time.time()
        metas = [p.parent for p in sorted(folder.rglob('meta/info.json'))
                 if re.fullmatch(r'v?3(?:\.\d+)*', str(json.loads(p.read_text()).get('codebase_version')))]
        media = sorted(folder.rglob('videos/*/chunk-*/*.mp4')) if metas else files
        videos = [p for p in media if p.suffix.lower() in VIDEO and now - p.stat().st_mtime > 120]
        for z in (p for p in files if p.suffix.lower() == '.zip'):
            try:
                videos += _unzip(z, derived, src)
            except (OSError, zipfile.BadZipFile, subprocess.CalledProcessError) as e:
                print(f'{src}: {z.name}: {e}', file=sys.stderr)
        videos = [v for v in videos if not any(a in v.name.lower() for a in AUX)]
        if not videos:
            continue
        per, default = licence_of(folder, Path(os.path.commonpath(metas)) if metas else None)
        man = _manifest(folder)
        if metas:
            recordings = (clip for meta in metas for clip in _lerobot(meta, [
                v for v in videos if len(metas) == 1 or meta.parent in v.parents or v.parents[3].name == meta.parent.name]))
        else:
            rows = _table_rows(folder, videos)
            recordings = ((v, {}, rows[v]) for v in videos)
        for v, episode, annotations in recordings:
            try:
                dur, fps, rot = duration(v)
            except Exception as e:  # unreadable or partial file
                print(f'{src}: {v.name}: {e}', file=sys.stderr)
                continue
            if not episode and dur <= 0:
                print(f'{src}: {v.name}: no positive duration', file=sys.stderr)
                continue
            head, lines, rotate = [], [], 0
            reader = READERS.get(src)
            got = reader(folder, v) if reader else None
            sidecars = [] if got or episode else _sidecars(folder, v, files)
            if got:
                head, lines, rotate = got
            for p in sidecars:
                if p.suffix.lower() in ('.srt', '.vtt', '.ass'):
                    cues = subtitles(p)
                else:
                    cues = timed(_read_table(p), fps)
                if cues:
                    head.append(f'{p.name}: {len(cues)} timed lines')
                    lines += [_fmt(a, b, t) for a, b, t in cues]
            for path, row in annotations:
                cues = timed([row], fps)
                if cues:
                    if path not in sidecars:
                        lines.extend(_fmt(a, b, text) for a, b, text in cues)
                else:
                    head.append('; '.join(f'{k}: {x}' for k, x in row.items() if x is not None and x != ''))
            manifest_key = v.relative_to(folder).as_posix() if episode else v.name
            m = man.get(manifest_key) or {}
            if m.get('note'):
                head.insert(0, 'note: ' + m['note'])
            lines.sort(key=lambda s: float(s.split('-')[0]) if s[0].isdigit() else 0)
            ann = '\n'.join(head + lines)
            cid = f'{_abbr(src)}-{hashlib.sha1(str(v).encode()).hexdigest()[:6]}'
            if episode:
                cid += f"-e{episode['episode_index']}"
            cands.append(dict(id=cid, source=src, video=str(v), name=v.name, duration_s=round(dur, 2), fps=round(fps, 2),
                              rotate=rotate, licence=per.get(manifest_key) or default or 'unknown',
                              url=m.get('url') or str(v), annotation=ann, n_timed=len(lines)) | episode)
    return cands


def _sheet_one(job):
    from ars.agent_workflows_verified.flows.knowledge_growth.video import frames
    c, out, o = job
    d = float(c['duration_s'])
    if d <= o['short_s']:
        interval, width, n = max(0.5, (d - 0.2) / max(1, o['short_tiles'] - 1)), o['short_width'], o['short_tiles']
    else:
        interval, width = max(o['scan_interval'], (d - 0.2) / max(1, o['scan_max_tiles'] - 1)), o['scan_width']
        n = o['scan_max_tiles']
    t = time.time()
    try:
        r = frames.run(c['video'], c.get('origin', 0.0), 0.0, max(0.0, d - 0.2), interval, width,
                       c.get('rotate', 0), n, c['id'], out)
    except Exception as e:
        return dict(id=c['id'], error=str(e)[:300])
    info = dict(id=c['id'], frames=len(r['frames']), interval=round(interval, 2), width=width,
                sheets=[[s['name'], s['w'], s['h']] for s in r['sheets']], s=round(time.time() - t, 1))
    path = Path(out) / f"{c['id']}.json"
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(info), encoding='utf-8')
    tmp.replace(path)
    return info


def triage_sheets(cands, ids, out, opts, jobs=8):
    from concurrent.futures import ProcessPoolExecutor
    by = {c['id']: c for c in cands}
    Path(out).mkdir(parents=True, exist_ok=True)
    work = [(by[i], out, opts) for i in ids if i in by and not (Path(out) / f'{i}.json').exists()]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(_sheet_one, work))


def main(argv=None):
    p = argparse.ArgumentParser(prog='adapters', description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('discover')
    d.add_argument('--sources', required=True)
    d.add_argument('--derived', required=True)
    d.add_argument('--out', required=True)
    d.add_argument('--only', nargs='*', default=[])
    d.add_argument('--exclude', nargs='*', default=[])
    s = sub.add_parser('sheets')
    s.add_argument('--cands', required=True)
    s.add_argument('--ids', nargs='+', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--short-s', type=float, default=90)
    s.add_argument('--short-tiles', type=int, default=16)
    s.add_argument('--short-width', type=int, default=256)
    s.add_argument('--scan-interval', type=float, default=10)
    s.add_argument('--scan-max-tiles', type=int, default=120)
    s.add_argument('--scan-width', type=int, default=192)
    s.add_argument('--jobs', type=int, default=8)
    a = p.parse_args(argv)
    if a.cmd == 'discover':
        cands = discover(a.sources, a.derived, a.only, a.exclude)
        path = Path(a.out)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for c in cands:
                f.write(json.dumps(c, ensure_ascii=False) + '\n')
        tmp.replace(path)
        n = collections.Counter(c['source'] for c in cands)
        h = collections.Counter()
        for c in cands:
            h[c['source']] += c['duration_s'] / 3600
        json.dump({k: [n[k], round(h[k], 2)] for k in sorted(n)}, sys.stdout)
    else:
        cands = [json.loads(x) for x in open(a.cands, encoding='utf-8')]
        o = dict(short_s=a.short_s, short_tiles=a.short_tiles, short_width=a.short_width,
                 scan_interval=a.scan_interval, scan_max_tiles=a.scan_max_tiles, scan_width=a.scan_width)
        json.dump(triage_sheets(cands, a.ids, a.out, o, a.jobs), sys.stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
