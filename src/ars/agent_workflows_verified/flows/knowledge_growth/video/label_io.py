"""Portable video/window identities and indexes for v2 analyses."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        yield from (json.loads(line) for line in f if line.strip())


def video_key(video, source):
    parts = video.replace('\\', '/').split('/')
    return '/'.join(parts[parts.index(source):]) if source in parts else video.replace('\\', '/')


def identity(video, source, window):
    key = json.dumps([source, video_key(video, source), [round(float(x), 6) for x in window]])
    return 'clip-' + hashlib.sha256(key.encode()).hexdigest()[:24]


def label_list(path, remote_root=None):
    for row in rows(path):
        video, source, t = row['video'], row['source'], row['t']
        clip = identity(video, source, t)
        local = row.get('local_video', video)
        if '://' in local:
            local = Path(unquote(urlsplit(local).path)).name
        if remote_root is None:
            local = str((Path(path).resolve().parent / local).resolve())
        else:
            local = str(PurePosixPath(remote_root) / local)
        # analyse records the fourth field (selection reason) in the run manifest.
        yield clip, dict(id=clip, video=local, url=video, name=video_key(video, source),
                         source=source, licence=row['licence'], domain=row['domain'],
                         duration_s=t[1], annotation=row['annotation'], existing_analysis=row.get('existing_analysis')), t, 'coverage'


def indexed_labels(folders):
    """Read portable indexes or legacy analysis session folders, even after moving a run."""
    manifests, attached, windows, seen = {}, {}, {}, set()
    for folder in map(Path, folders):
        for index in sorted(folder.rglob('labels.jsonl')):
            for row in rows(index):
                if row['status'] == 'final':
                    path = (index.parent / row['analysis']).resolve()
                    seen.add(path)
                    yield dict(row, analysis=str(path))
        for path in sorted(folder.rglob('*.analysis.json')):
            path = path.resolve()
            if path in seen:
                continue
            analysis = next((p for p in path.parents if p.name == 'analysis'), None)
            if analysis is None:
                continue
            rdir = analysis.parent
            mpath = rdir.parent.parent / 'manifest.json'
            if mpath not in manifests:
                m = manifests[mpath] = json.loads(mpath.read_text(encoding='utf-8'))
                placed = {}
                for rnd in m.get('rounds', []):
                    for group in rnd.get('cluster_detail', []):
                        if group.get('written') or group.get('refined') or (
                                group.get('verdict') == 'exists' and not rnd.get('paused')):
                            for uid in group['cards']:
                                cid, card = uid.rsplit(':', 1)
                                placed.setdefault(cid, []).append(card)
                attached[mpath] = placed
            clip = path.name.removesuffix('.analysis.json')
            rec = manifests[mpath]['clips'].get(clip, {})
            if rec.get('status') != 'final' or path.parent.name != rec.get('session'):
                continue
            if rdir not in windows:
                windows[rdir] = json.loads((rdir / 'clips.json').read_text(encoding='utf-8'))
            w = windows[rdir][clip]
            yield dict(clip=clip, video=w['video'], source=rec['source'], licence=rec['licence'],
                       t=[w['origin'], round(w['origin'] + w['duration_s'], 6)], url=rec['url'],
                       analysis=str(path), status='final',
                       prior_tree=manifests[mpath]['config']['tree']['root'],
                       prior_cards=attached[mpath].get(clip, []))
