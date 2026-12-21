"""Stage local files and anonymous Hugging Face resolve URLs (e.g. CaryxAI/everyday-activities-ego-raw)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from http.client import IncompleteRead
from urllib.error import URLError
from urllib.request import build_opener, Request

from .label_io import rows, video_key

def verified(path, row):
    if not path.is_file() or (row.get('bytes') is not None and path.stat().st_size != row['bytes']):
        return False
    if not row.get('sha256'):
        return True
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest() == row['sha256']


def download(opener, url, dest, row):
    part = dest.with_suffix('.mp4.part')
    size = part.stat().st_size if part.exists() else 0
    if size and size == row['bytes'] and verified(part, row):
        part.replace(dest)
        return
    offset = size if size < row['bytes'] else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    with opener.open(Request(url, headers=headers), timeout=120) as response:
        resume = response.status == 206 and offset
        if resume and not response.headers['Content-Range'].startswith(f'bytes {offset}-'):
            raise ValueError(f'wrong range for {url}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with part.open('ab' if resume else 'wb') as f:
            shutil.copyfileobj(response, f, 1 << 20)
    if not verified(part, row):
        raise ValueError(f'size or SHA-256 mismatch: {part}')
    part.replace(dest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('videos', 'outline', 'config', 'job'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--video-root', type=Path, default=Path(os.environ.get('ARS_VIDEO_ROOT', Path.home() / '.ars' / 'video' / 'media')))
    a = p.parse_args(argv)
    a.job.mkdir(parents=True, exist_ok=True)
    for src, name in ((a.outline, 'outline.txt'), (a.config, 'config.json')):
        if src.resolve() != (a.job / name).resolve():
            shutil.copyfile(src, a.job / name)
    planned, skipped, available = [], {}, {}
    opener = build_opener()
    root = a.video_root.resolve()
    for row in rows(a.videos):
        video = row['video']
        if row.get('existing_analysis'):
            planned.append(row)
            continue
        if video not in skipped and video not in available:
            local = a.videos.resolve().parent / row.get('local_video', video)
            dest = (root / video_key(video, row['source'])).resolve()
            if local.is_file() and verified(local, row):
                available[video] = str(local.resolve())
            elif verified(dest, row):
                available[video] = str(dest)
            else:
                url = row.get('download_url', '')
                if row['source'] != 'hubego-100k' and url.startswith('https://huggingface.co/') and row.get('sha256') and row.get('bytes'):
                    dest.relative_to(root)
                    try:
                        download(opener, url, dest, row)
                        available[video] = str(dest)
                    except (URLError, TimeoutError, ConnectionError, IncompleteRead, ValueError) as e:
                        skipped[video] = str(e)
                else:
                    skipped[video] = 'no verified local file or anonymous download with SHA-256'
        if video in available:
            planned.append(dict(row, local_video=available[video]))
    report = [dict(video=video, reason=reason) for video, reason in skipped.items()]
    for name, records in (('videos.jsonl', planned), ('skipped.jsonl', report)):
        with (a.job / name).open('w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(planned)} windows ready, {len(skipped)} recordings skipped')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
