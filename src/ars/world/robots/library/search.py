"""Name search and content-addressed thumbnails for local robot libraries."""
import json
from pathlib import Path
import subprocess
import sys
from ars.world.assets.sources import digest
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.model import fingerprint


def thumbnail(entry, cache):
    entry, cache = Path(entry).resolve(), Path(cache).resolve()
    identity = {p.relative_to(entry.parent).as_posix(): digest(p)
                for p in sorted(entry.parent.rglob('*')) if p.is_file()}
    key = fingerprint({'files': identity, 'entry': entry.name, 'renderer': 'robot-thumbnail-2'})
    target = cache / 'robot-thumbnails' / (key + '.png')
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-m', 'ars', 'robots', 'thumbnail', str(entry), str(target)],
                       check=True, capture_output=True, text=True)
    return str(target)


def search(name, source_root, packs_root, cache_root):
    rows = []
    query = name.casefold().replace('-', '_')
    for folder in sorted(Path(source_root).iterdir()):
        if folder.is_dir() and query in folder.name.casefold().replace('-', '_'):
            for entry in sorted(folder.glob('*.xml')):
                if entry.stem.startswith('scene'): continue
                rows.append({'name': folder.name, 'library': 'menagerie', 'entry': str(entry.resolve()),
                             'thumbnail': thumbnail(entry, cache_root)})
    for manifest in sorted(p.with_name('manifest.json') for p in Path(packs_root).rglob('part.json') if p.with_name('manifest.json').is_file() and not p.with_name('sensor.json').is_file()):
        pack = json.loads(manifest.read_text(encoding="utf-8"))
        if query not in pack['id'].casefold().replace('-', '_'): continue
        root = pack_source_root(manifest, pack['source'], menagerie=source_root)
        entry = root / pack['entry']
        rows.append({'name': pack['id'], 'library': 'ars', 'manifest': str(manifest.resolve()),
                     'entry': str(entry.resolve()), 'thumbnail': thumbnail(entry, cache_root)})
    return {'tags': ['structure'], 'candidates': rows}
