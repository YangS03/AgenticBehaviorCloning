"""Install archives of the public ARS asset library (Hugging Face dataset, no login) as the local asset library:
download (resumable), SHA-256 check, unpack, catalogue index with absolute paths, `asset_library` setting.

Layout: <library>/<source>/... (the archives), catalogue/index.json, catalogue/installed.json ({source: archive SHA-256}),
LICENSES/ and ATTRIBUTION.md. Setting: ars.base.records.library_files."""
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request
import zipfile

from ars.base.records import library_files
from ars.base.records.library_files import LibraryError, file_sha

DATASET = 'https://huggingface.co/datasets/ShuaiYang03/Assets_3d'
BASE = DATASET + '/resolve/main/'
# source: (attribution as in the dataset's ATTRIBUTION.md, holds non-commercial assets)
SOURCES = {'simready': ('NVIDIA', False), 'usdcraft': ('NVIDIA', False), 'artvip': ('X-Humanoid ArtVIP team', False),
           'geniesim': ('AgiBot World Genie Sim Assets', True),
           'robowild': ('xlangai/RoboWild (assets from X-Humanoid ArtVIP)', True)}
DEFAULT_SOURCES = tuple(name for name, (_, non_commercial) in SOURCES.items() if not non_commercial)
# Index fields that describe the dataset itself or the library's own collision refit.
DATASET_FIELDS = ('zip', 'refit', 'path')
STALLS = 5  # downloads in a row that end without a new byte
TIMEOUT = 60


def say(text):
    print(text, file=sys.stderr, flush=True)


def _open(name, start=0):
    headers = {'User-Agent': 'ars-asset-library'}
    if start:
        headers['Range'] = f'bytes={start}-'
    return urllib.request.urlopen(urllib.request.Request(BASE + name, headers=headers), timeout=TIMEOUT)


def _size(name):
    with _open(name) as reply:
        return int(reply.headers['Content-Length'])


def download(name, sha, folder):
    """The dataset file `name` in `folder`, checked against `sha`; a partial download continues where it stopped."""
    target = folder / f'{sha[:16]}-{Path(name).name}'
    if target.is_file():
        return target
    part, stalls = target.with_name(target.name + '.part'), 0
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        start = part.stat().st_size if part.is_file() else 0
        error = None
        try:
            with _open(name, start) as reply:
                resumed = reply.status == 206
                total = int(reply.headers['Content-Length']) + (start if resumed else 0)
                done = start if resumed else 0
                shown = done
                with open(part, 'ab' if resumed else 'wb') as stream:
                    while chunk := reply.read(1 << 20):
                        stream.write(chunk)
                        done += len(chunk)
                        if done - shown >= 256 << 20:
                            shown = done
                            say(f'  {name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB')
            if done >= total:
                break
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # the partial file already has every byte
                break
            if exc.code < 500 and exc.code != 429:
                raise LibraryError(f'LIBRARY_DOWNLOAD: {name}: HTTP {exc.code}') from None
            error = exc
        except (OSError, http.client.HTTPException) as exc:
            error = exc
        stalls = 0 if part.is_file() and part.stat().st_size > start else stalls + 1
        if stalls >= STALLS:
            raise LibraryError(f'LIBRARY_DOWNLOAD: {name}: {error or "connection closed"}; run the same command again to continue')
    if file_sha(part) != sha:
        part.unlink()
        raise LibraryError(f'LIBRARY_SHA256: {name} differs from SHA256SUMS; the download was removed, run the command again')
    os.replace(part, target)
    return target


def _checksums():
    with _open('SHA256SUMS') as reply:
        lines = reply.read().decode('utf-8').splitlines()
    return {name: sha for sha, _, name in (line.partition('  ') for line in lines) if name}


def _unpack(archive, source, library, staging):
    """archive's <source>/ folder as <library>/<source>, in place only when complete."""
    fresh = staging / 'unpack' / source
    shutil.rmtree(fresh, ignore_errors=True)
    with zipfile.ZipFile(archive) as content:
        members = content.infolist()
        if any(not m.filename.startswith(source + '/') or '..' in m.filename.split('/') for m in members):
            raise LibraryError(f'LIBRARY_ARCHIVE: {archive.name} holds files outside {source}/')
        need, free = sum(m.file_size for m in members), shutil.disk_usage(library).free
        if need > free:
            raise LibraryError(f'LIBRARY_SPACE: {source} needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free in {library}')
        content.extractall(fresh)
    final = library / source
    if final.exists():
        old = staging / 'unpack' / (source + '.old')
        shutil.rmtree(old, ignore_errors=True)
        os.replace(final, old)
    os.replace(fresh / source, final)
    shutil.rmtree(staging / 'unpack')


def catalogue_row(row, library):
    """A dataset index record as a catalogue record: absolute paths, and the fields the dataset has no value for
    (its one picture per asset stands in for the six-view sheet)."""
    absolute = lambda path: (library / path).as_posix() if path else None
    return {**{k: v for k, v in row.items() if k not in DATASET_FIELDS},
            'outputs': {k: absolute(v) for k, v in row['outputs'].items()}, 'thumbnail': absolute(row.get('thumbnail')),
            'license_file': absolute(row.get('license_file')), 'attribution': row.get('attribution') or SOURCES[row['source']][0],
            'six_view_sheet': absolute(row.get('six_view_sheet') or row.get('thumbnail')), 'render_checks': row.get('render_checks') or {}}


def _write_json(path, value, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + '.new')
    staging.write_text(json.dumps(value, indent=indent, ensure_ascii=False), encoding='utf-8')
    if path.is_file():
        shutil.copymode(path, staging)
    os.replace(staging, path)


def _setting():
    """(file that holds the setting, its JSON, the current asset_library or None)."""
    named = os.environ.get(library_files.SETTING_ENV)
    if named:
        path = Path(named)
        value = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        return path, value, value or None
    from ars.base.contracts.env import dependency_environment
    path = dependency_environment()[0] / 'ars-env.json'
    value = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    return path, value, value.get('asset_library')


def _save_setting(library, wanted):
    """Point asset_library at the library; returns what was done, in words for the user."""
    path, value, current = _setting()
    if current == wanted:
        return f'asset_library in {path} already names this library'
    if os.environ.get(library_files.SETTING_ENV):
        _write_json(path, wanted, indent=2)
    elif path.is_file():
        _write_json(path, {**value, 'asset_library': wanted}, indent=2)
    elif wanted == library_files.DEFAULT:
        return 'default location, no setting needed'
    else:
        path = library / 'asset-library.json'
        _write_json(path, wanted, indent=2)
        return f'this environment has no ars-env.json: set {library_files.SETTING_ENV}={path}'
    return f'asset_library written to {path}'


def install(sources=None, to=None, *, yes=False, replace_setting=False):
    names = list(dict.fromkeys(sources or DEFAULT_SOURCES))
    if unknown := [n for n in names if n not in SOURCES]:
        raise LibraryError(f'unknown source {", ".join(unknown)}; the sources are {", ".join(SOURCES)}')
    _, _, current = _setting()
    own = current and not current.get('host') and (Path(current['root']) / 'catalogue/installed.json').is_file()
    library = Path(to or (current if own else library_files.DEFAULT)['root']).expanduser().resolve()
    index, record = library / 'catalogue/index.json', library / 'catalogue/installed.json'
    wanted = {'index': str(index), 'root': str(library)}
    if current and current != wanted and not replace_setting:
        raise LibraryError(f'asset_library already names {current.get("host", "")}{":" if current.get("host") else ""}{current["root"]}; '
                           'pass --replace-setting to point it at the new library')
    installed = json.loads(record.read_text(encoding='utf-8')) if record.is_file() else {}
    if index.exists() and not record.is_file():
        raise LibraryError(f'{library} holds another asset library; choose an empty directory with --to')
    if taken := [n for n in names if n not in installed and (library / n).exists()]:
        raise LibraryError(f'{library / taken[0]} exists and was not installed by this command; choose another directory with --to')

    sums = _checksums()
    todo = [n for n in names if installed.get(n) != sums[n + '.zip']]
    sizes = {n: _size(n + '.zip') for n in todo}
    say(f'Asset library {library}\nSource: {DATASET}')
    for name in names:
        size = f'{sizes[name] / 1e9:.2f} GB' if name in sizes else 'installed'
        say(f'  {name}: {size}' + (' (NON-COMMERCIAL licences, see ATTRIBUTION.md)' if SOURCES[name][1] else ''))
    if todo:
        say(f'  download {sum(sizes.values()) / 1e9:.2f} GB; the unpacked files need additional space')
    if todo and not sources and not yes:
        if not sys.stdin.isatty() or input('Install these sources? [y/N] ').strip().lower() not in ('y', 'yes'):
            raise LibraryError('nothing installed; pass --yes to install all sources above, or --source to choose')

    staging = library / '.install'
    if todo:
        rows = json.loads(download('index.json', sums['index.json'], staging).read_text(encoding='utf-8'))
        for name in ['ATTRIBUTION.md', *(n for n in sums if n.startswith('LICENSES/'))]:
            (library / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(download(name, sums[name], staging), library / name)
        for name in todo:
            say(f'{name}: downloading')
            archive = download(name + '.zip', sums[name + '.zip'], staging)
            say(f'{name}: checked, unpacking')
            _unpack(archive, name, library, staging)
            kept = json.loads(index.read_text(encoding='utf-8')) if index.is_file() else []
            _write_json(index, [r for r in kept if r['source'] != name]
                        + [catalogue_row(r, library) for r in rows if r['source'] == name])
            installed[name] = sums[name + '.zip']
            _write_json(record, installed, indent=2)
            archive.unlink()
        shutil.rmtree(staging)
    setting = _save_setting(library, wanted)
    say(setting)
    return dict(library=str(library), index=str(index), sources=sorted(installed), setting=setting,
                assets=len(json.loads(index.read_text(encoding='utf-8'))))
