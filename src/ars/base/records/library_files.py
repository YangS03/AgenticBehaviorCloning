"""Files of the self-built asset library: where it is, and its files read in place or copied over ssh into a local cache.
On the host that holds the library the files are read in place; elsewhere they come over ssh (read-only: `cat`,
`sha256sum`, `tar -c` on that host) into a local cache and are checked against the host's SHA-256 listing.

Setting `asset_library` = {index, root, host?, ssh?}: the JSON file ARS_ASSET_LIBRARY names, else the key in the
dependency environment's ars-env.json, else the asset catalogue under ~/.ars/assets. `root` holds every output path of the index;
`host` means index and root are paths on that host; `ssh` replaces the command prefix.

A data-layer reader: the asset records (ars.world.assets.library.records) and the sealed-scene references (ars.base.project.references)
both read library files through it."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import tarfile
import uuid

_ROOT = Path.home() / '.ars' / 'assets'
DEFAULT = {'index': str(_ROOT / 'catalogue' / 'index.json'), 'root': str(_ROOT)}
SSH = ('ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20')
SETTING_ENV = 'ARS_ASSET_LIBRARY'
LIST_TIMEOUT = 60
COPY_TIMEOUT = 900


class LibraryError(ValueError):
    """The record cannot be resolved or copied (unknown id, unusable status, host unreachable, SHA-256 mismatch)."""


def settings(environ=None):
    environ = os.environ if environ is None else environ
    if environ.get(SETTING_ENV):
        source = environ[SETTING_ENV]
        found = json.loads(Path(source).read_text(encoding='utf-8'))
    else:
        from ars.base.contracts.env import dependency_environment
        marker = dependency_environment()[0] / 'ars-env.json'
        found = json.loads(marker.read_text(encoding='utf-8')).get('asset_library') if marker.is_file() else None
        source = str(marker)
    found = found or dict(DEFAULT)
    absolute = lambda value: isinstance(value, str) and (PurePosixPath(value).is_absolute() or Path(value).is_absolute())
    ssh = found.get('ssh', [])
    if not (absolute(found.get('index')) and absolute(found.get('root'))) or not isinstance(found.get('host', ''), str) \
            or not (isinstance(ssh, list) and all(isinstance(a, str) for a in ssh)):
        raise LibraryError(f'asset_library in {source}: index and root are absolute paths, host a string, ssh a list of strings')
    return found


def cache_dir(config):
    from ars.base.records.artifacts import artifact_home, checked_root
    root = os.environ['ARS_CACHE_ROOT'] if os.environ.get('ARS_CACHE_ROOT') else artifact_home()['path'] / 'cache'
    return checked_root(root) / 'asset-library' / re.sub(r'[^A-Za-z0-9_.-]', '_', config['host'])


def remote(config, command, timeout):
    argv = [*(config.get('ssh') or SSH), config['host'], command]
    try:
        done = subprocess.run(argv, capture_output=True, timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LibraryError(f'LIBRARY_UNREACHABLE: {config["host"]}: {type(exc).__name__}; search online instead') from None
    if done.returncode:
        tail = done.stderr.decode('utf-8', 'replace').strip()[-400:]
        raise LibraryError(f'LIBRARY_UNREACHABLE: {config["host"]} exited {done.returncode}: {tail}; search online instead')
    return done.stdout


def _relative(config, path):
    root, path = PurePosixPath(config['root']), PurePosixPath(path)
    if '..' in path.parts or not path.is_relative_to(root) or path == root:
        raise LibraryError(f'LIBRARY_PATH: {path} is not under the library root {root}')
    return path.relative_to(root).as_posix()


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _listing(config, relatives):
    command = f'cd {shlex.quote(config["root"])} && find {" ".join(map(shlex.quote, relatives))} -type f -exec sha256sum -- {{}} +'
    hashes = {}
    for line in remote(config, command, LIST_TIMEOUT).decode('utf-8', 'replace').splitlines():
        sha, _, name = line.partition('  ')
        if not re.fullmatch(r'[0-9a-f]{64}', sha) or not name:
            raise LibraryError(f'LIBRARY_LISTING: unexpected sha256sum line {line[:120]!r}')
        hashes[PurePosixPath(name).as_posix()] = sha
    return hashes


def cached_file(config, path):
    """The local file for library file `path` without contacting a host: the file itself in a local library, else the
    cache copy fetch made; None when there is none. Callers check its SHA-256."""
    if not config.get('host'):
        resolved, root = Path(path).resolve(), Path(config['root']).resolve()
        return resolved if resolved.is_relative_to(root) and resolved.is_file() else None
    target = cache_dir(config) / 'files' / _relative(config, path)
    return target if target.is_file() else None


def fetch(config, paths):
    """{path: local Path} for library paths (files or directories). Remote paths go through the cache: the host's
    SHA-256 listing first, then one tar stream for the files the cache lacks, each checked against the listing."""
    if not config.get('host'):
        local = {}
        root = Path(config['root']).resolve()
        for path in paths:
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(root) or not resolved.exists():
                raise LibraryError(f'LIBRARY_PATH: {path} is missing or leaves the library root')
            local[path] = resolved
        return local
    relatives = {path: _relative(config, path) for path in paths}
    hashes = _listing(config, sorted(set(relatives.values())))
    if not all(any(name == rel or name.startswith(rel + '/') for name in hashes) for rel in relatives.values()):
        raise LibraryError(f'LIBRARY_PATH: {sorted(relatives.values())} not all found on {config["host"]}')
    files = cache_dir(config) / 'files'
    missing = [name for name, sha in hashes.items() if not (files / name).is_file() or file_sha(files / name) != sha]
    if missing:
        command = f'cd {shlex.quote(config["root"])} && tar -cf - -- {" ".join(map(shlex.quote, missing))}'
        stream = io.BytesIO(remote(config, command, COPY_TIMEOUT))
        staging = files.parent / f'.staging-{uuid.uuid4().hex}'
        staging.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(fileobj=stream, mode='r:') as archive:
                members = [m for m in archive.getmembers() if m.isfile()]
                if sorted(m.name for m in members) != sorted(missing):
                    raise LibraryError('LIBRARY_LISTING: the copied files differ from the host listing')
                archive.extractall(staging, members=members, filter='data')
            for name in missing:
                if file_sha(staging / name) != hashes[name]:
                    raise LibraryError(f'LIBRARY_SHA256: {name} differs from the SHA-256 on {config["host"]}; not used')
            for name in missing:
                (files / name).parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / name, files / name)
        except tarfile.TarError as exc:
            raise LibraryError(f'LIBRARY_LISTING: the copy from {config["host"]} is not a tar stream ({exc})') from None
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return {path: files / rel for path, rel in relatives.items()}
