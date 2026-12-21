"""Prepare a runtime that runs the checkout's current ARS source (stdlib only, Python >= 3.12).

    <dependency python> -I -B tools/launch/ars_runtime.py prepare --repo <checkout> --cache-root <dir>
        --role NAME=<dependency python> [--role NAME=...] [--extra-path NAME=<dir>]...
        [--require NAME=mod1,mod2]... [--optional NAME=mod1,mod2]... [--record <json>] [--launcher <label>]
        [--keep N] [--max-age-days D]

The source set mirrors the wheel layout (src/ars -> ars/, LICENSE -> ars/LICENSE) and includes uncommitted and untracked files. Each file is read once; the
digests are computed from those bytes and the snapshot <cache-root>/sources/<tree_sha256>/ is written from
the same bytes, so a snapshot is by construction exactly what its digest describes, even while other
agents keep editing the checkout. A running process keeps its snapshot; later edits only reach new
launches. Every role gets an overlay venv under <cache-root>/runtimes/<role>-<key>/ whose only site file
is ars_runtime.pth: the snapshot first, then the dependency interpreter's non-stdlib sys.path (ARS source
trees removed), then extra paths. The .pth holds path lines only, so import lines and patches of the
dependency environment never run. A new runtime is verified once before it is published; cache hits are
reused from their marker files without re-hashing or re-verification.

After a new snapshot is published, old snapshots (and their runtimes) are pruned when they are neither
among the --keep most recently used nor used within --max-age-days; see prune().

The JSON line also records which Warp kernel cache the launched ARS will use (kernel_cache; see
kernel_cache_record()): per-cache-root by default, or the machine-wide shared cache when the caller's
environment has ARS_SHARED_KERNEL_CACHE=1. Nothing about the cache is created or changed here.

Each role also records its dependency environment (environment): the ars-env.json marker that
tools/env/provision_env.py writes into a provisioned environment (name, lock SHA-256), whether that lock
matches the checkout's lock for this platform (REPO_LOCK: tools/env/main.lock.txt on Windows,
tools/env/main.linux.lock.txt on Linux; line-ending-normalised SHA-256), or null for an environment
without a marker. --optional modules are looked up with importlib.util.find_spec only (nothing is imported)
on the dependency and extra paths; the missing ones are listed in optional_missing and never fail the launch.

Stdout is exactly one JSON line (schema ars.launch-runtime.v1). Exit codes: 0 ok; 2 copying the source or
verifying a newly created runtime failed; 3 environment or dependency problem; 1 anything else.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import locale
import os
from pathlib import Path, PurePath
import re
import shutil
import subprocess
import sys
import time
import uuid

SCHEMA = 'ars.launch-runtime.v1'
SNAPSHOT_SCHEMA = 'ars.launch-runtime.snapshot.v1'
OVERLAY_SCHEMA = 'ars.launch-runtime.overlay.v1'
SNAPSHOT_GIT_SCHEMA = 'ars.launch-runtime.snapshot-git.v1'
TOOL_VERSION = 4  # Bump whenever snapshot layout, overlay layout, key or verification semantics change.
EXCLUDED_DIRS = frozenset({'__pycache__', 'node_modules', '.pytest_cache'})
EXCLUDED_SUFFIXES = ('.pyc', '.pyo')
LICENSES = (('LICENSE', 'ars/LICENSE'),)
DIRTY_SCOPE = ('src/ars', 'LICENSE')
EDITOR = 'ars/front/editor/web/'
PATCH_MODULES = ('ars_basket_contact_demo',)
PACKAGE_DIR_NAMES = ('site-packages', 'dist-packages')
DEFAULT_KEEP, DEFAULT_MAX_AGE_DAYS = 5, 7.
STALE_TMP_SECONDS = 86400.
SNAPSHOT_NAME = re.compile(r'^[0-9a-f]{64}$')
SENTINEL = 'ARS-RUNTIME-PROBE:'
QUERY_TIMEOUT, VENV_TIMEOUT, VERIFY_TIMEOUT = 120, 300, 600
ROLE_NAME = re.compile(r'^[A-Za-z][A-Za-z0-9_-]{0,31}$')
MODULE_NAME = re.compile(r'^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*$')
WINDOWS = os.name == 'nt'
# Opt-in shared Warp kernel cache; the same names and rules as ars.base.records.artifacts (cross-checked by tests).
SHARED_KERNEL_CACHE_ENV, KERNEL_CACHE_ROOT_ENV = 'ARS_SHARED_KERNEL_CACHE', 'ARS_KERNEL_CACHE_ROOT'
DIST_INFO = re.compile(r'^(?P<name>[^-]+)-(?P<version>[^-]+)\.dist-info$', re.IGNORECASE)
# Provisioned dependency environments (tools/env/provision_env.py): marker file and this platform's repository lock
# (provision_env.py PLATFORMS; tests check that the names agree).
ENV_MARKER = 'ars-env.json'
REPO_LOCK = 'tools/env/main.linux.lock.txt' if sys.platform.startswith('linux') else 'tools/env/main.lock.txt'

# Test hook: called as _SYNC_HOOK(temporary_snapshot_dir) after the copy and before it is published.
_SYNC_HOOK = None


class Failure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _sync_failure(message):
    return Failure(2, message)


def _environment_failure(message):
    return Failure(3, message)


def _usage_failure(message):
    return Failure(1, message)


class SourceChanged(Failure):
    def __init__(self, message):
        super().__init__(2, message)


def _utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _norm(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _inside(path, root):
    path, root = Path(path), Path(root)
    return path == root or root in path.parents


# ---------------------------------------------------------------- source set and digests

def _walk(root, prefix, mapping):
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
        for name in sorted(files):
            if name.endswith(EXCLUDED_SUFFIXES):
                continue
            path = Path(directory, name)
            _add(mapping, prefix + path.relative_to(root).as_posix(), path)


def _add(mapping, relative, path):
    key = relative.casefold() if WINDOWS else relative
    if key in mapping['_keys']:
        raise _sync_failure('source set maps two files to ' + relative)
    mapping['_keys'].add(key)
    mapping[relative] = path


def source_files(repo):
    """Return {snapshot-relative posix path: source path}, mirroring the wheel layout."""
    repo = Path(repo)
    mapping = {'_keys': set()}
    _walk(repo/'src'/'ars', 'ars/', mapping)
    for source, target in LICENSES:
        if (repo/source).is_file():
            _add(mapping, target, repo/source)
    del mapping['_keys']
    return mapping


def snapshot_files(snapshot):
    """Return the mapped file set of an existing snapshot directory (the one containing ars/)."""
    mapping = {'_keys': set()}
    _walk(Path(snapshot)/'ars', 'ars/', mapping)
    del mapping['_keys']
    return mapping


def read_files(mapping):
    try:
        return {relative: mapping[relative].read_bytes() for relative in sorted(mapping)}
    except OSError as error:
        raise SourceChanged('source file disappeared or became unreadable while reading: ' + str(error)) from None


def tree_digest(contents):
    digest = hashlib.sha256()
    for relative in sorted(contents):
        digest.update(relative.encode())
        digest.update(b'\0')
        digest.update(contents[relative])
        digest.update(b'\0')
    return digest.hexdigest()


def _is_python_file(name):
    # pathlib's rglob('*.py') is case-insensitive on Windows.
    return name.lower().endswith('.py') if WINDOWS else name.endswith('.py')


def package_digest(contents):
    """The value ars.app.runtime.session.process.package_digest() returns when run inside the snapshot (or wheel)."""
    names = [relative[len('ars/'):] for relative in contents
             if relative.startswith('ars/') and _is_python_file(relative.rsplit('/', 1)[-1])]
    digest = hashlib.sha256()
    for name in sorted(names, key=PurePath):
        digest.update(PurePath(name).as_posix().encode())
        digest.update(b'\0')
        digest.update(contents['ars/'+name])
    return digest.hexdigest()


def frontend_digest(contents):
    return tree_digest({k[len(EDITOR):]: v for k, v in contents.items() if k.startswith(EDITOR)})


def source_identity(contents):
    return {'tree_sha256': tree_digest(contents), 'package_digest': package_digest(contents),
            'frontend_sha256': frontend_digest(contents),
            'app_js_sha256': hashlib.sha256(contents[EDITOR+'app.js']).hexdigest(),
            'file_count': len(contents)}


def checkout_identity(repo):
    """Current identity of a checkout's mapped source set (used by entry points to cross-check)."""
    return source_identity(read_files(source_files(repo)))


# ---------------------------------------------------------------- snapshot

def _publish(temporary, final):
    """Atomically rename temporary to final. False when another process created final first."""
    for attempt in range(5):
        try:
            os.rename(temporary, final)
            return True
        except OSError as error:
            if final.exists():
                return False
            last = error
            time.sleep(.2*(attempt+1))
    raise _sync_failure(f'could not move {temporary} to {final}: {last}')


def record_git(snapshot, git):
    """git.json: the Git HEAD of a snapshot taken from a clean checkout (no dirty path in DIRTY_SCOPE), written once
    per snapshot; a sealed scene names the ARS code by it (ars.base.project.bundle._code_link). A dirty or unknown
    checkout records nothing."""
    path = Path(snapshot)/'git.json'
    if not git['head'] or git['dirty_paths'] != [] or path.is_file():
        return
    temporary = path.with_name('git.json.'+uuid.uuid4().hex[:8]+'.tmp')
    try:
        temporary.write_text(json.dumps({'schema': SNAPSHOT_GIT_SCHEMA, 'head': git['head']})+'\n', encoding='utf-8')
        os.replace(temporary, path)
    except OSError:
        pass  # evidence only: a seal from this snapshot then refuses


def _move_aside(path):
    """Move an incomplete cache entry out of the way; stale .tmp-* entries are pruned later."""
    try:
        os.rename(path, path.with_name('.tmp-'+uuid.uuid4().hex))
    except OSError as error:
        raise _sync_failure(f'incomplete cache entry {path} could not be replaced: {error}') from None


def _snapshot_complete(directory):
    return (directory/'identity.json').is_file() and (directory/'ars'/'__init__.py').is_file()


def _touch(directory):
    try:
        marker = directory/'last-used'
        marker.touch()
        os.utime(marker)
    except OSError:
        pass


def _write_snapshot(directory, contents, identity):
    for relative, data in contents.items():
        path = directory/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (directory/'last-used').touch()
    record = {'schema': SNAPSHOT_SCHEMA, 'tool_version': TOOL_VERSION, **identity, 'created_utc': _utc_now()}
    # identity.json is the completeness marker, so it is written last.
    (directory/'identity.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')


def sync_source(repo, cache):
    """Return (identity, snapshot dir, reused). The snapshot is written from the bytes that were hashed."""
    sources = cache/'sources'
    sources.mkdir(parents=True, exist_ok=True)
    contents = read_files(source_files(repo))
    if 'ars/__init__.py' not in contents or EDITOR+'app.js' not in contents:
        raise _sync_failure('src/ars/__init__.py or src/ars/front/editor/web/app.js disappeared while reading')
    identity = source_identity(contents)
    final = sources/identity['tree_sha256']
    if _snapshot_complete(final):
        _touch(final)
        return identity, final, True
    if final.exists():
        _move_aside(final)
    temporary = sources/('.tmp-'+uuid.uuid4().hex)
    try:
        temporary.mkdir()
        _write_snapshot(temporary, contents, identity)
        if _SYNC_HOOK is not None:
            _SYNC_HOOK(temporary)
        if _publish(temporary, final):
            return identity, final, False
        if _snapshot_complete(final):
            _touch(final)
            return identity, final, True
        raise _sync_failure('a concurrently created snapshot is incomplete: '+str(final))
    except OSError as error:
        raise _sync_failure(f'snapshot copy failed: {error}') from None
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _last_used(directory):
    for name in ('last-used', 'identity.json'):
        try:
            return (directory/name).stat().st_mtime
        except OSError:
            pass
    try:
        return directory.stat().st_mtime
    except OSError:
        return 0.


def _running(runtime):
    """True when the runtime's interpreter is running: Windows refuses write access to a running image.

    Elsewhere a running interpreter cannot be detected; --keep and --max-age-days are the protection there.
    """
    if not WINDOWS:
        return False
    try:
        with open(runtime/'Scripts'/'python.exe', 'r+b'):
            return False
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _remove(path):
    """Delete a cache entry: rename it away atomically first, then delete what can be deleted."""
    doomed = path.with_name('.tmp-'+uuid.uuid4().hex)
    try:
        os.rename(path, doomed)
    except OSError:
        return False
    shutil.rmtree(doomed, ignore_errors=True)
    return True


def prune(cache, current, keep=DEFAULT_KEEP, max_age_days=DEFAULT_MAX_AGE_DAYS, now=None):
    """Remove old snapshots and their runtimes; return (removed snapshot names, number of failures).

    A snapshot is removed only when it is not the current one, not among the `keep` most recently used and
    unused for more than `max_age_days` days. Its runtimes are removed first; when one is running or cannot
    be removed, the snapshot is kept. Incomplete runtimes and .tmp-* entries older than a day are
    removed too. Failures are skipped.
    """
    now = time.time() if now is None else now
    sources, runtimes = cache/'sources', cache/'runtimes'
    snapshots = sorted(((_last_used(p), p) for p in sources.iterdir() if p.is_dir() and SNAPSHOT_NAME.match(p.name)),
                       key=lambda item: item[0], reverse=True)
    protected = {p.name for _, p in snapshots[:keep]} | {current}
    doomed = {p.name: p for used, p in snapshots
              if p.name not in protected and now - used > max_age_days*86400.}
    by_snapshot, stale = {}, []
    for entry in (runtimes.iterdir() if runtimes.is_dir() else ()):
        if not entry.is_dir():
            continue
        if entry.name.startswith('.tmp-'):
            stale.append(entry)
            continue
        try:
            tree = json.loads((entry/'runtime.json').read_text(encoding='utf-8'))['tree_sha256']
        except (OSError, ValueError, KeyError, TypeError):
            stale.append(entry)  # incomplete runtime: removed once it is older than a day
            continue
        by_snapshot.setdefault(tree, []).append(entry)
    removed, failures = [], 0
    for name, snapshot in doomed.items():
        owned = by_snapshot.get(name, ())
        if any(_running(entry) for entry in owned):
            failures += 1  # a process still runs from this snapshot
            continue
        results = [_remove(entry) for entry in owned]
        failures += results.count(False)
        if all(results) and _remove(snapshot):
            removed.append(name)
        elif all(results):
            failures += 1
    stale += [p for p in sources.iterdir() if p.is_dir() and p.name.startswith('.tmp-')]
    for entry in stale:
        try:
            old = now - entry.stat().st_mtime > STALE_TMP_SECONDS
        except OSError:
            continue
        if old:
            shutil.rmtree(entry, ignore_errors=True)
            failures += entry.exists()
    return removed, failures


# ---------------------------------------------------------------- dependency interpreters and overlays

QUERY = r'''
import glob, json, os, site, sys, sysconfig
def n(p):
    return os.path.normcase(os.path.abspath(p))
paths = sysconfig.get_paths()
skip = {n(p) for p in (paths.get('stdlib'), paths.get('platstdlib'), sys.prefix, sys.base_prefix,
                       sys.exec_prefix, sys.base_exec_prefix, os.path.join(sys.base_exec_prefix, 'DLLs'),
                       os.path.join(paths.get('platstdlib') or '', 'lib-dynload')) if p}
entries = []
for p in sys.path:
    if not p:
        continue
    a = os.path.abspath(p)
    base = os.path.basename(a).lower()
    if n(a) in skip or (base.startswith('python') and base.endswith('.zip')):
        continue
    entries.append(a)
pth = []
for d in site.getsitepackages():
    for f in sorted(glob.glob(os.path.join(glob.escape(d), '*.pth'))):
        try:
            with open(f, 'rb') as h:
                lines = h.read().decode('utf-8', 'replace').splitlines()
        except OSError:
            continue
        if any(l.startswith(('import ', 'import\t')) for l in lines):
            pth.append(f)
print(%r + json.dumps({'version': list(sys.version_info[:3]), 'executable': sys.executable,
                       'paths': entries, 'skipped_pth_imports': pth}))
''' % SENTINEL

VERIFY = r'''
import importlib, json, os, sys
cfg = json.loads(sys.argv[1])
def n(p):
    return os.path.normcase(os.path.abspath(p))
snapshot = n(cfg['snapshot'])
def inside(p, root):
    p = n(p)
    return p == root or p.startswith(root.rstrip(os.sep) + os.sep)
out = {'version': list(sys.version_info[:3]), 'executable': sys.executable, 'sys_path': sys.path}
try:
    import ars
    out['ars_file'] = ars.__file__
    from ars.app.runtime.session.process import package_digest
    out['package_digest'] = package_digest()
except BaseException as e:
    out['ars_error'] = type(e).__name__ + ': ' + str(e)
failed = {}
for name in cfg['require']:
    try:
        importlib.import_module(name)
    except BaseException as e:
        failed[name] = type(e).__name__ + ': ' + str(e)
out['require_failed'] = failed
out['patches_loaded'] = [m for m in cfg['patches'] if m in sys.modules]
out['foreign_ars'] = sorted(k for k, m in list(sys.modules.items())
                            if (k == 'ars' or k.startswith('ars.')) and getattr(m, '__file__', None)
                            and not inside(m.__file__, snapshot))
hooks = {}
for k in ('sitecustomize', 'usercustomize'):
    f = getattr(sys.modules.get(k), '__file__', None)
    if f and any(inside(f, n(d)) for d in cfg['foreign']):
        hooks[k] = f
out['foreign_hooks'] = hooks
print(%r + json.dumps(out))
''' % SENTINEL


def _child_env():
    env = dict(os.environ)
    env.pop('__PYVENV_LAUNCHER__', None)  # a venv redirector variable must not leak into other interpreters
    return env


def _probe(command, timeout, what):
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, env=_child_env(),
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        return None, f'{what} could not run: {error}'
    text = done.stdout.decode('utf-8', 'replace')
    for line in reversed(text.splitlines()):
        if line.startswith(SENTINEL):
            try:
                return json.loads(line[len(SENTINEL):]), None
            except ValueError:
                break
    tail = (done.stderr.decode('utf-8', 'replace').strip().splitlines() or ['no output'])[-1]
    return None, f'{what} failed (exit {done.returncode}): {tail}'


def _is_source_tree(path):
    return (Path(path)/'ars'/'__init__.py').is_file() and Path(path).name.lower() not in PACKAGE_DIR_NAMES


def split_dependency_paths(entries):
    """Return (kept, dropped): ARS source trees/snapshots are dropped, missing entries and duplicates skipped."""
    kept, dropped, seen = [], [], set()
    for entry in entries:
        key = _norm(entry)
        if key in seen or not os.path.exists(entry):
            continue
        seen.add(key)
        (dropped if _is_source_tree(entry) else kept).append(entry)
    return kept, dropped


def dependency_packages(paths):
    """Installed distributions (dist-info name and version) on the dependency paths.

    An in-place dependency upgrade keeps every path unchanged, so the overlay key must also cover what
    is installed there; otherwise a runtime verified against the old packages would be reused."""
    found = set()
    for entry in paths:
        directory = Path(entry)
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if child.suffix == '.dist-info' and child.is_dir():
                found.add(child.name.casefold() if WINDOWS else child.name)
    return sorted(found)


def lock_digest(path):
    """SHA-256 of a lock file with CRLF normalised to LF (provision_env.py lock_digest), or None."""
    try:
        return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    except OSError:
        return None


def environment_record(python, repo_lock):
    """The provisioned environment a dependency python belongs to (its ars-env.json), or None."""
    scripts = Path(python).parent
    if scripts.name.lower() not in ('scripts', 'bin') or not (scripts.parent/'pyvenv.cfg').is_file():
        return None
    marker = scripts.parent/ENV_MARKER
    try:
        data = json.loads(marker.read_text(encoding='utf-8'))
        lock = data.get('lock') or {}
        return {'name': data.get('name'), 'marker': str(marker), 'lock_sha256': lock.get('sha256'),
                'matches_repo_lock': None if repo_lock is None else lock.get('sha256') == repo_lock,
                'created_utc': data.get('created_utc'), 'python_version': (data.get('python') or {}).get('version')}
    except (OSError, ValueError, AttributeError):
        return None


def optional_missing(modules, paths):
    """Modules not found on the role's paths (find_spec only; nothing is imported)."""
    from importlib.machinery import PathFinder
    return [m for m in modules if PathFinder.find_spec(m, list(paths)) is None]


def query_dependency(name, python):
    path = Path(python)
    if not path.is_absolute():
        raise _environment_failure(f'role {name}: dependency python must be an absolute path: {python}')
    if not path.is_file():
        raise _environment_failure(f'role {name}: dependency python not found: {python}')
    info, error = _probe([str(path), '-I', '-B', '-c', QUERY], QUERY_TIMEOUT, f'role {name}: dependency python')
    if error:
        raise _environment_failure(error)
    if tuple(info['version']) < (3, 12):
        raise _environment_failure(f'role {name}: Python >= 3.12 required, {python} is '
                                   + '.'.join(map(str, info['version'])))
    kept, dropped = split_dependency_paths(info['paths'])
    return {'python': str(path), 'resolved': str(path.resolve()), 'version': info['version'],
            'paths': kept, 'dropped': dropped, 'skipped_pth_imports': info['skipped_pth_imports'],
            'packages': dependency_packages(kept)}


def _overlay_layout(directory, version):
    if WINDOWS:
        return directory/'Scripts'/'python.exe', directory/'Lib'/'site-packages'
    return directory/'bin'/'python', directory/'lib'/f'python{version[0]}.{version[1]}'/'site-packages'


def _pth_bytes(lines, version):
    for line in lines:
        if not os.path.isabs(line) or '\n' in line or '\r' in line:
            raise _environment_failure('runtime path is not a plain absolute path: '+repr(line))
    text = ''.join(line+'\n' for line in lines)
    # site.py reads .pth files with the locale encoding up to 3.12 and UTF-8 first from 3.13.
    encoding = 'utf-8' if tuple(version[:2]) >= (3, 13) else locale.getencoding()
    try:
        return text.encode(encoding)
    except UnicodeEncodeError:
        raise _environment_failure(f'runtime paths cannot be written in the {encoding} .pth encoding') from None


def _runtime_complete(directory, version):
    return (directory/'runtime.json').is_file() and _overlay_layout(directory, version)[0].is_file()


def prepare_overlay(cache, name, dependency, extra, require, identity, snapshot):
    """Return (runtime dir, reused). A new runtime is verified before it is published."""
    lines = [str(snapshot), *dependency['paths'], *extra]
    key_source = json.dumps([dependency['resolved'], dependency['paths'], dependency['packages'], extra, sorted(require),
                             identity['tree_sha256'], TOOL_VERSION], separators=(',', ':'))
    key = hashlib.sha256(key_source.encode()).hexdigest()[:24]
    runtimes = cache/'runtimes'
    runtimes.mkdir(parents=True, exist_ok=True)
    final = runtimes/f'{name}-{key}'
    if _runtime_complete(final, dependency['version']):
        return final, True
    pth = _pth_bytes(lines, dependency['version'])
    record = {'schema': OVERLAY_SCHEMA, 'tool_version': TOOL_VERSION, 'key': key, 'role': name,
              'dependency_python': dependency['python'], 'dependency_python_resolved': dependency['resolved'],
              'dependency_paths': dependency['paths'], 'dependency_packages': dependency['packages'],
              'extra_paths': extra, 'dropped_paths': dependency['dropped'],
              'skipped_pth_imports': dependency['skipped_pth_imports'], 'verified_modules': require,
              'python_version': dependency['version'], 'tree_sha256': identity['tree_sha256'],
              'snapshot': str(snapshot), 'pth_sha256': hashlib.sha256(pth).hexdigest()}
    if final.exists():
        _move_aside(final)
    temporary = runtimes/('.tmp-'+uuid.uuid4().hex)
    try:
        try:
            done = subprocess.run([dependency['python'], '-I', '-B', '-m', 'venv', '--without-pip', str(temporary)],
                                  capture_output=True, timeout=VENV_TIMEOUT, env=_child_env(),
                                  stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as error:
            raise _environment_failure(f'role {name}: venv creation could not run: {error}') from None
        if done.returncode:
            tail = (done.stderr.decode('utf-8', 'replace').strip().splitlines() or ['no output'])[-1]
            raise _environment_failure(f'role {name}: venv creation failed (exit {done.returncode}): {tail}')
        python, site_dir = _overlay_layout(temporary, dependency['version'])
        if not python.is_file():
            raise _environment_failure(f'role {name}: venv has no interpreter at {python}')
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir/'ars_runtime.pth').write_bytes(pth)
        code, message = verify_overlay(name, python, dependency, extra, require, identity, snapshot)
        if code:
            raise Failure(code, message)
        # runtime.json is the completeness marker, so it is written last.
        (temporary/'runtime.json').write_text(json.dumps({**record, 'created_utc': _utc_now()}, indent=2)+'\n',
                                              encoding='utf-8')
        if _publish(temporary, final):
            return final, False
        if _runtime_complete(final, dependency['version']):
            return final, True
        raise _sync_failure(f'a concurrently created runtime is incomplete: {final}')
    except OSError as error:
        raise _sync_failure(f'role {name}: runtime creation failed: {error}') from None
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def verify_overlay(name, python, dependency, extra, require, identity, snapshot):
    config = {'snapshot': str(snapshot), 'require': require, 'patches': list(PATCH_MODULES),
              'foreign': [*dependency['paths'], *extra]}
    out, error = _probe([str(python), '-I', '-B', '-c', VERIFY, json.dumps(config)], VERIFY_TIMEOUT,
                        f'role {name}: runtime python {python}')
    if error:
        return 2, error
    if out['version'] != dependency['version']:
        return 2, f'role {name}: runtime python version {out["version"]} differs from {dependency["version"]}'
    if 'ars_error' in out:
        return 2, f'role {name}: ars import from the snapshot failed: {out["ars_error"]}'
    if not out.get('ars_file') or not _inside(Path(out['ars_file']).resolve(), snapshot.resolve()):
        return 2, f'role {name}: ars imported from {out.get("ars_file")} instead of snapshot {snapshot}'
    if out['package_digest'] != identity['package_digest']:
        return 2, f'role {name}: package digest {out["package_digest"]} != {identity["package_digest"]}'
    if out['foreign_ars']:
        return 2, f'role {name}: ars modules loaded outside the snapshot: {", ".join(out["foreign_ars"][:5])}'
    if out['require_failed']:
        module, reason = next(iter(out['require_failed'].items()))
        return 3, f'role {name}: required module {module} does not import: {reason}'
    if out['patches_loaded']:
        return 3, f'role {name}: dependency environment auto-loaded {", ".join(out["patches_loaded"])}'
    if out['foreign_hooks']:
        return 3, f'role {name}: dependency environment injects {", ".join(sorted(out["foreign_hooks"]))}'
    return 0, None


# ---------------------------------------------------------------- kernel cache record

def artifact_home(environ):
    """Mirrors ars.base.records.artifacts.artifact_home: this checkout's artifact root (artifact_root.py, which reads
    ARS_ARTIFACT_ROOT first), else the per-user legacy home <LOCALAPPDATA>/AgenticReal2Sim."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('ars_artifact_root', Path(__file__).resolve().parent/'artifact_root.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        return Path(module.resolve(environ=environ)['path'])
    except (LookupError, OSError, ValueError):
        return Path(environ.get('LOCALAPPDATA', Path.home()/'.local/share'))/'AgenticReal2Sim'


def kernel_cache_record(environ, dependencies):
    """Return ({mode, env, root}, {role: shared kernel cache dir}) for the launch record.

    Mirrors ars.base.records.artifacts: ARS_SHARED_KERNEL_CACHE=1 selects <root>/warp-<warp>_newton-<newton> with root
    ARS_KERNEL_CACHE_ROOT or <artifact root>/kernel-cache (artifact_home); unset, empty or 0 keeps
    <cache-root>/warp. Versions come from each role's *.dist-info names; a role without warp-lang and
    newton gets no directory. An invalid switch value or root fails here, before anything is launched."""
    value = environ.get(SHARED_KERNEL_CACHE_ENV, '')
    if value not in ('', '0', '1'):
        raise _usage_failure(f'{SHARED_KERNEL_CACHE_ENV} must be 1 (on) or 0/unset (off), got {value!r}')
    if value != '1':
        return {'mode': 'per-cache-root', 'env': value or None, 'root': None}, {}
    root = Path(environ.get(KERNEL_CACHE_ROOT_ENV) or artifact_home(environ)/'kernel-cache').expanduser()
    if not root.is_absolute():
        raise _usage_failure(f'{KERNEL_CACHE_ROOT_ENV} must be an absolute path: {root}')
    root = root.resolve()
    for parent in (root, *root.parents):
        if (parent/'.git').exists() or (parent/'pyproject.toml').exists():
            raise _usage_failure(f'the shared kernel cache cannot be inside a source checkout: {root}')
    directories = {}
    for name, dependency in dependencies.items():
        versions = {}
        for entry in dependency['packages']:
            match = DIST_INFO.match(entry)
            if match:
                versions[match['name'].lower().replace('-', '_')] = match['version']
        if 'warp_lang' in versions and 'newton' in versions:
            directories[name] = str(root/f"warp-{versions['warp_lang']}_newton-{versions['newton']}")
    return {'mode': 'shared', 'env': value, 'root': str(root)}, directories


# ---------------------------------------------------------------- git identity

def git_identity(repo):
    base = ['git', '-c', 'safe.directory='+repo.as_posix(), '-C', str(repo)]
    try:
        head = subprocess.run(base+['rev-parse', 'HEAD'], capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        status = subprocess.run(base+['status', '--porcelain=v1', '-z', '--untracked-files=all', '--', *DIRTY_SCOPE],
                                capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return {'head': None, 'dirty_paths': None}
    text = head.stdout.decode('ascii', 'replace').strip()
    sha = text if head.returncode == 0 and re.fullmatch(r'[0-9a-f]{40}', text) else None
    if status.returncode:
        return {'head': sha, 'dirty_paths': None}
    tokens = status.stdout.decode('utf-8', 'replace').split('\0')
    dirty, index = set(), 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if len(token) < 4:
            continue
        dirty.add(token[3:])
        if token[0] in 'RC':
            index += 1  # skip the original path of a rename/copy
    return {'head': sha, 'dirty_paths': sorted(dirty)}


# ---------------------------------------------------------------- command line

class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _usage_failure(message)


def _pairs(values, option):
    result = []
    for value in values or ():
        name, sep, rest = value.partition('=')
        if not sep or not rest:
            raise _usage_failure(f'{option} expects NAME=VALUE, got {value!r}')
        result.append((name, rest))
    return result


def parse(argv):
    parser = _Parser(prog='ars_runtime.py', description='Prepare runtimes that run the current ARS checkout.')
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='sync the source snapshot and per-role overlay runtimes')
    prepare.add_argument('--repo', required=True)
    prepare.add_argument('--cache-root', required=True)
    prepare.add_argument('--role', action='append', required=True, metavar='NAME=PYTHON')
    prepare.add_argument('--extra-path', action='append', metavar='NAME=DIR')
    prepare.add_argument('--require', action='append', metavar='NAME=MOD[,MOD]')
    prepare.add_argument('--optional', action='append', metavar='NAME=MOD[,MOD]',
                         help='report (never fail on) modules missing from the role, e.g. worker=gs_nyx,torch')
    prepare.add_argument('--record')
    prepare.add_argument('--launcher')
    prepare.add_argument('--keep', type=int, default=DEFAULT_KEEP, metavar='N',
                         help='always keep the N most recently used snapshots (default %(default)s)')
    prepare.add_argument('--max-age-days', type=float, default=DEFAULT_MAX_AGE_DAYS, metavar='D',
                         help='always keep snapshots used within D days (default %(default)s)')
    args = parser.parse_args(argv)
    if args.keep < 0 or not args.max_age_days >= 0:
        parser.error('--keep and --max-age-days must be nonnegative')
    return args


def _modules(values, option, roles):
    result = {name: [] for name in roles}
    for name, modules in _pairs(values, option):
        if name not in roles:
            raise _usage_failure(f'{option} names unknown role {name}')
        for module in filter(None, (m.strip() for m in modules.split(','))):
            if not MODULE_NAME.match(module):
                raise _usage_failure(f'invalid module name {module!r}')
            if module not in result[name]:
                result[name].append(module)
    return result


def prepare(args):
    if sys.version_info < (3, 12):
        raise _environment_failure('ars_runtime.py needs Python >= 3.12')
    repo = Path(args.repo).resolve()
    if not (repo/'src'/'ars'/'__init__.py').is_file() or not (repo/'src'/'ars'/'front'/'editor'/'web'/'app.js').is_file():
        raise _usage_failure(f'not an ARS checkout (src/ars/__init__.py, src/ars/front/editor/web/app.js): {repo}')
    cache = Path(args.cache_root).resolve()
    if _inside(cache, repo):
        raise _usage_failure(f'--cache-root must be outside the checkout: {cache}')
    record = Path(args.record).resolve() if args.record else None
    if record is not None and _inside(record, repo):
        raise _usage_failure(f'--record must be outside the checkout: {record}')
    roles = {}
    for name, python in _pairs(args.role, '--role'):
        if not ROLE_NAME.match(name):
            raise _usage_failure(f'invalid role name {name!r}')
        if name in roles:
            raise _usage_failure(f'role {name} given twice')
        roles[name] = python
    extras = {name: [] for name in roles}
    for name, directory in _pairs(args.extra_path, '--extra-path'):
        if name not in roles:
            raise _usage_failure(f'--extra-path names unknown role {name}')
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            raise _environment_failure(f'role {name}: extra path is not an existing absolute directory: {directory}')
        extras[name].append(str(path.resolve()))
    requires = _modules(args.require, '--require', roles)
    optionals = _modules(args.optional, '--optional', roles)
    with ThreadPoolExecutor(max_workers=len(roles)) as pool:
        futures = {name: pool.submit(query_dependency, name, python) for name, python in roles.items()}
        dependencies = {name: future.result() for name, future in futures.items()}
    kernel_cache, kernel_dirs = kernel_cache_record(os.environ, dependencies)
    repo_lock = lock_digest(repo/REPO_LOCK)
    environments = {name: environment_record(python, repo_lock) for name, python in roles.items()}
    missing = {name: optional_missing(optionals[name], [*dependencies[name]['paths'], *extras[name]])
               for name in roles}
    git = git_identity(repo)
    cache.mkdir(parents=True, exist_ok=True)
    identity, snapshot, source_reused = sync_source(repo, cache)
    record_git(snapshot, git)
    with ThreadPoolExecutor(max_workers=len(roles)) as pool:
        futures = {name: pool.submit(prepare_overlay, cache, name, dependencies[name], extras[name],
                                     requires[name], identity, snapshot) for name in roles}
        overlays = {name: future.result() for name, future in futures.items()}
    if not source_reused:
        try:
            _, failures = prune(cache, snapshot.name, args.keep, args.max_age_days)
        except OSError:
            failures = 1
        if failures:
            print(f'ars-runtime: note: {failures} old cache entries could not be removed (in use?); '
                  'they are retried at the next new snapshot', file=sys.stderr)
    result = {
        'schema': SCHEMA, 'launcher': args.launcher, 'created_utc': _utc_now(), 'repo': str(repo), 'git': git,
        'source': {**{k: identity[k] for k in ('tree_sha256', 'package_digest', 'frontend_sha256',
                                               'app_js_sha256')},
                   'snapshot': str(snapshot), 'file_count': identity['file_count'], 'reused': source_reused},
        'roles': {name: {'python': str(_overlay_layout(overlays[name][0], dependencies[name]['version'])[0]),
                         'dependency_python': dependencies[name]['python'],
                         'dependency_paths': dependencies[name]['paths'], 'extra_paths': extras[name],
                         'dropped_paths': dependencies[name]['dropped'],
                         'skipped_pth_imports': dependencies[name]['skipped_pth_imports'],
                         'python_version': '.'.join(map(str, dependencies[name]['version'])),
                         'reused': overlays[name][1],
                         'environment': environments[name],
                         'optional_missing': missing[name],
                         **({'kernel_cache_dir': kernel_dirs[name]} if name in kernel_dirs else {})}
                  for name in roles},
        'repo_lock_sha256': repo_lock,
        'kernel_cache': kernel_cache}
    line = json.dumps(result, separators=(',', ':'))
    if record is not None:
        try:
            record.parent.mkdir(parents=True, exist_ok=True)
            temporary = record.with_name(record.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
            temporary.write_text(line+'\n', encoding='utf-8')
            os.replace(temporary, record)
        except OSError as error:
            raise Failure(1, f'could not write --record {record}: {error}') from None
    return line


def main(argv=None):
    try:
        args = parse(sys.argv[1:] if argv is None else argv)
        line = prepare(args)
    except Failure as failure:
        message = ' '.join(str(failure).split())
        print('ars-runtime: '+message, file=sys.stderr)
        return failure.code
    except KeyboardInterrupt:
        print('ars-runtime: interrupted', file=sys.stderr)
        return 1
    except Exception as error:  # pragma: no cover - last-resort single-line report
        print(f'ars-runtime: internal error: {type(error).__name__}: {" ".join(str(error).split())}',
              file=sys.stderr)
        return 1
    print(line, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
