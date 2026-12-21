"""OVRTX shader cache slots: persistent cache directories per (OVRTX version, driver), one process per slot.

OVRTX writes its shader, derived-data and texture caches in place while it renders, and its cache root is fixed for
the whole process (every later renderer must name the same ``cache_root_path``). So a process holds one slot,
``<root>/<key>/slot-<n>``, from its first renderer to its exit: it takes the first slot whose lock file
``slot-<n>.lock`` it can lock exclusively (an OS lock, fcntl or msvcrt, released by the OS when the process ends,
crash or kill included), creating ``slot-<n+1>`` when every slot is taken, and every renderer of the process uses that
path. Slots are never moved, replaced or deleted. A new (empty) slot is seeded once, when it is taken, by copying a
populated slot that no process holds (taken under that slot's lock for the copy): first one of the same root, then one
under SEED_ENV (a read-only root: the agent sandbox reads the host's). ``ars dev prewarm --ovrtx`` warms slot-0 and,
when asked, copies it into further slots (``fill``). Without any cache root a process uses one temporary directory,
removed at exit. The OVRTX log goes to the process's temp directory, never into a slot.
"""
import atexit
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid

SEED_ENV = 'ARS_OVRTX_CACHE_SEED'  # a read-only cache root whose free slots seed this process's new slot
# Not copied into a slot: OVRTX's per-directory instance locks (their names embed the absolute cache path) and logs.
_SKIP = ('app_instance_lock', '.lock', '.log', '.ars-part-')
_guard = threading.Lock()
_held = None     # this process's Slot
_temps = []      # directories removed at exit: the log directory, a rootless process cache
log = logging.getLogger(__name__)


class Slot:
    """The process's cache: ``path`` (OVRTX cache_root_path), ``log`` (a log_file_path in the process temp dir),
    ``number`` (None for a rootless temporary cache), ``seeded_from`` and ``copy_s`` (the one seeding copy)."""

    def __init__(self, root, key, number, path, lock, seeded_from=None, copy_s=0.):
        self.root, self.key, self.number, self.path, self.lock = root, key, number, path, lock
        self.seeded_from, self.copy_s = seeded_from, copy_s
        self.log = _temp('ars-ovrtx-log-') / f'ovrtx-{os.getpid()}.log'

    def fill(self, count):
        """fill(root, key, count) from this slot, which must be slot-0 (prewarm)."""
        assert self.number == 0, f'fill copies slot-0, this process holds {self.path}'
        return fill(self.root, self.key, count)


def _temp(prefix):
    path = Path(tempfile.mkdtemp(prefix=f'{prefix}{os.getpid()}-'))
    _temps.append(path)
    return path


def _lock(stream, wait):
    """Exclusive OS lock on an open file; False when ``wait`` is false and another process holds it."""
    stream.seek(0)
    if os.name == 'nt':
        import msvcrt
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                if not wait:
                    return False
                time.sleep(.5)
    import fcntl
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        return True
    except BlockingIOError:
        return False


def _unlock(stream):
    stream.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_UN)


def _slots(directory):
    """[(number, slot dir)] under a key directory, by number."""
    if not directory.is_dir():
        return []
    found = [(int(p.name[5:]), p) for p in directory.glob('slot-*') if p.is_dir() and p.name[5:].isdigit()]
    return sorted(found)


def _populated(path):
    return path.is_dir() and any(True for _ in path.iterdir())


def copy_slot(source, target):
    """Copy ``source``'s files into ``target`` (both locked by the caller); each file lands whole (a temporary name,
    then one rename), so a kill mid-copy leaves complete files only."""
    for folder, dirs, files in os.walk(source):
        dirs[:] = [name for name in dirs if not any(mark in name for mark in _SKIP)]
        out = target / Path(folder).relative_to(source)
        out.mkdir(parents=True, exist_ok=True)
        for name in files:
            if any(mark in name for mark in _SKIP):
                continue
            part = out / f'{name}.ars-part-{os.getpid()}'
            shutil.copy2(Path(folder) / name, part)
            os.replace(part, out / name)


def _seed(path, key, root, environ):
    """Fill the empty, locked slot ``path`` from the first populated slot no process holds (same root first, then
    SEED_ENV); returns (source or None, seconds)."""
    started = time.perf_counter()
    bases = [Path(root) / key] + ([Path(environ[SEED_ENV]) / key] if environ.get(SEED_ENV) else [])
    for base in bases:
        for _, source in _slots(base):
            lock = source.parent / f'{source.name}.lock'
            if source == path or not _populated(source) or not lock.is_file():
                continue
            try:
                stream = lock.open('rb')
            except OSError:
                continue
            with stream:
                if not _lock(stream, wait=False):
                    continue
                try:
                    copy_slot(source, path)
                finally:
                    _unlock(stream)
            return source, round(time.perf_counter() - started, 2)
    return None, round(time.perf_counter() - started, 2)


def acquire(root, key, environ=os.environ, *, number=None):
    """This process's Slot (the same one on every call: OVRTX keeps one cache root per process). ``root``: the host's
    cache root, or None (a temporary cache, removed at exit). ``number``: wait for that slot (prewarm: 0) instead of
    taking the first free one."""
    global _held
    with _guard:
        if _held is not None:
            if (_held.root, _held.key) != (None if root is None else Path(root), key) or (
                    number is not None and number != _held.number):
                log.warning('OVRTX cache: this process keeps %s (asked for root %s key %s slot %s)', _held.path, root,
                            key, number)
            return _held
        if root is None:
            _held = Slot(None, key, None, _temp('ars-ovrtx-cache-'), None)
            return _held
        directory = Path(root) / key
        directory.mkdir(parents=True, exist_ok=True)
        candidates = [number] if number is not None else range(1 << 16)
        for n in candidates:
            stream = (directory / f'slot-{n}.lock').open('a+b')
            if _lock(stream, wait=number is not None):
                break
            stream.close()
        path = directory / f'slot-{n}'
        path.mkdir(exist_ok=True)
        source, seconds = (None, 0.) if _populated(path) else _seed(path, key, root, environ)
        _held = Slot(Path(root), key, n, path, stream, source, seconds)
        if source is not None:
            log.info('OVRTX cache: slot %s seeded from %s in %.1f s', path, source, seconds)
        return _held


def fill(root, key, count):
    """Copy slot-0 of ``key`` (held by this process: prewarm) into slots 1..count-1, each under its own lock (waits
    for a process using it to end). Returns the slot paths written."""
    source = Path(root) / key / 'slot-0'
    written = []
    for n in range(1, count):
        target = source.parent / f'slot-{n}'
        with (source.parent / f'slot-{n}.lock').open('a+b') as stream:
            _lock(stream, wait=True)
            try:
                target.mkdir(exist_ok=True)
                copy_slot(source, target)
            finally:
                _unlock(stream)
        written.append(str(target))
    return written


def _reset_for_tests():
    """Forget this process's slot (tests that take slots in turn); closes its lock."""
    global _held
    with _guard:
        if _held is not None and _held.lock is not None:
            _held.lock.close()
        _held = None


@atexit.register
def _cleanup():
    for path in _temps:
        shutil.rmtree(path, ignore_errors=True)
