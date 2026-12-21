"""File activity during an agent run: every modification stored, every read kept as a link only.

Three sources, all vendor-neutral:
  1. Directory change notifications on the watched roots (Windows ReadDirectoryChangesW, Linux inotify, both via
     ctypes; other platforms fall back to polling every `poll_s`, which merges writes closer together than that).
     A changed file is read and stored at once; identical content is not stored twice.
  2. Reports from the Python audit hook (pyhook/sitecustomize.py) that every Python process started by the
     agent loads: reads become links (path, size, mtime, process, time); writes are attributed to their
     process and their files are tracked until they stop changing, also outside the watched roots.
  3. A reconciliation scan every `reconcile_s` and at the end, in case a notification was lost.
The archive's own database files and the `exclude` directories (e.g. the run record) are never captured: archiving
the archive feeds back on itself, since every stored version changes the database again.
Limit: a file that existed before the run has no stored "before" version; its first stored version is the
first change seen.
"""
import ctypes
import hashlib
import json
import os
import queue
import select
import struct
import sys
import threading
import time
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", "cache", "node_modules", "agent_trace", ".trace_spool"}
TRANSIENT = (".pending-",)  # temp files written then renamed (ARS atomic_json); the final file is captured
HOOK_DIR = Path(__file__).resolve().with_name("pyhook")


def _ars_run(parts):
    """Inside an ARS run directory (runs/<task>/<32-hex run id>/...): ARS rewrites those files with os.replace, which
    fails on Windows while any other process has the target open, so they are never read (rec.py records the runs)."""
    return any(p == "runs" and len(parts) > i + 2 and len(parts[i + 2]) == 32 and all(c in "0123456789abcdef" for c in parts[i + 2])
               for i, p in enumerate(parts))


def _skipped(path, roots):
    if path.name.startswith(TRANSIENT) or path.suffix == ".tmp" or _ars_run(path.parts[:-1]):
        return True
    for root in roots:
        if path.is_relative_to(root):
            return any(part in SKIP_DIRS for part in path.relative_to(root).parts[:-1])
    return any(part in SKIP_DIRS for part in path.parts[:-1])


def _read_shared(path):
    """Read a file letting its writer delete or rename it meanwhile (FILE_SHARE_DELETE on Windows; a plain open()
    makes the writer's os.replace of that file fail with WinError 32). Replacing *onto* a file that is open still
    fails on Windows (WinError 5), hence the skipped temp files and ARS run directories above."""
    if os.name != "nt":
        return Path(path).read_bytes()
    import msvcrt
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = ctypes.c_void_p
    GENERIC_READ, SHARE_ALL, OPEN_EXISTING = 0x80000000, 0x7, 3
    handle = k32.CreateFileW(str(path), GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING, 0, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise OSError(k32.GetLastError(), "cannot open for shared reading", str(path))
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


class _DirectoryWatch(threading.Thread):
    """Recursive change notifications for one directory (Windows only)."""

    FILE_LIST_DIRECTORY, SHARE_ALL, OPEN_EXISTING, BACKUP_SEMANTICS = 0x1, 0x7, 3, 0x02000000
    FILTER = 0x1 | 0x2 | 0x8 | 0x10 | 0x40  # file name, dir name, size, last write, creation

    def __init__(self, root, on_change, on_overflow):
        super().__init__(daemon=True)
        self.root, self.on_change, self.on_overflow = root, on_change, on_overflow
        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = ctypes.c_void_p
        self.k32 = k32
        self.handle = k32.CreateFileW(str(root), self.FILE_LIST_DIRECTORY, self.SHARE_ALL, None, self.OPEN_EXISTING,
                                      self.BACKUP_SEMANTICS, None)
        if self.handle in (None, ctypes.c_void_p(-1).value):
            raise OSError(f"cannot watch {root}")
        self.stopped = False

    def run(self):
        buf = ctypes.create_string_buffer(256 * 1024)
        got = ctypes.c_ulong()
        while not self.stopped:
            ok = self.k32.ReadDirectoryChangesW(ctypes.c_void_p(self.handle), buf, len(buf), True, self.FILTER,
                                                ctypes.byref(got), None, None)
            if self.stopped or not ok:
                break
            if got.value == 0:  # buffer overflow: changes were lost, rescan
                self.on_overflow()
                continue
            offset = 0
            while True:
                nxt, action, length = (int.from_bytes(buf.raw[offset + i:offset + i + 4], "little") for i in (0, 4, 8))
                name = buf.raw[offset + 12:offset + 12 + length].decode("utf-16-le")
                self.on_change(self.root / name, action)
                if not nxt:
                    break
                offset += nxt

    def stop(self):
        self.stopped = True
        self.k32.CancelIoEx(ctypes.c_void_p(self.handle), None)
        self.k32.CloseHandle(ctypes.c_void_p(self.handle))


class _InotifyWatch(threading.Thread):
    """Recursive change notifications for one directory (Linux inotify, one watch per directory).

    A file is reported when a writer closes it or it is renamed into place (IN_CLOSE_WRITE, IN_MOVED_TO), not when
    it is created, so a just-created empty file is not stored as a version of its own. A new directory gets its
    watches and is reported as a whole, which also captures files written into it before its watch existed."""

    IN_CLOSE_WRITE, IN_MOVED_FROM, IN_MOVED_TO, IN_CREATE, IN_DELETE = 0x8, 0x40, 0x80, 0x100, 0x200
    IN_Q_OVERFLOW, IN_IGNORED, IN_ONLYDIR, IN_ISDIR = 0x4000, 0x8000, 0x01000000, 0x40000000
    IN_NONBLOCK, IN_CLOEXEC = 0o4000, 0o2000000
    MASK = IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE
    EVENT = struct.Struct("iIII")  # wd, mask, cookie, len (struct inotify_event), then the name

    def __init__(self, root, on_change, on_overflow, watch_dir):
        super().__init__(daemon=True)
        self.root, self.on_change, self.on_overflow, self.watch_dir = Path(root), on_change, on_overflow, watch_dir
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fd = self.libc.inotify_init1(self.IN_NONBLOCK | self.IN_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), f"cannot watch {root}: inotify_init1 failed")
        self.dirs, self.stopped = {}, False
        try:
            if not self._add(self.root):
                raise OSError(ctypes.get_errno(), f"cannot watch {root}")
            self._add_tree(self.root)
        except BaseException:
            os.close(self.fd)
            raise

    def _add(self, folder):
        wd = self.libc.inotify_add_watch(self.fd, os.fsencode(str(folder)), self.MASK | self.IN_ONLYDIR)
        if wd < 0:
            return False
        self.dirs[wd] = Path(folder)
        return True

    def _add_tree(self, folder):
        stack = [Path(folder)]
        while stack:
            try:
                entries = list(os.scandir(stack.pop()))
            except OSError:
                continue
            for entry in entries:
                if entry.is_dir(follow_symlinks=False) and self.watch_dir(Path(entry.path)):
                    if not self._add(entry.path):
                        self.on_overflow()  # e.g. the per-user watch limit: the periodic scans still see it
                    stack.append(Path(entry.path))

    def run(self):
        try:
            while not self.stopped:
                if not select.select([self.fd], [], [], 0.2)[0]:
                    continue
                try:
                    data = os.read(self.fd, 256 * 1024)
                except BlockingIOError:
                    continue
                offset = 0
                while offset + self.EVENT.size <= len(data):
                    wd, mask, _, length = self.EVENT.unpack_from(data, offset)
                    name = data[offset + self.EVENT.size:offset + self.EVENT.size + length].split(b"\0", 1)[0]
                    offset += self.EVENT.size + length
                    self._event(wd, mask, name)
        except OSError:
            pass
        finally:
            os.close(self.fd)

    def _event(self, wd, mask, name):
        if mask & self.IN_Q_OVERFLOW:  # events were lost: rescan
            return self.on_overflow()
        if mask & self.IN_IGNORED:
            self.dirs.pop(wd, None)
            return
        folder = self.dirs.get(wd)
        if folder is None or not name:
            return
        path = folder / os.fsdecode(name)
        if mask & self.IN_ISDIR:
            if mask & (self.IN_CREATE | self.IN_MOVED_TO) and self.watch_dir(path):
                self._add(path)
                self._add_tree(path)
                self.on_change(path, 1)  # FILE_ACTION_ADDED: the recorder captures the files inside
            elif mask & (self.IN_DELETE | self.IN_MOVED_FROM):
                self.on_overflow()  # the files below it are gone: a scan records their deletion
        elif mask & (self.IN_CLOSE_WRITE | self.IN_MOVED_TO):
            self.on_change(path, 3)  # FILE_ACTION_MODIFIED
        elif mask & (self.IN_DELETE | self.IN_MOVED_FROM):
            self.on_change(path, 2)  # FILE_ACTION_REMOVED

    def stop(self):
        self.stopped = True  # run() sees it within its 0.2 s select timeout and closes the descriptor


class FileRecorder:
    def __init__(self, store, roots, spool=None, reconcile_s=30.0, max_bytes=50_000_000, poll_s=1.0, record_reads=True,
                 record_writes=True, exclude=()):
        self.store, self.max_bytes, self.reconcile_s, self.poll_s = store, max_bytes, reconcile_s, poll_s
        self.roots = [Path(r).resolve() for r in roots if r and Path(r).is_dir()]
        self.exclude = [Path(e).resolve() for e in exclude if e]
        db = getattr(store, "path", None)
        db = Path(db).resolve() if db else None
        self.store_files = {db.with_name(db.name + s) for s in ("", "-wal", "-shm", "-journal")} if db else set()
        self.spool, self.record_reads = (Path(spool) if spool else None), record_reads
        self.record_writes = record_writes
        self.seen, self.last_sha, self.pending, self.offsets, self.read_seen = {}, {}, {}, {}, set()
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.watches, self.threads = [], []
        self.mode = "notify" if os.name == "nt" or sys.platform.startswith("linux") else "poll"
        for root in self.roots:
            for path, stat in self._files(root):
                self.seen[path] = (stat.st_size, stat.st_mtime_ns)

    # -- locating files
    def _excluded(self, path):
        return path in self.store_files or any(path.is_relative_to(e) for e in self.exclude)

    def _watched_dir(self, path):
        """True for a directory whose files are recorded (the same rule as _files)."""
        return path.name not in SKIP_DIRS and not _ars_run(path.parts) and not self._excluded(path)

    def _root_of(self, path):
        return next((r for r in self.roots if path.is_relative_to(r)), None)

    def _files(self, root):
        stack = [root]
        while stack:
            folder = stack.pop()
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS and not _ars_run(Path(entry.path).parts) and not self._excluded(Path(entry.path)):
                        stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and not self._excluded(Path(entry.path)):
                    try:
                        yield Path(entry.path), entry.stat()
                    except OSError:
                        continue

    # -- capture one file version
    def capture(self, path, deleted=False):
        path = Path(path)
        if self.spool and path.is_relative_to(self.spool):
            return
        if _skipped(path, self.roots) or self._excluded(path):
            return
        root = self._root_of(path)
        rel = path.relative_to(root).as_posix() if root else path.as_posix()
        with self.lock:
            if deleted or not path.exists():
                if path in self.seen or path in self.last_sha:
                    self.seen.pop(path, None)
                    self.last_sha.pop(path, None)
                    self.store.artifact(root or "", rel, "deleted")
                return
            if not path.is_file():
                return
            try:
                stat = path.stat()
            except OSError:
                return
            key = (stat.st_size, stat.st_mtime_ns)
            change = "modified" if path in self.seen or path in self.last_sha else "created"
            if stat.st_size > self.max_bytes:
                if self.seen.get(path) != key:
                    self.seen[path] = key
                    self.store.artifact(root or "", rel, change, size=stat.st_size, mtime=stat.st_mtime, note="too large; not stored")
                return
            data = None
            for attempt in range(20):  # the writer may still hold the file
                try:
                    data = _read_shared(path)
                    if not data and attempt == 0:  # a writer may just have truncated the file
                        time.sleep(0.05)
                        stat = path.stat()
                        key = (stat.st_size, stat.st_mtime_ns)
                        if stat.st_size > self.max_bytes:
                            self.seen[path] = key
                            self.store.artifact(root or "", rel, change, size=stat.st_size, mtime=stat.st_mtime, note="too large; not stored")
                            return
                        continue
                    break
                except OSError:
                    data = None
                    time.sleep(0.05)
            self.seen[path] = key
            if data is None:
                self.store.artifact(root or "", rel, change, size=stat.st_size, mtime=stat.st_mtime, note="unreadable while locked")
                return
            sha = hashlib.sha256(data).hexdigest()
            if self.last_sha.get(path) == sha:
                return
            self.last_sha[path] = sha
            self.store.artifact(root or "", rel, change, data=data, size=len(data), mtime=stat.st_mtime)

    def scan(self):
        current = {}
        for root in self.roots:
            for path, stat in self._files(root):
                current[path] = (stat.st_size, stat.st_mtime_ns)
        for path, key in current.items():
            if self.seen.get(path) != key:
                self.capture(path)
        for path in [p for p in list(self.seen) if self._root_of(p) and p not in current]:
            self.capture(path, deleted=True)
        for path in list(self.pending):
            self.capture(path)

    # -- background work
    def _on_change(self, path, action):
        self.queue.put((path, action == 2))  # FILE_ACTION_REMOVED

    def _tail_spool(self):
        for log in sorted(self.spool.glob("*.jsonl")) if self.spool and self.spool.is_dir() else []:
            start = self.offsets.get(log, 0)
            with log.open("rb") as stream:
                stream.seek(start)
                chunk = stream.read()
            end = chunk.rfind(b"\n") + 1
            if not end:
                continue
            self.offsets[log] = start + end
            for line in chunk[:end].splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                path = Path(rec["path"])
                if rec["op"] == "write":
                    if self.record_writes:
                        self.pending[path] = time.monotonic()
                    self.store.access("write", str(path), rec.get("time"), rec.get("pid"), rec.get("process"), "python-hook")
                elif self.record_reads and (rec["pid"], str(path)) not in self.read_seen:
                    self.read_seen.add((rec["pid"], str(path)))
                    try:
                        if _skipped(path, self.roots):
                            raise OSError("not touched")
                        st = path.stat()
                        size, mtime = st.st_size, st.st_mtime
                    except OSError:
                        size = mtime = None
                    self.store.access("read", str(path), rec.get("time"), rec.get("pid"), rec.get("process"), "python-hook",
                                      size=size, mtime=mtime)

    def _loop(self):
        last_reconcile = time.monotonic()
        while not self.stop_event.wait(self.poll_s if self.mode == "poll" else 0.25):
            self._tail_spool()
            now = time.monotonic()
            for path, since in list(self.pending.items()):  # files written through the hook, inside or outside roots
                self.capture(path)
                if now - since > 10:
                    self.pending.pop(path, None)
            if self.mode == "poll" or now - last_reconcile >= self.reconcile_s:
                self.scan()
                last_reconcile = now

    def start(self):
        if self.mode == "notify":
            rescan = lambda: self.queue.put((None, False))  # noqa: E731
            watches = []
            try:
                for r in self.roots:
                    watches.append(_DirectoryWatch(r, self._on_change, rescan) if os.name == "nt"
                                   else _InotifyWatch(r, self._on_change, rescan, self._watched_dir))
                self.watches = watches
            except (OSError, AttributeError):
                for w in watches:
                    if isinstance(w, _InotifyWatch):
                        os.close(w.fd)
                self.mode, self.watches = "poll", []
        for w in self.watches:
            w.start()
        self.threads = [threading.Thread(target=self._worker_safe, daemon=True), threading.Thread(target=self._loop, daemon=True)]
        for t in self.threads:
            t.start()
        return self

    def _worker_safe(self):
        while not self.stop_event.is_set() or not self.queue.empty():
            try:
                path, removed = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if path is None:
                self.scan()
            elif _skipped(path, self.roots) or self._excluded(path):  # before any stat: even a stat makes a concurrent os.replace fail
                continue
            elif path.is_dir():
                for sub, _ in self._files(path):
                    self.capture(sub)
            else:
                self.capture(path, deleted=removed)

    def stop(self, timeout_s=120.0):
        """Stop watching, finish the queued changes and the final scan. Raises if a thread is still running, so the
        caller never closes the store under it."""
        for w in self.watches:
            w.stop()
        for w in self.watches:  # no more notifications once these have returned
            w.join(timeout=5)
        self.stop_event.set()
        for t in self.threads:  # the worker drains the queue first
            t.join(timeout=timeout_s)
        running = [t.name for t in [*self.watches, *self.threads] if t.is_alive()]
        if running:
            raise RuntimeError(f"trace recorder did not stop within {timeout_s} s: {', '.join(running)}")
        self._tail_spool()
        for path in list(self.pending):
            self.capture(path)
        self.scan()


def hook_environment(env, spool):
    """Environment for the agent process so its Python children report file opens to `spool`."""
    spool = Path(spool)
    spool.mkdir(parents=True, exist_ok=True)
    out = dict(env)
    out["PYTHONPATH"] = str(HOOK_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out["RECON_TRACE_SPOOL"] = str(spool)
    out["RECON_TRACE_HOOK_DIR"] = str(HOOK_DIR)
    return out


__all__ = ["FileRecorder", "hook_environment", "HOOK_DIR"]
