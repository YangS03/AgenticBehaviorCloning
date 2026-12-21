"""Vendor-neutral agent trace archive: one SQLite file with events, raw stream, and file snapshots.

Events from any agent are normalized by a declarative mapping (JSON rules), never by vendor code:
  {"name": "...", "rules": [{"match": {"type": "item.completed", "item.type": "agent_message"},
                             "kind": "message", "fields": {"item_id": "item.id", "text": "item.text"}}]}
Field values are dotted paths into the event; a value starting with "=" is a literal. Unmatched events are
kept with kind "raw", so nothing is lost. Neutral kinds: message, reasoning, command, tool_call,
file_change, plan, usage, error, stderr, lifecycle, raw.

Files under the watched roots that appear or change during the run are stored as content-addressed
blobs and linked to the last event seen before the change.

  python recorder.py import --events <events.jsonl> --mapping <mapping.json> --out <trace.sqlite> [--watch DIR] [--run-id ID]
"""
import argparse
import hashlib
import json
import mimetypes
import os
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA_VERSION = 1
FIELDS = ("item_id", "name", "status", "text", "input", "output", "exit_code")
SKIP_DIRS = {".git", "__pycache__", "cache", "node_modules", "agent_trace"}

DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, runner TEXT, model TEXT, started_at TEXT, finished_at TEXT,
  exit_code INTEGER, wall_time_s REAL, cwd TEXT, command TEXT, prompt TEXT, usage TEXT, info TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run_id TEXT, seq INTEGER, t REAL, kind TEXT, item_id TEXT,
  name TEXT, status TEXT, text TEXT, input TEXT, output TEXT, exit_code INTEGER, raw TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, seq);
CREATE TABLE IF NOT EXISTS blobs(sha TEXT PRIMARY KEY, size INTEGER, data BLOB);
CREATE TABLE IF NOT EXISTS artifacts(id INTEGER PRIMARY KEY, run_id TEXT, path TEXT, root TEXT, version INTEGER,
  change TEXT, sha TEXT, size INTEGER, mtime REAL, t REAL, after_seq INTEGER, mime TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS artifacts_path ON artifacts(run_id, path, version);
CREATE TABLE IF NOT EXISTS file_access(id INTEGER PRIMARY KEY, run_id TEXT, op TEXT, path TEXT, t REAL, after_seq INTEGER,
  pid INTEGER, process TEXT, source TEXT, size INTEGER, mtime REAL);
CREATE INDEX IF NOT EXISTS file_access_run ON file_access(run_id, op, after_seq);
"""


def _get(value, path):
    if path.startswith("="):
        return path[1:]
    for part in [p for p in path.split(".") if p]:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _text(value):
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


class Mapping:
    """Declarative event normalizer; the empty mapping keeps every event as raw."""

    def __init__(self, spec=None):
        if isinstance(spec, (str, Path)):
            builtin = Path(__file__).with_name("mappings") / f"{spec}.json"
            path = builtin if not Path(spec).exists() and builtin.is_file() else Path(spec)
            spec = json.loads(path.read_text(encoding="utf-8"))
        self.spec = spec or {"name": "raw", "rules": []}

    def normalize(self, event):
        if not isinstance(event, dict):
            return {"kind": "raw", "text": _text(event)}
        for rule in self.spec.get("rules", []):
            if all(_get(event, k) == v for k, v in rule.get("match", {}).items()):
                out = {"kind": rule["kind"]}
                for key, path in rule.get("fields", {}).items():
                    if key in FIELDS:
                        out[key] = _get(event, path)
                return out
        name = event.get("type") or event.get("event") or event.get("kind")
        return {"kind": "raw", "name": name if isinstance(name, str) else None}


class Store:
    """Thread-safe writer for one archive file (WAL, so a viewer can read while the run writes)."""

    def __init__(self, path, run_id):
        self.path, self.run_id = Path(path), run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(DDL)
        self.db.execute("INSERT OR REPLACE INTO meta VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.lock = threading.Lock()
        self.seq = self.db.execute("SELECT COALESCE(MAX(seq), -1) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
        self.t0, self.t0_wall = time.monotonic(), time.time()

    def now(self):
        return round(time.monotonic() - self.t0, 3)

    def run(self, **info):
        cols = ("runner", "model", "started_at", "finished_at", "exit_code", "wall_time_s", "cwd", "command", "prompt", "usage", "info")
        values = {k: _text(v) if k in ("command", "usage", "info") else v for k, v in info.items() if k in cols}
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO runs(run_id) VALUES(?)", (self.run_id,))
            for key, value in values.items():
                self.db.execute(f"UPDATE runs SET {key}=? WHERE run_id=?", (value, self.run_id))
            self.db.commit()

    def event(self, normalized, raw, t="now"):
        with self.lock:
            self.seq += 1
            row = [self.run_id, self.seq, self.now() if t == "now" else t, normalized.get("kind", "raw")]
            row += [_text(normalized.get(k)) if k != "exit_code" else normalized.get(k) for k in FIELDS]
            exit_code = row[-1]
            row[-1] = exit_code if isinstance(exit_code, int) else None
            self.db.execute("INSERT INTO events(run_id, seq, t, kind, item_id, name, status, text, input, output, exit_code, raw)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (*row, raw))
            self.db.commit()
            return self.seq

    def blob(self, data):
        sha = hashlib.sha256(data).hexdigest()
        self.db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?,?)", (sha, len(data), sqlite3.Binary(data)))
        return sha

    def artifact(self, root, rel, change, data=None, size=None, mtime=None, note=None, t="now"):
        with self.lock:
            version = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM artifacts WHERE run_id=? AND path=?",
                                      (self.run_id, rel)).fetchone()[0] + 1
            sha = self.blob(data) if data is not None else None
            mime = mimetypes.guess_type(rel)[0] or ("text/plain" if data is not None and _is_text(data) else "application/octet-stream")
            after = self.seq
            if t == "now":
                t = self.now()
                # A version belongs to the step in which it was written, not the one in which it was captured:
                # attach it to the last event at or before the file's own modification time.
                if isinstance(mtime, (int, float)):
                    t = round(min(t, mtime - self.t0_wall), 3)
                    seq = self.db.execute("SELECT MAX(seq) FROM events WHERE run_id=? AND t<=?", (self.run_id, t)).fetchone()[0]
                    after = -1 if seq is None else seq
            self.db.execute("INSERT INTO artifacts(run_id, path, root, version, change, sha, size, mtime, t, after_seq, mime, note)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (self.run_id, rel, str(root), version, change, sha, size, mtime, t, after, mime, note))
            self.db.commit()

    def access(self, op, path, wall_time, pid, process, source, size=None, mtime=None):
        """A file read or write reported by a process. Reads are links only: no content is stored."""
        t = round(wall_time - self.t0_wall, 3) if isinstance(wall_time, (int, float)) else self.now()
        with self.lock:
            # Reports arrive slightly later than they happen: attach them to the last event before their own time.
            seq = self.db.execute("SELECT MAX(seq) FROM events WHERE run_id=? AND t<=?", (self.run_id, t)).fetchone()[0]
            self.db.execute("INSERT INTO file_access(run_id, op, path, t, after_seq, pid, process, source, size, mtime)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (self.run_id, op, path, t, self.seq if seq is None else seq, pid, process, source, size, mtime))
            self.db.commit()

    def close(self):
        with self.lock:
            self.db.commit()
            self.db.close()


def _is_text(data):
    try:
        data[:4096].decode("utf-8")
        return b"\x00" not in data[:4096]
    except UnicodeDecodeError:
        return False


class Watcher(threading.Thread):
    """Poll roots; store files that appear or change after the baseline scan (bounded size)."""

    def __init__(self, store, roots, interval=5.0, max_bytes=50_000_000):
        super().__init__(daemon=True)
        self.store, self.roots = store, [Path(r).resolve() for r in roots if r]
        self.interval, self.max_bytes = interval, max_bytes
        self.stop_event = threading.Event()
        self.seen = {}
        for root in self.roots:
            for path, stat in self._files(root):
                self.seen[path] = (stat.st_size, stat.st_mtime_ns)

    def _files(self, root):
        if not root.is_dir():
            return
        stack = [root]
        while stack:
            folder = stack.pop()
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS:
                        stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    try:
                        yield Path(entry.path), entry.stat()
                    except OSError:
                        continue

    def scan(self, t="now"):
        current = {}
        for root in self.roots:
            for path, stat in self._files(root):
                current[path] = (root, stat)
        for path, (root, stat) in current.items():
            key = (stat.st_size, stat.st_mtime_ns)
            if self.seen.get(path) == key:
                continue
            change = "modified" if path in self.seen else "created"
            self.seen[path] = key
            rel = path.relative_to(root).as_posix()
            if stat.st_size > self.max_bytes:
                self.store.artifact(root, rel, change, size=stat.st_size, mtime=stat.st_mtime, note="too large; not stored", t=t)
                continue
            try:
                data = path.read_bytes()
            except OSError as exc:
                self.store.artifact(root, rel, change, size=stat.st_size, mtime=stat.st_mtime, note=f"unreadable: {exc}", t=t)
                continue
            self.store.artifact(root, rel, change, data=data, size=len(data), mtime=stat.st_mtime, t=t)
        for path in [p for p in self.seen if p not in current and any(p.is_relative_to(r) for r in self.roots)]:
            root = next(r for r in self.roots if path.is_relative_to(r))
            del self.seen[path]
            self.store.artifact(root, path.relative_to(root).as_posix(), "deleted", t=t)

    def run(self):
        while not self.stop_event.wait(self.interval):
            self.scan()

    def stop(self):
        self.stop_event.set()
        self.join(timeout=self.interval * 2)
        self.scan()


def import_stream(events_path, mapping, out, run_id, watch=(), stderr_path=None, info=None):
    """Build an archive after the fact from a raw JSONL stream; event times are unknown (null)."""
    store = Store(out, run_id)
    store.run(**(info or {}))
    mapper = Mapping(mapping)
    for line in Path(events_path).read_text(encoding="utf-8", errors="replace").splitlines():
        record_line(store, mapper, line, t=None)
    if stderr_path and Path(stderr_path).is_file():
        for line in Path(stderr_path).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                store.event({"kind": "stderr", "text": line}, None, t=None)
    for root in watch:
        watcher = Watcher(store, [root])
        watcher.seen = {}
        watcher.scan(t=None)
    store.close()
    return out


def record_line(store, mapper, line, t="now"):
    line = line.rstrip("\r\n")
    if not line.strip():
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return store.event({"kind": "raw", "text": line}, line, t=t)
    return store.event(mapper.normalize(event), line, t=t)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trace-recorder", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("import")
    p.add_argument("--events", required=True)
    p.add_argument("--stderr")
    p.add_argument("--mapping")
    p.add_argument("--out", required=True)
    p.add_argument("--run-id", default="imported")
    p.add_argument("--watch", action="append", default=[], help="directory whose current files are stored as artifacts")
    p.add_argument("--info", help="JSON file with run fields (runner, model, started_at, ...)")
    args = parser.parse_args(argv)
    info = json.loads(Path(args.info).read_text(encoding="utf-8")) if args.info else None
    print(import_stream(args.events, args.mapping, args.out, args.run_id, args.watch, args.stderr, info))


if __name__ == "__main__":
    main()
