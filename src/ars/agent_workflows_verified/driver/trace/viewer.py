"""Web viewer for agent trace archives (stdlib only, read-only).

  python viewer.py <archive.sqlite | directory> [--port 18700] [--host 127.0.0.1]

A directory is searched recursively for *.sqlite archives. The page shows the run summary, the event
timeline (filter by kind, search), each event's command/input/output/raw record, the files the run
produced (each version, image and text preview, diff to the previous version), and which files changed
right after each event. Archives are opened read-only, so a live run can be watched while it writes.
"""
import argparse
import difflib
import json
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("viewer.html")


def find_archives(target):
    target = Path(target).resolve()
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*.sqlite") if p.is_file())


class Archive:
    def __init__(self, path):
        self.path = Path(path)

    def query(self, sql, args=()):
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in db.execute(sql, args).fetchall()]
        finally:
            db.close()

    def runs(self):
        rows = self.query("SELECT * FROM runs ORDER BY started_at")
        for r in rows:
            r["events"] = self.query("SELECT COUNT(*) n FROM events WHERE run_id=?", (r["run_id"],))[0]["n"]
            r["artifacts"] = self.query("SELECT COUNT(*) n FROM artifacts WHERE run_id=?", (r["run_id"],))[0]["n"]
            r["kinds"] = {x["kind"]: x["n"] for x in self.query("SELECT kind, COUNT(*) n FROM events WHERE run_id=? GROUP BY kind", (r["run_id"],))}
            r["failed_commands"] = self.query("SELECT COUNT(*) n FROM events WHERE run_id=? AND exit_code IS NOT NULL AND exit_code<>0",
                                              (r["run_id"],))[0]["n"]
        return rows

    def events(self, run, kinds=None, q=None, collapse=True, offset=0, limit=500):
        sql = ("SELECT id, seq, t, kind, item_id, name, status, exit_code, substr(text,1,300) text, length(output) output_len,"
               " (SELECT COUNT(*) FROM artifacts a WHERE a.run_id=e.run_id AND a.after_seq=e.seq) produced FROM events e WHERE run_id=?")
        args = [run]
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            args += kinds
        if q:
            sql += " AND (text LIKE ? OR input LIKE ? OR output LIKE ? OR name LIKE ?)"
            args += [f"%{q}%"] * 4
        if collapse:  # one row per item: keep the last event of an item, plus every event without an item id
            sql += (" AND (item_id IS NULL OR seq = (SELECT MAX(seq) FROM events x WHERE x.run_id=e.run_id"
                    " AND x.item_id=e.item_id AND x.kind=e.kind))")
        sql += " ORDER BY seq LIMIT ? OFFSET ?"
        args += [limit, offset]
        return self.query(sql, args)

    def event(self, event_id):
        rows = self.query("SELECT * FROM events WHERE id=?", (event_id,))
        if not rows:
            return None
        e = rows[0]
        if e["item_id"]:
            e["history"] = self.query("SELECT id, seq, t, status FROM events WHERE run_id=? AND item_id=? AND kind=? ORDER BY seq",
                                      (e["run_id"], e["item_id"], e["kind"]))
        e["produced"] = self.query("SELECT id, path, version, change, sha, size, mime, note FROM artifacts WHERE run_id=? AND after_seq=?"
                                   " ORDER BY path", (e["run_id"], e["seq"]))
        e["reads"] = self.query("SELECT path, size, mtime, pid, process, t FROM file_access WHERE run_id=? AND op='read' AND after_seq=?"
                                " ORDER BY t", (e["run_id"], e["seq"])) if self.has_access() else []
        e["writes"] = self.query("SELECT path, pid, process, t FROM file_access WHERE run_id=? AND op='write' AND after_seq=?"
                                 " ORDER BY t", (e["run_id"], e["seq"])) if self.has_access() else []
        return e

    def has_access(self):
        return bool(self.query("SELECT name FROM sqlite_master WHERE type='table' AND name='file_access'"))

    def reads(self, run):
        if not self.has_access():
            return []
        return self.query("SELECT path, COUNT(*) n, MIN(after_seq) first_seq, MAX(after_seq) last_seq, MAX(size) size,"
                          " GROUP_CONCAT(DISTINCT pid) pids FROM file_access WHERE run_id=? AND op='read' GROUP BY path ORDER BY path", (run,))

    def writers(self, run, path):
        if not self.has_access():
            return []
        return self.query("SELECT DISTINCT pid, process FROM file_access WHERE run_id=? AND op='write' AND (path=? OR path LIKE ?)",
                          (run, path, "%" + path.replace("/", "\\")))

    def tree(self, run, seq):
        """Directory state after event `seq`: newest version of every path at or before it, and what changed in it."""
        rows = self.query("SELECT a.path, a.version, a.change, a.sha, a.size, a.mime, a.after_seq FROM artifacts a"
                          " WHERE a.run_id=? AND a.after_seq<=? AND a.version=(SELECT MAX(version) FROM artifacts b"
                          " WHERE b.run_id=a.run_id AND b.path=a.path AND b.after_seq<=?) ORDER BY a.path", (run, seq, seq))
        return [dict(r, changed_here=r["after_seq"] == seq) for r in rows if r["change"] != "deleted"]

    def artifacts(self, run):
        return self.query("SELECT path, COUNT(*) versions, MAX(version) last, MAX(t) t, MAX(size) size, MAX(mime) mime,"
                          " MIN(after_seq) first_seq, MAX(after_seq) last_seq FROM artifacts WHERE run_id=? GROUP BY path ORDER BY path", (run,))

    def versions(self, run, path):
        return self.query("SELECT id, version, change, sha, size, mtime, t, after_seq, mime, note FROM artifacts"
                          " WHERE run_id=? AND path=? ORDER BY version", (run, path))

    def blob(self, sha):
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = db.execute("SELECT data FROM blobs WHERE sha=?", (sha,)).fetchone()
            return bytes(row[0]) if row else None
        finally:
            db.close()

    def diff(self, old, new, name="file"):
        a = (self.blob(old) or b"").decode("utf-8", errors="replace").splitlines() if old else []
        b = (self.blob(new) or b"").decode("utf-8", errors="replace").splitlines()
        return "\n".join(difflib.unified_diff(a, b, f"{name} (previous)", f"{name} (this version)", lineterm=""))


class Handler(BaseHTTPRequestHandler):
    archives = []

    def log_message(self, *args):
        pass

    def send(self, body, mime="application/json", code=200):
        if isinstance(body, (dict, list)) or body is None:
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith(("text/", "application/json")) else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self.send(PAGE.read_bytes(), "text/html")
            if url.path == "/api/archives":
                return self.send([{"index": i, "path": str(a.path), "size": a.path.stat().st_size} for i, a in enumerate(self.archives)])
            archive = self.archives[int(q.get("a", 0))]
            if url.path == "/api/runs":
                return self.send(archive.runs())
            if url.path == "/api/events":
                kinds = [k for k in q.get("kinds", "").split(",") if k]
                return self.send(archive.events(q["run"], kinds, q.get("q"), q.get("collapse", "1") == "1",
                                                int(q.get("offset", 0)), int(q.get("limit", 500))))
            if url.path == "/api/event":
                return self.send(archive.event(int(q["id"])))
            if url.path == "/api/artifacts":
                return self.send(archive.artifacts(q["run"]))
            if url.path == "/api/versions":
                return self.send({"versions": archive.versions(q["run"], q["path"]), "writers": archive.writers(q["run"], q["path"])})
            if url.path == "/api/reads":
                return self.send(archive.reads(q["run"]))
            if url.path == "/api/tree":
                return self.send(archive.tree(q["run"], int(q["seq"])))
            if url.path == "/api/blob":
                data = archive.blob(q["sha"])
                return self.send(data if data is not None else b"missing", q.get("mime") or "application/octet-stream",
                                 200 if data is not None else 404)
            if url.path == "/api/diff":
                return self.send(archive.diff(q.get("old"), q["new"], q.get("name", "file")), "text/plain")
            return self.send({"error": "not found"}, code=404)
        except (KeyError, ValueError, IndexError, sqlite3.Error) as exc:
            return self.send({"error": f"{type(exc).__name__}: {exc}"}, code=400)


def serve(target, port=18700, host="127.0.0.1"):
    archives = [Archive(p) for p in find_archives(target)]
    if not archives:
        raise SystemExit(f"no *.sqlite archive at {target}")
    handler = type("BoundHandler", (Handler,), {"archives": archives})
    server = ThreadingHTTPServer((host, port), handler)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trace-viewer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target")
    parser.add_argument("--port", type=int, default=18700)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    server = serve(args.target, args.port, args.host)
    print(f"trace viewer: http://{args.host}:{server.server_address[1]}/  ({len(server.RequestHandlerClass.archives)} archive(s))", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
