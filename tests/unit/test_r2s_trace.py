"""Trace archive: vendor-neutral mapping, live recording through agent_run, import, toggle, web viewer API."""
import json
import sqlite3
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from r2s_support import Sandbox
from ars.agent_workflows_verified.driver import agent_run
from ars.agent_workflows_verified.driver.trace import recorder, viewer

# A made-up agent format (not any vendor's): the mapping alone makes it readable.
FAKE_AGENT = r'''
import json, sys, time
from pathlib import Path
sys.stdin.read()
out, source, outside = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def emit(e): print(json.dumps(e), flush=True)
emit({"ev": "say", "body": "planning"})
data = source.read_bytes()
emit({"ev": "run", "id": "c1", "cmd": "measure.py", "stdout": "w=0.92", "rc": 0})
time.sleep(0.1)  # a real agent spawns a process between announcing a command and its first write
(out / "measure.py").write_text("print(0.92)\n")
(out / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))
time.sleep(0.4)
(out / "measure.py").write_text("print(0.925)\n")   # second write within the same step, no event in between
time.sleep(0.4)
emit({"ev": "run", "id": "c2", "cmd": "build.py", "stdout": "boom", "rc": 1})
time.sleep(0.1)
(out / "measure.py").write_text("print(0.93)\n")
(outside / "scratch.txt").write_text("outside the watched roots\n")
time.sleep(0.6)
emit({"ev": "tool", "id": "t1", "tool": "view_image", "args": {"path": "plot.png"}, "result": "ok"})
emit({"ev": "unknown-to-mapping", "x": 1})
print("plain text line")
print("warning on stderr", file=sys.stderr)
'''
MAPPING = {"name": "fake", "rules": [
    {"match": {"ev": "say"}, "kind": "message", "fields": {"text": "body"}},
    {"match": {"ev": "run"}, "kind": "command", "fields": {"item_id": "id", "text": "cmd", "output": "stdout", "exit_code": "rc"}},
    {"match": {"ev": "tool"}, "kind": "tool_call", "fields": {"item_id": "id", "name": "tool", "input": "args", "output": "result"}}]}


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        self.work = self.box.root / "work"
        self.work.mkdir()
        (self.work / "old.txt").write_text("existed before the run")
        self.source = self.box.root / "input.bin"
        self.source.write_bytes(b"SECRET-INPUT-CONTENT")
        self.outside = self.box.root / "elsewhere"
        self.outside.mkdir()
        agent = self.box.root / "agent.py"
        agent.write_text(FAKE_AGENT)
        (self.box.root / "mapping.json").write_text(json.dumps(MAPPING))
        self.runner = self.box.root / "runner.json"
        self.runner.write_text(json.dumps({"id": "fake", "model": "m", "command": [sys.executable, "-B", str(agent), str(self.work),
                                                                                   str(self.source), str(self.outside)],
                                           "prompt": "stdin", "trace": {"mapping": "mapping.json", "interval_s": 0.2}}))
        self.prompt = self.box.root / "p.md"
        self.prompt.write_text("go")

    def rows(self, db, sql, args=()):
        con = sqlite3.connect(db)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def test_mapping_is_declarative_and_keeps_unknown_events(self):
        m = recorder.Mapping(MAPPING)
        self.assertEqual(m.normalize({"ev": "run", "cmd": "x", "rc": 2})["exit_code"], 2)
        self.assertEqual(m.normalize({"ev": "other"})["kind"], "raw")
        codex = recorder.Mapping(Path(recorder.__file__).with_name("mappings") / "codex_exec_jsonl.json")
        cmd = codex.normalize({"type": "item.completed", "item": {"id": "i", "type": "command_execution", "command": "ls",
                                                                  "aggregated_output": "a", "exit_code": 0, "status": "completed"}})
        self.assertEqual((cmd["kind"], cmd["text"], cmd["exit_code"]), ("command", "ls", 0))

    def test_live_trace_events_artifacts_and_copy(self):
        summary = agent_run.run(self.runner, self.prompt, str(self.box.root), self.box.root / "records", watch=[str(self.work)])
        db = summary["trace"]
        kinds = [r[0] for r in self.rows(db, "SELECT kind FROM events ORDER BY seq")]
        self.assertEqual(kinds[:3], ["message", "command", "command"])
        self.assertIn("tool_call", kinds)
        self.assertIn("raw", kinds)       # unknown event and the plain text line are kept
        self.assertIn("stderr", kinds)
        self.assertTrue(all(t is not None for (t,) in self.rows(db, "SELECT t FROM events")))
        failed = self.rows(db, "SELECT text, exit_code FROM events WHERE exit_code=1")
        self.assertEqual(failed, [("build.py", 1)])
        arts = self.rows(db, "SELECT path, version, change, after_seq FROM artifacts ORDER BY path, version")
        paths = {(p, v) for p, v, _, _ in arts}
        # Every modification is stored, including the second write inside one step.
        contents = [bytes(d) for (d,) in self.rows(db, "SELECT b.data FROM artifacts a JOIN blobs b ON a.sha=b.sha"
                                                       " WHERE a.path='measure.py' ORDER BY a.version")]
        self.assertEqual([c.replace(b"\r\n", b"\n") for c in contents], [b"print(0.92)\n", b"print(0.925)\n", b"print(0.93)\n"])
        self.assertIn(("plot.png", 1), paths)
        self.assertNotIn("old.txt", {p for p, *_ in arts})  # files that existed before the run are not copied
        c1 = self.rows(db, "SELECT seq FROM events WHERE item_id='c1'")[0][0]
        v12 = [a for a in arts if a[0] == "measure.py" and a[1] in (1, 2)]
        self.assertTrue(all(a[3] == c1 for a in v12))  # both versions belong to the step of command c1
        # A Python write outside the watched roots is still stored (absolute path).
        outside = [p for p, *_ in arts if p.endswith("elsewhere/scratch.txt")]
        self.assertEqual(len(outside), 1)
        # Reads are links: path, size and process, never content.
        reads = self.rows(db, "SELECT path, size, pid, after_seq FROM file_access WHERE op='read' AND path LIKE '%input.bin'")
        self.assertEqual(len(reads), 1)
        self.assertEqual(reads[0][1], len(b"SECRET-INPUT-CONTENT"))
        self.assertFalse(self.rows(db, "SELECT 1 FROM blobs WHERE data=?", (b"SECRET-INPUT-CONTENT",)))
        writes = self.rows(db, "SELECT path, pid FROM file_access WHERE op='write' AND path LIKE '%measure.py'")
        self.assertTrue(writes and all(pid for _, pid in writes))
        # The step view: after c1 the directory holds the second version of measure.py.
        tree = viewer.Archive(db).tree(summary["run_id"], c1)
        self.assertEqual({r["path"]: r["version"] for r in tree}["measure.py"], 2)
        run = self.rows(db, "SELECT exit_code, prompt, info FROM runs")[0]
        self.assertEqual(run[0], 0)
        self.assertEqual(run[1], "go")

    def test_switches(self):
        summary = agent_run.run(self.runner, self.prompt, str(self.box.root), self.box.root / "records", watch=[str(self.work)],
                                trace_options={"read_links": False, "files": False})
        db = summary["trace"]
        self.assertEqual(self.rows(db, "SELECT COUNT(*) FROM artifacts")[0][0], 0)
        self.assertEqual(self.rows(db, "SELECT COUNT(*) FROM file_access WHERE op='read'")[0][0], 0)
        self.assertGreater(self.rows(db, "SELECT COUNT(*) FROM events")[0][0], 0)

    def test_trace_off(self):
        summary = agent_run.run(self.runner, self.prompt, str(self.box.root), self.box.root / "records", trace=False)
        self.assertNotIn("trace", summary)
        self.assertFalse((self.box.root / "records" / summary["run_id"] / "trace.sqlite").exists())

    def test_copy_into_result_folder(self):
        from r2s_support import run_rec
        scene = self.box.root / "scene"
        code, _, err = run_rec("init", str(scene), "--inputs", str(self.box.inputs), "--manifest", str(self.box.manifest),
                               "--output-root", str(self.box.out), "--env", str(self.box.env), "--no-view")
        self.assertEqual(code, 0, err)
        summary = agent_run.run(self.runner, self.prompt, str(self.box.root), self.box.root / "records", scenes=[scene],
                                watch=[str(self.work)])
        copy = Path(summary["scenes"][0]["trace"])
        self.assertEqual(copy, self.box.out / "agent_trace" / f"{summary['run_id']}.sqlite")
        self.assertTrue(copy.is_file())

    def test_import_and_viewer(self):
        events = self.box.root / "events.jsonl"
        events.write_text("\n".join(json.dumps(e) for e in [{"ev": "say", "body": "hi"}, {"ev": "run", "id": "c", "cmd": "x", "rc": 0}]))
        (self.work / "a.py").write_bytes(b"print(1)\n")
        db = self.box.root / "imported.sqlite"
        recorder.import_stream(events, MAPPING, db, "r1", watch=[self.work], info={"runner": "fake"})
        self.assertEqual(self.rows(db, "SELECT COUNT(*) FROM events")[0][0], 2)
        self.assertIsNone(self.rows(db, "SELECT t FROM events")[0][0])  # unknown time stays null
        server = viewer.serve(self.box.root, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        get = lambda p: urllib.request.urlopen(base + p, timeout=10).read()
        archives = json.loads(get("/api/archives"))
        idx = next(a["index"] for a in archives if a["path"].endswith("imported.sqlite"))
        self.assertIn(b"Agent Trace", get("/"))
        runs = json.loads(get(f"/api/runs?a={idx}"))
        self.assertEqual(runs[0]["run_id"], "r1")
        evs = json.loads(get(f"/api/events?a={idx}&run=r1&kinds=command"))
        self.assertEqual([e["text"] for e in evs], ["x"])
        detail = json.loads(get(f"/api/event?a={idx}&id={evs[0]['id']}"))
        self.assertIn('"rc": 0', detail["raw"])
        files = json.loads(get(f"/api/artifacts?a={idx}&run=r1"))
        a_py = [f for f in files if f["path"] == "a.py"][0]
        sha = json.loads(get(f"/api/versions?a={idx}&run=r1&path=a.py"))["versions"][0]["sha"]
        self.assertEqual(get(f"/api/blob?a={idx}&sha={sha}"), b"print(1)\n")
        self.assertIn("+print(1)", get(f"/api/diff?a={idx}&new={sha}&name=a.py").decode())
        self.assertEqual(a_py["versions"], 1)


class RecorderDoesNotBlockWriters(unittest.TestCase):
    """The file recorder must never make an agent's atomic write fail (WinError 32 seen in ARS's run writer)."""

    def test_ars_atomic_writes_while_archiving(self):
        import os
        import tempfile
        from ars.agent_workflows_verified.driver.trace import files
        run = "0123456789abcdef0123456789abcdef"
        self.assertTrue(files._skipped(Path("w/.pending-abc"), []))
        self.assertTrue(files._skipped(Path(f"w/out/gate/c0ffee/ars/runs/local-run/{run}/receipt.json"), []))
        self.assertFalse(files._skipped(Path("w/out/runs/notes.json"), []))
        self.assertFalse(files._skipped(Path("w/evidence/render.json"), []))

        class Store:
            def __init__(self):
                self.paths = []

            def artifact(self, root, rel, change, **kw):
                self.paths.append(rel)

            def access(self, *a, **kw):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "out" / "gate" / "c0ffee" / "ars" / "runs" / "local-run" / run
            folder.mkdir(parents=True)
            target, errors, store = folder / "out.json", [], Store()
            recorder = files.FileRecorder(store, [tmp], reconcile_s=0.05, poll_s=0.01).start()
            try:
                for i in range(300):  # ARS atomic_json: .pending- temp file, then os.replace onto the target
                    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=folder)
                    with os.fdopen(fd, "w") as stream:
                        stream.write(str(i))
                    try:
                        os.replace(temp, target)
                    except OSError as exc:
                        errors.append(exc)
                        os.unlink(temp)
                (Path(tmp) / "notes.txt").write_text("agent file")
            finally:
                recorder.stop()
            self.assertEqual(errors, [])
            self.assertEqual(target.read_text(), "299")
            self.assertEqual(store.paths, ["notes.txt"])  # agent files are still archived, ARS run files never touched

    def test_archive_never_stores_its_own_database(self):
        import tempfile
        from ars.agent_workflows_verified.driver.trace import files
        with tempfile.TemporaryDirectory() as tmp:
            store = recorder.Store(Path(tmp) / "trace.sqlite", "r1")  # inside the watched root
            rec = files.FileRecorder(store, [tmp], reconcile_s=0.05, poll_s=0.01).start()
            try:
                (Path(tmp) / "notes.txt").write_text("agent file")
                for i in range(20):  # each event changes trace.sqlite-wal
                    store.event({"kind": "message", "text": str(i)}, None)
            finally:
                rec.stop()
                store.close()
            with sqlite3.connect(str(Path(tmp) / "trace.sqlite")) as db:
                paths = sorted({row[0] for row in db.execute("SELECT path FROM artifacts")})
            db.close()
            self.assertEqual(paths, ["notes.txt"])


class RecorderKeepsEveryWrite(unittest.TestCase):
    """Writes closer together than the polling interval (here from this process, so no Python hook reports them)."""

    class Store:
        def __init__(self):
            self.versions = []

        def artifact(self, root, rel, change, data=None, **_):
            self.versions.append((rel, change, data))

        def access(self, *args, **kwargs):
            pass

    def test_truncate_then_write_records_only_the_completed_version(self):
        import tempfile
        from unittest.mock import patch
        from ars.agent_workflows_verified.driver.trace import files
        store = self.Store()
        with tempfile.TemporaryDirectory() as tmp:
            rec = files.FileRecorder(store, [tmp])
            path = Path(tmp).resolve() / "notes"
            path.write_bytes(b"first")
            rec.capture(path)
            with path.open("wb") as writer:
                def finish_write(_):
                    writer.write(b"second")
                    writer.flush()
                with patch.object(files.time, "sleep", side_effect=finish_write):
                    rec.capture(path)
            rec.scan()
            self.assertEqual([data for _, _, data in store.versions], [b"first", b"second"])

    def test_quick_rewrites_in_a_root_and_a_new_subdirectory_are_all_stored(self):
        # Linux used to poll once per second (poll_s), so the first of two writes 0.3 s apart was never seen.
        import tempfile
        from ars.agent_workflows_verified.driver.trace import files
        store = self.Store()
        with tempfile.TemporaryDirectory() as tmp:
            rec = files.FileRecorder(store, [tmp], reconcile_s=30.0, poll_s=1.0).start()
            try:
                for text in ("one", "two"):
                    (Path(tmp) / "a.txt").write_text(text)
                    time.sleep(0.3)
                (Path(tmp) / "sub").mkdir()
                time.sleep(0.3)
                for text in ("three", "four"):
                    (Path(tmp) / "sub" / "b.txt").write_text(text)
                    time.sleep(0.3)
            finally:
                rec.stop()
        stored = {rel: [d for r, _, d in store.versions if r == rel and d] for rel, *_ in store.versions}
        self.assertEqual(stored.get("a.txt"), [b"one", b"two"], (rec.mode, store.versions))
        self.assertEqual(stored.get("sub/b.txt"), [b"three", b"four"], (rec.mode, store.versions))


if __name__ == "__main__":
    unittest.main()
