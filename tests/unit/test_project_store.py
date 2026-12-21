import contextlib
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from ars.front.cli.main import main
from ars.base.project import store as project


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ["ARS_TEST_TMP"])
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="project-", dir=root))
        self.source = self.root / "source"
        self.source.mkdir()
        self.store = project.ProjectStore.create(self.root / "bundle", "recon")
        self.out = self.root / "saved.arsrecon"

    def test_pack_repeated_record_from_stale_plan_store(self):
        other = project.ProjectStore.open(self.store.path)
        rid = self.store.put_record("plan", {"version": 1})
        first = self.store.save({})
        project.pack(self.store, self.out)
        self.assertEqual(other.put_record("plan", {"version": 1}), rid)
        second = other.save({})
        self.assertEqual(other.manifest(second)["records_added"], [rid])
        index = self.store.path / "records.jsonl"
        rows = [json.loads(line) for line in index.read_bytes().splitlines()]
        self.assertEqual([row["seq"] for row in rows], [0, 1])

        # Reproduce the legacy index in desk-single, where both handles wrote seq 0.
        rows[1]["seq"] = 0
        index.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.assertEqual(project.pack(self.store, self.out)["saves_added"], 1)
        restored = project.ProjectStore(project.unpack(self.out, self.root / "restored"))
        self.assertEqual([s["id"] for s in restored.saves()], [first, second])
        self.assertEqual(restored.records(second), [rid, rid])
        self.assertTrue(project.verify(restored.path)["ok"])

    def test_objects_dedupe_and_append_reuse(self):
        rid = self.store.put_bytes(b"dedupe")
        obj = self.store.path / "objects" / rid
        before = obj.stat().st_mtime_ns
        self.assertEqual(self.store.put_bytes(b"dedupe"), rid)
        self.assertEqual(obj.stat().st_mtime_ns, before)
        self.assertEqual(list(obj.parent.iterdir()), [obj])

        other = self.root / "other"
        other.mkdir()
        initial = b"abcdefghijk"
        tail = b"lmnopqrstuv"
        (self.source / "file").write_bytes(initial)
        (other / "copy").write_bytes(initial)
        with patch.object(project, "CHUNK_BYTES", 8):
            s0 = self.store.save({"left": self.source, "right": other})
            entries = self.store.manifest(s0)["entries"]
            chunks = entries["left/file"]["chunks"]
            self.assertEqual(chunks, entries["right/copy"]["chunks"])
            self.assertEqual([self.store.read_object(c) for c in chunks], [initial[:8], initial[8:]])
            objects0 = {p.name for p in obj.parent.iterdir()}
            self.assertEqual(objects0, {rid, s0, *chunks})
            mtimes = {c: (obj.parent / c).stat().st_mtime_ns for c in chunks}

            with (self.source / "file").open("ab") as stream:
                stream.write(tail)
            s1 = self.store.save({"left": self.source, "right": other})
            entry = self.store.manifest(s1)["entries"]["left/file"]
            self.assertEqual(entry["chunks"][:len(chunks)], chunks)
            tail_chunks = entry["chunks"][len(chunks):]
            self.assertEqual([self.store.read_object(c) for c in tail_chunks], [tail[:8], tail[8:]])
            self.assertEqual(entry["size"], len(initial + tail))
            self.assertEqual(entry["sha256"], hashlib.sha256(initial + tail).hexdigest())
            self.assertEqual({p.name for p in obj.parent.iterdir()} - objects0, {s1, *tail_chunks})
            self.assertEqual({c: (obj.parent / c).stat().st_mtime_ns for c in chunks}, mtimes)

    def test_save_reads_at_most_the_bytes_a_file_holds(self):
        # read(CHUNK_BYTES) allocated 64 MiB per file: ~22 ms each on Windows, ~5 min for a run's 13k session files.
        sizes = {}
        for n, size in enumerate((0, 1, 9, 17, 24)):
            (self.source / f"f{n}").write_bytes(os.urandom(size))
            sizes[f"f{n}"] = size
        asked, real = [], Path.open

        def opened(path, *args, **kwargs):
            stream = real(path, *args, **kwargs)
            if path.parent != self.source:
                return stream
            read = stream.read

            class Counted:
                def __init__(self):
                    self.fileno, self.seek = stream.fileno, stream.seek

                def read(self, n=-1):
                    asked.append((path.name, n))
                    return read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    stream.close()
            return Counted()
        with patch.object(project, "CHUNK_BYTES", 8), patch.object(Path, "open", opened):
            save = self.store.save({"src": self.source})
        self.assertTrue(asked)
        self.assertTrue(all(0 < n <= min(8, sizes[name]) for name, n in asked), asked)
        entries = self.store.manifest(save)["entries"]
        for name, size in sizes.items():
            data = (self.source / name).read_bytes()
            self.assertEqual(b"".join(self.store.read_object(c) for c in entries[f"src/{name}"]["chunks"]), data)
            self.assertEqual(entries[f"src/{name}"]["sha256"], hashlib.sha256(data).hexdigest())

    def test_work_store_skips_fsync_and_packs_from_the_source_files(self):
        (self.source / "a").write_bytes(b"alpha" * 10)
        (self.source / "b").write_bytes(b"beta" * 10)
        counts = {}
        for durable in (True, False):
            store = project.ProjectStore.create(self.root / f"work-{durable}", "recon", durable=durable)
            with patch.object(project.os, "fsync") as fsync:
                store.save({"src": self.source})
            counts[durable] = fsync.call_count
        self.assertEqual(counts[True] - counts[False], 3, "two file objects and the manifest")
        chunk = store.manifest(store.head())["entries"]["src/a"]["chunks"][0]
        (store.path / "objects" / chunk).write_bytes(b"not read")  # pack() reads the source file while it holds the bytes
        self.assertEqual(store.read_object(chunk), b"alpha" * 10)
        project.pack(store, self.out)
        with project.PackReader(self.out) as reader:
            self.assertEqual(b"".join(reader.read_file(reader.head(), "src/a")), b"alpha" * 10)
        (self.source / "a").write_bytes(b"changed")  # a source that changed since: the object file is read
        self.assertEqual(store.read_object(chunk), b"not read")

    def test_save_chain_and_records(self):
        nested = self.source / "nested"
        nested.mkdir()
        original = {"file": b"version zero", "nested/other": b"original nested"}
        for name, data in original.items():
            (self.source / name).write_bytes(data)
        r0 = self.store.put_record("example", {"version": 0})
        s0 = self.store.save({"src": self.source}, label="zero")
        (self.source / "file").write_bytes(b"version one")
        r1 = self.store.put_record("example", {"version": 1})
        s1 = self.store.save({"src": self.source}, label="one")
        (self.source / "file").write_bytes(b"version two")
        (nested / "other").write_bytes(b"overwritten")
        self.store.put_record("example", {"version": 2})
        s2 = self.store.save({"src": self.source}, label="two")
        self.store.put_record("example", {"unsaved": True})

        saves = self.store.saves()
        self.assertEqual([s["seq"] for s in saves], [0, 1, 2])
        self.assertEqual([s["parent"] for s in saves], [None, s0, s1])
        self.assertEqual(self.store.head(), s2)
        entries = self.store.manifest(s1)["entries"]
        self.assertEqual(set(entries), {"src/file", "src/nested/other"})
        for name, data in {"src/file": b"version one", "src/nested/other": original["nested/other"]}.items():
            entry = entries[name]
            self.assertEqual(entry["size"], len(data))
            self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(self.store.records(s1), [r0, r1])

        dest = self.store.materialize(s0, self.root / "materialized")
        actual = {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
        self.assertEqual(actual, {"src/" + name: data for name, data in original.items()})

    def test_crash_mid_save_keeps_previous_save(self):
        file = self.source / "file"
        file.write_bytes(b"before")
        s0 = self.store.save({"src": self.source})
        file.write_bytes(b"after")
        with patch.object(project, "_commit_save_line", side_effect=RuntimeError("crash")):
            with self.assertRaises(RuntimeError):
                self.store.save({"src": self.source})
        self.assertEqual(self.store.head(), s0)
        self.assertTrue(project.verify(self.store.path)["ok"])

        project.pack(self.store.path, self.out)
        reopened = project.ProjectStore.open(self.store.path)
        reopened.put_record("example", {"second": True})
        s1 = reopened.save({"src": self.source})
        self.assertEqual(reopened.saves()[-1]["seq"], 1)
        self.assertEqual(reopened.saves()[-1]["parent"], s0)
        with patch.object(project, "_pack_insert_save_row", side_effect=RuntimeError("crash")):
            with self.assertRaises(RuntimeError):
                project.pack(reopened.path, self.out)
        report = project.verify(self.out)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["saves"], 1)
        with project.PackReader(self.out) as reader:
            self.assertEqual(reader.head(), s0)
            self.assertEqual(reader._conn.execute("SELECT COUNT(*) FROM records").fetchone()[0], 0)

        with (reopened.path / "saves.jsonl").open("ab") as stream:
            stream.write(b'{"seq": 9')
        report = project.verify(reopened.path)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["torn_lines"], ["saves.jsonl:3"])
        reopened = project.ProjectStore.open(reopened.path)
        s2 = reopened.save({"src": self.source})
        self.assertEqual(reopened.saves()[-1]["seq"], 2)
        self.assertEqual(reopened.saves()[-1]["parent"], s1)
        self.assertEqual(reopened.head(), s2)
        self.assertTrue(project.verify(reopened.path)["ok"])

    def test_pack_read_only_and_lazy(self):
        data = b"abcdefgh01234567tail"
        (self.source / "file").write_bytes(data)
        rid = self.store.put_record("example", {"text": "hello"})
        with patch.object(project, "CHUNK_BYTES", 8):
            sid = self.store.save({"src": self.source})
        project.pack(self.store.path, self.out)
        before_hash = hashlib.sha256(self.out.read_bytes()).hexdigest()
        before_mtime = self.out.stat().st_mtime_ns
        with project.PackReader(self.out) as reader:
            statements = []
            reader._conn.set_trace_callback(statements.append)
            self.assertEqual(reader.saves(), self.store.saves())
            manifest = reader.manifest(sid)
            self.assertEqual(manifest, self.store.manifest(sid))
            self.assertEqual(reader.get_record(rid), {
                "schema": project.RECORD_SCHEMA, "type": "example", "body": {"text": "hello"}})
            chunks = manifest["entries"]["src/file"]["chunks"]
            statements.clear()
            stream = reader.read_file(sid, "src/file")
            self.assertEqual(statements, [])
            self.assertEqual(next(stream), data[:8])
            self.assertEqual(len(statements), 2)  # Manifest and first chunk only.
            self.assertEqual(list(stream), [data[8:16], data[16:]])
            self.assertEqual(len(statements), 1 + len(chunks))
            self.assertEqual(list(reader.read_file(sid, "src/file")),
                             [self.store.read_object(c) for c in chunks])
            with self.assertRaises(sqlite3.OperationalError):
                reader._conn.execute("INSERT INTO meta VALUES ('write-test', X'00')")
        self.assertEqual(hashlib.sha256(self.out.read_bytes()).hexdigest(), before_hash)
        self.assertEqual(self.out.stat().st_mtime_ns, before_mtime)

    def test_pack_unpack_round_trip_byte_identical(self):
        (self.source / "empty").write_bytes(b"")
        large = self.source / "large"
        large.write_bytes(b"abcdefghijklmno")
        with patch.object(project, "CHUNK_BYTES", 8):
            for n in range(3):
                self.store.put_record("example", {"n": n})
                with large.open("ab") as stream:
                    stream.write(bytes([n]) * 9)
                self.store.save({"src": self.source}, label=str(n))
        result = project.pack(self.store.path, self.out)
        self.assertEqual(result["saves_added"], 3)
        dest = project.unpack(self.out, self.root / "unpacked")
        source_files = {p.relative_to(self.store.path).as_posix(): p.read_bytes()
                        for p in self.store.path.rglob("*") if p.is_file()}
        unpacked_files = {p.relative_to(dest).as_posix(): p.read_bytes()
                          for p in dest.rglob("*") if p.is_file()}
        self.assertEqual(set(source_files), set(unpacked_files))
        for name in source_files:
            self.assertEqual(source_files[name], unpacked_files[name], name)
        entries = self.store.manifest(self.store.head())["entries"]
        self.assertEqual(entries["src/empty"]["chunks"], [])
        self.assertGreater(len(entries["src/large"]["chunks"]), 1)

        self.store.put_record("example", {"n": 3})
        with large.open("ab") as stream:
            stream.write(b"fourth")
        with patch.object(project, "CHUNK_BYTES", 8):
            self.store.save({"src": self.source}, label="fourth")
        unsaved = self.store.put_record("example", {"unsaved": True})
        result = project.pack(self.store.path, self.out)
        self.assertEqual(result["saves_added"], 1)
        with project.PackReader(self.out) as reader:
            self.assertEqual(reader._conn.execute("SELECT COUNT(*) FROM objects WHERE sha256=?",
                                                  (unsaved,)).fetchone()[0], 0)
        for path in (self.store.path, self.out, dest):
            report = project.verify(path)
            self.assertTrue(report["ok"], report)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["project", "verify", str(self.out)]), 0)
        self.assertTrue(json.loads(output.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()


class PackCompressionTests(unittest.TestCase):

    def setUp(self):
        root = Path(os.environ["ARS_TEST_TMP"])
        root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="pack-v2-", dir=root))
        self.source = self.root / "source"
        self.source.mkdir()
        self.files = {"log.jsonl": b'{"step": 1, "ok": true}\n' * 4000, "frame.png": b"\x89PNG" + b"0" * 50000,
                      "noise.bin": os.urandom(70000), "empty": b""}
        for name, data in self.files.items():
            (self.source / name).write_bytes(data)
        self.store = project.ProjectStore.create(self.root / "bundle", "scene")
        self.store.save({"src": self.source})
        self.out = self.root / "saved.arsscene"
        project.pack(self.store.path, self.out)

    def codecs(self, path):
        with closing(sqlite3.connect(path)) as conn:
            names = {name: entry["chunks"][0] for name, entry in self.store.manifest(self.store.head())["entries"].items()
                     if entry["chunks"]}
            return {name: conn.execute("SELECT codec FROM objects WHERE sha256=?", (chunk,)).fetchone()[0]
                    for name, chunk in names.items()}

    def test_round_trip_and_skip_list(self):
        self.assertEqual(self.codecs(self.out), {"src/log.jsonl": "zlib", "src/frame.png": "", "src/noise.bin": ""})
        with project.PackReader(self.out) as reader:
            for name, data in self.files.items():
                self.assertEqual(b"".join(reader.read_file(reader.head(), "src/" + name)), data, name)
        dest = project.unpack(self.out, self.root / "unpacked")
        self.assertEqual(project.ProjectStore.open(dest).manifest(self.store.head()), self.store.manifest(self.store.head()))
        self.assertTrue(project.verify(self.out)["ok"])

    def test_v1_refused_then_migrated(self):
        v1 = self.root / "old.arsscene"
        with closing(sqlite3.connect(self.out)) as conn, closing(sqlite3.connect(v1)) as old:
            old.executescript("""CREATE TABLE meta (key TEXT PRIMARY KEY, value BLOB NOT NULL);
                CREATE TABLE objects (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, data BLOB NOT NULL);
                CREATE TABLE records (seq INTEGER PRIMARY KEY, id TEXT NOT NULL, line BLOB NOT NULL);
                CREATE TABLE saves (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, parent TEXT, line BLOB NOT NULL);""")
            with old:
                for key, value in conn.execute("SELECT key, value FROM meta"):
                    old.execute("INSERT INTO meta VALUES (?, ?)", (key, b"ars.project-pack.v1" if key == "schema" else value))
                for digest, size, codec, data in conn.execute("SELECT sha256, size, codec, data FROM objects"):
                    old.execute("INSERT INTO objects VALUES (?, ?, ?)", (digest, size, project._inflate(codec, data)))
                for seq, rid, line in conn.execute("SELECT seq, id, line FROM records"):
                    old.execute("INSERT INTO records VALUES (?, ?, ?)", (seq, rid, line))
                for seq, sid, parent, line in conn.execute("SELECT seq, id, parent, line FROM saves"):
                    old.execute("INSERT INTO saves VALUES (?, ?, ?, ?)", (seq, sid, parent, line))
        v1.chmod(0o444)
        with self.assertRaisesRegex(ValueError, "ars project migrate"):
            project.PackReader(v1)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["project", "migrate", str(v1)])
        report = json.loads(output.getvalue())["packs"][0]
        self.assertEqual((report["previous"], report["schema"]), ("ars.project-pack.v1", project.PACK_SCHEMA))
        self.assertLess(report["bytes_after"], report["bytes_before"])
        self.assertEqual(v1.stat().st_mode & 0o777, 0o444)
        self.assertEqual(self.codecs(v1), self.codecs(self.out))
        with project.PackReader(v1) as reader:
            self.assertEqual({n: b"".join(reader.read_file(reader.head(), "src/" + n)) for n in self.files}, self.files)
        self.assertFalse(project.migrate(v1)["migrated"])

    def test_carry_save_and_partial_materialize(self):
        other = self.root / "other"
        other.mkdir()
        (other / "new").write_bytes(b"replaced")
        self.store.save({"src/sub": other}, carry=True)
        entries = self.store.manifest(self.store.head())["entries"]
        self.assertEqual(set(entries), {f"src/{n}" for n in self.files} | {"src/sub/new"})
        dest = self.store.materialize(self.store.head(), self.root / "only", only=("src/log.jsonl", "src/sub"))
        self.assertEqual(sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()),
                         ["src/log.jsonl", "src/sub/new"])
