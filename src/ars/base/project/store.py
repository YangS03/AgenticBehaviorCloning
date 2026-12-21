"""Content-addressed directory bundles and SQLite project packs."""
from contextlib import closing, contextmanager, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4
import zlib

BUNDLE_SCHEMA = "ars.project-bundle.v1"
SAVE_SCHEMA = "ars.project-save.v1"
RECORD_SCHEMA = "ars.project-record.v1"
PACK_SCHEMA = "ars.project-pack.v2"
OLD_PACK_SCHEMAS = ("ars.project-pack.v1",)  # migrate() rewrites these; nothing else reads them
KINDS = ("recon", "scene", "exec")
CHUNK_BYTES = 64 * 2**20

# A pack stores each object on its own: zlib (level 6; the main env has no zstd) unless the object belongs to a file
# that is compressed already or a probe of its first MiB does not shrink by 1/16. Readers inflate only the objects they
# read, so opening a scene never inflates the plan media or the parts of the store it does not touch.
ZLIB_LEVEL = 6
PROBE_BYTES = 2**20
COMPRESSED_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".jpg", ".jpeg", ".png", ".webp", ".gif",
                       ".gz", ".tgz", ".zip", ".zst", ".xz", ".bz2", ".7z", ".br", ".lz4", ".ktx2", ".bundle")


def _codec(data, name=None):
    """('zlib', deflated) or ('', data): see COMPRESSED_SUFFIXES and PROBE_BYTES."""
    if not data or (name is not None and name.lower().endswith(COMPRESSED_SUFFIXES)):
        return "", data
    if len(data) > 4 * PROBE_BYTES:
        probe = data[:PROBE_BYTES]
        if len(zlib.compress(probe, ZLIB_LEVEL)) > len(probe) - len(probe) // 16:
            return "", data
    packed = zlib.compress(data, ZLIB_LEVEL)
    return ("zlib", packed) if len(packed) <= len(data) - len(data) // 16 else ("", data)


def _inflate(codec, blob):
    if codec == "":
        return blob
    if codec == "zlib":
        return zlib.decompress(blob)
    raise ValueError(f"unknown pack object codec {codec!r}")


def _pack_schema(conn, path):
    schema = conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0].decode()
    if schema in OLD_PACK_SCHEMAS:
        raise ValueError(f"{path} is an {schema} pack; convert it once with `ars project migrate {path}`")
    if schema != PACK_SCHEMA:
        raise ValueError(f"{path}: unsupported pack schema {schema}")


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lines(raw_lines, name, torn):
    rows = []
    for n, raw in enumerate(raw_lines, 1):
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            torn.append(f"{name}:{n}")
            continue
        rows.append((value, raw))
    return rows


def _index(path, torn):
    with path.open("rb") as stream:
        return _lines(stream, path.name, torn)


def _commit_save_line(store, line):
    with (store.path / "saves.jsonl").open("ab") as stream:
        stream.write(_encoded(line) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


class ProjectStore:
    path: Path
    kind: str
    project_id: str

    def __init__(self, path, *, durable=True):
        """durable=False (a throwaway work copy, e.g. bundle.pack_recon's) writes objects without fsync."""
        self.path = Path(path)
        self.durable = durable
        self._fresh = {}  # object sha256 -> (source file, offset, size) of the objects this instance wrote from files
        meta = json.loads((self.path / "bundle.json").read_bytes())
        self.kind, self.project_id = meta["kind"], meta["project_id"]
        self._record_ids = []
        self._record_offset = 0
        self._save_count = self._saved_records = 0

    @contextmanager
    def _writer(self):
        from ars.base.project.scene_repo import _Lock
        path = self.path.resolve()
        held = _Lock(path.with_name(path.name + ".writer.lock")).acquire(60.)
        try:
            yield
        finally:
            held.release()

    def _read_new_records(self, stream):
        stream.seek(self._record_offset)
        self._record_ids.extend(row["id"] for row, _ in _lines(stream, "records.jsonl", []))
        self._record_offset = stream.tell()

    @classmethod
    def create(cls, path, kind, *, durable=True) -> "ProjectStore":
        if kind not in KINDS:
            raise ValueError(kind)
        path = Path(path)
        path.mkdir()
        (path / "objects").mkdir()
        with (path / "bundle.json").open("xb") as stream:
            stream.write(_encoded(dict(schema=BUNDLE_SCHEMA, kind=kind,
                                       project_id=uuid4().hex, created_t=time.time())))
        (path / "records.jsonl").touch()
        (path / "saves.jsonl").touch()
        return cls(path, durable=durable)

    @classmethod
    def open(cls, path, *, durable=True) -> "ProjectStore":
        store = cls(path, durable=durable)
        with store._writer():
            for name in ("records.jsonl", "saves.jsonl"):
                with (store.path / name).open("rb+") as stream:
                    if stream.seek(0, os.SEEK_END):
                        stream.seek(-1, os.SEEK_END)
                        if stream.read(1) != b"\n":
                            stream.write(b"\n")
        return store

    def put_bytes(self, data: bytes) -> str:
        return self._put(data)[0]

    def _put(self, data):
        """(sha256, whether this call wrote the object)."""
        digest = _sha(data)
        target = self.path / "objects" / digest
        if target.exists():
            return digest, False
        tmp = target.with_name(f"{digest}.tmp-{os.getpid()}")
        with tmp.open("wb") as stream:
            stream.write(data)
            if self.durable:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(tmp, target)
        return digest, True

    def read_object(self, sha: str) -> bytes:
        # An object just written from a file is read from that file when it still holds it: the first read of a new
        # file is slow where a scanner opens every new file (Windows: ~10 ms each, 13k objects per run; pack()).
        if source := self._fresh.get(sha):
            path, offset, size = source
            with suppress(OSError), open(path, "rb") as stream:
                stream.seek(offset)
                if _sha(data := stream.read(size)) == sha:
                    return data
        return (self.path / "objects" / sha).read_bytes()

    def put_record(self, type: str, body: dict) -> str:
        with self._writer():
            rid = self.put_bytes(_encoded(dict(schema=RECORD_SCHEMA, type=type, body=body)))
            with (self.path / "records.jsonl").open("a+b") as stream:
                self._read_new_records(stream)
                seq = len(self._record_ids)
                stream.write(_encoded(dict(seq=seq, id=rid, schema=type, t=time.time())) + b"\n")
                stream.flush()
                self._record_offset = stream.tell()
                self._record_ids.append(rid)
        return rid

    def get_record(self, rid: str) -> dict:
        return json.loads(self.read_object(rid))

    def save(self, sources: dict, *, label: str = "", carry: bool = False) -> str:
        """A new save of `sources` ({name: directory}; a name may have several /-separated parts, e.g.
        plans/<id>). carry=True also keeps every entry of the previous save outside all source names, so a caller
        replaces some directories without materializing the rest."""
        with self._writer():
            return self._save(sources, label, carry)

    def _save(self, sources, label, carry):
        saves = self.saves()
        self._saved_records += sum(len(self.manifest(s["id"])["records_added"]) for s in saves[self._save_count:])
        self._save_count = len(saves)
        with (self.path / "records.jsonl").open("rb") as stream:
            self._read_new_records(stream)
        parent = saves[-1]["id"] if saves else None
        previous = self.manifest(parent)["entries"] if parent else {}
        entries = {}
        if carry:
            entries = {key: entry for key, entry in previous.items()
                       if not any(key.startswith(name + "/") for name in sources)}
        for name, root in sorted(sources.items()):
            if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in (".", "..") for part in name.split("/")):
                raise ValueError(f"invalid source name: {name}")
            root = Path(root)
            if root.is_symlink():
                raise ValueError(f"symlink: {root}")
            for directory, dirs, files in os.walk(root, followlinks=False):
                dirs.sort()
                for leaf in sorted(dirs + files):
                    path = Path(directory) / leaf
                    if path.is_symlink():
                        raise ValueError(f"symlink: {path}")
                for leaf in sorted(files):
                    path = Path(directory) / leaf
                    if leaf.endswith(("-wal", "-shm", "-journal")):
                        raise ValueError(f"SQLite owner must close first: {path}")
                    key = name + "/" + path.relative_to(root).as_posix()
                    entries[key] = _file_entry(self, path, previous.get(key))
        added = self._record_ids[self._saved_records:]
        line = dict(seq=len(saves), parent=parent, t=time.time(), label=label)
        manifest = dict(schema=SAVE_SCHEMA, project_id=self.project_id, **line,
                        entries=entries, records_added=added)
        sid = self.put_bytes(_encoded(manifest))
        with (self.path / "records.jsonl").open("ab") as stream:
            os.fsync(stream.fileno())
        _commit_save_line(self, dict(id=sid, **line))
        self._save_count += 1
        self._saved_records = len(self._record_ids)
        return sid

    def saves(self) -> list[dict]:
        return sorted((row for row, _ in _index(self.path / "saves.jsonl", [])), key=lambda row: row["seq"])

    def head(self) -> str | None:
        saves = self.saves()
        return saves[-1]["id"] if saves else None

    def manifest(self, save_id: str) -> dict:
        return json.loads(self.read_object(save_id))

    def records(self, save_id: str) -> list[str]:
        ids = []
        for save in self.saves():
            ids.extend(self.manifest(save["id"])["records_added"])
            if save["id"] == save_id:
                break
        return ids

    def materialize(self, save_id: str, dest, *, only=None) -> Path:
        """Write the files of one save under `dest`; `only` (e.g. ("git", "plans/<id>", "git/index.json")) limits it
        to those files and directories."""
        dest = Path(dest)
        dest.mkdir()
        for name, entry in self.manifest(save_id)["entries"].items():
            if only is not None and not any(name == part or name.startswith(part + "/") for part in only):
                continue
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as stream:
                for chunk in entry["chunks"]:
                    stream.write(self.read_object(chunk))
        return dest


def _file_entry(store, path, previous):
    # Reads ask for at most the bytes left: read(CHUNK_BYTES) allocates 64 MiB for every file, ~22 ms each on Windows.
    digest, size, chunks = hashlib.sha256(), 0, []
    with path.open("rb") as stream:
        total = os.fstat(stream.fileno()).st_size
        if previous is not None and previous["size"] <= total:
            prefix = previous["size"]
            while size < prefix:
                data = stream.read(min(CHUNK_BYTES, prefix - size))
                if not data:
                    break
                digest.update(data)
                size += len(data)
            if digest.copy().hexdigest() == previous["sha256"]:
                chunks = list(previous["chunks"])
            else:
                stream.seek(0)
                digest, size = hashlib.sha256(), 0
        while size < total and (data := stream.read(min(CHUNK_BYTES, total - size))):
            digest.update(data)
            chunk, written = store._put(data)
            if written:
                store._fresh[chunk] = (path, size, len(data))
            chunks.append(chunk)
            size += len(data)
    return dict(size=size, sha256=digest.hexdigest(), chunks=chunks)


class PackReader:
    def __init__(self, path):
        self._conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            _pack_schema(self._conn, path)
        except BaseException:
            self._conn.close()
            raise
        self.kind = self._conn.execute("SELECT value FROM meta WHERE key='kind'").fetchone()[0].decode()
        self.project_id = self._conn.execute("SELECT value FROM meta WHERE key='project_id'").fetchone()[0].decode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def saves(self) -> list[dict]:
        return [row for row, _ in _lines((r[0] for r in self._conn.execute(
            "SELECT line FROM saves ORDER BY seq")), "saves.jsonl", [])]

    def head(self) -> str | None:
        saves = self.saves()
        return saves[-1]["id"] if saves else None

    def manifest(self, save_id) -> dict:
        return json.loads(self.read_object(save_id))

    def read_object(self, sha) -> bytes:
        row = self._conn.execute("SELECT codec, data FROM objects WHERE sha256=?", (sha,)).fetchone()
        if row is None:
            raise KeyError(f"no object {sha} in the pack")
        return _inflate(*row)

    def read_file(self, save_id, name):
        for chunk in self.manifest(save_id)["entries"][name]["chunks"]:
            yield self.read_object(chunk)

    def get_record(self, rid) -> dict:
        return json.loads(self.read_object(rid))

    def close(self) -> None:
        self._conn.close()


def _pack_insert_save_row(conn, save, raw):
    conn.execute("INSERT INTO saves VALUES (?, ?, ?, ?)", (save["seq"], save["id"], save["parent"], raw))


def _chunk_names(manifest):
    """{chunk sha256: a file name holding it} for the codec choice; records and manifests have no name."""
    return {chunk: name for name, entry in manifest["entries"].items() for chunk in entry["chunks"]}


def _insert_object(conn, digest, data, name):
    codec, blob = _codec(data, name)
    inserted = conn.execute("INSERT OR IGNORE INTO objects VALUES (?, ?, ?, ?)",
                            (digest, len(data), codec, blob)).rowcount
    return inserted, inserted * len(blob)


CREATE_TABLES = """
    CREATE TABLE meta (key TEXT PRIMARY KEY, value BLOB NOT NULL);
    CREATE TABLE objects (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, codec TEXT NOT NULL, data BLOB NOT NULL);
    CREATE TABLE records (seq INTEGER PRIMARY KEY, id TEXT NOT NULL, line BLOB NOT NULL);
    CREATE TABLE saves (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, parent TEXT, line BLOB NOT NULL);
"""


def _pack_save(conn, store, save):
    manifest = store.manifest(save["id"])
    ids = {save["id"], *manifest["records_added"]}
    for entry in manifest["entries"].values():
        ids.update(entry["chunks"])
    names = _chunk_names(manifest)
    objects_added = bytes_added = 0
    with conn:
        for digest in sorted(ids):
            if conn.execute("SELECT 1 FROM objects WHERE sha256=?", (digest,)).fetchone():
                continue
            inserted, stored = _insert_object(conn, digest, store.read_object(digest), names.get(digest))
            objects_added += inserted
            bytes_added += stored
        first = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        records = _index(store.path / "records.jsonl", [])
        for seq, (row, raw) in enumerate(records[first:first + len(manifest["records_added"])], first):
            # Older concurrent writers could reuse a sequence number. Keep both events in append order.
            if row["seq"] != seq:
                row["seq"] = seq
                raw = _encoded(row) + b"\n"
            conn.execute("INSERT INTO records VALUES (?, ?, ?)", (row["seq"], row["id"], raw))
        raw = next(raw for row, raw in _index(store.path / "saves.jsonl", []) if row["seq"] == save["seq"])
        _pack_insert_save_row(conn, save, raw)
    return objects_added, bytes_added


def pack(bundle, out) -> dict:
    """Appends the saves of `bundle` (a store directory or an open ProjectStore) missing from the pack `out`."""
    store = bundle if isinstance(bundle, ProjectStore) else ProjectStore(bundle)
    out = Path(out)
    if not str(out).endswith(".ars" + store.kind):
        raise ValueError(f"expected .ars{store.kind}")
    new = not out.exists()
    target = out.with_name(f"{out.name}.tmp-{os.getpid()}") if new else out
    result = dict(pack=str(out), saves_added=0, objects_added=0, bytes_added=0)
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        if new:
            conn.executescript(CREATE_TABLES)
            with conn:
                conn.executemany("INSERT INTO meta VALUES (?, ?)", [
                    ("schema", PACK_SCHEMA.encode()), ("kind", store.kind.encode()),
                    ("project_id", store.project_id.encode()),
                    ("bundle_json", (store.path / "bundle.json").read_bytes())])
        else:
            _pack_schema(conn, out)
        if conn.execute("SELECT value FROM meta WHERE key='project_id'").fetchone()[0].decode() != store.project_id:
            raise ValueError("project_id differs")
        existing = dict(conn.execute("SELECT seq, id FROM saves"))
        saves = store.saves()
        for save in saves:
            if save["seq"] in existing and existing[save["seq"]] != save["id"]:
                raise ValueError("diverged")
        for save in saves:
            if save["seq"] not in existing:
                objects, size = _pack_save(conn, store, save)
                result["saves_added"] += 1
                result["objects_added"] += objects
                result["bytes_added"] += size
    if new:
        os.replace(target, out)
    return result


def unpack(pack_path, dest) -> Path:
    dest = Path(dest)
    dest.mkdir()
    (dest / "objects").mkdir()
    with PackReader(pack_path) as reader:
        conn = reader._conn
        (dest / "bundle.json").write_bytes(conn.execute("SELECT value FROM meta WHERE key='bundle_json'").fetchone()[0])
        for digest, codec, data in conn.execute("SELECT sha256, codec, data FROM objects"):
            (dest / "objects" / digest).write_bytes(_inflate(codec, data))
        for name in ("records", "saves"):
            with (dest / f"{name}.jsonl").open("wb") as stream:
                for (raw,) in conn.execute(f"SELECT line FROM {name} ORDER BY seq"):
                    stream.write(raw)
    return dest


def _verify(reader, objects, records, saves, torn):
    errors, bad = [], set()
    size = 0
    for digest in sorted(objects):
        data = reader.read_object(digest)
        size += len(data)
        if _sha(data) != digest:
            errors.append(f"object sha256: {digest}")
            bad.add(digest)
    for name, rows in (("records", records), ("saves", saves)):
        if [row["seq"] for row in rows] != list(range(len(rows))):
            errors.append(f"{name}: noncontiguous seq")
    record_ids = {row["id"] for row in records}
    parent = None
    for save in saves:
        sid = save["id"]
        if save["parent"] != parent:
            errors.append(f"save parent: {sid}")
        parent = sid
        if sid not in objects:
            errors.append(f"missing manifest: {sid}")
            continue
        if sid in bad:
            continue
        manifest = reader.manifest(sid)
        for name, entry in manifest["entries"].items():
            digest, length = hashlib.sha256(), 0
            for chunk in entry["chunks"]:
                if chunk not in objects:
                    errors.append(f"missing chunk: {chunk}")
                    continue
                data = reader.read_object(chunk)
                digest.update(data)
                length += len(data)
            if length != entry["size"] or digest.hexdigest() != entry["sha256"]:
                errors.append(f"file size/sha256: {sid}/{name}")
        for rid in manifest["records_added"]:
            if rid not in objects or rid not in record_ids:
                errors.append(f"missing record object/index: {rid}")
    return dict(ok=not errors, kind=reader.kind, project_id=reader.project_id,
                saves=len(saves), objects=len(objects), bytes=size, errors=errors, torn_lines=torn)


def migrate(path) -> dict:
    """Rewrite an old-schema pack (OLD_PACK_SCHEMAS: v1 stored every object raw) as PACK_SCHEMA in place. Records,
    saves and object bytes stay identical, so every save, scene_file_id and plan_id is unchanged; the file keeps its
    mode (sealed scenes are read-only). A current pack is left alone."""
    path = Path(path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as old:
        schema = old.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0].decode()
        if schema == PACK_SCHEMA:
            return dict(pack=str(path), migrated=False, schema=schema)
        if schema not in OLD_PACK_SCHEMAS:
            raise ValueError(f"{path}: unsupported pack schema {schema}")
        names = {}
        for (line,) in old.execute("SELECT line FROM saves ORDER BY seq"):
            (data,) = old.execute("SELECT data FROM objects WHERE sha256=?", (json.loads(line)["id"],)).fetchone()
            names.update(_chunk_names(json.loads(data)))
        target = path.with_name(f"{path.name}.migrate-{os.getpid()}")
        before = path.stat().st_size
        try:
            with closing(sqlite3.connect(target)) as new:
                new.execute("PRAGMA journal_mode=DELETE")
                new.executescript(CREATE_TABLES)
                with new:
                    new.executemany("INSERT INTO meta VALUES (?, ?)", [
                        (key, PACK_SCHEMA.encode() if key == "schema" else value)
                        for key, value in old.execute("SELECT key, value FROM meta")])
                    for name in ("records", "saves"):
                        columns = "seq, id, line" if name == "records" else "seq, id, parent, line"
                        new.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns.split(', ')))})",
                                        old.execute(f"SELECT {columns} FROM {name} ORDER BY seq"))
                    for digest, data in old.execute("SELECT sha256, data FROM objects"):
                        if _sha(data) != digest:
                            raise ValueError(f"{path}: object {digest} does not match its sha256; not migrated")
                        _insert_object(new, digest, data, names.get(digest))
            checked = verify(target)
            if not checked["ok"]:
                raise ValueError(f"{path}: migrated pack does not verify: {checked['errors'][:5]}")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    mode = path.stat().st_mode
    path.chmod(mode | 0o200)  # Windows cannot replace a read-only file
    os.replace(target, path)
    path.chmod(mode)
    return dict(pack=str(path), migrated=True, schema=PACK_SCHEMA, previous=schema, bytes_before=before,
                bytes_after=path.stat().st_size)


def verify(path) -> dict:
    path, torn = Path(path), []
    if path.is_dir():
        reader = ProjectStore(path)
        records = [row for row, _ in _index(path / "records.jsonl", torn)]
        saves = [row for row, _ in _index(path / "saves.jsonl", torn)]
        objects = {p.name for p in (path / "objects").iterdir() if ".tmp-" not in p.name}
        return _verify(reader, objects, records, saves, torn)
    with PackReader(path) as reader:
        conn = reader._conn
        records = [row for row, _ in _lines((r[0] for r in conn.execute(
            "SELECT line FROM records ORDER BY seq")), "records.jsonl", torn)]
        saves = [row for row, _ in _lines((r[0] for r in conn.execute(
            "SELECT line FROM saves ORDER BY seq")), "saves.jsonl", torn)]
        objects = {r[0] for r in conn.execute("SELECT sha256 FROM objects")}
        return _verify(reader, objects, records, saves, torn)
