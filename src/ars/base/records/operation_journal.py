"""Durable command identities and bounded playback intervals; no physics imports.

Durability contract (see INTERFACES.md): one persistent connection in WAL mode with
synchronous=NORMAL and one transaction per command. A process crash keeps every committed
command; a power loss may lose the last few committed commands, but the database itself is
never corrupted (WAL replay or rollback on the next open).
"""
import json
import sqlite3
import threading


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


SCHEMA = (
    "CREATE TABLE identity (value TEXT NOT NULL)",
    """CREATE TABLE requests (
        request_id TEXT PRIMARY KEY COLLATE BINARY,
        sequence INTEGER UNIQUE NOT NULL,
        command TEXT NOT NULL,
        state TEXT NOT NULL,
        digest TEXT)""",
    """CREATE TABLE intervals (
        id INTEGER PRIMARY KEY,
        start TEXT NOT NULL,
        finish TEXT)""",
)


class OperationJournal:
    def __init__(self, context):
        self.path = context.path / "operations.sqlite"
        self.identity = context.identity()
        # A new service cannot infer the outcome of a crashed physical process.
        if self.path.exists():
            raise ValueError("operation journal already exists; use a new run")
        self._lock = threading.RLock()
        # Intents whose rows are not yet committed: a failed commit can still re-insert them.
        self._intents = {}
        # Autocommit mode: transactions are explicit, so one command is one BEGIN..COMMIT.
        self._db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            # One transaction for the schema (executescript would commit it statement by statement).
            self._db.execute("BEGIN IMMEDIATE")
            for statement in SCHEMA:
                self._db.execute(statement)
            self._db.execute("INSERT INTO identity VALUES (?)", (encoded(self.identity),))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.close()
            raise

    @property
    def closed(self):
        return self._db is None

    @property
    def in_transaction(self):
        with self._lock:
            return self._db is not None and self._db.in_transaction

    def _connection(self):
        if self._db is None:
            raise OSError("operation journal closed")
        return self._db

    def _write(self, sql, args):
        """Run one statement inside the open command transaction, or as its own transaction."""
        with self._lock:
            db = self._connection()
            if db.in_transaction:
                return db.execute(sql, args)
            db.execute("BEGIN IMMEDIATE")
            try:
                cursor = db.execute(sql, args)
                db.execute("COMMIT")
                return cursor
            except BaseException:
                db.rollback()
                raise

    def lookup(self, rid):
        with self._lock:
            return self._connection().execute(
                "SELECT command,state,digest,sequence FROM requests WHERE request_id=?", (rid,)).fetchone()

    def begin(self, command, sequence):
        """Open this command's transaction and insert its PENDING intent (committed by complete or settle)."""
        rid = command["request_id"]
        text = encoded(command)
        with self._lock:
            db = self._connection()
            opened = not db.in_transaction
            if opened:
                db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO requests VALUES (?,?,?,'PENDING',NULL)", (rid, sequence, text))
            except BaseException:
                if opened:
                    db.rollback()
                raise
            self._intents[rid] = (sequence, text)

    def complete(self, rid, digest):
        """Mark COMPLETE and commit the command transaction; re-insert an intent lost to a failed commit."""
        with self._lock:
            db = self._connection()
            opened = not db.in_transaction
            if opened:
                db.execute("BEGIN IMMEDIATE")
            try:
                updated = db.execute("UPDATE requests SET state='COMPLETE',digest=? WHERE request_id=?",
                                     (digest, rid)).rowcount
                if not updated:
                    if rid not in self._intents:
                        raise OSError("operation journal has no intent for this request")
                    sequence, text = self._intents[rid]
                    db.execute("INSERT INTO requests VALUES (?,?,?,'COMPLETE',?)", (rid, sequence, text, digest))
                db.execute("COMMIT")
            except BaseException:
                db.rollback()
                raise
            self._intents.pop(rid, None)

    def _commit_or_rollback(self):
        db = self._db
        if db is None or not db.in_transaction:
            return
        try:
            db.execute("COMMIT")
        except sqlite3.Error:
            try:
                db.rollback()
            except sqlite3.Error:
                pass

    def settle(self):
        """Commit what the open command transaction holds when the command cannot complete.

        The PENDING row then records an unknown outcome on disk, as a crash would. If the commit
        fails the transaction is rolled back; the retained intent is re-inserted by ``complete``.
        Never raises: the caller is already reporting the original recording failure.
        """
        with self._lock:
            self._commit_or_rollback()

    def open(self):
        """Start one command's transaction; every journal write until complete/settle joins it."""
        with self._lock:
            db = self._connection()
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")

    def abort(self, rid):
        """The command ``rid`` will not execute: drop its intent and keep earlier writes of the
        transaction (an interval finish), rolling back if they cannot be committed. Never raises."""
        with self._lock:
            self._intents.pop(rid, None)
            self._commit_or_rollback()

    def start_interval(self, value):
        return self._write("INSERT INTO intervals(start) VALUES (?)", (encoded(value),)).lastrowid

    def finish_interval(self, key, value):
        text = encoded(value)
        with self._lock:
            db = self._connection()
            opened = not db.in_transaction
            if opened:
                db.execute("BEGIN IMMEDIATE")
            try:
                previous = db.execute("SELECT finish FROM intervals WHERE id=?", (key,)).fetchone()
                if previous is None or previous[0] not in (None, text):
                    raise ValueError("interval completion conflicts")
                db.execute("UPDATE intervals SET finish=? WHERE id=?", (text, key))
                if opened:
                    db.execute("COMMIT")
            except BaseException:
                if opened:
                    db.rollback()
                raise

    def close(self):
        """Commit an interrupted command's PENDING intent, checkpoint the WAL and close. Idempotent."""
        with self._lock:
            db, self._db = self._db, None
            if db is None:
                return
            try:
                if db.in_transaction:
                    try:
                        db.execute("COMMIT")
                    except sqlite3.Error:
                        db.rollback()
                try:
                    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass
            finally:
                db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def inspect_journal(path):
    """Read-only summary: an unfinished interval never claims a durable endpoint.

    The journal is in WAL mode; a read-only connection sees every committed transaction,
    including those still in ``operations.sqlite-wal`` while the worker runs.
    """
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("operation journal integrity check failed")
        counts = dict(db.execute("SELECT state,count(*) FROM requests GROUP BY state"))
        intervals, unfinished = db.execute(
            "SELECT count(*),coalesce(sum(finish IS NULL),0) FROM intervals").fetchone()
        return dict(schema="ars.operation-journal-summary.v1", identity=json.loads(
            db.execute("SELECT value FROM identity").fetchone()[0]),
            requests=counts, intervals=intervals, unfinished_intervals=unfinished,
            complete=not unfinished and not counts.get("PENDING", 0),
            coverage="OPERATIONS_ONLY", continuous_frames=False)
    finally:
        db.close()
