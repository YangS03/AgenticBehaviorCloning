"""Derived on-disk index of the knowledge tree: stdlib sqlite3 with FTS5. Never committed. Every query opens it, checks
shard mtime/size against its manifest, re-indexes only changed shards, and reads only the rows it returns, so no call
loads the whole tree.

Text matching. One FTS5 `unicode61` table holds six columns (titles+aliases, summary, statement, note, limits and
the rest, and for a test point the titles and aliases of its capability and groups). CJK runs
are indexed as overlapping character bigrams followed by the single characters, so a CJK query of any length is a
substring match (one character: that token; two or more: phrase of bigrams). The `trigram` tokenizer cannot match
the one- and two-character words most Chinese queries consist of. Latin words are prefix matches; an unknown word of
four or more letters is widened to known words found through a trigram index of the vocabulary and kept when their
similarity ratio is high enough (typo tolerance). Whitespace-separated terms are ANDed.

Ranking. FTS5 bm25 reads the whole document list of every query phrase (for its IDF), so it costs about 1 us per
matching document wherever the hits are. A query whose phrases match at most RANK_CAP documents in total is ranked by
bm25 with column weights 10/4/2/1/1/0.2. A broader one is ranked by field tier (title/alias, then summary, then statement,
then the rest) and within a tier in tree order, read as a stream; `info['broad']` tells the caller so it can narrow
the query with more terms or a subtree.

Loose pass. When the exact hits do not fill the requested page (or `fuzzy=True`), the query's CJK bigrams (a
one-character run as itself), its Latin terms (with the typo widening) and its CJK characters are ORed. Candidates
come from the rarest of these phrases first, at most RANK_CAP rowids read in all, so a broad loose query costs
about as much as a capped one; only the best few are then scored on their own indexed text: `match` is the share
of the query's bigrams and terms a hit contains. Order: field tier (the best field holding a matched bigram or
term; hits that match only characters come last), then `match`, then the share of query characters, then tree
order. Loose hits follow every exact hit and carry `fuzzy: true` and `match`; `info['fuzzy']` says the pass ran.
So a wrong or extra character, a different word order or one dead term among good ones still finds the node."""
import hashlib
import json
import os
import random
import sqlite3
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from ars.agent_workflows_verified.knowledge import links as code_links, relations as rel, store
from ars.agent_workflows_verified.knowledge.documents import LATIN, TOKEN, Near, columns

INDEX_SCHEMA = 'ars.ktree-index.v12'
WEIGHTS = (10.0, 4.0, 2.0, 1.0, 1.0, 0.2)  # head, summary, statement, note, limits, context (a test point's capability)
TYPO_MIN_LEN = 4
TYPO_RATIO = 0.75
TYPO_CANDIDATES = 4
MAX_LIMIT = 200
RANK_CAP = 10000  # documents bm25 may visit per query (sum over its phrases); also the loose-pass candidate cap
FUZZY_MIN_CHARS = 0.5  # share of the query's characters a loose hit needs when none of its bigrams or terms match
PAGE = 200


def default_path(root=None):
    """ARS_KNOWLEDGE_INDEX, else <ARS_CACHE_ROOT>/knowledge/, else <repo>/build/knowledge-index/ (git-ignored)."""
    explicit = os.environ.get('ARS_KNOWLEDGE_INDEX')
    if explicit:
        return Path(explicit)
    root = Path(root or store.default_root()).resolve()
    cache = os.environ.get('ARS_CACHE_ROOT')
    base = Path(cache) / 'knowledge' if cache else root.parents[1] / 'build' / 'knowledge-index'
    return base / f'{hashlib.sha1(str(root).encode()).hexdigest()[:12]}.sqlite'


def skey(node_id):
    """Sortable key: each component gets its digit count as prefix, so text order is tree (pre-)order and a subtree
    is the range [skey, skey + '/')."""
    return '.'.join(str(len(p)) + p for p in node_id.split('.'))


_DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS manifest(shard TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, lo INTEGER, hi INTEGER);
CREATE TABLE IF NOT EXISTS nodes(rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, skey TEXT UNIQUE, parent TEXT,
  depth INTEGER, kind TEXT, shard TEXT, title_zh TEXT, title_en TEXT, nchild INTEGER DEFAULT 0, json TEXT);
CREATE INDEX IF NOT EXISTS nodes_parent ON nodes(parent, skey);
CREATE INDEX IF NOT EXISTS nodes_kind ON nodes(kind, skey);
CREATE INDEX IF NOT EXISTS nodes_shard ON nodes(shard);
CREATE TABLE IF NOT EXISTS tags(node INTEGER, key TEXT, val TEXT);
CREATE INDEX IF NOT EXISTS tags_key ON tags(key, node);
CREATE INDEX IF NOT EXISTS tags_node ON tags(node);
CREATE TABLE IF NOT EXISTS vocab(rowid INTEGER PRIMARY KEY, term TEXT UNIQUE, n INTEGER);
CREATE TABLE IF NOT EXISTS vocab_shard(shard TEXT, term TEXT, n INTEGER);
CREATE INDEX IF NOT EXISTS vocab_shard_s ON vocab_shard(shard);
CREATE VIRTUAL TABLE IF NOT EXISTS vocab_tri USING fts5(term, tokenize='trigram');
CREATE TABLE IF NOT EXISTS links(node INTEGER, kind TEXT, target TEXT, file TEXT);
CREATE INDEX IF NOT EXISTS links_file ON links(file);
CREATE INDEX IF NOT EXISTS links_target ON links(target);
CREATE INDEX IF NOT EXISTS links_node ON links(node);
CREATE TABLE IF NOT EXISTS relations(node INTEGER, src TEXT, type TEXT, dst TEXT, cond TEXT);
CREATE INDEX IF NOT EXISTS relations_src ON relations(src);
CREATE INDEX IF NOT EXISTS relations_dst ON relations(dst);
CREATE INDEX IF NOT EXISTS relations_node ON relations(node);
"""
# porter: wiping, wiped and wipes match wipe (the columns are already lower-cased tokens, so CJK passes unchanged)
_FTS = "CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(head, summary, statement, note, limits, context{opts}, " \
       "tokenize='porter unicode61')"


class Index:
    """An open, up-to-date index of one tree root. Use `open_index`."""

    def __init__(self, conn, root, path, refreshed):
        self.conn = conn
        self.root = Path(root)
        self.path = path
        self.refreshed = refreshed  # shards re-indexed by this open

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ reads
    def node(self, node_id):
        row = self.conn.execute('SELECT json, nchild FROM nodes WHERE id=?', (node_id,)).fetchone()
        if row is None:
            raise KeyError(node_id)
        n = json.loads(row[0])
        n['children'] = row[1]
        return n

    def titles(self, ids):
        ids = sorted(set(ids))
        rows = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = 'SELECT id, title_zh, title_en FROM nodes WHERE id IN (%s)' % ','.join('?' * len(chunk))
            rows.update({r[0]: {'zh': r[1], 'en': r[2]} for r in self.conn.execute(q, chunk)})
        return rows

    def path_titles(self, rows):
        """{id: [{id, title}] for the ancestors} for a page of hit ids."""
        anc = {i: [i.rsplit('.', k)[0] for k in range(i.count('.'), 0, -1)] for i in rows}
        names = self.titles(a for chain in anc.values() for a in chain)
        return {i: [{'id': a, 'title': names[a]} for a in chain if a in names] for i, chain in anc.items()}


def _fts_options(conn):
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.probe USING fts5(a, content='', contentless_delete=1)")
        conn.execute('DROP TABLE temp.probe')
        return ", content='', contentless_delete=1"
    except sqlite3.OperationalError:
        return ''  # SQLite < 3.43: keep a content copy so rows can be deleted


def _scan(root):
    folder = Path(root) / store.TREE_DIR
    out = {}
    with os.scandir(folder) as entries:
        for e in entries:
            if e.name.endswith('.jsonl') and e.is_file():
                st = e.stat()
                out[e.name[:-6]] = (st.st_mtime_ns, st.st_size)
    return out


def _drop_shard(conn, shard):
    rows = [r[0] for r in conn.execute('SELECT rowid FROM nodes WHERE shard=?', (shard,))]
    for i in range(0, len(rows), 500):
        chunk = rows[i:i + 500]
        marks = ','.join('?' * len(chunk))
        conn.execute(f'DELETE FROM fts WHERE rowid IN ({marks})', chunk)
        conn.execute(f'DELETE FROM tags WHERE node IN ({marks})', chunk)
        conn.execute(f'DELETE FROM links WHERE node IN ({marks})', chunk)
        conn.execute(f'DELETE FROM relations WHERE node IN ({marks})', chunk)
    conn.execute('DELETE FROM nodes WHERE shard=?', (shard,))
    for term, n in conn.execute('SELECT term, n FROM vocab_shard WHERE shard=?', (shard,)).fetchall():
        conn.execute('UPDATE vocab SET n=n-? WHERE term=?', (n, term))
    gone = conn.execute('SELECT rowid FROM vocab WHERE n<=0').fetchall()
    conn.executemany('DELETE FROM vocab_tri WHERE rowid=?', gone)
    conn.execute('DELETE FROM vocab WHERE n<=0')
    conn.execute('DELETE FROM vocab_shard WHERE shard=?', (shard,))


def _add_shard(conn, root, shard):
    # tree order inside a shard, so a subtree below shard level is one contiguous rowid range
    nodes = sorted(store.read_shard(Path(root) / store.TREE_DIR / f'{shard}.jsonl'), key=lambda n: skey(n['id']))
    counts = {}
    node_rows, fts_rows, tag_rows = [], [], []
    near = Near(root, nodes)
    for n in nodes:
        cols = columns(n, near.context(n))
        for col in cols:
            for t in col.split():
                if LATIN.match(t):
                    counts[t] = counts.get(t, 0) + 1
        node_rows.append((n['id'], skey(n['id']), n['parent'], store.depth(n['id']), n['kind'], shard,
                          n['title']['zh'], n['title']['en'], json.dumps(n, ensure_ascii=False)))
        fts_rows.append(cols)
    cur = conn.cursor()
    cur.executemany('INSERT INTO nodes(id, skey, parent, depth, kind, shard, title_zh, title_en, json) '
                    'VALUES (?,?,?,?,?,?,?,?,?)', node_rows)
    ids = dict(conn.execute('SELECT id, rowid FROM nodes WHERE shard=?', (shard,)))
    cur.executemany('INSERT INTO fts(rowid, head, summary, statement, note, limits, context) VALUES (?,?,?,?,?,?,?)',
                    [(ids[n['id']], *cols) for n, cols in zip(nodes, fts_rows)])
    for n in nodes:
        for k, vals in n.get('tags', {}).items():
            tag_rows += [(ids[n['id']], k, str(v)) for v in vals]
    cur.executemany('INSERT INTO tags(node, key, val) VALUES (?,?,?)', tag_rows)
    cur.executemany('INSERT INTO links(node, kind, target, file) VALUES (?,?,?,?)',
                    [(ids[n['id']], *t) for n in nodes for t in code_links.targets(n)])
    cur.executemany('INSERT INTO relations(node, src, type, dst, cond) VALUES (?,?,?,?,?)',
                    [(ids[n['id']], n['id'], e.get('type'), e.get('to'), e.get('when') or '')
                     for n in nodes for e in rel.edges(n)])
    cur.executemany('INSERT INTO vocab_shard(shard, term, n) VALUES (?,?,?)', [(shard, t, c) for t, c in counts.items()])
    for t, c in counts.items():
        if conn.execute('UPDATE vocab SET n=n+? WHERE term=?', (c, t)).rowcount == 0:
            rowid = conn.execute('INSERT INTO vocab(term, n) VALUES (?,?)', (t, c)).lastrowid
            conn.execute('INSERT INTO vocab_tri(rowid, term) VALUES (?,?)', (rowid, t))
    outside = [n['parent'] for n in nodes if n['parent'] and store.shard_of(n['parent']) != shard]
    return outside, (min(ids.values(), default=0), max(ids.values(), default=-1))


def _refresh(conn, root, current, known):
    changed = sorted(s for s in current if known.get(s) != current[s])
    # a test point's search context comes from its capability, which may sit in the branch shard above its own
    above = [s for s in changed if store.depth(s) < store.SHARD_DEPTH]
    changed = sorted(set(changed) | {s for s in current for a in above if s.startswith(a + '.')})
    removed = sorted(s for s in known if s not in current)
    if not changed and not removed:
        return []
    with conn:
        for shard in changed + removed:
            _drop_shard(conn, shard)
            conn.execute('DELETE FROM manifest WHERE shard=?', (shard,))
        outside = set()
        for shard in changed:
            parents, span = _add_shard(conn, root, shard)
            outside.update(parents)
            conn.execute('INSERT INTO manifest VALUES (?,?,?,?,?)', (shard, *current[shard], *span))
        shards = changed + removed
        marks = ','.join('?' * len(shards))
        # child counts of re-indexed nodes and of the parents (in other shards) of their top nodes
        parents = sorted(outside | {r[0] for r in conn.execute(
            f'SELECT DISTINCT n.id FROM nodes n WHERE n.shard IN ({marks})', shards)})
        for i in range(0, len(parents), 500):
            chunk = parents[i:i + 500]
            conn.execute('UPDATE nodes SET nchild=(SELECT count(*) FROM nodes c WHERE c.parent=nodes.id) '
                         f'WHERE id IN ({",".join("?" * len(chunk))})', chunk)
        if removed:  # parents of removed shards' top nodes live in their branch shard
            conn.execute('UPDATE nodes SET nchild=(SELECT count(*) FROM nodes c WHERE c.parent=nodes.id) '
                         'WHERE depth<?', (store.SHARD_DEPTH,))
    return changed + removed


LOCK_TIMEOUT_S = 300  # a full build takes seconds; a writer holding the lock this long is stuck


def _connect(path, check_same_thread, readonly=False):
    target = Path(path).resolve().as_uri() + '?mode=ro' if readonly else str(path)
    return sqlite3.connect(target, uri=readonly, timeout=30, check_same_thread=check_same_thread)


def _known(conn):
    """{shard: (mtime_ns, size)} of an index of this schema, else None (no index, another schema, unreadable)."""
    try:
        if conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone() != (INDEX_SCHEMA,):
            return None
        return {s: (m, z) for s, m, z in conn.execute('SELECT shard, mtime_ns, size FROM manifest')}
    except sqlite3.DatabaseError:
        return None


def _reader(path, current, check_same_thread):
    """A read-only connection to the index at `path` when it is current (every shard as scanned) and not in WAL mode
    (which an older ARS used; a writer converts it), else None."""
    try:
        conn = _connect(path, check_same_thread, readonly=True) if path.is_file() else None
        if conn and (_known(conn) != current or conn.execute('PRAGMA journal_mode').fetchone() == ('wal',)):
            conn.close()
            return None
    except sqlite3.Error:
        return None
    return conn


def _create(conn, root):
    conn.executescript(_DDL)
    conn.execute(_FTS.format(opts=_fts_options(conn)))
    with conn:
        conn.execute("INSERT INTO meta VALUES ('schema', ?)", (INDEX_SCHEMA,))
        conn.execute("INSERT INTO meta VALUES ('root', ?)", (str(root.resolve()),))


def _lock(stream, path):
    """Exclusive OS lock on the open lock file (released when the process dies; _unlock)."""
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    while True:
        try:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                return msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            import fcntl
            return fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f'knowledge index {path} was locked by another writer for {LOCK_TIMEOUT_S} s') from None
            time.sleep(0.05)


def _unlock(stream):
    if os.name == 'nt':
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _build(path, root, current):
    """A new index built into a temporary file next to `path`, then moved into place; returns the shards indexed."""
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        conn = sqlite3.connect(temporary)
        try:
            _create(conn, root)
            refreshed = _refresh(conn, root, current, {})
        finally:
            conn.close()
        deadline = time.monotonic() + 30
        while True:  # Windows refuses to replace a file a reader still has open
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return refreshed


def _in_memory(path, root, current, check_same_thread):
    """The index refreshed in memory, from a copy of the one at `path` when that is readable: for a process that may
    read the index but not write it (an agent's sandbox, a stale shared index)."""
    conn = sqlite3.connect(':memory:', check_same_thread=check_same_thread)
    known = None
    with suppress(sqlite3.Error):
        disk = _connect(path, check_same_thread, readonly=True)
        try:
            disk.backup(conn)
        finally:
            disk.close()
        known = _known(conn)
    if known is None:
        conn.close()
        conn = sqlite3.connect(':memory:', check_same_thread=check_same_thread)
        _create(conn, root)
    return Index(conn, root, path, _refresh(conn, root, current, known or {}))


def open_index(root=None, path=None, *, rebuild=False, check_same_thread=True):
    """Open the index of `root`, re-indexing changed shards first; returns an Index. `check_same_thread=False` lets a
    caller that serialises its own calls (the viewer) use the connection from another thread.

    A current index opens read-only (`mode=ro`), so a reader needs no write access to the file or its folder (an
    agent's sandbox reading a shared ARS_KNOWLEDGE_INDEX). Writers hold the OS lock on <index>.lock, so concurrent
    openers never race: a new index (none yet, another schema, or `rebuild`) is built into a temporary file and moved
    into place; changed shards are re-indexed in place in one transaction (rollback journal: a read-only reader cannot
    create WAL's shared-memory file). Where the index folder is not writable, a stale index is refreshed in memory."""
    root = Path(root or store.default_root())
    path = Path(path) if path else default_path(root)
    current = _scan(root)
    if not rebuild and (conn := _reader(path, current, check_same_thread)):
        return Index(conn, root, path, [])
    try:
        return _write(path, root, current, rebuild, check_same_thread)
    except (OSError, sqlite3.OperationalError):  # no write access here (or a writer stuck past LOCK_TIMEOUT_S)
        if rebuild:
            raise
        return _in_memory(path, root, current, check_same_thread)


def _write(path, root, current, rebuild, check_same_thread):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + '.lock', 'a+b') as stream:
        _lock(stream, path)
        try:
            if not rebuild and (conn := _reader(path, current, check_same_thread)):  # refreshed while this one waited
                return Index(conn, root, path, [])
            conn = _connect(path, check_same_thread) if not rebuild and path.is_file() else None
            known = conn and _known(conn)
            if known is None:
                if conn:
                    conn.close()
                refreshed = _build(path, root, current)
                conn = _connect(path, check_same_thread)
            else:
                try:
                    conn.execute('PRAGMA journal_mode=DELETE')  # an index an older ARS left in WAL mode
                    refreshed = _refresh(conn, root, current, known)
                except BaseException:
                    conn.close()
                    raise
        finally:
            _unlock(stream)
    return Index(conn, root, path, refreshed)


# ---------------------------------------------------------------------- queries
def _typo_candidates(conn, word):
    from difflib import SequenceMatcher  # only on the typo path, to keep the per-call import cost low
    tri = sorted({word[i:i + 3] for i in range(len(word) - 2)})
    expr = ' OR '.join(f'"{t}"' for t in tri)
    rows = conn.execute('SELECT term FROM vocab_tri WHERE vocab_tri MATCH ? ORDER BY rank LIMIT 50', (expr,)).fetchall()
    if len(word) <= 6:  # a short word with a dropped or swapped letter may share no trigram: words with its first letter
        rows += conn.execute('SELECT term FROM vocab WHERE term>=? AND term<? AND length(term) BETWEEN ? AND ? LIMIT 2000',
                             (word[0], word[0] + '￿', len(word) - 2, len(word) + 2)).fetchall()
    scored = []
    for (term,) in set(rows):
        if abs(len(term) - len(word)) <= 2:
            ratio = SequenceMatcher(None, word, term).ratio()
            if ratio >= TYPO_RATIO:
                scored.append((-ratio, term))
    return [t for _, t in sorted(scored)[:TYPO_CANDIDATES]]


def _known_prefix(conn, word):
    """Some node holds a word with this prefix after stemming (wipe matches wiping): no typo widening then."""
    return conn.execute('SELECT 1 FROM fts WHERE fts MATCH ? LIMIT 1', (f'"{word}"*',)).fetchone()


def _limit(limit):
    return max(1, min(int(limit), MAX_LIMIT))


def _excluded(conn, facts):
    """Subtree ranges whose own tag filters reject `facts` ({tag: value or values}: a filter passes when one of its
    allowed values is among the fact's); a missing tag never excludes."""
    out = []
    for k, v in facts.items():
        vals = sorted({str(x) for x in ([v] if isinstance(v, (str, int, float)) else v)})
        if not vals:
            continue
        rows = conn.execute('SELECT n.skey FROM nodes n WHERE n.rowid IN (SELECT node FROM tags WHERE key=?) '
                            'AND NOT EXISTS (SELECT 1 FROM tags t WHERE t.node=n.rowid AND t.key=? AND t.val IN '
                            f'({",".join("?" * len(vals))}))', (k, k, *vals))
        out += [r[0] for r in rows]
    ranges = []
    for s in sorted(out):
        if not ranges or not (s >= ranges[-1][0] and s < ranges[-1][1]):
            ranges.append((s, s + '/'))
    return ranges


def _inside(s, ranges):
    return any(lo <= s < hi for lo, hi in ranges)


def _parse(conn, text):
    """[[alternative phrases] per ANDed part], typo substitutions; a phrase is (FTS5 text, prefix word or '')."""
    parts, typos = [], {}
    for term in text.split():
        for cjk, latin in TOKEN.findall(term):
            if cjk:
                bigrams = ' '.join(cjk[i:i + 2] for i in range(len(cjk) - 1))
                parts.append([(f'"{bigrams or cjk}"', '')])
                continue
            word = latin.lower()
            alts = [(f'"{word}"*', word)]
            if len(word) >= TYPO_MIN_LEN and LATIN.match(word) and not _known_prefix(conn, word):
                found = _typo_candidates(conn, word)
                if found:
                    typos[word] = found
                alts += [(f'"{t}"', '') for t in found]
            parts.append(alts)
    return parts, typos


def _expression(parts):
    return ' AND '.join('(' + ' OR '.join(p for p, _ in alts) + ')' for alts in parts)


def match_expression(conn, text):
    """FTS5 MATCH text for a user query, and the typo substitutions made ({word: [candidates]})."""
    parts, typos = _parse(conn, text)
    return _expression(parts), typos


def _documents(conn, phrase, prefix, cap):
    """Documents of one phrase, counted up to `cap` (Latin prefixes: occurrences from the vocabulary, an upper bound)."""
    if prefix:
        return conn.execute('SELECT sum(n) FROM (SELECT n FROM vocab WHERE term>=? AND term<? LIMIT 5000)',
                            (prefix, prefix + '\uffff')).fetchone()[0] or 0
    return conn.execute('SELECT count(*) FROM (SELECT rowid FROM fts WHERE fts MATCH ? LIMIT ?)',
                        (phrase, cap)).fetchone()[0]


def _broad(conn, parts):
    """True when bm25 would visit more than RANK_CAP documents for these phrases."""
    budget = RANK_CAP
    for alts in parts:
        for phrase, prefix in alts:
            budget -= _documents(conn, phrase, prefix, budget + 1)
            if budget < 0:
                return True
    return False


def _ranges(conn, under):
    """Rowid ranges (lo, hi) that cover the subtree `under`, in shard order; [] when the node is unknown."""
    s = skey(under)
    if store.depth(under) >= store.SHARD_DEPTH:  # inside one shard, which is stored in tree order
        lo = conn.execute('SELECT rowid FROM nodes WHERE skey>=? AND skey<? ORDER BY skey LIMIT 1', (s, s + '/'))
        hi = conn.execute('SELECT rowid FROM nodes WHERE skey>=? AND skey<? ORDER BY skey DESC LIMIT 1', (s, s + '/'))
        lo, hi = lo.fetchone(), hi.fetchone()
        return [(lo[0], hi[0])] if lo else []
    own = store.shard_of(under)
    rows = conn.execute('SELECT shard, lo, hi FROM manifest WHERE shard=? OR (shard>=? AND shard<?)',
                        (own, under + '.', under + '/')).fetchall()
    return [(lo, hi) for _, lo, hi in sorted(rows, key=lambda r: store.key(r[0]))]


def _tiers(expr):
    """Field tiers of a broad query: title/alias, summary, statement, then everything else."""
    head, summary, statement = (f'{{{c}}} : ({expr})' for c in ('head', 'summary', 'statement'))
    return [head, f'({summary}) NOT ({head})', f'(({statement}) NOT ({head})) NOT ({summary})',
            f'((({expr}) NOT ({head})) NOT ({summary})) NOT ({statement})']


def _loose_units(text, typos):
    """(units, chars): a unit is ('c', bigram or one-character run) or ('l', word, typo alternatives)."""
    units, chars = [], []
    for term in text.split():
        for cjk, latin in TOKEN.findall(term):
            if cjk:
                chars += [c for c in cjk if c not in chars]
                grams = [cjk[i:i + 2] for i in range(len(cjk) - 1)] or [cjk]
                units += [('c', g) for g in grams if ('c', g) not in units]
            else:
                word = latin.lower()
                if all(u[1] != word for u in units):
                    units.append(('l', word, tuple(typos.get(word, ()))))
    return units, chars


def _has(unit, words):
    if unit[0] == 'c':
        return unit[1] in words
    stem = rel.stem(unit[1])
    return any(w.startswith(unit[1]) or rel.stem(w).startswith(stem) for w in words) or any(a in words for a in unit[2])


def _loose(conn, units, chars, where, args, excluded, seen, want):
    """Scored loose candidates [(row, match)], at most `want` of them, and whether the candidate cap cut them.

    Stage 1 reads rowids only: each phrase is counted up to an equal share of RANK_CAP, then the rarest phrases are
    read first until RANK_CAP rowids, recording which bigrams/terms and characters each candidate matched and
    whether a bigram or term is in its title/aliases. Stage 2 scores the best few candidates on their own text."""
    phrases = []
    for i, u in enumerate(units):
        alts = [f'"{u[1]}"'] if u[0] == 'c' else [f'"{u[1]}"*'] + [f'"{a}"' for a in u[2]]
        phrases.append((' OR '.join(alts), i))
    phrases += [(f'"{c}"', -1 - j) for j, c in enumerate(chars) if ('c', c) not in units]
    cap = max(RANK_CAP, PAGE)
    per = max(cap // len(phrases), PAGE)
    count_sql = 'SELECT count(*) FROM (SELECT rowid FROM fts WHERE fts MATCH ? LIMIT ?)'
    counted = sorted((conn.execute(count_sql, (expr, per + 1)).fetchone()[0], key, expr) for expr, key in phrases)
    sql = 'SELECT fts.rowid, n.id, n.skey FROM fts CROSS JOIN nodes n ON n.rowid = fts.rowid WHERE fts MATCH ?' + \
          ''.join(' AND ' + w for w in where) + ' LIMIT ?'
    cand, budget, cut = {}, cap, False
    for count, key, expr in counted:  # rarest phrase first
        if not count:
            continue
        if count > budget:
            cut = True
            if cand:
                break
        read = 0
        for rowid, node_id, s in conn.execute(sql, [expr, *args, budget]):
            read += 1
            if node_id in seen or (excluded and _inside(s, excluded)):
                continue
            c = cand.setdefault(rowid, [set(), set(), False, s])
            (c[0] if key >= 0 else c[1]).add(key)
        if key >= 0:
            for (rowid,) in conn.execute('SELECT rowid FROM fts WHERE fts MATCH ? LIMIT ?',
                                         (f'{{head}} : ({expr})', budget)):
                if rowid in cand:
                    cand[rowid][2] = True
        if read == budget:  # the cap stopped this phrase
            cut = True
            break
        budget -= read
    rough = sorted(cand.items(), key=lambda kv: (not kv[1][0], not kv[1][2], -len(kv[1][0]), -len(kv[1][1]), kv[1][3]))
    best = [rowid for rowid, _ in rough[:want * 3 + PAGE // 10]]
    rows = []
    for i in range(0, len(best), 500):
        chunk = best[i:i + 500]
        rows += conn.execute('SELECT id, title_zh, title_en, kind, skey, json FROM nodes WHERE rowid IN (%s)'
                             % ','.join('?' * len(chunk)), chunk).fetchall()
    scored = []
    for r in rows:
        cols = [set(c.split()) for c in columns(json.loads(r[5]))]
        share = sum(any(_has(u, c) for c in cols) for u in units) / len(units)
        cshare = sum(any(ch in c for c in cols) for ch in chars) / len(chars) if chars else 0.0
        if not share and cshare < FUZZY_MIN_CHARS:
            continue
        if share:
            tier = next(i for i, c in enumerate(cols) if any(_has(u, c) for u in units))
        else:
            tier = len(cols) + next(i for i, c in enumerate(cols) if any(ch in c for ch in chars))
        scored.append(((tier, -share, -cshare, r[4]), r, round(share, 2)))
    scored.sort(key=lambda s: s[0])
    return [(r, share) for _, r, share in scored[:want]], cut


def search(index, text, *, limit=20, offset=0, under='', kinds=None, levels=None, facts=None,
           fuzzy=False):
    """Ranked hits {id, title, kind, path} for `text`, then loose hits (also {fuzzy: true, match}) when the exact
    hits do not fill the page or `fuzzy`; returns (hits, info) with info = {typos, more, broad, fuzzy}."""
    conn = index.conn
    parts, typos = _parse(conn, text)
    if not parts:
        return [], {'typos': typos, 'more': False, 'broad': False, 'fuzzy': False}
    expr = _expression(parts)
    where, args = [], []
    if under:
        s = skey(under)
        where.append('+n.skey >= ? AND +n.skey < ?')
        args += [s, s + '/']
    for col, values in (('n.kind', kinds), ('n.depth', levels)):
        if values:
            where.append(f'+{col} IN ({",".join("?" * len(values))})')
            args += list(values)
    limit = _limit(limit)
    excluded = _excluded(conn, facts) if facts else []
    broad = _broad(conn, parts)
    # CROSS JOIN keeps the full-text match as the outer loop; the node filters are checked per hit.
    sql = 'SELECT n.id, n.title_zh, n.title_en, n.kind, n.skey, fts.rowid FROM fts CROSS JOIN nodes n ' \
          'ON n.rowid = fts.rowid WHERE fts MATCH ?' + ''.join(' AND ' + w for w in where)

    def pages():
        if not broad:
            ranked = sql + f' ORDER BY bm25(fts, {", ".join(map(str, WEIGHTS))}), n.skey LIMIT ? OFFSET ?'
            pos = 0
            while True:
                chunk = conn.execute(ranked, [expr, *args, PAGE, pos]).fetchall()
                yield chunk
                if len(chunk) < PAGE:
                    return
                pos += PAGE
        streamed = sql + ' AND fts.rowid > ? AND fts.rowid <= ? ORDER BY fts.rowid LIMIT ?'
        spans = _ranges(conn, under) if under else [(-1, 2 ** 62)]
        for tier in _tiers(expr):
            for lo, hi in spans:
                cursor = lo - 1
                while True:
                    chunk = conn.execute(streamed, [tier, *args, cursor, hi, PAGE]).fetchall()
                    yield chunk
                    if len(chunk) < PAGE:
                        break
                    cursor = chunk[-1][5]

    offset = int(offset)
    need = offset + limit + 1
    rows = []
    for chunk in pages():
        rows += [r for r in chunk if not (excluded and _inside(r[4], excluded))]
        if len(rows) >= need:
            break
    rows = [(r, None) for r in rows[:need]]
    ran = len(rows) < need and (fuzzy or len(rows) < offset + limit)
    if ran:
        units, chars = _loose_units(text, typos)
        loose, cut = _loose(conn, units, chars, where, args, excluded, {r[0] for r, _ in rows}, need - len(rows))
        rows += loose
        broad = broad or cut
    hits = [{'id': r[0], 'title': {'zh': r[1], 'en': r[2]}, 'kind': r[3],
             **({'fuzzy': True, 'match': share} if share is not None else {})} for r, share in rows[offset:]]
    more, hits = len(hits) > limit, hits[:limit]
    paths = index.path_titles([h['id'] for h in hits])
    errs = dict(conn.execute(f"SELECT id, json_array_length(json, '$.errors') FROM nodes WHERE id IN ({','.join('?' * len(hits))})",
                             [h['id'] for h in hits])) if hits else {}
    for h in hits:
        h['path'], h['related'] = paths[h['id']], rel.related(index, h['id'], brief=True)
        if errs.get(h['id']):
            h['errors'] = errs[h['id']]
    return hits, {'typos': typos, 'more': more, 'broad': broad, 'fuzzy': ran}


BRIEF_CHARS = 160  # one-line child summaries in browse pages: a test point's `tests` fits whole


def _brief(text):
    return text if len(text) <= BRIEF_CHARS else text[:BRIEF_CHARS - 1] + '…'


def browse(index, node_id='', *, limit=50, after='', lang='zh'):
    """The node (summary, split, note, how_to_use, entry, statement, tests, params; no children list) with a page of
    one-line children (title and a brief in `lang`, English where that language is missing: a test point's `tests`,
    else the summary or statement) after `after`."""
    conn = index.conn
    limit = _limit(limit)
    out = {'id': node_id, 'path': []}
    if node_id:
        n = index.node(node_id)
        out.update({k: n[k] for k in ('kind', 'title', 'summary', 'split', 'note', 'how_to_use', 'entry', 'statement',
                                      'example', 'tests', 'params', 'param_info', 'aliases', 'tags', 'flag', 'needs',
                                      'children', 'errors') if k in n})
        out['refs'] = len(n['refs'])
        out['path'] = index.path_titles([node_id])[node_id]
    start = skey(after) if after else ''
    if lang not in store.LANGS:
        raise ValueError(f'lang is one of {store.LANGS}')
    # a capability-tree statement is a plain English string: json_extract of '$.statement.en' gives NULL for it
    # a test point's brief is what it tests (what the solver must do); other nodes' is their summary or statement
    rows = conn.execute(f"SELECT id, title_zh, title_en, kind, nchild, coalesce(CASE kind WHEN 'testpoint' THEN "
                        f"coalesce(json_extract(json, '$.tests.{lang}'), json_extract(json, '$.tests.en')) END, "
                        f"json_extract(json, '$.summary.{lang}'), "
                        f"json_extract(json, '$.statement.{lang}'), json_extract(json, '$.summary.en'), "
                        "json_extract(json, '$.statement.en'), CASE json_type(json, '$.statement') WHEN 'text' THEN "
                        "json_extract(json, '$.statement') END, ''), coalesce(json_array_length(json, '$.errors'), 0) "
                        'FROM nodes WHERE parent=? AND skey>? ORDER BY skey LIMIT ?', (node_id, start, limit + 1)).fetchall()
    out['rows'] = [{'id': r[0], 'title': {'zh': r[1], 'en': r[2]}, 'kind': r[3], 'children': r[4], 'brief': _brief(r[5]),
                    **({'errors': r[6]} if r[6] else {})} for r in rows[:limit]]
    out['next'] = rows[limit - 1][0] if len(rows) > limit else ''
    return out


def ancestors(index, node_id):
    """The path from the top branch down to node_id: one entry per node with its summary (or statement) and split."""
    ids = [node_id]
    while '.' in ids[-1]:
        ids.append(ids[-1].rpartition('.')[0])
    out = []
    for i in reversed(ids):
        n = index.node(i)
        e = {k: n[k] for k in ('id', 'kind', 'title', 'summary', 'split', 'statement', 'note') if k in n}
        out.append(e)
    return out


def siblings(index, node_id, *, limit=50, after='', lang='zh'):
    """A page of the other children of node_id's parent, one line each (as browse rows)."""
    index.node(node_id)  # KeyError for an unknown id
    parent = node_id.rpartition('.')[0]
    page = browse(index, parent, limit=limit + 1, after=after, lang=lang)
    rows = [r for r in page['rows'] if r['id'] != node_id]
    more = bool(page['next']) or len(rows) > limit
    rows = rows[:_limit(limit)]
    return {'id': node_id, 'parent': parent, 'rows': rows, 'next': rows[-1]['id'] if more and rows else ''}


def get(index, node_id):
    """The stored node plus its child count, ancestor titles and generated `related` block (relations.related)."""
    n = index.node(node_id)
    n['path'] = index.path_titles([node_id])[node_id]
    n['related'] = rel.related(index, node_id)
    return n


def applicable(index, facts, *, under='', limit=50, after=''):
    """Leaves under `under` (in tree order, after `after`) that no tag filter on them or an ancestor rejects.
    A filter is {tag: [allowed values]}; a tag missing from the filter or from `facts` does not exclude."""
    conn = index.conn
    limit = _limit(limit)
    lo, hi = (skey(under), skey(under) + '/') if under else ('', '￿')
    if after:
        lo = max(lo, skey(after) + '\x00')
    gaps, cursor = [], lo
    for elo, ehi in _excluded(conn, facts or {}):
        if ehi <= cursor or elo >= hi:
            continue
        if elo > cursor:
            gaps.append((cursor, elo))
        cursor = max(cursor, ehi)
    if cursor < hi:
        gaps.append((cursor, hi))
    rows = []
    for glo, ghi in gaps:
        rows += conn.execute("SELECT id, title_zh, title_en FROM nodes WHERE kind='leaf' AND skey>=? AND skey<? "
                             'ORDER BY skey LIMIT ?', (glo, ghi, limit + 1 - len(rows))).fetchall()
        if len(rows) > limit:
            break
    hits = [{'id': r[0], 'title': {'zh': r[1], 'en': r[2]}} for r in rows[:limit]]
    return hits, (hits[-1]['id'] if len(rows) > limit else '')


SAMPLE_CAP = 200000  # candidates one draw may read; a bigger pool needs under, kinds or levels
SAMPLE_WEIGHTS = ('uniform', 'balanced', 'fresh')


def sample(index, *, count=1, under='', kinds=None, levels=None, facts=None, seed=None, weight='uniform'):
    """Draw `count` distinct nodes below `under` (kinds, levels and tag facts filter as in search); returns (hits, info)
    with info = {seed, candidates, weight}. The same seed and tree give the same draw. Weights: uniform (every
    candidate alike), balanced (every child subtree on the way down alike, so a big branch does not crowd out a small
    one), fresh (1 / (1 + usage.chosen): rarely chosen nodes first). A node whose `needs` names a missing framework
    piece is skipped with its subtree until that piece exists."""
    if weight not in SAMPLE_WEIGHTS:
        raise ValueError(f'weight {weight!r} not in {SAMPLE_WEIGHTS}')
    conn = index.conn
    where, args = [], []
    if under:
        index.node(under)  # KeyError for an unknown id
        s = skey(under)
        where.append('skey > ? AND skey < ?')
        args += [s, s + '/']
    for col, values in (('kind', kinds), ('depth', levels)):
        if values:
            where.append(f'{col} IN ({",".join("?" * len(values))})')
            args += list(values)
    sql = ("SELECT id, skey, coalesce(json_extract(json, '$.usage.chosen'), 0) FROM nodes"
           + (' WHERE ' + ' AND '.join(where) if where else '') + ' ORDER BY skey LIMIT ?')
    rows = conn.execute(sql, [*args, SAMPLE_CAP + 1]).fetchall()
    if len(rows) > SAMPLE_CAP:
        raise ValueError(f'over {SAMPLE_CAP} candidates: narrow the draw with under, kinds or levels')
    excluded = (_excluded(conn, facts) if facts else []) + [(s, s + '/') for (s,) in conn.execute(  # `needs`: a
        "SELECT skey FROM nodes WHERE json_extract(json, '$.needs') IS NOT NULL")]  # missing coupling, never drawn
    rows = [r for r in rows if not _inside(r[1], excluded)]
    seed = random.SystemRandom().randrange(2 ** 31) if seed is None else int(seed)
    rng = random.Random(seed)
    base = store.depth(under) if under else 0
    if weight == 'balanced':
        options = {}
        for node_id, _, _ in rows:
            parts = node_id.split('.')
            for d in range(base + 1, len(parts) + 1):
                options.setdefault('.'.join(parts[:d - 1]), set()).add('.'.join(parts[:d]))

        def w(row):
            parts, out = row[0].split('.'), 1.0
            for d in range(base + 1, len(parts) + 1):
                out /= len(options['.'.join(parts[:d - 1])])
            return out
    elif weight == 'fresh':
        def w(row):
            return 1.0 / (1 + int(row[2]))
    else:
        def w(row):
            return 1.0
    keyed = sorted(((rng.random() ** (1.0 / w(r)), r[1], r[0]) for r in rows), reverse=True)  # weighted, no replacement
    ids = [node_id for _, _, node_id in keyed[:max(0, int(count))]]
    names = index.titles(ids)
    kinds_of = dict(conn.execute(f'SELECT id, kind FROM nodes WHERE id IN ({",".join("?" * len(ids))})', ids)) if ids else {}
    paths = index.path_titles(ids)
    hits = [{'id': i, 'title': names[i], 'kind': kinds_of[i], 'path': paths[i]} for i in ids]
    return hits, {'seed': seed, 'candidates': len(rows), 'weight': weight}


linked = code_links.linked  # reverse links (links.py)


def stats(index):
    conn = index.conn
    kinds = dict(conn.execute('SELECT kind, count(*) FROM nodes GROUP BY kind'))
    return {'path': str(index.path), 'nodes': sum(kinds.values()), 'kinds': kinds,
            'shards': conn.execute('SELECT count(*) FROM manifest').fetchone()[0],
            'bytes': sum(p.stat().st_size for p in (index.path, Path(str(index.path) + '-wal')) if p.exists()),
            'refreshed': len(index.refreshed)}
