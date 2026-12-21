"""Checkpoint format v3: one `checkpoints/` directory per RunContext.

    checkpoints/
      index.sqlite                 the only index (meta, identities, branches, checkpoints, refs)
      config.json                  effective config + sha256
      identity/<sha256>.json       canonical identity JSON, written once, content-addressed
      blobs/<checkpoint_id>.npz    np.savez: __manifest__ (uint8 JSON) + one member per field, named by the field
      receipts/<kind>-<id>.json    begin / ready / saved / restored receipts
      exports/<export_id>/         export bundles

Loading never unpickles. No physics import, so `ars checkpoint inspect|verify|diff|prune` runs anywhere with numpy;
numpy is imported only inside the array functions (light-package rule in ars.front.cli.dev).
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import uuid
import zipfile

from ars.base.records.artifacts import atomic_json, checked_root
from ars.base.contracts.checkpoint import (Field, KEEP_MODES, ProviderEntry, SceneCheckpoint, MAX_CHECKPOINT_BYTES,
                                           MAX_DISK_BYTES, MAX_METADATA_BYTES)

FILE_SCHEMA = 'ars.scene-checkpoint-file.v3'
INDEX_SCHEMA = 'ars.checkpoint-index.v3'
PAGE_SCHEMA = 'ars.checkpoint-page.v2'
EXPORT_SCHEMA = 'ars.checkpoint-export.v2'
MANIFEST = '__manifest__'
KINDS = ('operation', 'boundary', 'evaluation')
KEEP_CHECKPOINTS_ENV = 'ARS_KEEP_CHECKPOINTS'
DIRECTORY = 'checkpoints'

TABLES = '''
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS identities(sha256 TEXT PRIMARY KEY, file TEXT NOT NULL, bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS branches(id TEXT PRIMARY KEY, parent_root TEXT, parent_checkpoint TEXT, fork_step INTEGER,
    created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints(id TEXT PRIMARY KEY, file TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL,
    bytes INTEGER NOT NULL, step INTEGER NOT NULL, branch TEXT NOT NULL REFERENCES branches(id),
    parent TEXT REFERENCES checkpoints(id), transaction_id TEXT UNIQUE, kind TEXT NOT NULL, label TEXT,
    identity_sha256 TEXT NOT NULL REFERENCES identities(sha256), created TEXT NOT NULL, manifest TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS checkpoints_branch_step ON checkpoints(branch, step);
CREATE TABLE IF NOT EXISTS refs(checkpoint TEXT NOT NULL REFERENCES checkpoints(id), holder TEXT NOT NULL,
    PRIMARY KEY(checkpoint, holder));
'''
COLUMNS = ('id', 'file', 'sha256', 'bytes', 'step', 'branch', 'parent', 'transaction_id', 'kind', 'label',
           'identity_sha256', 'created', 'manifest')
SELECT = 'SELECT rowid,' + ','.join(COLUMNS) + ' FROM checkpoints'


def _now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _fsync_dir(path):
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def root_of(run):
    """The checkpoints/ root of a RunContext (or of its path)."""
    return Path(getattr(run, 'path', run)) / DIRECTORY


def blob_root(path):
    """The checkpoints/ root that holds blob `path` (<root>/blobs/<id>.npz)."""
    return Path(path).parent.parent


def _connect(root, *, readonly=False):
    root = Path(root)
    if readonly:
        db = sqlite3.connect((root / 'index.sqlite').as_uri() + '?mode=ro', uri=True)
    else:
        db = sqlite3.connect(root / 'index.sqlite')
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=FULL')
    return db


def _open(root):
    """Create (or check) a writable root."""
    root = Path(root)
    checked_root(root.parent)
    for sub in ('blobs', 'identity', 'receipts'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    with closing(_connect(root)) as db, db:
        db.executescript(TABLES)
        db.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (INDEX_SCHEMA,))
        db.execute("INSERT OR IGNORE INTO meta VALUES ('created', ?)", (_now(),))
        schema = db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0]
    if schema != INDEX_SCHEMA:
        raise ValueError('unsupported checkpoint index schema: ' + schema)
    return root


def _row(root, row):
    sequence, *values = row
    item = dict(zip(COLUMNS, values))
    if item['file'] != 'blobs/' + item['id'] + '.npz':
        raise ValueError('invalid indexed checkpoint path')
    item.update(sequence=sequence, checkpoint_id=item.pop('id'), path=str(Path(root) / item.pop('file')))
    return item


def disk_bytes(root):
    """Bytes of one root from its index: blobs plus identity files (D-CAP counts only checkpoints/)."""
    root = Path(root)
    if not (root / 'index.sqlite').is_file():
        return 0
    with closing(_connect(root, readonly=True)) as db:
        blobs = db.execute('SELECT COALESCE(SUM(bytes),0) FROM checkpoints').fetchone()[0]
        identities = db.execute('SELECT COALESCE(SUM(bytes),0) FROM identities').fetchone()[0]
    return blobs + identities


def write_config(context, config):
    """checkpoints/config.json: the effective config the identity's `config` sha names."""
    root = _open(root_of(context))
    atomic_json(root / 'config.json', dict(effective=config.to_dict(), sha256=config.sha256))


def write_receipt(context, kind, request_id, value):
    """checkpoints/receipts/<kind>-<request_id>.json (kind: begin, ready, saved, restored); refuses to overwrite."""
    root = _open(root_of(context))
    path = root / 'receipts' / f'{kind}-{request_id}.json'
    if Path(path.name).name != path.name or path.exists():
        raise FileExistsError(path)
    atomic_json(path, value)
    return path


def register_branch(context, branch, *, parent_path=None):
    """Publish lineage only; never restore a lease or a live command."""
    if not isinstance(branch, str) or not branch:
        raise ValueError('branch identity required')
    parent_root = parent_id = fork_step = None
    if parent_path is not None:
        _, metadata = read_checkpoint(parent_path)
        parent_root = str(blob_root(Path(parent_path).resolve()))
        parent_id = metadata['checkpoint_id']
        fork_step = metadata['step']
    root = _open(root_of(context))
    with closing(_connect(root)) as db, db:
        db.execute('INSERT INTO branches VALUES (?, ?, ?, ?, ?)', (branch, parent_root, parent_id, fork_step, _now()))


def add_ref(root, checkpoint_id, holder):
    """Record that `holder` (e.g. 'episode:<id>/outcome') points at a checkpoint; retention keeps referenced ones."""
    with closing(_connect(root)) as db, db:
        if db.execute('SELECT 1 FROM checkpoints WHERE id=?', (checkpoint_id,)).fetchone() is None:
            raise ValueError('unknown checkpoint: ' + str(checkpoint_id))
        db.execute('INSERT OR IGNORE INTO refs VALUES (?, ?)', (checkpoint_id, holder))


def _lineage(root, branch):
    """Bound ancestors by the actual fork row, including equal-step futures."""
    segments, seen, ceiling = [], set(), None
    for _ in range(256):
        root = checked_root(root)
        key = (str(root), branch)
        if key in seen:
            raise ValueError('checkpoint branch cycle')
        seen.add(key)
        with closing(_connect(root, readonly=True)) as db:
            record = db.execute('SELECT parent_root,parent_checkpoint,fork_step FROM branches WHERE id=?', (branch,)).fetchone()
        if record is None:
            raise ValueError('unknown durable checkpoint branch')
        segments.append(dict(root=str(root), branch=branch, ceiling=ceiling))
        parent_root, parent_id, _ = record
        if parent_id is None:
            return segments
        if parent_root == '.':
            parent_root = root
        if not parent_root:
            raise ValueError('missing checkpoint ancestor root')
        with closing(_connect(parent_root, readonly=True)) as db:
            parent = db.execute(SELECT + ' WHERE id=?', (parent_id,)).fetchone()
        if parent is None:
            raise ValueError('missing checkpoint ancestor')
        parent = _row(parent_root, parent)
        branch, root, ceiling = parent['branch'], parent_root, parent['sequence']
    raise ValueError('checkpoint ancestry depth budget exceeded')


def _identity_summary(root, sha, cache):
    if sha not in cache:
        identity = json.loads(read_identity(root, sha))
        cache[sha] = {k: identity.get(k) for k in ('config', 'device', 'graph')}
    return cache[sha]


def query_checkpoints(run_path, branch, *, limit=100, cursor=None, start_step=0, end_step=None):
    """A bounded newest-first ars.checkpoint-page.v2 page of a run's checkpoints/ root; no engine, read-only."""
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError('checkpoint page limit must be in [1,200]')
    if type(start_step) is not int or start_step < 0 or (end_step is not None and (type(end_step) is not int or end_step < start_step)):
        raise ValueError('invalid checkpoint interval')
    # A run directory, or a checkpoints/ root itself (an export bundle).
    root = checked_root(Path(run_path) if (Path(run_path) / 'index.sqlite').is_file() else root_of(run_path))
    binding = _sha(json.dumps([str(root), branch, start_step, end_step]).encode())
    segment_index, before = 0, None
    if cursor is not None:
        if not isinstance(cursor, str) or len(cursor) > 256:
            raise ValueError('invalid checkpoint cursor')
        try:
            bound, index, rowid = cursor.split(':')
            segment_index, before = int(index), int(rowid)
        except (ValueError, TypeError) as exc:
            raise ValueError('invalid checkpoint cursor') from exc
        if bound != binding or segment_index < 0 or before < 1:
            raise ValueError('checkpoint cursor does not match query')
    segments = _lineage(root, branch)
    if segment_index >= len(segments):
        raise ValueError('checkpoint cursor beyond ancestry')
    rows, identities = [], {}
    for i in range(segment_index, len(segments)):
        segment = segments[i]
        sql, values = SELECT + ' WHERE branch=? AND step>=?', [segment['branch'], start_step]
        if end_step is not None:
            sql += ' AND step<=?'; values.append(end_step)
        if segment['ceiling'] is not None:
            sql += ' AND rowid<=?'; values.append(segment['ceiling'])
        if i == segment_index and before is not None:
            sql += ' AND rowid<?'; values.append(before)
        sql += ' ORDER BY rowid DESC LIMIT ?'; values.append(limit + 1 - len(rows))
        with closing(_connect(segment['root'], readonly=True)) as db:
            found = db.execute(sql, values).fetchall()
        for row in found:
            item = _row(segment['root'], row)
            manifest = json.loads(item.pop('manifest'))
            item.update(cursor=f'{binding}:{i}:{item["sequence"]}',
                        fields=sum(len(p['fields']) for p in manifest['providers']),
                        identity=_identity_summary(segment['root'], item['identity_sha256'], identities))
            rows.append(item)
        if len(rows) > limit:
            break
    next_cursor = rows[limit - 1]['cursor'] if len(rows) > limit else None
    rows = rows[:limit]
    for row in rows:
        row.pop('cursor')
    return dict(schema=PAGE_SCHEMA, branch=branch, items=rows, next_cursor=next_cursor,
                coverage='CHECKPOINTS_ONLY', block_validation='NOT_PERFORMED', leases_restored=False)


def _manifest(checkpoint, *, checkpoint_id, branch, parent, transaction_id, kind, label, created, context):
    import numpy as np
    providers = []
    for p in checkpoint.providers:
        fields = []
        for f in checkpoint.fields:
            if f.namespace != p.namespace:
                continue
            dtype = np.dtype(f.dtype)
            if dtype.kind not in 'biuf' or math.prod(f.shape) * dtype.itemsize != len(f.data):
                raise ValueError('invalid checkpoint field layout: ' + f.name)
            if not np.isfinite(np.frombuffer(f.data, dtype=dtype)).all():
                raise ValueError('nonfinite checkpoint field: ' + f.name)
            fields.append(dict(name=f.name, dtype=f.dtype, shape=list(f.shape), bytes=len(f.data), sha256=_sha(f.data),
                               encoding='json' if f.name in p.json_fields else 'raw'))
        providers.append(dict(namespace=p.namespace, version=p.version, guard_sha256=p.guard_sha256,
                              json_fields=list(p.json_fields), fields=fields))
    return dict(schema=FILE_SCHEMA, checkpoint_id=checkpoint_id, step=checkpoint.step, branch=branch, parent=parent,
                transaction_id=transaction_id, kind=kind, label=label, created=created,
                identity_sha256=checkpoint.identity_sha256, providers=providers, bytes=checkpoint.nbytes,
                context=context)


def _ensure_identity(root, db, checkpoint):
    sha, data = checkpoint.identity_sha256, checkpoint.identity.encode('utf-8')
    path = root / 'identity' / (sha + '.json')
    if path.exists():
        if _file_sha(path) != sha:
            raise ValueError('stored identity file is corrupt: ' + path.name)
    else:
        tmp = path.with_name('.tmp-' + uuid.uuid4().hex)
        with tmp.open('xb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    db.execute('INSERT OR IGNORE INTO identities VALUES (?, ?, ?)', (sha, 'identity/' + path.name, len(data)))


def write_checkpoint(context, checkpoint, *, transaction_id, branch, parent, kind='operation', label=None, description=None):
    """Write one blob atomically and index it (write protocol: identity, blob tmp + fsync, replace, index row)."""
    import numpy as np
    if type(checkpoint) is not SceneCheckpoint:
        raise ValueError('SceneCheckpoint required')
    if kind not in KINDS:
        raise ValueError('checkpoint kind must be one of ' + ','.join(KINDS))
    if checkpoint.nbytes > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint byte budget exceeded')
    if sum(len(f.data) for p in checkpoint.providers for f in checkpoint.fields if f.name in p.json_fields) > MAX_METADATA_BYTES:
        raise ValueError('checkpoint metadata byte budget exceeded')
    root = _open(root_of(context))
    with closing(_connect(root, readonly=True)) as db:
        existing = db.execute(SELECT + ' WHERE transaction_id=? AND branch=?', (transaction_id, branch)).fetchone()
    if existing:
        # Recover an indexed commit even when its receipt was lost after commit.
        row = _row(root, existing)
        previous, metadata = read_checkpoint(row['path'])
        if previous != checkpoint or metadata['parent'] != parent:
            raise ValueError('checkpoint transaction content conflicts')
        return dict(checkpoint_id=row['checkpoint_id'], path=row['path'], sha256=row['sha256'], durable=True,
                    branch=branch, parent=parent, step=checkpoint.step)
    if disk_bytes(root) + checkpoint.nbytes + len(checkpoint.identity) + 65536 > MAX_DISK_BYTES:
        raise ValueError(f'checkpoint disk budget full ({MAX_DISK_BYTES} bytes in {root}); '
                         f'free space with: ars checkpoint prune {root} --keep referenced')
    checkpoint_id, created = uuid.uuid4().hex, _now()
    manifest = _manifest(checkpoint, checkpoint_id=checkpoint_id, branch=branch, parent=parent,
                         transaction_id=transaction_id, kind=kind, label=label, created=created,
                         context=context.identity())
    if description is not None:
        manifest['description'] = description
    encoded = _canonical(manifest)
    if len(encoded.encode('utf-8')) > MAX_METADATA_BYTES:
        raise ValueError('checkpoint manifest byte budget exceeded')
    values = {MANIFEST: np.frombuffer(encoded.encode('utf-8'), dtype=np.uint8)}
    values.update({f.name: np.frombuffer(f.data, dtype=f.dtype).reshape(f.shape) for f in checkpoint.fields})
    path = root / 'blobs' / (checkpoint_id + '.npz')
    tmp = path.with_name('.tmp-' + path.name)
    with closing(_connect(root)) as db, db:
        if db.execute('SELECT 1 FROM branches WHERE id=?', (branch,)).fetchone() is None:
            db.execute('INSERT INTO branches VALUES (?, NULL, NULL, NULL, ?)', (branch, created))
        _ensure_identity(root, db, checkpoint)
        # Exclusive creation preserves every failed attempt; only indexed files are durable.
        with tmp.open('xb') as stream:
            np.savez(stream, **values)
            stream.flush(); os.fsync(stream.fileno())
        size = tmp.stat().st_size
        if size > MAX_CHECKPOINT_BYTES + MAX_METADATA_BYTES:
            raise ValueError('checkpoint file byte budget exceeded')
        sha = _file_sha(tmp)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
        # A crash between the replace and this commit leaves an orphan blob, which verify lists.
        db.execute(f'INSERT INTO checkpoints({",".join(COLUMNS)}) VALUES ({",".join("?" * len(COLUMNS))})',
                   (checkpoint_id, 'blobs/' + path.name, sha, size, checkpoint.step, branch, parent, transaction_id,
                    kind, label, checkpoint.identity_sha256, created, encoded))
    return dict(checkpoint_id=checkpoint_id, path=str(path), sha256=sha, durable=True,
                branch=branch, parent=parent, step=checkpoint.step)


def read_identity(root, sha):
    path = Path(root) / 'identity' / (sha + '.json')
    if not path.is_file():
        raise ValueError('checkpoint identity file missing: ' + path.name)
    data = path.read_bytes()
    if _sha(data) != sha:
        raise ValueError('stale or corrupt checkpoint identity file: ' + path.name)
    return data.decode('utf-8')


def read_manifest(path):
    """The __manifest__ of one blob, read without loading the field members."""
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        raw = arrays[MANIFEST]
    if raw.dtype != np.uint8 or raw.nbytes > MAX_METADATA_BYTES:
        raise ValueError('invalid checkpoint manifest member: ' + str(path))
    manifest = json.loads(raw.tobytes())
    if manifest.get('schema') != FILE_SCHEMA:
        raise ValueError(f'unsupported checkpoint file schema {manifest.get("schema")!r}: {path}')
    return manifest


def read_blob(path, *, deep=False):
    """(manifest, {field name: ndarray}). Checks the member set, dtypes, shapes and byte counts; deep adds per-field
    sha256. Raises ValueError naming the first bad field."""
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        if sum(i.file_size for i in archive.infolist()) > MAX_CHECKPOINT_BYTES + 2 * MAX_METADATA_BYTES:
            raise ValueError('checkpoint expanded byte budget exceeded')
    manifest = read_manifest(path)
    expected = {f['name']: f for p in manifest['providers'] for f in p['fields']}
    with np.load(path, allow_pickle=False) as arrays:
        names = set(arrays.files) - {MANIFEST}
        if names != set(expected):
            raise ValueError(f'checkpoint members differ from manifest: missing {sorted(set(expected) - names)} '
                             f'extra {sorted(names - set(expected))}')
        values = {}
        for name, f in expected.items():
            array = arrays[name]
            if (array.dtype.kind not in 'biuf' or array.dtype.str != f['dtype'] or list(array.shape) != f['shape']
                    or array.nbytes != f['bytes']):
                raise ValueError('checkpoint field layout differs from manifest: ' + name)
            if deep and _sha(np.ascontiguousarray(array).tobytes()) != f['sha256']:
                raise ValueError('checkpoint field sha256 mismatch: ' + name)
            values[name] = array
    return manifest, values


def scene_start_device(path):
    """Select the recorded backend without allocating the solver-state arrays."""
    path = Path(path)
    root = blob_root(path)
    with closing(_connect(root, readonly=True)) as db:
        row = db.execute(SELECT + ' WHERE file=?', ('blobs/' + path.name,)).fetchone()
    if row is None:
        raise ValueError('checkpoint is not durable (no index row)')
    backend = _identity_summary(root, _row(root, row)['identity_sha256'], {})['device']
    return 'cuda:0' if backend == 'cuda' else backend


def copy_settled_store(receipt, directory):
    """Package the single boundary written by a settle rollout."""
    source = Path(receipt['path'])
    relative = Path('dependencies') / receipt['sha256']
    shutil.copytree(source.parent.parent, Path(directory)/relative, dirs_exist_ok=True)
    return (relative/'blobs'/source.name).as_posix()


def read_scene_checkpoint(path):
    """Read a packaged scene start without opening the store for writing."""
    return read_checkpoint(path, scene_start=True)


def read_checkpoint(path, *, scene_start=False):
    """(SceneCheckpoint, manifest) of an indexed blob <root>/blobs/<id>.npz; the file sha256 is checked against the
    index and the identity file against its name."""
    import numpy as np
    if not scene_start:
        checked_root(blob_root(path))
    path = Path(path)
    if not path.is_absolute() or path.suffix != '.npz' or path.parent.name != 'blobs':
        raise ValueError('checkpoint file must be an absolute checkpoints/blobs/<id>.npz path')
    root = blob_root(path)
    if path.stat().st_size > MAX_CHECKPOINT_BYTES + MAX_METADATA_BYTES:
        raise ValueError('checkpoint file byte budget exceeded')
    with closing(_connect(root, readonly=True)) as db:
        row = db.execute(SELECT + ' WHERE file=?', ('blobs/' + path.name,)).fetchone()
    if row is None:
        raise ValueError('checkpoint is not durable (no index row)')
    row = _row(root, row)
    if _file_sha(path) != row['sha256']:
        raise ValueError('checkpoint file digest mismatch')
    manifest, values = read_blob(path)
    if (manifest['checkpoint_id'] != row['checkpoint_id'] or manifest['identity_sha256'] != row['identity_sha256']
            or _canonical(manifest) != row['manifest']):
        raise ValueError('checkpoint manifest differs from its index row')
    fields, providers = [], []
    for p in manifest['providers']:
        providers.append(ProviderEntry(p['namespace'], p['version'], p['guard_sha256'], tuple(p['json_fields'])))
        for f in p['fields']:
            array = values[f['name']]
            if not np.isfinite(array).all():
                raise ValueError('nonfinite checkpoint field: ' + f['name'])
            fields.append(Field(f['name'], tuple(array.shape), array.dtype.str, array.tobytes()))
    checkpoint = SceneCheckpoint(read_identity(root, row['identity_sha256']), manifest['step'], tuple(fields),
                                 tuple(providers))
    if checkpoint.nbytes > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint byte budget exceeded')
    return checkpoint, manifest


def export_checkpoints(context, branch, *, start_step=0, end_step=None):
    """Export a checked archive (checkpoints/exports/<id>/: its own index, blobs, identities, configs); continuous
    samples remain partial."""
    if type(start_step) is not int or start_step < 0 or (end_step is not None and (type(end_step) is not int or end_step < start_step)):
        raise ValueError('invalid checkpoint interval')
    root = _open(root_of(context))
    included, cursor = [], None
    while True:
        page = query_checkpoints(context.path, branch, limit=200, cursor=cursor)
        included.extend(page['items'])
        cursor = page['next_cursor']
        if cursor is None:
            break
        if len(included) > 10000:
            raise ValueError('checkpoint export row budget exceeded')
    selected = [r['checkpoint_id'] for r in included if r['step'] >= start_step and (end_step is None or r['step'] <= end_step)]
    if not selected:
        raise ValueError('checkpoint export selection is empty')
    # A selected interval may precede a descendant branch's fork. Preserve the fork anchors as context even when they
    # are outside the selected interval; prefixes are retained so selected ranges never orphan parents.
    lineage = _lineage(root, branch)
    anchors = {(s['root'], s['ceiling']) for s in lineage if s['ceiling'] is not None}
    first = next(i for i, r in enumerate(included) if r['checkpoint_id'] in selected
                 or (str(blob_root(r['path'])), r['sequence']) in anchors)
    included = included[first:]
    (root / 'exports').mkdir(exist_ok=True)
    pending = root / 'exports' / (uuid.uuid4().hex + '.pending')
    pending.mkdir()
    configs, entries = {}, []
    try:
        _open(pending)
        with closing(_connect(pending)) as db, db:
            for segment in lineage:
                with closing(_connect(segment['root'], readonly=True)) as source:
                    relation = source.execute('SELECT parent_checkpoint,fork_step,created FROM branches WHERE id=?',
                                              (segment['branch'],)).fetchone()
                # Relocated archives resolve ancestor roots through their own index.
                db.execute('INSERT INTO branches VALUES (?, ?, ?, ?, ?)',
                           (segment['branch'], '.' if relation[0] else None, *relation))
            for row in reversed(included):
                source = Path(row['path'])
                checkpoint, manifest = read_checkpoint(source)
                config = json.loads((blob_root(source) / 'config.json').read_text(encoding='utf-8'))
                if config.get('sha256') != json.loads(checkpoint.identity).get('config'):
                    raise ValueError('export config identity mismatch')
                effective = config['effective']
                if effective.get('model_robots') or any(e.get('surface') or e.get('volume') for k in ('cloths', 'softs') for e in effective.get(k, [])):
                    raise ValueError('export asset closure not qualified for imported assets')
                if _sha(json.dumps(effective, sort_keys=True, allow_nan=False).encode()) != config['sha256']:
                    raise ValueError('export effective config digest mismatch')
                configs[config['sha256']] = config
                if source.stat().st_size + disk_bytes(root) + 65536 > MAX_DISK_BYTES:
                    raise ValueError('checkpoint export disk budget exceeded')
                target = pending / 'blobs' / source.name
                with source.open('rb') as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst); dst.flush(); os.fsync(dst.fileno())
                if _file_sha(target) != row['sha256']:
                    raise ValueError('checkpoint changed during export')
                _ensure_identity(pending, db, checkpoint)
                db.execute(f'INSERT INTO checkpoints({",".join(COLUMNS)}) VALUES ({",".join("?" * len(COLUMNS))})',
                           (row['checkpoint_id'], 'blobs/' + source.name, row['sha256'], row['bytes'], row['step'],
                            row['branch'], row['parent'], row['transaction_id'], row['kind'], row['label'],
                            row['identity_sha256'], row['created'], _canonical(manifest)))
                entries.append(dict(file='blobs/' + source.name, sha256=row['sha256']))
        atomic_json(pending / 'configs.json', configs)
        for name in ('index.sqlite', 'configs.json'):
            entries.append(dict(file=name, sha256=_file_sha(pending / name)))
        atomic_json(pending / 'manifest.json', dict(schema=EXPORT_SCHEMA, status='COMPLETE_CHECKPOINT_ARCHIVE',
                    coverage='PARTIAL_CHECKPOINTS_ONLY', branch=branch, start_step=start_step, end_step=end_step,
                    selected=selected, files=entries, configs=list(configs), assets=[], asset_policy='PROCEDURAL_ONLY',
                    missing=['continuous_frames', 'complete_event_operation_links'], human_review='REVIEW_PENDING'))
        target = pending.with_suffix('')
        pending.rename(target)
        return dict(path=str(target), coverage='PARTIAL_CHECKPOINTS_ONLY', selected=len(selected), included=len(included))
    except Exception as exc:
        # Failed attempts remain visible; no completed archive is published.
        if (pending / 'manifest.json').exists():
            (pending / 'manifest.json').rename(pending / 'unpublished-manifest.json')
        atomic_json(pending / 'failure.json', dict(status='INCOMPLETE', error=str(exc)))
        raise


def _rows(root):
    with closing(_connect(root, readonly=True)) as db:
        return [_row(root, r) for r in db.execute(SELECT + ' ORDER BY rowid')]


def verify(root, *, deep=False):
    """{'ok', 'errors', 'warnings', 'checked'} of one root; never modifies anything."""
    root = Path(root)
    if not (root / 'index.sqlite').is_file():
        return dict(ok=False, errors=[f'{root}: no index.sqlite'], warnings=[], checked=0)
    errors, warnings = [], []
    rows = _rows(root)
    ids = {r['checkpoint_id'] for r in rows}
    for r in rows:
        path = Path(r['path'])
        if not path.is_file():
            errors.append(f"{r['checkpoint_id']}: blob missing ({path.name})")
            continue
        if _file_sha(path) != r['sha256']:
            errors.append(f"{r['checkpoint_id']}: file sha256 differs from the index (corrupt blob {path.name})")
            if not deep:
                continue
        try:
            manifest, _ = read_blob(path, deep=deep)
            if manifest['checkpoint_id'] != r['checkpoint_id'] or manifest['identity_sha256'] != r['identity_sha256']:
                errors.append(f"{r['checkpoint_id']}: manifest differs from its index row")
        except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
            errors.append(f"{r['checkpoint_id']}: {error}")
        try:
            read_identity(root, r['identity_sha256'])
        except ValueError as error:
            errors.append(f"{r['checkpoint_id']}: {error}")
        if r['parent'] is not None and r['parent'] not in ids:
            warnings.append(f"{r['checkpoint_id']}: parent {r['parent']} is not in the index (pruned)")
    indexed = {Path(r['path']).name for r in rows}
    for blob in sorted((root / 'blobs').iterdir()):
        if blob.name not in indexed:
            errors.append(f'orphan blob (no index row): blobs/{blob.name}')
    used = {r['identity_sha256'] for r in rows}
    for ident in sorted((root / 'identity').iterdir()):
        if ident.name.startswith('.tmp-'):
            errors.append(f'orphan identity temp file: identity/{ident.name}')
        elif _file_sha(ident) != ident.stem:
            errors.append(f'stale or corrupt identity file: identity/{ident.name}')
        elif ident.stem not in used:
            warnings.append(f'unreferenced identity file: identity/{ident.name}')
    with closing(_connect(root, readonly=True)) as db:
        for checkpoint, holder in db.execute('SELECT checkpoint, holder FROM refs'):
            if checkpoint not in ids:
                errors.append(f'dangling ref {holder} -> {checkpoint}')
    return dict(ok=not errors, errors=errors, warnings=warnings, checked=len(rows))


def inspect(path):
    """A root: index summary. A blob: its manifest (providers and fields table)."""
    path = Path(path)
    if path.suffix == '.npz':
        return read_manifest(path)
    rows = _rows(path)
    branches = {}
    for r in rows:
        b = branches.setdefault(r['branch'], dict(count=0, bytes=0, steps=[r['step'], r['step']]))
        b['count'] += 1
        b['bytes'] += r['bytes']
        b['steps'] = [min(b['steps'][0], r['step']), max(b['steps'][1], r['step'])]
    with closing(_connect(path, readonly=True)) as db:
        identities = [dict(sha256=s, bytes=n) for s, n in db.execute('SELECT sha256, bytes FROM identities')]
        refs = db.execute('SELECT COUNT(*) FROM refs').fetchone()[0]
    return dict(root=str(path), schema=INDEX_SCHEMA, checkpoints=len(rows), branches=branches, identities=identities,
                refs=refs, disk_bytes=disk_bytes(path),
                items=[dict(id=r['checkpoint_id'], step=r['step'], branch=r['branch'], bytes=r['bytes'], kind=r['kind'],
                            label=r['label'], identity=r['identity_sha256'][:12]) for r in rows])


def _key_diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def diff(a, b):
    """Identity keys, provider set/versions/guards and per-field differences of two blobs."""
    import numpy as np
    ma, va = read_blob(a)
    mb, vb = read_blob(b)
    ia = json.loads(read_identity(blob_root(a), ma['identity_sha256']))
    ib = json.loads(read_identity(blob_root(b), mb['identity_sha256']))
    result = dict(step=[ma['step'], mb['step']], identity=dict(equal=ia == ib, differs=_key_diff(ia, ib)))
    pa = {p['namespace']: p for p in ma['providers']}
    pb = {p['namespace']: p for p in mb['providers']}
    shared = set(pa) & set(pb)
    result['providers'] = dict(only_a=sorted(set(pa) - set(pb)), only_b=sorted(set(pb) - set(pa)),
                               version=sorted(n for n in shared if pa[n]['version'] != pb[n]['version']),
                               guard=sorted(n for n in shared if pa[n]['guard_sha256'] != pb[n]['guard_sha256']))
    json_fields = {n for p in (*pa.values(), *pb.values()) for n in p['json_fields']}
    fields = {}
    for name in sorted(set(va) | set(vb)):
        x, y = va.get(name), vb.get(name)
        if x is None or y is None:
            fields[name] = 'only in ' + ('b' if x is None else 'a')
        elif x.dtype != y.dtype or x.shape != y.shape:
            fields[name] = f'layout {x.dtype.str}{list(x.shape)} vs {y.dtype.str}{list(y.shape)}'
        elif name in json_fields:
            if x.tobytes() != y.tobytes():
                fields[name] = 'json differs'
        elif not np.array_equal(x, y):
            fields[name] = ('max_abs_diff %.6g' % float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
                            if x.dtype.kind in 'iuf' and x.size else 'differs')
    result['fields'] = dict(compared=len(set(va) | set(vb)), differing=fields)
    return result


def keep_checkpoints(value=None, environ=None):
    """The retention mode: the explicit value (CLI) wins over ARS_KEEP_CHECKPOINTS; default 'referenced'."""
    value = value or (os.environ if environ is None else environ).get(KEEP_CHECKPOINTS_ENV) or 'referenced'
    if value not in KEEP_MODES:
        raise ValueError(f'{KEEP_CHECKPOINTS_ENV} / --keep-checkpoints must be one of {KEEP_MODES}, got {value!r}')
    return value


def prune(root, keep, *, dry_run=False):
    """Retention of one root. none: the whole directory; referenced: checkpoints with a refs row stay, the other blobs,
    rows and unused identity files go; all: nothing. Returns a report."""
    root = Path(root)
    if keep not in KEEP_MODES:
        raise ValueError(f'keep must be one of {KEEP_MODES}')
    report = dict(root=str(root), keep=keep, dry_run=dry_run, removed_checkpoints=0, removed_bytes=0, kept=0)
    if not (root / 'index.sqlite').is_file():
        return report
    rows = _rows(root)
    if keep == 'all':
        report['kept'] = len(rows)
        return report
    if keep == 'none':
        report.update(removed_checkpoints=len(rows),
                      removed_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
        if not dry_run:
            shutil.rmtree(root)
        return report
    with closing(_connect(root, readonly=True)) as db:
        held = {c for (c,) in db.execute('SELECT DISTINCT checkpoint FROM refs')}
    drop = [r for r in rows if r['checkpoint_id'] not in held]
    report.update(removed_checkpoints=len(drop), removed_bytes=sum(r['bytes'] for r in drop), kept=len(rows) - len(drop))
    if dry_run:
        return report
    with closing(_connect(root)) as db, db:
        for r in drop:
            # Kept descendants keep their parent id for lineage display; verify reports it as pruned.
            db.execute('DELETE FROM checkpoints WHERE id=?', (r['checkpoint_id'],))
        used = {s for (s,) in db.execute('SELECT DISTINCT identity_sha256 FROM checkpoints')}
        unused = [(sha, file) for sha, file in db.execute('SELECT sha256, file FROM identities') if sha not in used]
        for sha, _ in unused:
            db.execute('DELETE FROM identities WHERE sha256=?', (sha,))
    for r in drop:
        Path(r['path']).unlink(missing_ok=True)
    for _, file in unused:
        (root / file).unlink(missing_ok=True)
    with closing(_connect(root)) as db:
        db.execute('VACUUM')
    return report


def checkpoint_roots(top):
    """Every checkpoints/ root (a directory holding index.sqlite) under top, export bundles excluded."""
    return sorted(p.parent for p in Path(top).rglob('index.sqlite')
                  if p.parent.name == DIRECTORY and 'exports' not in p.parent.relative_to(top).parts)


def retain(top, keep, *, dry_run=False):
    """Run-end retention: prune every checkpoints/ root under a run directory; a list of reports."""
    return [prune(root, keep, dry_run=dry_run) for root in checkpoint_roots(top)]


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ars checkpoint', description='inspect, verify, diff, prune and export '
                                     'checkpoint format v3 directories (no physics import)')
    ops = parser.add_subparsers(dest='operation', required=True)
    p = ops.add_parser('inspect', help='a checkpoints/ root (index summary) or one blob (manifest)')
    p.add_argument('path', type=Path)
    p = ops.add_parser('verify', help='blob sha vs index, manifest vs members, identity files, orphans, refs')
    p.add_argument('root', type=Path)
    p.add_argument('--deep', action='store_true', help='also check every field sha256')
    p = ops.add_parser('diff', help='identity, provider and field differences of two blobs')
    p.add_argument('a', type=Path)
    p.add_argument('b', type=Path)
    p = ops.add_parser('prune', help='retention of one root (same code as run-end retention)')
    p.add_argument('root', type=Path)
    p.add_argument('--keep', choices=KEEP_MODES, required=True)
    p.add_argument('--dry-run', action='store_true')
    p = ops.add_parser('export', help='export one branch of a run directory (its checkpoints/ root)')
    p.add_argument('run', type=Path)
    p.add_argument('branch')
    p.add_argument('--start-step', type=int, default=0)
    p.add_argument('--end-step', type=int)
    args = parser.parse_args(argv)
    code = 0
    if args.operation == 'inspect':
        result = inspect(args.path.resolve())
    elif args.operation == 'verify':
        result = verify(args.root.resolve(), deep=args.deep)
        code = 0 if result['ok'] else 1
    elif args.operation == 'diff':
        result = diff(args.a.resolve(), args.b.resolve())
    elif args.operation == 'prune':
        result = prune(args.root.resolve(), args.keep, dry_run=args.dry_run)
    else:
        class Run:
            path = args.run.resolve()
            def identity(self):
                return {}
        result = export_checkpoints(Run(), args.branch, start_step=args.start_step, end_step=args.end_step)
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write('\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
