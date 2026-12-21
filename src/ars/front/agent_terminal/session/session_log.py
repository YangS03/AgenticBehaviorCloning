"""Append-only agent session records and content-addressed file versions."""
import base64
import contextvars
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

from ars.base.contracts.agent.log_codec import PayloadCodec, pack, payload, records, summarize
from ars.base.contracts.scene.repo import git_command
from ars.base.project.store import ProjectStore

CALL_RECORD = contextvars.ContextVar('ars_call_record', default=None)
MCP_REQUEST = contextvars.ContextVar('ars_mcp_request', default=None)
# The `_meta` keys of the MCP tools/call request (what the agent CLI sends besides the arguments), recorded per tool row.
MCP_META = contextvars.ContextVar('ars_mcp_meta', default=None)
BLOB_LOCK = threading.RLock()
# Workspace paths whose bytes other records already hold (R1): the rec patch blobs and the scene's
# dependency closures (Git history), robot parse caches, the check runs' Warp kernel cache (recompiled on demand;
# 40-60% of the med-1128 blobs), the plan store (the .arsrecon plans) and a copied knowledge tree index (rebuilt from
# the tree). files.jsonl still records each version's sha256 and size, with stored=false.
REBUILDABLE_DIRS = (('.recon', 'blobs'), ('checks', 'cache'), ('checks', 'kernel-cache'), ('pack-cache',),
                    ('plan-store',))
KNOWLEDGE_INDEX = b'ars.ktree-index'
# SQLite's shared-memory index, write-ahead log and rollback journal next to a database: transient companions of the
# database file, not versions of it. While a write transaction runs, Windows refuses reads of the byte-range locked
# `-shm` (errno 13). The scan never records them.
TRANSIENT_SUFFIXES = ('-shm', '-wal', '-journal')
# Windows refuses a read, open or replace while another process holds the file (sharing or lock violation, errno 13):
# such an operation is retried DISK_RETRIES times, DISK_RETRY_S apart (doubling), before it counts as failed.
DISK_RETRIES = 4
DISK_RETRY_S = 0.05


def retried(operation):
    """`operation()`, retried on PermissionError (a Windows sharing or lock violation) DISK_RETRIES times."""
    for attempt in range(DISK_RETRIES + 1):
        try:
            return operation()
        except PermissionError:
            if attempt == DISK_RETRIES:
                raise
            time.sleep(DISK_RETRY_S * 2 ** attempt)


def rebuildable(relative, data):
    """Whether the recorder keeps only the sha256 of workspace file `relative` (POSIX) with bytes `data`."""
    parts = tuple(relative.split('/')[:-1])
    if any(parts[i:i + len(d)] == d for d in REBUILDABLE_DIRS for i in range(len(parts))):
        return True
    if any(a == 'dependencies' and len(b) == 64 and all(c in '0123456789abcdef' for c in b) for a, b in zip(parts, parts[1:])):
        return True
    return data.startswith(b'SQLite format 3\x00') and KNOWLEDGE_INDEX in data


def worker_result(result, worker_session_id=None, *, write=False):
    record = CALL_RECORD.get()
    if record is None or result.get('status') in ('RUNNING','not_executed'):
        return
    if any(receipt is result for receipt in record['receipts']):
        return
    record['receipts'].append(result)
    worker_session_id = worker_session_id or record['worker_session_id']
    if write and not record['write_receipt']:
        record['before'] = None
    if record['write_receipt'] and not write:
        return
    record['write_receipt'] |= write
    record['worker_session_id'] = worker_session_id
    state = result.get('data') or {}
    fields = ('generation', 'step', 'sequence', 'history_version')
    before = result.get('before') or state
    after = result.get('after') or state
    if 'generation' in before:
        values = dict(worker_session_id=worker_session_id, **{k: before.get(k, result.get(k)) for k in fields})
        if record['before'] is None:
            record['before'] = values
    if 'generation' in after:
        record['after'] = dict(worker_session_id=worker_session_id, **{k: after.get(k, result.get(k)) for k in fields})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def coord(worker_session_id, sample):
    return dict(worker_session_id=worker_session_id, generation=sample['generation'], step=sample['step'])


def encoded(value):
    return (json.dumps(value, ensure_ascii=False) + '\n').encode('utf-8')


def interventions(run_dir, episode=None):
    run_dir = Path(run_dir)
    outcomes = [json.loads(path.read_bytes()) for path in sorted(run_dir.glob('episode-*-outcome.json'))]
    episode_id = outcomes[0]['episode_id'] if len(outcomes) == 1 else None
    if (run_dir/'rollout.json').is_file():
        episode_id = json.loads((run_dir/'rollout.json').read_bytes())['episode_id']
    if episode is not None and episode != episode_id:
        return []
    texts = {}
    for path in sorted((run_dir / 'agent').glob('session-*/events.jsonl')):
        for line in path.read_bytes().splitlines():
            event = json.loads(line)
            if event['kind'] == 'input' and event['state'] == 'requested' and event['origin'] == 'teacher':
                digest = hashlib.sha256(event['text'].encode('utf-8')).hexdigest()
                texts[event['session'], event['origin_session'], event['client_id'], digest] = event['text']
    result = []
    for path in sorted((run_dir / 'agent').glob('session-*/persistence')):
        store = ProjectStore(path)
        for line in (path / 'records.jsonl').read_bytes().splitlines():
            row = json.loads(line)
            if row['schema'] != 'ars.intervention.v1':
                continue
            body = store.get_record(row['id'])['body']
            key = body['session'], body['teacher_session'], body['client_id'], body['text_sha']
            result.append(dict(body, intervention_id=row['id'], episode_id=episode_id,
                               text=texts.get(key), recorder_session_dir=path.parent.name))
    return result


class SessionLog:
    def __init__(self, run_dir, session, emit, roots=None):
        self.session = session
        self.emit = emit
        self.agent = Path(run_dir) / 'agent'
        self.blobs = self.agent / 'blobs'
        self.roots = {name: Path(path).resolve() for name, path in (roots or {}).items()}
        self.versions = {}
        self.streams = {}
        self.codecs = {name: PayloadCodec() for name in ('rpc.jsonl', 'tools.jsonl')}
        self.log_cap = int(os.environ.get('ARS_AGENT_LOG_BYTES', 200 * 1024 * 1024))
        self.parts = dict.fromkeys(self.codecs, 0)
        self.lock = threading.RLock()
        self.last_sync = time.monotonic()
        self.failed = False
        self.closed = False
        self.active_tools = 0
        self.close_requested = False
        self.store = None
        self.manifest_body = None
        self.thread_ids = []
        self.turn = None
        self.turn_before = None
        self.links = []
        self.items = {}
        self.path = self.agent if session is None else self.agent / f'session-{session:03d}'
        self._disk(self._open)
        self.git_roots = {}
        self.git_dirty = set()
        self._disk(self._choose_modes)
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _disk(self, operation):
        """Run a log write; the first OSError stops this log (a later row could not be decoded after a half-written
        one) and emits AGENT_LOG_WRITE_FAILED with the path. The agent's turn goes on: the run records the gap as a
        framework diagnostic (pipeline.Editor.event)."""
        if self.failed or self.closed:
            return None
        try:
            return operation()
        except OSError as exc:
            self._failed(exc)
            return None

    def _failed(self, exc):
        with self.lock:
            if self.failed:
                return
            self.failed = True
        where = '' if exc.filename else f' (log {self.path})'
        self.emit('error', session=self.session, code='AGENT_LOG_WRITE_FAILED', message=f'{exc}{where}')

    @staticmethod
    def _git(root, *args):
        return subprocess.run([*git_command(root), *args], capture_output=True,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def _choose_modes(self):
        for name, root in self.roots.items():
            top = self._git(root, 'rev-parse', '--show-toplevel')
            if top.returncode == 0 and self._git(root, 'check-ignore', '-q', str(root)).returncode != 0:
                self.git_roots[name] = Path(os.fsdecode(top.stdout).strip()).resolve()

    def _open(self):
        self.blobs.mkdir(parents=True, exist_ok=True)
        if self.session is None:
            self.streams['events.jsonl'] = (self.agent / 'server-events.jsonl').open('ab')
            return
        suffix = 2
        stem = self.path
        while self.path.exists():
            self.path = stem.with_name(f'{stem.name}-{suffix}')
            suffix += 1
        os.makedirs(self.path, exist_ok=False)
        for name in ('rpc.jsonl', 'events.jsonl', 'tools.jsonl', 'files.jsonl', 'stderr.log'):
            self.streams[name] = (self.path / name).open('ab')
        self.store = ProjectStore.create(self.path / 'persistence', 'exec')

    def leak_flag(self, intervention, reason, severity):
        body = dict(intervention_id=intervention['intervention_id'], episode_id=intervention['episode_id'],
                    reason=reason, severity=severity, flagged_by_session=self.session, time=time.time())
        def write():
            with self.lock:
                identity = self.store.put_record('ars.leak-flag.v1', body)
                self._sync(True)
                return identity
        identity = self._disk(write)
        return None if identity is None else body

    def manifest(self, *, backend, backend_version, model, effort, tier, role, policy, instructions,
                 tool_surface, thread_id, resumed_from=None):
        if thread_id is not None and thread_id not in self.thread_ids:
            self.thread_ids.append(thread_id)
        body = dict(session=self.session, backend=backend, backend_version=backend_version, model=model,
                    effort=effort, tier=tier, role=role,
                    policy_sha=None if policy is None else hashlib.sha256(canonical(policy)).hexdigest(),
                    instructions_sha=hashlib.sha256((instructions or '').encode('utf-8')).hexdigest(),
                    tool_surface_sha=hashlib.sha256(canonical(tool_surface)).hexdigest(),
                    thread_ids=list(self.thread_ids), resumed_from=resumed_from,
                    recorder_session_dir=self.path.relative_to(self.agent.parent).as_posix())
        if body != self.manifest_body:
            self._disk(lambda: self.store.put_record('ars.agent-session.v1', body))
            self.manifest_body = body

    def sample(self, published, boundary, policy_versions):
        if published is None:
            return dict(state=None, coord=None, reason='no_published_sample')
        worker_session_id, sample = published
        position = coord(worker_session_id, sample)
        def write():
            blob = self.store.put_bytes(canonical(sample))
            body = dict(kind='sample', blob=blob, coord=position, time_s=sample.get('time_s'),
                        fidelity='APPROX', policy_versions=policy_versions,
                        history_version=sample.get('history_version'), session=self.session,
                        turn=self.turn, boundary=boundary)
            return self.store.put_record('ars.state.v1', body)
        return dict(state=self._disk(write), coord=position, reason=None)

    def begin_turn(self, turn, published, policy_versions):
        if self.turn == turn:
            return
        self.turn = turn
        self.turn_before = self.sample(published, 'before', policy_versions)

    def action(self, *, before, after, request_id=None, item_id=None, journal_sequence=None):
        self.links.append(dict(session=self.session, turn=self.turn, request_id=request_id, item_id=item_id,
                               scene_file_id=None, before=before, after=after, journal_sequence=journal_sequence))

    def end_turn(self, published, policy_versions):
        if self.turn is None:
            return
        after = self.sample(published, 'after', policy_versions)
        before = self.turn_before
        self._disk(lambda: self.store.put_record('ars.turn-samples.v1', dict(
            session=self.session, turn=self.turn, state_before=before['state'], state_after=after['state'],
            before=before['coord'], after=after['coord'],
            reason_before=before['reason'], reason_after=after['reason'])))
        for link in self.links:
            for key, sample in (('before', before), ('after', after)):
                matches = link[key] is not None and link[key] == sample['coord']
                link['state_' + key] = sample['state'] if matches else None
                link['reason_' + key] = None if matches else sample['reason'] or 'sample_coord_differs'
            self._disk(lambda: self.store.put_record('ars.step-link.v1', link))
        self.links.clear()
        self.items.clear()
        self.turn = None

    def _sync(self, force=False):
        with self.lock:
            now = time.monotonic()
            if force or now - self.last_sync >= 2:
                for stream in self.streams.values():
                    stream.flush()
                    os.fsync(stream.fileno())
                if self.store is not None:
                    with (self.store.path / 'records.jsonl').open('ab') as stream:
                        os.fsync(stream.fileno())
                self.last_sync = now

    def row(self, name, value, force=False):
        row = {'t': time.time(), 'mono_ns': time.monotonic_ns(), **value}
        def write():
            with self.lock:
                if name in self.codecs:
                    body, _, fields = payload(row)
                    arrays = []
                    for key in fields:
                        if key in body:
                            body[key] = summarize(body[key], [key], arrays, self.blob)
                    if arrays:
                        row['array_paths'] = arrays
                    data = pack(self.codecs[name].encode(row)) + b'\n'
                    stream = self.streams[name]
                    part = self.parts[name] + 1
                    next_name = f'{Path(name).stem}.{part:06}.jsonl'
                    marker = encoded({'rotate_to': next_name})
                    if stream.tell() and stream.tell() + len(data) + len(marker) > self.log_cap:
                        self.streams[name] = (self.path / next_name).open('xb')
                        stream.write(marker)
                        stream.flush()
                        os.fsync(stream.fileno())
                        stream.close()
                        self.parts[name] = part
                else:
                    data = encoded(row)
                self.streams[name].write(data)
                self.streams[name].flush()
                self._sync(force)
        self._disk(write)

    def rpc(self, direction, message):
        paths = []
        msg = self.images(message, paths, ('msg',))
        row = {'dir': direction, 'msg': msg}
        if paths:
            row['image_paths'] = paths
        self.row('rpc.jsonl', row)

    def stderr(self, raw):
        def write():
            with self.lock:
                self.streams['stderr.log'].write(raw)
                self.streams['stderr.log'].flush()
                self._sync()
        self._disk(write)

    def event(self, event):
        # Every row names its thread: backend events carry theirs, others (inputs, policies, allowances) are the session thread's.
        if 'thread' not in event and self.thread_ids:
            event = {**event, 'thread': self.thread_ids[-1]}
        self.row('events.jsonl', event)
        if event['kind'] == 'done':
            self.scan('done')
        elif event['kind'] == 'session' and event.get('state') in {'closed', 'failed'}:
            self._disk(lambda: self._sync(True))

    def blob(self, data):
        sha = hashlib.sha256(data).hexdigest()
        def write():
            with BLOB_LOCK:
                target = self.blobs / sha
                if not target.exists():
                    temporary = self.blobs / f'{sha}.tmp-{os.getpid()}'
                    with retried(lambda: temporary.open('wb')) as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    if not target.exists():
                        retried(lambda: os.replace(temporary, target))
            return sha
        return self._disk(write)

    def images(self, value, paths=None, path=()):
        if isinstance(value, list):
            return [self.images(item, paths, path + (i,)) for i, item in enumerate(value)]
        if not isinstance(value, dict):
            return value
        if value.get('type') == 'image' and isinstance(value.get('data'), str):
            if paths is not None:
                paths.append(path)
            data = base64.b64decode(value['data'])
            return {**{k: v for k, v in value.items() if k != 'data'},
                    'data': {'blob': self.blob(data), 'mime': value.get('mimeType'), 'bytes': len(data)}}
        return {k: self.images(v, paths, path + (k,)) for k, v in value.items()}

    def tool(self, name, arguments, request_id, result, *, worker_session_id=None, before=None, after=None,
             duration=0., status='completed', receipts=(), thread=None):
        # thread: {thread, parent, nickname} of the backend thread that made the call (backend claim_call); without one
        # the session thread, marked thread_by 'session'.
        thread = dict(thread, thread_by='item') if thread else dict(thread=self.thread_ids[-1] if self.thread_ids else None,
                                                                   thread_by='session')
        if MCP_META.get():
            thread['mcp_meta'] = MCP_META.get()
        self.row('tools.jsonl', dict(session=self.session, tool=name, arguments=arguments, request_id=request_id,
                 worker_session_id=worker_session_id, turn=self.turn, **thread,
                 before=before, after=after, result=self.images(result), receipts=self.images(list(receipts)),
                 duration=duration, status=status))
        if self.turn is not None:
            positions = [None if value is None else coord(value['worker_session_id'], value) for value in (before, after)]
            self.action(before=positions[0], after=positions[1], request_id=request_id,
                        journal_sequence=None if after is None else after.get('sequence'))

    def scan(self, cause, *, item_id=None, request_id=None):
        if not self.failed and not self.closed:
            self.queue.put((cause, item_id, request_id))

    def wait(self):
        self.queue.join()

    def _work(self):
        while True:
            request = self.queue.get()
            try:
                if request is None:
                    return
                self._disk(lambda: self._scan(*request))
            finally:
                self.queue.task_done()

    def _candidates(self, name, root, cause):
        if name in self.git_roots:
            top = self.git_roots[name]
            if cause == 'baseline':
                head = os.fsdecode(self._git(root, 'rev-parse', 'HEAD').stdout).strip()
                self.row('files.jsonl', dict(root=name, cause=cause, git_head=head, git_toplevel=str(top)))
            entries = iter(self._git(top, '--no-optional-locks', 'status', '--porcelain=v1', '-z', '--untracked-files=all',
                                     '--', str(root)).stdout.split(b'\0'))
            paths = set()
            for entry in entries:
                if not entry:
                    continue
                paths.add(top / os.fsdecode(entry[3:]))
                if b'R' in entry[:2] or b'C' in entry[:2]:
                    paths.add(top / os.fsdecode(next(entries)))
            return paths
        paths = set()
        for folder, dirs, files in os.walk(root):
            # Never traverse Git internals, Codex configuration/credentials, or the recorder itself.
            dirs[:] = [d for d in dirs if d not in {'.git', '.codex', '.ssh'}
                       and (Path(folder) / d).resolve() != self.agent.resolve()]
            paths.update(Path(folder) / filename for filename in files)
        return paths

    def _scan(self, cause, item_id, request_id):
        current, dirty = {}, set()
        for name, root in self.roots.items():
            candidates = self._candidates(name, root, cause)
            if name in self.git_roots:
                dirty.update((name, path.relative_to(root).as_posix()) for path in candidates if path.is_relative_to(root))
                candidates.update(root / path for old_name, path in self.versions if old_name == name)
            for path in sorted(candidates):
                key = (name, path.relative_to(root).as_posix())
                try:
                    resolved = path.resolve()
                    if (not resolved.is_relative_to(root) or {'.git', '.codex', '.ssh'} & set(resolved.parts)
                            or self.agent.resolve() in resolved.parents or path.name.endswith(TRANSIENT_SUFFIXES)):
                        continue
                    if path.is_dir():
                        continue
                    stat = path.stat()
                    stamp = (stat.st_size, stat.st_mtime_ns)
                    clean = key in self.git_dirty and key not in dirty
                    if self.versions.get(key) == stamp and not clean:
                        current[key] = stamp
                        continue
                    data = retried(path.read_bytes)
                except FileNotFoundError:
                    continue
                except PermissionError:  # the agent's process still holds it: keep the last version, read it next scan
                    if key in self.versions:
                        current[key] = self.versions[key]
                    continue
                current[key] = stamp
                kept = rebuildable(key[1], data)
                sha = hashlib.sha256(data).hexdigest() if kept else self.blob(data)
                self.row('files.jsonl', dict(root=name, path=key[1], sha256=sha, bytes=len(data),
                         mtime_ns=stat.st_mtime_ns, cause=cause, item_id=item_id, request_id=request_id,
                         **({'stored': False} if kept else {})))
        for name, path in self.versions.keys() - current.keys():
            self.row('files.jsonl', dict(root=name, path=path, sha256=None, deleted=True,
                     cause=cause, item_id=item_id, request_id=request_id))
        self.versions, self.git_dirty = current, dirty
        if cause == 'done':
            self._sync(True)

    def close(self):
        if self.closed:
            return
        self.close_requested = True
        if self.active_tools:
            self._disk(lambda: self._sync(True))
            return
        self.wait()
        self.queue.put(None)
        self.worker.join()
        self._disk(lambda: self._sync(True))
        for stream in self.streams.values():
            try:
                stream.close()
            except OSError as exc:
                self._failed(exc)
        self.closed = True


def references(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {'blob', 'sha256'} and isinstance(child, str) and len(child) == 64:
                yield child
            else:
                yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def export(run_dir, out, session=None):
    """Copy the sessions and the blobs they reference that exist. `run_dir` is a run directory or an unpacked recon
    sessions directory (`.recon/sessions-<id>`, without blobs unless packed with --session-blobs)."""
    source, target = Path(run_dir).resolve(), Path(out)
    agent = source / 'agent' if (source / 'agent').is_dir() else source
    target.mkdir(parents=True, exist_ok=True)
    (target / 'blobs').mkdir(exist_ok=True)
    index = {'schema': 'ars.agent-log-export.v1', 'source': str(source), 'sessions': []}
    blobs = set()
    for folder in sorted(agent.glob('session-*')):
        if session is not None and folder.name.split('-')[1] != f'{session:03d}':
            continue
        destination = target / folder.name
        shutil.copytree(folder, destination, ignore=lambda directory, names:
                        [name for name in names if Path(directory) == folder
                         and name.split('.')[0] in {'rpc', 'tools'} and name.endswith('.jsonl')])
        for name in ('tools.jsonl', 'rpc.jsonl'):
            if (folder / name).exists():
                with (destination / name).open('wb') as output:
                    for row in records(folder / name):
                        output.write(encoded(row))
        files = {}
        for path in sorted(p for p in destination.rglob('*') if p.is_file()):
            digest, lines = hashlib.sha256(), 0
            with path.open('rb') as stream:
                for line in stream:
                    digest.update(line)
                    lines += 1
                    if path.suffix == '.jsonl':
                        blobs.update(sha for sha in references(json.loads(line)) if (agent / 'blobs' / sha).is_file())
            files[path.relative_to(destination).as_posix()] = {'sha256': digest.hexdigest(), 'lines': lines}
        index['sessions'].append({'name': folder.name, 'files': files})
    for sha in sorted(blobs):
        shutil.copyfile(agent / 'blobs' / sha, target / 'blobs' / sha)
    with (target / 'index.json').open('xb') as stream:
        stream.write(encoded(index))
    return index
