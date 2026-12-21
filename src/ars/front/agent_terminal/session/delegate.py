"""Delegated workers on isolated Git lines (worktrees): a build session started with `delegation` hands work to worker
sessions (`ars_delegate`), waits on unreported completions (`ars_delegate_status(wait_s)`), reads results
(`ars_delegate_result`), and previews/accepts 3-way merges (`ars_delegate_merge`). Workers sync with main via
`ars_line_sync`.

Each worker gets its own linked worktree `<scene>/.agent/lines/<id>` on branch `line/<id>`. Scene reads (including
`ars_scene` and `ars_state`) and writes resolve to that line; writes commit and run a headless MuJoCo compile without
touching the parent's live editor or needing `expected_head`. Scope (`names`, `region`) is advisory and reported at
merge; robots, scene video/task-card evidence, records/seal, trials, live sim, budgets and delegation remain parent-only.
Calls beyond `max_workers` (default 4, cap 8) queue FIFO; `budget_tokens` defaults to 100k and is clamped to stage left.

Each worker gets the scene's source video and its frame ranges (`frames`, source frame numbers, validated against the
video's frame count; without them the whole video). Its opening text names them with their times for `rec video
frames --out <line>/.agent/video`; the result lists the ranges and the frames the worker sampled there."""
import asyncio
from contextlib import nullcontext
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import time
import uuid

from ars.base.contracts.agent.usage import charged_tokens
from ars.base.project.scene_merge import preview_summary

from ..backend import tags
from .common import ToolError
from .delegate_frames import FRAMES_DIR, format_frames, frames_viewed, source_videos, worker_frames
from .delegate_merge import PreparedPreviews, _merge_failed, _physical_findings, _validate_resolve

DEFAULT_MAX_WORKERS = 4
MAX_WORKERS = 8
DEFAULT_BUDGET_TOKENS = 100_000  # a whole-scene worker
MAX_WAIT_S = 600.
SCOPE_NAME = re.compile(r'[A-Za-z0-9_*][A-Za-z0-9_.*-]{0,63}')
SLUG_CLEAN = re.compile(r'[^A-Za-z0-9_.-]+')
# roles: a multi-worker run's worker roles (the first is the default); None: single-worker mode, `role` refused.
DEFAULTS = dict(backend='codex', model=None, budget_tokens=DEFAULT_BUDGET_TOKENS, max_workers=DEFAULT_MAX_WORKERS,
                timeout_s=3600., roles=None)
STATES_QUEUED = frozenset({'queued'})
STATES_RUNNING = frozenset({'starting', 'running'})
STATES_ACTIVE = STATES_QUEUED | STATES_RUNNING
POLL_S = 1.
FILE_LIMIT = 200
CALL_LIMIT = 100


def worker_prompt(template, values):
    if callable(template):
        return template(values)
    if template:
        return template.format_map(values)
    return f"Worker {values['worker_id']} ({values['branch']}, base {values['base']}): {values['brief']}"


def scoped_access(access, worker, delegation):
    """Access of a delegated worker (line worker or legacy item worker) or a delegating build session."""
    if worker is not None:
        if access.tier != 1 or delegation is not None:
            raise ValueError('a delegated worker is a build tier session without delegation')
        if worker.get('line'):
            return access._replace(classes=(access.classes & tags.WORKER_CLASSES) | {'line-sync'},
                                   items=None, line=str(worker['line']))
        return access._replace(classes=access.classes & tags.WORKER_CLASSES,
                               items=frozenset({worker['item']}), line=None)
    if delegation is not None:
        if access.tier != 1:
            raise ValueError('only a build session may delegate')
        return access._replace(classes=access.classes | {'delegate'} | ({'delegate-roles'} if delegation.get('roles') else set()))
    return access


def _wait_limit(wait_s):
    from ..tools.calls import DETACH_S
    cap = min(MAX_WAIT_S, DETACH_S - 5.) if DETACH_S > 5. else MAX_WAIT_S
    return max(0., min(float(wait_s or 0.), cap))


def _normalize_scope(scope):
    if scope is None:
        return {'names': [], 'region': None}
    if not isinstance(scope, dict):
        raise ToolError('scope must be an object {names?, region?}')
    extra = set(scope) - {'names', 'region'}
    if extra:
        raise ToolError(f'scope has unexpected keys {sorted(extra)}; allowed: names, region')
    names = scope.get('names')
    if names is None:
        norm_names = []
    elif isinstance(names, list) and all(isinstance(n, str) and SCOPE_NAME.fullmatch(n) for n in names):
        norm_names = list(names)
    else:
        raise ToolError('scope.names must be a list of entity names or prefix* patterns')
    region = scope.get('region')
    if region is None:
        norm_region = None
    elif (isinstance(region, list) and len(region) == 6
          and all(isinstance(v, (int, float)) and math.isfinite(v) for v in region)):
        norm_region = [float(v) for v in region]
    else:
        raise ToolError('scope.region must be [x0, y0, z0, x1, y1, z1] finite numbers')
    return {'names': norm_names, 'region': norm_region}


def _format_scope(scope):
    parts = []
    if scope.get('names'):
        parts.append('names=' + ', '.join(scope['names']))
    if scope.get('region'):
        parts.append('region=' + json.dumps([round(v, 3) for v in scope['region']]))
    return '; '.join(parts) if parts else 'unrestricted (advisory)'


def _scope_slug(scope):
    if scope.get('names'):
        raw = SLUG_CLEAN.sub('-', scope['names'][0].replace('*', '')).strip('-._')
        if raw:
            return raw[:32]
    return 'task'


class Delegations(PreparedPreviews):
    def __init__(self, service):
        self.service = service
        self.workers = {}  # worker id -> record
        self.ids = itertools.count(1)
        self._nonce = uuid.uuid4().hex[:4]
        self.tasks = {}
        self.queue = []  # FIFO of queued worker records
        self._queue_lock = asyncio.Lock()
        self._stopped_parents = set()
        self._stopped_all = False

    async def end_worker(self, number):
        """Stop one worker session without the service lock (its parent's stop holds it): cancel its tool calls, close
        its CLI (the backend flushes child-thread usage first) and its recorder."""
        service = self.service
        session = service.sessions.get(number)
        if session is None or session.worker is None or session.backend is None:
            return
        if service.step_interrupt is not None:
            await service.step_interrupt(number)
        if service.cancel_tools is not None:
            await service.cancel_tools(number)
        await session.backend.close()
        if number in service.recorders:
            service.recorders[number].close()

    def config(self, access):
        session = self.service.sessions.get(access.session)
        if session is None or session.delegation is None:
            raise ToolError('this session was not started with delegation')
        return session, {**DEFAULTS, **{k: v for k, v in session.delegation.items() if v is not None}}

    def _cap(self, config):
        return min(max(1, int(config['max_workers'])), MAX_WORKERS)

    def _clamp_budget(self, config, requested):
        req = int(config['budget_tokens']) if requested is None else int(requested)
        if req <= 0:
            raise ToolError('budget_tokens must be positive')
        left_src = config.get('budget_left')
        left = left_src() if callable(left_src) else left_src
        if left is not None:
            left = max(0, int(left))
            if left <= 0:
                raise ToolError('no stage token budget left for a worker')
            req = min(req, left)
        return req

    def _main_repo(self):
        tools = self.service.tools
        getter = getattr(tools, '_main_repo', tools._repo)
        return getter()

    def view(self, record):
        return {k: record.get(k) for k in ('id', 'role', 'branch', 'line', 'base', 'scope', 'frames', 'session', 'state', 'budget_tokens',
                                       'usage', 'tokens', 'elapsed_s', 'reason', 'merged')}

    async def start(self, access, brief, scope=None, worker_id=None, budget_tokens=None, timeout_s=None, frames=None,
                    video=None, role=None):
        parent, config = self.config(access)
        if not isinstance(brief, str) or not brief.strip():
            raise ToolError('brief must be a nonempty text')
        roles = list(config.get('roles') or ())
        if role is not None and role not in roles:
            raise ToolError(f'role {role!r}: ' + (f"roles are {', '.join(roles)}" if roles else 'single-worker mode, omit role'))
        inputs, videos = source_videos(self._main_repo())
        continuing = worker_id is not None and frames is None and video is None
        chosen = None if continuing else await asyncio.to_thread(worker_frames, inputs, videos, frames, video)
        eff_timeout = float(config['timeout_s']) if timeout_s is None else float(timeout_s)
        if eff_timeout <= 0:
            raise ToolError('timeout_s must be positive')
        eff_budget = self._clamp_budget(config, budget_tokens)
        wconfig = {**config, 'budget_tokens': eff_budget, 'timeout_s': eff_timeout}

        if worker_id is not None:
            record = self._record(access, worker_id)
            if record['state'] in STATES_ACTIVE:
                raise ToolError(f"worker {worker_id!r} is still {record['state']}; wait for it to end first")
            if record.get('_prepared') is not None:
                record['_prepared'].cancel()
            if record.get('merged'):
                raise ToolError(f'worker {worker_id!r} was already merged and cannot be continued; '
                                'make small fixes yourself or start a new worker for larger region work')
            repo = self._main_repo()
            has_worktree = bool(record.get('line') and Path(record['line']).is_dir())
            has_branch = bool(hasattr(repo, 'line_branch_exists') and await asyncio.to_thread(repo.line_branch_exists, worker_id))
            if not has_worktree and not has_branch:
                raise ToolError(f'line worktree and branch for {worker_id!r} no longer exist')
            if scope is not None:
                record['scope'] = _normalize_scope(scope)
            if chosen is not None:
                record['frames'] = chosen
            record.update(role=role or record.get('role'), brief=brief, state='queued', session=None, budget_tokens=eff_budget, reason=None,
                          started=None, final=None, calls=[], done=asyncio.get_running_loop().create_future(),
                          reported=False, last_preview=None, stop_requested=False, stop_reason=None, _prepared=None,
                          _config=wconfig, _requested_budget=budget_tokens, _continuing=True)
        else:
            norm_scope = _normalize_scope(scope)
            repo = self._main_repo()
            head = await asyncio.to_thread(repo.head)
            wid = f's{parent.number}-w{next(self.ids)}-{self._nonce}-{_scope_slug(norm_scope)}'
            branch = f'line/{wid}'
            record = dict(id=wid, role=role or (roles[0] if roles else None), branch=branch, line=None, base=head,
                          scope=norm_scope, frames=chosen, parent=parent.number, session=None, state='queued',
                          budget_tokens=eff_budget, usage=None, tokens=0, elapsed_s=0., reason=None, started=None,
                          folder=None, final=None, calls=[], done=asyncio.get_running_loop().create_future(), brief=brief, reported=False,
                          merged=False, last_preview=None, stop_requested=False, stop_reason=None,
                          _worktree_removed=False, _branch_deleted=False,
                          _config=wconfig, _requested_budget=budget_tokens, _continuing=False)
            self.workers[wid] = record

        cap = self._cap(config)
        launch_now = False
        stopped_now = False
        async with self._queue_lock:
            if self._stopped_all or parent.number in self._stopped_parents:
                record['stop_requested'] = True
                stopped_now = True
            else:
                running_mine = sum(1 for r in self.workers.values() if r['parent'] == parent.number and r['state'] in STATES_RUNNING)
                running_all = sum(1 for r in self.workers.values() if r['state'] in STATES_RUNNING)
                if running_mine < cap and running_all < MAX_WORKERS:
                    record['state'] = 'starting'
                    launch_now = True
                else:
                    self.queue.append(record)
        if stopped_now:
            self._finish(record, 'stopped', record.get('stop_reason') or 'parent stopped')
            return self.view(record)
        if launch_now:
            await self._launch(record, raise_on_error=True, from_queue=False)
        return self.view(record)

    def _launch_stopped(self, record):
        return bool(record.get('stop_requested') or self._stopped_all or record['parent'] in self._stopped_parents)

    async def _cleanup_line(self, record, *, delete_branch=True):
        """Remove the linked worktree (and optionally delete `line/<id>`) idempotently."""
        if record.get('_worktree_removed') and (not delete_branch or record.get('_branch_deleted')):
            return
        if not record.get('line') and not (delete_branch and record.get('branch')):
            return
        try:
            main_repo = self._main_repo()
        except Exception:
            return
        if hasattr(main_repo, 'line_remove'):
            try:
                await asyncio.to_thread(main_repo.line_remove, record['id'], delete_branch=delete_branch)
            except Exception:
                pass
        record['_worktree_removed'] = True
        if record.get('line'):
            from ..tools.scene_line import LINE_WRITE_LOCKS
            LINE_WRITE_LOCKS.pop(str(Path(record['line']).resolve()), None)
        if delete_branch:
            record['_branch_deleted'] = True

    async def _abort_launch(self, record, reason):
        if record['session'] is not None:
            await self._end(record)
        self._finish(record, 'stopped', reason, signal_done=False)
        await self._cleanup_line(record, delete_branch=True)
        if not record['done'].done():
            record['done'].set_result(None)
        return False

    async def _launch(self, record, *, raise_on_error=False, from_queue=False):
        if self._launch_stopped(record):
            return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
        wconfig = record['_config']
        if from_queue:
            try:
                eff_budget = self._clamp_budget(wconfig, record['_requested_budget'])
            except ToolError as exc:
                self._finish(record, 'budget', str(exc))
                return False
            record['budget_tokens'] = eff_budget
            wconfig = {**wconfig, 'budget_tokens': eff_budget}
            record['_config'] = wconfig
        try:
            repo = self._main_repo()
            if record.get('_continuing'):
                if record.get('line') and Path(record['line']).is_dir():
                    line_path = Path(record['line'])
                    folder = line_path / '.agent'
                    folder.mkdir(parents=True, exist_ok=True)
                elif hasattr(repo, 'line_reattach'):
                    line_repo = await asyncio.to_thread(repo.line_reattach, record['id'])
                    record['line'] = str(line_repo.root)
                    record['_worktree_removed'] = False
                    folder = line_repo.prepare_agent_dir()
                else:
                    raise ValueError(f"line worktree for {record['id']!r} no longer exists")
            else:
                base_head = await asyncio.to_thread(repo.head)
                if self._launch_stopped(record):
                    return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
                record['base'] = base_head
                if hasattr(repo, 'line_add'):
                    line_repo = await asyncio.to_thread(repo.line_add, record['id'], base_head)
                    record['line'] = str(line_repo.root)
                    record['branch'] = repo.line_branch(record['id'])
                    record['_worktree_removed'] = False
                    record['_branch_deleted'] = False
                    folder = line_repo.prepare_agent_dir()
                else:
                    # Fallback for minimal FakeRepo in unit tests without git worktrees
                    folder = self.service.tools._agent_dir(repo) / 'lines' / record['id']
                    folder.mkdir(parents=True, exist_ok=True)
                    record['line'] = str(folder)
            record['folder'] = folder
            if self._launch_stopped(record):
                return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
        except asyncio.CancelledError:
            await self._abort_launch(record, record.get('stop_reason') or 'stopped')
            raise
        except Exception as exc:
            if self._launch_stopped(record):
                return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
            self._finish(record, 'failed', f'{type(exc).__name__}: {exc}')
            await self._cleanup_line(record, delete_branch=not record.get('_continuing'))
            if raise_on_error:
                await self._drain_queue()
                raise ToolError(f'worker line setup failed: {exc}') from None
            return False

        record['started'] = time.monotonic()
        inputs = source_videos(repo)[0]
        values = dict(
            worker_id=record['id'], role=record.get('role'), branch=record['branch'], line=record['line'], base=record['base'],
            scope=_format_scope(record['scope']), brief=record['brief'], budget_tokens=int(wconfig['budget_tokens']),
            timeout_s=int(wconfig['timeout_s']), result_path=str(Path(record['folder']) / 'result.json'),  # read back by _collect
            scene_root=record['line'], inputs_dir=str(inputs) if inputs else 'none', frames=format_frames(record['frames']))
        try:
            text = worker_prompt(wconfig.get('prompt'), values)
            record['session'] = await self.service.start(
                wconfig['backend'], self.service.port, 1, model=wconfig['model'], persist_thread=True,
                cwd=record['folder'],
                worker=dict(id=record['id'], parent=record['parent'], line=record['line'],
                            branch=record['branch'], scope=record['scope']))
        except asyncio.CancelledError:
            await self._abort_launch(record, record.get('stop_reason') or 'stopped')
            raise
        except (ValueError, KeyError, OSError) as exc:
            if self._launch_stopped(record):
                return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
            self._finish(record, 'failed', f'{type(exc).__name__}: {exc}')
            await self._cleanup_line(record, delete_branch=not record.get('_continuing'))
            if raise_on_error:
                await self._drain_queue()
                raise ToolError(f'worker did not start: {exc}') from None
            return False
        if self._launch_stopped(record):
            return await self._abort_launch(record, record.get('stop_reason') or 'stopped')
        record['state'] = 'running'
        self.tasks[record['id']] = asyncio.create_task(self._watch(record, text, wconfig))
        return True

    async def _drain_queue(self):
        while True:
            picked = None
            async with self._queue_lock:
                running_all = sum(1 for r in self.workers.values() if r['state'] in STATES_RUNNING)
                if running_all >= MAX_WORKERS:
                    return
                for idx, candidate in enumerate(self.queue):
                    if self._launch_stopped(candidate):
                        continue
                    parent_session = self.service.sessions.get(candidate['parent'])
                    if parent_session is None or not getattr(parent_session, 'active', True):
                        continue
                    cap = self._cap(candidate['_config'])
                    running_mine = sum(1 for r in self.workers.values()
                                       if r['parent'] == candidate['parent'] and r['state'] in STATES_RUNNING)
                    if running_mine < cap:
                        picked = self.queue.pop(idx)
                        picked['state'] = 'starting'
                        break
            if picked is None:
                return
            await self._launch(picked, raise_on_error=False, from_queue=True)

    def _listen(self, record):
        number = record['session']

        def listener(event):
            if event.get('session') != number:
                return
            kind = event['kind']
            if kind == 'message' and event.get('role') == 'assistant' and event.get('final'):
                record['final'] = event.get('text')
            elif kind == 'tool_call' and event.get('final') and len(record['calls']) < CALL_LIMIT:
                record['calls'].append({k: event.get(k) for k in ('tool', 'status', 'thread')})
            elif kind == 'done' and not record['turn_done'].done():
                record['turn_done'].set_result(event.get('status'))
            elif kind == 'session' and event.get('state') in {'closed', 'failed'} and not record['turn_done'].done():
                record['turn_done'].set_result(event['state'])
        return listener

    def _sample(self, record):
        session = self.service.sessions.get(record['session'])
        usage = getattr(getattr(session, 'backend', None), 'usage', None)
        if usage:
            record['usage'] = dict(usage)
            record['tokens'] = charged_tokens(usage)
        if record['started'] is not None:
            record['elapsed_s'] = round(time.monotonic() - record['started'], 1)

    async def _watch(self, record, text, config):
        record['turn_done'] = asyncio.get_running_loop().create_future()
        listener = self._listen(record)
        self.service.log.listeners.add(listener)
        state, reason = 'failed', None
        try:
            await self.service.send(text, session=record['session'], origin='delegate', origin_session=record['parent'])
            deadline = record['started'] + float(config['timeout_s'])
            while True:
                try:
                    status = await asyncio.wait_for(asyncio.shield(record['turn_done']), POLL_S)
                    state = 'completed' if status == 'completed' else 'failed'
                    reason = None if state == 'completed' else f'turn {status}'
                    break
                except asyncio.TimeoutError:
                    pass
                self._sample(record)
                if record['tokens'] > int(config['budget_tokens']):
                    state, reason = 'budget', f"{record['tokens']} tokens > budget {config['budget_tokens']}"
                    break
                if time.monotonic() > deadline:
                    state, reason = 'timeout', f"over {config['timeout_s']} s"
                    break
        except asyncio.CancelledError:
            state, reason = 'stopped', record.get('stop_reason') or 'stopped'
        except (ValueError, RuntimeError, ConnectionError, OSError) as exc:
            state, reason = 'failed', f'{type(exc).__name__}: {exc}'
        finally:
            try:
                await self._end(record)
                if hasattr(self.service.tools, 'fits_settled'):  # also when the worker exited itself (no session end)
                    await self.service.tools.fits_settled(record.get('line'), builds=True)
            finally:
                self.service.log.listeners.discard(listener)
                self._finish(record, state, reason, signal_done=False)
                if state == 'stopped':
                    await self._cleanup_line(record, delete_branch=True)
                elif state in ('failed', 'timeout', 'budget'):
                    res = record.get('result') or {}
                    head = res.get('head')
                    has_commits = bool(head and record.get('base') and head != record['base'])
                    # Always remove the worktree; keep branch ref only if commits exist that parent may still merge.
                    await self._cleanup_line(record, delete_branch=not has_commits)
                if state != 'stopped':
                    self._prepare_preview(record)
                if not record['done'].done():
                    record['done'].set_result(None)
                if state != 'stopped':
                    await self._drain_queue()

    async def _end(self, record):
        session = self.service.sessions.get(record['session'])
        if session is None or not session.active:
            return
        if getattr(session.backend, 'turn', None) is not None:
            try:
                await asyncio.wait_for(session.backend.interrupt(), 10)
            except (asyncio.TimeoutError, ValueError, RuntimeError, ConnectionError, OSError):
                pass
        await self.end_worker(record['session'])

    def _finish(self, record, state, reason, *, signal_done=True):
        if record['session'] is not None:
            self._sample(record)
        record['state'], record['reason'] = state, reason
        try:
            record['result'] = self._collect(record)
        except (OSError, ValueError) as exc:
            record['result'] = dict(error=f'{type(exc).__name__}: {exc}')
        if signal_done and not record['done'].done():
            record['done'].set_result(None)

    def _collect(self, record):
        """Worker's staged files, result.json, line diff vs base, head, final message and tool calls."""
        from ars.base.project.scene_repo import SceneRepo, SceneRepoError
        folder = record.get('folder')
        files = []
        if folder is not None and Path(folder).is_dir():
            root = Path(folder)
            for path in sorted(p for p in root.rglob('*') if p.is_file() and 'build' not in p.relative_to(root).parts
                               and p.relative_to(root).parts[0] != FRAMES_DIR)[:FILE_LIMIT]:
                data = path.read_bytes()
                files.append(dict(path='.agent/' + path.relative_to(root).as_posix(), bytes=len(data),
                                  sha256=hashlib.sha256(data).hexdigest()))
            result_file = root / 'result.json'
            try:
                reported = json.loads(result_file.read_text(encoding='utf-8')) if result_file.is_file() else None
            except ValueError:
                reported = 'result.json is not JSON'
        else:
            reported = None

        head = record.get('base')
        diff = None
        line_dir = record.get('line')
        if line_dir and (Path(line_dir) / 'scene.json').is_file():
            try:
                line_repo = SceneRepo.open(Path(line_dir) / 'scene.json')
                head = line_repo.head()
                if record.get('base') and head and head != record['base']:
                    diff = line_repo.diff(record['base'], head)
            except SceneRepoError:
                pass
        return dict(files=files, reported=reported, head=head, diff=diff, frames=record.get('frames'),
                    frames_viewed=frames_viewed(folder) if folder is not None else [],
                    final_message=record['final'], tool_calls=record['calls'])

    def _record(self, access, worker_id):
        record = self.workers.get(worker_id)
        if record is None or record['parent'] != access.session:
            raise ToolError(f'no worker {worker_id!r} of this session')
        return record

    async def status(self, access, worker_id=None, wait_s=0):
        wait = _wait_limit(wait_s)
        if worker_id is not None:
            record = self._record(access, worker_id)
            if wait > 0 and not record['done'].done():
                try:
                    await asyncio.wait_for(asyncio.shield(record['done']), wait)
                except asyncio.TimeoutError:
                    pass
            if record['state'] in STATES_RUNNING:
                self._sample(record)
            ended = []
            if record['done'].done() and not record['reported']:
                record['reported'] = True
                ended = [record['id']]
            return dict(self.view(record), ended=ended)
        mine = [r for r in self.workers.values() if r['parent'] == access.session]
        unreported = [r for r in mine if r['done'].done() and not r['reported']]
        active = [r for r in mine if not r['done'].done()]
        if wait > 0 and not unreported and active:
            waiters = [asyncio.ensure_future(asyncio.shield(r['done'])) for r in active]
            try:
                await asyncio.wait(waiters, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    if not waiter.done():
                        waiter.cancel()
            mine = [r for r in self.workers.values() if r['parent'] == access.session]
            unreported = [r for r in mine if r['done'].done() and not r['reported']]
        for record in mine:
            if record['state'] in STATES_RUNNING:
                self._sample(record)
        for record in unreported:
            record['reported'] = True
        return dict(workers=[self.view(r) for r in mine], ended=[r['id'] for r in unreported])

    async def result(self, access, worker_id, wait_s=0):
        record = self._record(access, worker_id)
        wait = _wait_limit(wait_s)
        if wait > 0 and not record['done'].done():
            try:
                await asyncio.wait_for(asyncio.shield(record['done']), wait)
            except asyncio.TimeoutError:
                pass
        if not record['done'].done():
            if record['state'] in STATES_RUNNING:
                self._sample(record)
            note = 'queued; call again with wait_s' if record['state'] in STATES_QUEUED else 'still running; call again with wait_s'
            return dict(self.view(record), note=note)
        record['reported'] = True
        return dict(self.view(record), **record['result'])

    def _prepare_others(self, parent):
        """After a merge moved HEAD: prepare again the previews of the parent's other ended, unmerged workers."""
        for other in self.workers.values():
            if other['parent'] == parent and other['state'] not in STATES_ACTIVE and other['state'] != 'stopped':
                self._prepare_preview(other)

    async def merge(self, access, worker_id, accept=False, resolve=None):
        """Preview or accept merging a worker's line. A failure leaves the line and the other workers' merges as they
        were, and its error names the next step. An accept holds the scene gate exclusively (as scene writes do) from
        its re-preview through commit and reload, so the coordinator's parallel scene writes queue behind it (T31).
        The refusals that need no merge (no preview, another resolve, the line moved) come first; an accept with HEAD,
        line and resolve of the last preview takes that preview instead of merging again (T31: 72 s / 69 s refusals)."""
        record, resolve = self._record(access, worker_id), _validate_resolve(resolve)
        self._mergeable(record, worker_id, accept, resolve)
        tools = self.service.tools
        if hasattr(tools, 'fits_settled'):  # main's and the line's fitted collisions commit first (collision_jobs)
            await tools.fits_settled(record.get('line'), main=True)
        async with (tools.scene_gate().exclusive() if accept and hasattr(tools, 'scene_gate') else nullcontext()):
            return await self._merge(record, worker_id, accept, resolve)

    @staticmethod
    def _mergeable(record, worker_id, accept, resolve):
        """The merge refusals that read only the record; returns its last preview. merge runs them before the scene
        gate (no wait) and _merge again under it (a resume, a preview or an accept may change the record meanwhile)."""
        if record['state'] in STATES_ACTIVE:
            raise ToolError(f"worker {worker_id!r} is still {record['state']}; wait for it to end (ars_delegate_status(wait_s=...)) before merging")
        if record.get('merged'):
            raise ToolError(f'worker {worker_id!r} was already merged (commit {record.get("merge_commit", "")[:12]})')
        if not record.get('branch'):
            raise ToolError(f'worker {worker_id!r} has no line branch')
        last = record.get('last_preview')
        if accept and last is None:
            raise ToolError(f'preview worker {worker_id!r} with accept=false before accepting (re-preview required)', 'structure')
        if accept and dict(resolve or {}) != last['resolve']:
            raise ToolError(f"resolve differs from last preview of {worker_id!r}; re-preview with the same resolve before "
                            'accepting', 'structure')
        return last

    async def _merge(self, record, worker_id, accept, resolve):
        from ars.base.project.scene_repo import SceneRepoError
        last = self._mergeable(record, worker_id, accept, resolve)
        main_repo = self._main_repo()
        try:
            if accept:  # one git call: HEAD and the line now
                mine, theirs = (await asyncio.to_thread(main_repo.git, 'rev-parse', 'HEAD', record['branch'])).split()
                if theirs != last['theirs']:
                    raise ToolError(f"worker line {worker_id!r} moved since preview ({last['theirs'][:12]} -> {theirs[:12]}); "
                                    're-preview with accept=false before accepting', 'structure')
            prepared = None if accept or resolve else await self._take_prepared(record, main_repo)
            preview = (last['preview'] if accept and mine == last['mine'] else prepared['preview'] if prepared else await
                       asyncio.to_thread(main_repo.merge_preview, record['branch'], resolve=resolve, scope=record.get('scope'),
                                         base=record.get('reapply_base')))
        except SceneRepoError as exc:
            raise _merge_failed(worker_id, str(exc)) from None

        out = dict(worker_id=worker_id, branch=record['branch'],
                   **{k: preview[k] for k in ('base', 'mine', 'theirs', 'diff', 'conflicts', 'outside_scope',
                                              'neighbours_changed', 'errors')},
                   whole_resolved=preview.get('whole_resolved') or {}, committed=False)
        if accept and mine == last['mine'] and last.get('physical') is not None:
            out['physical'] = last['physical']
        if not accept:
            record['last_preview'] = dict(mine=preview['mine'], theirs=preview['theirs'], resolve=dict(resolve or {}),
                                          tree=preview['tree'], preview=preview)
            if preview.get('nothing_to_merge'):
                out['status'] = 'nothing to merge'
                out['message'] = 'nothing to merge'
                return out
            physical = prepared['physical'] if prepared else await self._physical_preview(main_repo, preview, record)
            if physical is not None:
                out['physical'] = record['last_preview']['physical'] = physical
            return out

        # HEAD moved since the preview (the coordinator commits its own edits, T30): this preview against the current
        # HEAD is the re-preview; it refuses on conflicts or errors, else one physical preview and the merge. The
        # physical preview is advice the agent weighs before it accepts: a re-preview showing physical problems the
        # agent's own preview did not show becomes its preview and is not merged; an accept again merges it (T32).
        moved = preview['mine'] != last['mine']
        expected_parent, expected_tree = (preview['mine'], preview['tree']) if moved else (last['mine'], last['tree'])
        note = f"HEAD moved since your preview ({last['mine'][:12]} -> {preview['mine'][:12]}); re-previewed: " if moved else ''
        if preview['conflicts']:
            names = ', '.join(c['entity'] for c in preview['conflicts'][:8])
            raise _merge_failed(worker_id, f'{note}unresolved merge conflicts ({len(preview["conflicts"])}): {names}')
        if preview['errors']:
            raise _merge_failed(worker_id, note + 'merge validation failed: ' + '; '.join(preview['errors'][:5]))
        if note and not preview.get('nothing_to_merge'):
            out['physical'] = physical = await self._physical_preview(main_repo, preview, record)
            out['note'] = note + preview_summary(preview, (physical or {}).get('ok', True))
            unseen = _physical_findings(physical) - _physical_findings(last.get('physical'))
            if unseen:
                record['last_preview'] = dict(mine=preview['mine'], theirs=preview['theirs'], resolve=dict(resolve or {}),
                                              tree=preview['tree'], preview=preview, physical=physical)
                return dict(out, status='not merged: new physical problems', message=(
                    f"not merged: the re-preview against the moved HEAD shows {len(unseen)} physical problem(s) your "
                    "preview did not (see physical). This is now your preview: accept again to merge it as it is, or "
                    "fix first (your scene edits, or continue the worker and ars_line_sync) and preview again."))

        if preview.get('nothing_to_merge'):
            record['merged'] = True
            await self._cleanup_line(record, delete_branch=True)
            return dict(out, committed=False, status='nothing to merge', message='nothing to merge', reload='NONE')

        tools = self.service.tools
        if hasattr(tools, 'merge_and_reload'):
            from ..tools.scene_line import MergeReverted
            try:
                made = await tools.merge_and_reload(
                    worker_id, record['branch'], resolve=resolve, scope=record.get('scope'),
                    expected_parent=expected_parent, expected_tree=expected_tree, base=record.get('reapply_base'),
                    preview=preview)
            except MergeReverted as exc:
                # The revert keeps the line's commits in HEAD's history: merge from the old base next time, so a
                # re-preview applies the line again instead of finding nothing to merge (T29 w3).
                record['reapply_base'] = preview['base']
                record['last_preview'] = None
                raise _merge_failed(worker_id, f'{exc}; a new preview applies the line again') from None
        else:
            try:
                made = await asyncio.to_thread(
                    main_repo.merge_commit, record['branch'],
                    subject=f'Merge worker line {worker_id} ({record["branch"]})',
                    trailers={'ARS-Tool': 'ars_delegate_merge', 'ARS-Worker': worker_id, 'ARS-Line': record['branch']},
                    resolve=resolve, scope=record.get('scope'),
                    expected_parent=expected_parent, expected_tree=expected_tree, base=record.get('reapply_base'),
                    preview=preview)
            except SceneRepoError as exc:
                raise _merge_failed(worker_id, str(exc)) from None

        record['merged'] = True
        record.pop('reapply_base', None)
        if not made.get('committed', True):
            await self._cleanup_line(record, delete_branch=True)
            return dict(out, committed=False, status=made.get('status', 'nothing to merge'),
                        message='nothing to merge', reload='NONE')

        record['merge_commit'] = made['commit']
        await self._cleanup_line(record, delete_branch=True)
        self._prepare_others(record['parent'])
        return dict(out, committed=True, commit=made['commit'], parent=made['parent'],
                    second_parent=made['second_parent'], reload=(made.get('reload') or {}).get('status'),
                    **({'settled': made['settled']} if made.get('settled') else {}))

    async def sync_line(self, access, resolve=None):
        from ars.base.project.scene_repo import SceneRepo, SceneRepoError
        from ..tools.scene_line import line_write_lock
        if access.line is None:
            raise ToolError('ars_line_sync is only available on a delegated worker line')
        resolve = _validate_resolve(resolve)
        main_repo = self._main_repo()
        line_repo = self.service.tools._repo() if hasattr(self.service.tools, '_repo') else SceneRepo.open(Path(access.line) / main_repo.scene_name)
        try:
            main_head = await asyncio.to_thread(main_repo.head)
            record = next((r for r in self.workers.values() if r.get('line') and access.line
                           and Path(r['line']).resolve() == Path(access.line).resolve()), None)
            base = record.get('reapply_base') if record else None
            async with line_write_lock(line_repo.root):  # not during this line's own scene writes
                synced = await asyncio.to_thread(line_repo.line_sync, main_head, resolve=resolve, base=base)
            if base is not None and synced['status'] == 'MERGED':
                record.pop('reapply_base')  # the line now descends from main's revert with its work on top
            return synced
        except SceneRepoError as exc:
            raise ToolError(str(exc), 'structure') from None

    async def stop_children(self, parent, reason):
        """Stop active (queued, starting, running) workers of `parent` (None: all), keeping usage, and clean up their lines."""
        async with self._queue_lock:
            if parent is None:
                self._stopped_all = True
            else:
                self._stopped_parents.add(parent)
            to_drop = [r for r in self.queue if parent in (None, r['parent'])]
            self.queue = [r for r in self.queue if parent not in (None, r['parent'])]
            for r in to_drop:
                r['stop_requested'] = True
                r['stop_reason'] = reason
            for r in self.workers.values():
                if parent in (None, r['parent']) and r['state'] in STATES_RUNNING:
                    r['stop_requested'] = True
                    r['stop_reason'] = reason
        for record in to_drop:
            self._finish(record, 'stopped', reason)
            await self._cleanup_line(record, delete_branch=True)
        for record in list(self.workers.values()):
            if parent not in (None, record['parent']):
                continue
            if record['state'] in STATES_RUNNING:
                record['stop_requested'] = True
                record['stop_reason'] = reason
                task = self.tasks.get(record['id'])
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                if record['state'] in STATES_RUNNING:
                    if record['session'] is not None:
                        await self._end(record)
                    self._finish(record, 'stopped', reason)
            if not record.get('merged'):
                await self._cleanup_line(record, delete_branch=True)
