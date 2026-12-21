"""Tool calls that outlast DETACH_S: the call answers RUNNING with a call_id and the run goes on; the same tool, arguments
and call_id collect it. A RUNNING answer also carries what the tool's progress function (CALL_RUN) returns. A call still
queued behind the robot or scene gate after DETACH_S answers BUSY and never runs.

Background calls (background(): ars_checks, a render of trial samples) answer RUNNING after BACKGROUND_S instead; once
one ends, its result rides on the session's next reply (FINISHED_FIELD, like collision_jobs.FIT_FIELD), or the same
call with its call_id waits for it. Each is bound to the commit HEAD was when it started: a result whose commit is no
longer HEAD says so (`stale`). The same call while one runs on the same HEAD joins it. The driver waits for them before
it reads what they write (ars.base.process.pending_commits: the trial start for checks, the seal for both)."""
from pathlib import Path
import asyncio
from contextlib import nullcontext
import json
import os
import time
import uuid

from ars.base.process import pending_commits

from ..session.common import CALL_RUN, ToolError
from ..session.session_log import CALL_RECORD
from .collision_jobs import FIT_FIELD
from .scene import DEFERRABLE

DETACH_S = float(os.environ.get('ARS_TOOL_DETACH_S', 600))
BACKGROUND_S = float(os.environ.get('ARS_TOOL_BACKGROUND_S', 20))
FINISHED_FIELD = 'finished_calls'
RUNNING_NOTE = ('RUNNING means the work continues. To collect it, add its call_id string to the same tool arguments. '
                'BUSY means another call holds the robot or scene gate.')
BACKGROUND_NOTE = f'Its result comes on a later reply ({FINISHED_FIELD}); call again with call_id only to wait for it.'
# Fields any reply of the session may carry, whatever the tool (attach(), collision_jobs, finished()).
REPLY_FIELDS = {'stability': 'meta', FIT_FIELD: 'meta', FINISHED_FIELD: 'meta'}
WAIT_FIELDS = dict(status='meta', running_s='meta', call_id='meta', note='meta', waiting_for='meta', waited_s='meta', **REPLY_FIELDS)
# Gated tools that take the scene gate themselves, only for their commit: their builds run before it.
GATE_IN_TOOL = frozenset({'ars_scene_add_object'})


def background(name, arguments):
    """The pending_commits kind of a call that goes on in the background, else None. A render of samples (a trial's
    proof stills or video) reads one materialised commit (--scene-commit) and holds no gate; with compare_frames its
    images are the answer, so it stays a plain call."""
    if name == 'ars_checks':
        return 'checks'
    if name == 'ars_recording_render' and arguments.get('samples') is not None and not arguments.get('compare_frames'):
        return 'render'
    return None


def stale(run):
    """Why the result of `run` no longer describes HEAD (the commit it is bound to is not HEAD now), or None."""
    if not run.get('commit') or not run.get('root'):
        return None
    from ars.base.project.scene_repo import SceneRepo
    try:
        head = SceneRepo(run['root']).head()
    except Exception:  # noqa: BLE001 - a repository that cannot be read says nothing about staleness
        return None
    return None if head == run['commit'] else f"bound to commit {run['commit'][:12]}; HEAD is now {head[:12]}"


class Running(dict):
    """The same call can join this execution."""


class Busy(dict):
    """The call expired before admission."""


class CallRuns:
    """ArsTools' call runs (self.runs: call_id -> run), one per tool call, kept until collected or the session ends."""

    @property
    def delivered(self):
        """call_ids whose result a FINISHED_FIELD returned (a later collect says so)."""
        return self.__dict__.setdefault('_delivered', set())

    async def _run(self, name, arguments, access, call_id):
        from .core import CONCURRENCY, FIT_TOOLS, LIVE_SCENE_TOOLS  # core imports this module
        runs = self.runs
        for key, previous in list(runs.items()):
            if (key != call_id and previous['session'] == access.session and previous['task'].done()
                    and not previous.get('background')):
                del runs[key]
        kind = background(name, arguments)
        mode = 'free' if kind == 'render' else CONCURRENCY[name]
        gate = self.scene_gate()

        async def execute():
            CALL_RUN.set(run)
            if name == 'ars_pause' and access.session in self.active_steps:
                run['started'] = time.monotonic()
                return await self.ars_pause()
            on_line = access.line is not None
            if name in GATE_IN_TOOL or name in FIT_TOOLS and self._fits(line=access.line):
                run['started'] = run['created']  # building or waiting for a fitted collision, not queued at the gate
            if name in FIT_TOOLS:
                await self.collision_wait(access.line)
            if not on_line and name in LIVE_SCENE_TOOLS:
                if name == 'ars_robot_model':
                    run['progress'] = lambda: dict(phase='loading pending scene edits')
                if await self.flush_scene(name) is not None:
                    run['started'] = run['created']
            if await self.renders_wait(name, arguments):  # a records write waits for the renders of its files
                run['started'] = run['started'] or run['created']
            async with (nullcontext() if (on_line or mode == 'free' or name in GATE_IN_TOOL) else
                        gate.hold(mode == 'exclusive', control=mode == 'control')):
                run['started'] = run['started'] or time.monotonic()
                await self.watch_install(name, access.session)
                if name == 'ars_robot_model':
                    run['progress'] = lambda: dict(phase='reading compiled robot model')
                result = await getattr(self, name)(**{k:v for k,v in arguments.items()
                                                      if not (k == 'reload' and name in DEFERRABLE) and k != 'expected_head'})
                config = getattr(getattr(self.bridge, 'startup', None), 'config', None)
                if config and isinstance(result, dict):
                    scene = Path(access.line) / Path(config).name if access.line else Path(config)
                    result = await asyncio.to_thread(attach, scene, result)
                return self.collision_attach(access.session, await self.watch_attach(name, access.session, result))

        def expire_queue():
            if task.done() or run['started'] is not None:return
            if gate.holds(task):
                run['started'] = run['created']
                return
            blocker = gate.blocker(control=mode == 'control')
            holder = next((other for other in runs.values() if other['task'] is blocker), None)
            waiting_for = {k:holder[k] if holder else None for k in ('tool','call_id')}
            run['busy'] = Busy(status='BUSY', waiting_for=waiting_for, waited_s=round(time.monotonic()-run['created'], 2))
            task.cancel()

        limit = DETACH_S
        if call_id is not None:
            run = runs.get(call_id)
            if (run is None or run['session'] != access.session or run['tool'] != name
                    or run['tier'] != access.tier or run['arguments'] != arguments):
                raise ToolError('No matching call for this call_id' + (
                    f' (its result was returned in {FINISHED_FIELD})' if call_id in self.delivered else ''))
        else:
            root, head = await asyncio.to_thread(self.call_head) if kind else (None, None)
            run = next((r for r in runs.values() if kind and not r['task'].done() and r['session'] == access.session
                        and r['tool'] == name and r['tier'] == access.tier and r['arguments'] == arguments
                        and r.get('commit') == head), None)  # the same work on the same HEAD runs once: join it
            if run is not None:
                limit = BACKGROUND_S
            else:
                call_id = uuid.uuid4().hex
                run = runs[call_id] = dict(tool=name, call_id=call_id, session=access.session, tier=access.tier,
                                           arguments=arguments, started=None, created=time.monotonic(),
                                           record=CALL_RECORD.get(), root=root, commit=head)
                task = run['task'] = asyncio.create_task(execute())
                timer = asyncio.get_running_loop().call_later(DETACH_S, expire_queue)
                def finished(done):
                    timer.cancel()
                    if not done.cancelled():done.exception()
                task.add_done_callback(finished)
                if kind:
                    limit = BACKGROUND_S
                    if root is not None:
                        pending_commits.track(root, task, kind)
        call_id, task = run['call_id'], run['task']
        run['collecting'] = run.get('collecting', 0) + 1  # meanwhile no other reply returns it (finished())
        try:
            await asyncio.wait({task}, timeout=limit)
        finally:
            run['collecting'] -= 1
        if 'busy' not in run and not task.done():
            elapsed = time.monotonic() - (run['started'] or run['created'])
            progress = await asyncio.to_thread(run['progress']) if 'progress' in run else {}
            run['background'] = run.get('background') or bool(kind)
            note = f'{RUNNING_NOTE} {BACKGROUND_NOTE}' if run['background'] else RUNNING_NOTE
            return Running(status='RUNNING', call_id=call_id, running_s=round(elapsed, 2), note=note, **progress)
        if runs.pop(call_id, None) is None and call_id in self.delivered:  # another reply returned it meanwhile
            raise ToolError(f'No matching call for this call_id (its result was returned in {FINISHED_FIELD})')
        if 'busy' in run:return run['busy']
        record, origin = CALL_RECORD.get(), run['record']
        if record is not None and origin is not None and record is not origin:
            for field in ('receipts','before','after','worker_session_id','write_receipt'):
                record[field] = origin[field]
        result = task.result()
        if kind and isinstance(result, dict) and (why := await asyncio.to_thread(stale, run)):
            result = {**result, 'stale': why}
        return result

    def call_head(self):
        """(scene repository root, HEAD) of the calling session's scene (a worker's line or the main scene), or
        (None, None) without one."""
        try:
            repo = self._repo()
            return str(repo.root), repo.head()
        except Exception:  # noqa: BLE001 - no scene repository: the call is bound to no commit
            return None, None

    async def finished(self, access):
        """{FINISHED_FIELD: ...} for a reply to `access`'s session, or {}: its background calls that ended and were not
        returned yet, {call_id: {tool, result | error, stale?}}, each result as its own tool's reply shows it; they are
        removed."""
        from .core import McpContent
        out = {}
        for key, run in list(self.runs.items()):
            if (run['session'] != access.session or not run.get('background') or not run['task'].done()
                    or run.get('collecting')):
                continue
            del self.runs[key]
            self.delivered.add(key)
            task, entry = run['task'], dict(tool=run['tool'])
            if task.cancelled():
                entry['error'] = run['busy']['status'] if 'busy' in run else 'cancelled'
            elif (exc := task.exception()) is not None:
                entry['error'] = (f'{type(exc).__name__}: {exc}' if not isinstance(exc, ToolError) or exc.tag in access.tags
                                  else "failed; the details are not available to this session's tier")
            else:
                result = task.result()
                if isinstance(result, McpContent):  # its JSON text; images come only with a plain call
                    result = next((json.loads(b['text']) for b in result if b.get('type') == 'text'), {})
                entry['result'] = self.shaped(run['tool'], result, access) if isinstance(result, dict) else result
                if why := await asyncio.to_thread(stale, run):
                    entry['stale'] = why
            out[key] = entry
        return {FINISHED_FIELD: out} if out else {}

    @staticmethod
    def with_finished(value, limit, finished):
        """A reply: `value` (a JSON result, compacted within `limit`, or McpContent blocks) with `finished` (finished())
        whole beside that limit, inside the JSON object when it was not cut, else as one more text line or block."""
        from .core import McpContent, compact
        if isinstance(value, McpContent):
            if finished:
                value.append(dict(type='text', text=compact(finished, None)))
            return value
        text = compact(value, limit)
        if not finished:
            return text
        if isinstance(value, dict) and len(text) == len(compact(value, None)):
            return compact({**value, **finished}, None)
        return text + '\n' + compact(finished, None)

    async def renders_wait(self, name, arguments):
        """Before a records write (ars_scene_write_records): wait for the running renders whose outputs (the .mp4, its
        .json summary, its stills) it names. Returns whether it waited."""
        rendering = self.__dict__.get('_rendering') or {}
        if name != 'ars_scene_write_records' or not rendering or not isinstance(arguments.get('files'), dict):
            return False
        try:
            root = self._agent_dir(self._repo())
        except Exception:  # noqa: BLE001 - no scene: the write refuses on its own
            return False
        sources = [str(root / s) for s in arguments['files'].values() if isinstance(s, str)]
        tasks = {task for target, task in list(rendering.items())
                 if any(s.startswith(str(target.with_suffix(''))) for s in sources)}
        if tasks:
            await asyncio.gather(*(asyncio.shield(t) for t in tasks), return_exceptions=True)
        return bool(tasks)

    async def cancel_runs(self, *sessions):
        """End the calls of `sessions`: every one of their calls is cancelled before any wait (a fit of one session
        may need the scene gate a call of another holds), then their fits commit and their fit builds end."""
        tasks = []
        for key, run in list(self.runs.items()):
            if run['session'] in sessions:
                del self.runs[key]
                run['task'].cancel()
                tasks.append(run['task'])
        await asyncio.gather(*tasks, return_exceptions=True)
        # Then (no call of these sessions holds or queues on the gate a fit commit takes) their fits commit and their
        # fit builds end before the sessions do.
        for session in sessions:
            await self.collision_wait(session=session, builds=True)
        for session in sessions:
            await self.watch_forget(session)


def attach(scene, result):
    from ars.base.project.scene_repo import SceneRepo
    from ars.base.process.stability import StabilityWatch
    dotgit = scene.parent / '.git'
    if scene.suffix == '.json' and (dotgit.is_file() or (dotgit / 'checks' / StabilityWatch.version / 'current').is_file()):
        watch = StabilityWatch.for_repo(SceneRepo.open(scene))
        if watch.current.is_file() and (message := watch.event()):
            return dict(result, stability=message)
    return result
