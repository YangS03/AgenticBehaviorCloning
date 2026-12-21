"""The editor a stage's agent sessions run in: opening it on a scene, agent turns and handoffs, recovery from backend
errors, scene reloads, and the agent's sandbox."""
import asyncio
from contextlib import asynccontextmanager, suppress
import inspect
import os
from pathlib import Path
import re
import shutil
import uuid

from ars.base.process import pending_commits
from ars.base.contracts.agent import docs_index
from .stage import (BlockedHandoff, FrameworkError, INFRA_DELAYS, INFRA_RETRIES, STALL_TURNS, environment, footprint,
                    framework_bug, infra_retry, read, read_request, reject, stalled, tool_progress)

RESUME_DELAYS = (30, 120, 300)
LEASE_STATE_HZ = 30  # state push rate the lease page asks for (editor hello state_hz)
# Non-transport agent backend errors of the infrastructure, not of the agent's request (a bad request stays terminal):
# a prompt the API flagged (the driver's prompt). Retried like a transport error.
INFRA_ERROR_TEXT = re.compile(r'flagged', re.I)
# A failed session-log write stops that session's log but never the agent's turn: a framework diagnostic only.
LOG_ERROR = 'AGENT_LOG_WRITE_FAILED'


def infra_error(event):
    """Whether an agent backend error event is the infrastructure's (INFRA_ERROR_TEXT), not the agent's."""
    return event.get('kind') == 'error' and not event.get('transport') and (
        event.get('code') == 'BACKEND_ERROR' and bool(INFRA_ERROR_TEXT.search(str(event.get('message') or ''))))


def agent_sandbox(environ=None):
    """(editor settings, agent environment) that fit the agent's shell into its Codex workspace-write sandbox, which
    writes only its cwd and the writable roots. The run's cache root (ARS_CACHE_ROOT: robot, pack and knowledge-index
    caches) is a writable root. The shared Warp kernel cache stays read-only to the agent, so it never writes kernels
    other runs load: the agent's processes compile into <cache root>/agent-kernel-cache, seeded from the shared cache
    (ARS_KERNEL_CACHE_SEED, artifacts.seed_kernel_cache); its OVRTX renderers lock slots of their own root
    <cache root>/agent-ovrtx-cache, each new slot copied once from a free slot of the host's (ARS_OVRTX_CACHE_SEED).
    The data and artifact roots stay read-only: they hold the run's own records. A shared knowledge index (ARS_KNOWLEDGE_INDEX) is read-only too (knowledge/index.py open_index).
    The shared root is resolved as run_settings and artifacts.kernel_cache_root do (workflows import contracts only)."""
    environ = os.environ if environ is None else environ
    if not environ.get('ARS_CACHE_ROOT'):return {}, {}
    cache = Path(environ['ARS_CACHE_ROOT'])
    cache.mkdir(parents=True, exist_ok=True)  # a writable root must exist when the sandbox starts
    agent = {'ARS_STARTUP_CACHE': ''}  # the framework workers' pickled mesh parses: the agent's processes never load or write them
    agent['ARS_ASSET_CACHE_ROOT'] = ''  # the agent's own packs keep their convex cache in the run's (writable) cache root
    if environ.get('ARS_SHARED_KERNEL_CACHE') == '1':
        agent['ARS_KERNEL_CACHE_ROOT'] = str(cache/'agent-kernel-cache')
        shared = environ.get('ARS_KERNEL_CACHE_ROOT') or (environ.get('ARS_ARTIFACT_ROOT') and str(Path(environ['ARS_ARTIFACT_ROOT'])/'kernel-cache'))
        if shared:agent['ARS_KERNEL_CACHE_SEED'] = shared
    # The host's OVRTX shader cache likewise: the host root read-only (ARS_OVRTX_CACHE_SEED), the agent's own root in
    # its cache
    # (world.render.ovrtx.cache; the host root resolved as world.render.ovrtx.shared_cache_root does).
    ovrtx = environ.get('ARS_OVRTX_CACHE_ROOT') or (
        environ.get('ARS_KERNEL_CACHE_ROOT') and str(Path(environ['ARS_KERNEL_CACHE_ROOT']).parent/'ovrtx-cache')) or (
        environ.get('ARS_ARTIFACT_ROOT') and str(Path(environ['ARS_ARTIFACT_ROOT'])/'ovrtx-cache'))
    agent['ARS_OVRTX_CACHE_ROOT'] = str(cache/'agent-ovrtx-cache')
    if ovrtx:agent['ARS_OVRTX_CACHE_SEED'] = ovrtx
    return {'ARS_AGENT_TERMINAL_WRITABLE_ROOTS': str(cache)}, agent


async def start_agent(service, *, port, tier, proxy=None, task_text='', without=(), delegation=None):
    # δ2: agent_env reaches only the Codex child process.
    options = {}
    if without:  # capability classes this session alone does not get, or 'all' (human2sim phase 1)
        options['without'] = without
    if delegation is not None:  # a build session whose variant has a worker session: its ars_delegate tools
        options['delegation'] = delegation
    if 'agent_env' in inspect.signature(service.start).parameters:
        options['agent_env'] = {**agent_sandbox()[1], **({'HTTPS_PROXY': proxy} if proxy else {})}
    elif proxy:
        raise RuntimeError('--agent-proxy requires lane δ2: service.start(..., agent_env=...)')
    if 'persist_thread' in inspect.signature(service.start).parameters:
        options['persist_thread'] = True
    return await service.start('codex', port=port, tier=tier, task_text=task_text, **options)


async def start_episode(episode, task):
    # F1b: an active episode slices unpaced multi-step batches in the worker.
    return await episode.start(task)


class Editor:
    def __init__(self, pipeline, stage, scene, cwd, *, plan=None):
        self.pipeline, self.stage = pipeline, stage
        self.scene, self.cwd, self.plan = Path(scene), Path(cwd), plan
        self.identity = uuid.uuid4().hex
        self.lease_ready = asyncio.Event()
        self.lease_error = None
        self.closed = False
        self.transport_retries = {}
        self.completed = set()
        self.events = []
        self.prompts = {}
        # The soft doc reminder (docs_notes): the build session, its finished turns, and sessions whose context was
        # compacted. The agent reads its docs on demand.
        self.docs_session, self.turns, self.compacted = None, {}, set()

    async def lease(self):
        import aiohttp
        async with aiohttp.ClientSession() as http:
            while not self.closed:
                self.lease_ready.clear()
                async with http.ws_connect(self.url+'/ws') as ws:
                    # The lease page reads no state; its push only keeps the agents' published sample fresh.
                    await ws.send_json(dict(schema='ars.editor-hello.v2', state_hz=LEASE_STATE_HZ))
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:break
                        event = message.json()
                        if event['type'] == 'hello':
                            await ws.send_json(dict(schema='ars.editor-request.v1', id='pipeline-acquire',
                                session_id=event['session_id'], kind='acquire'))
                        elif event['type'] == 'result' and event['id'] == 'pipeline-acquire':
                            if event['result']['status'] != 'ACQUIRED':
                                self.lease_error = RuntimeError(str(event['result']))
                            self.lease_ready.set()
                        elif event['type'] == 'scene_changed':break  # reconnect to the new worker and acquire, as pages do
                await asyncio.sleep(.05)

    def event(self, value):
        self.stage.sample(self.identity, self.service)
        if value.get('delegate') is not None:
            return  # a delegated worker's event: its usage counts (sampled above); its turns and errors are not the parent's
        self.stage.outages.mark(value['kind'] == 'error' and bool(value.get('retrying')))
        if value['kind'] == 'done':
            self.completed.add(value['session'])
            self.turns[value['session']] = self.turns.get(value['session'], 0)+1
            if value.get('status') == 'failed':self.events.append(value)
            if value.get('status') == 'completed':
                self.transport_retries.pop(value['session'], None)
                self.stage.resumes = 0
        if value['kind'] == 'error' and value.get('code') == LOG_ERROR:
            framework_bug(getattr(self.pipeline, 'out', None), self.stage, 'agent log', value.get('message'),
                          session=value.get('session'))
        elif value['kind'] == 'error' and not value.get('retrying'):self.events.append(value)
        if value['kind'] == 'compaction':self.compacted.add(value['session'])

    def notes_source(self):
        """Who phrases the soft notes: the run's agent Session; None without one (a stand-in pipeline)."""
        return getattr(self.pipeline, 'agent', None)

    def docs_notes(self, session, running=False):
        """The soft doc reminder for the build session, never blocking: after a context compaction a re-read line
        (context-compacted; steers a running turn)."""
        agent = self.notes_source()
        if not agent or session != self.docs_session:return []
        notes = []
        if session in self.compacted:
            self.compacted.discard(session)
            notes.append(agent.event('context-compacted'))
        return notes

    async def open(self):
        from aiohttp import web
        ports = self.pipeline.ports
        context = ports.RunContext.create(task_id='pipeline', candidate_commit=self.pipeline.candidate,
            root=self.stage.root/'data', cache=self.stage.root/'cache')
        self.directory = context.path
        interpreter = ports.current_interpreter()
        # Boundary checkpoints where the scene supports them: a trial retried from a mark resumes from its save
        # (driver/segment.py resume) instead of replaying the prefix.
        self.startup = ports.EditorStartup(self.scene, context, interpreter,
            self.pipeline.device, 0, use_cuda_graph='auto', allow_ik_objectives=self.pipeline.profile['behaviour_scripts'],
            checkpoints='boundaries')
        if ports.spare_enabled(os.environ):
            self.startup.spares = ports.SparePool(interpreter, context, device=self.pipeline.device)
        self.runner = web.AppRunner(ports.create_app(self.pipeline.editor_root, self.startup))
        await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await site.start()
        self.port = self.runner.addresses[0][1]
        self.url = f'http://127.0.0.1:{self.port}'
        self.service = self.startup.episode.agents
        self.stage.services[self.identity] = self.service
        self.service.log.listeners.add(self.event)
        self.startup.begin()
        await asyncio.shield(self.startup.task)
        if self.startup.status != 'READY':raise RuntimeError(str(self.startup.snapshot()))
        self.lease_task = asyncio.create_task(self.lease())
        await self.ready()
        return self

    async def ready(self):
        await self.lease_ready.wait()
        if self.lease_error:raise self.lease_error

    async def start(self, tier, without=(), delegation=None):
        await self.ready()
        if delegation is not None and 'budget_left' not in delegation:
            delegation = {**delegation, 'budget_left': self.stage.tokens_left}
        # A student's task is the one it is sent, not the input of the run that built the scene: a hint may use its words.
        return await start_agent(self.service, port=self.port, tier=tier, proxy=self.pipeline.agent_proxy,
            task_text='' if tier == 3 else self.pipeline.task_text, without=without, delegation=delegation)

    async def send(self, session, text, *, terminal=False):
        if terminal:
            target = self.service.sessions[session]
            target.inbox.append(('driver', text))
            self.service.log.emit('message', session=session, thread=target.backend.thread, role='user',
                                  text=text, origin='driver', final=True)
            return
        await self.ready()
        self.stage.check()
        self.completed.discard(session)
        self.prompts.setdefault(session, text)
        await self.service.send(text, session=session)

    def budget_low(self):
        """The budget-low event for recon caps newly below 20% left, once per crossing, else ''."""
        agent = self.notes_source()
        if not agent or self.stage.name != 'recon':return ''
        return agent.budget_note(self.stage.last_usage, self.stage.caps, self.stage.budget_low)

    async def recover(self):
        while self.events:
            event = self.events[0]
            session = event['session']
            related = [e for e in self.events if e['session'] == session]
            transport = next((e for e in related if e.get('transport')), None)
            # An infrastructure error (infra_error) is retried like a transport error, at most INFRA_RETRIES times.
            infra = None if transport else next((e for e in related if infra_error(e)), None)
            fatal = next((e for e in self.events if e['kind'] == 'error' and not e.get('transport')
                          and not infra_error(e)), None)
            if transport and transport.get('code') == 'BACKEND_EXITED':
                fatal = fatal or next((e for e in related if e['kind'] == 'done' and e.get('error')
                                       and not e.get('transport')), None)
            self.stage.check()
            retry = transport or infra
            if fatal or not retry:
                raise RuntimeError(str(fatal or event))
            self.stage.resumes = self.transport_retries.get(session, 0)
            if (self.stage.infra_retries >= INFRA_RETRIES) if infra else (self.stage.resumes >= self.stage.max_resumes):
                framework_bug(getattr(self.pipeline, 'out', None), self.stage, 'agent backend', str(retry))
                raise FrameworkError(f"agent backend error persisted through its retries: {retry.get('code')}: "
                                     f"{retry.get('message') or retry.get('error')}")
            if infra:
                framework_bug(getattr(self.pipeline, 'out', None), self.stage, 'agent backend', str(infra), retried=True)
                delay = INFRA_DELAYS[min(self.stage.infra_retries, len(INFRA_DELAYS)-1)]
                self.stage.infra_retries += 1
                if session not in self.service.sessions:  # the server log: nothing to resume
                    self.events[:] = [e for e in self.events if e['session'] != session]
                    continue
            else:
                delay = RESUME_DELAYS[min(self.stage.resumes, len(RESUME_DELAYS)-1)]
                self.stage.resumes += 1
                self.transport_retries[session] = self.stage.resumes
            backend = self.service.sessions[session].backend
            backend.emit('session', state='reconnecting', backend=backend.name, thread_id=backend.thread,
                         attempt=self.stage.resumes, delay_s=delay, error=retry.get('message') or retry.get('error'))
            await asyncio.sleep(delay)
            self.stage.check()
            fatal = next((e for e in self.events if e['kind'] == 'error' and not e.get('transport')
                          and not infra_error(e)), None)
            if fatal:
                raise RuntimeError(str(fatal))
            self.events[:] = [e for e in self.events if e['session'] != session]
            try:
                missing = await backend.resume()
                prompt = 'Continue from where you stopped. The previous turn ended on a connection error.'
                if missing:
                    self.service.sessions[session].token_usage = 0
                    backend.emit('session', state='idle', backend=backend.name, thread_id=backend.thread, fresh_reason=missing)
                    prompt = self.prompts[session]+f'\nConsult log.md and the existing workspace at {self.cwd} before continuing.'
                await self.send(session, prompt)
            except ConnectionError as exc:
                self.events.append(dict(session=session, kind='error', transport=True, message=str(exc)))

    async def turn(self, session, prompt):
        notes = [self.budget_low(), *self.docs_notes(session)]  # Stage.watch refreshes last_usage every 50 ms
        await self.send(session, '\n\n'.join([prompt, *filter(None, notes)]))
        while True:
            self.stage.check()
            if self.events:await self.recover()
            if session in self.completed:break
            if note := self.budget_low():await self.service.send(note, session=session)  # steers the running turn
            if session in self.compacted:
                for note in self.docs_notes(session, running=True):await self.service.send(note, session=session)
            await asyncio.sleep(.05)
        if self.events:await self.recover()

    async def build_handoff(self, session, prompt, path, **request):
        self.prompts[session] = prompt
        self.docs_session = session
        return await self.handoff(session, prompt, path, f'Continue building. Write the required handoff at {path} when ready.', **request)

    async def handoff(self, session, prompt, path, nudge=None, **request):
        """The agent's handoff at `path`, as read_request(path, **request); an invalid one goes back to the agent."""
        nudge = nudge or (f'Continue the assigned work. Write the required handoff at {path} when complete; '
            'do not claim success without the requested evidence.')
        if getattr(self.stage, 'name', None) == 'recon':
            nudge += (' Only if you are still blocked after trying the alternatives your instructions list, atomically write '
                +str(self.cwd/'handoff.blocked.json')+' as your instructions define it and end the turn.')
        await self.turn(session, prompt)
        idle = 0
        while True:
            message = nudge
            if path.is_file():
                try:return read_request(path, **request)
                except ValueError as error:message = reject(path, error)
            before = self.progress()
            await self.turn(session, message)
            idle = 0 if path.is_file() or self.progress() != before else idle+1
            if idle >= STALL_TURNS:
                self.stage.reason = f'stalled: {idle} continue turns without progress'
                self.stage.blocked = dict(status='blocked', reason=self.stage.reason)
                raise BlockedHandoff(self.stage.blocked)

    def progress(self):
        directory = getattr(self, 'directory', None)
        return footprint(self.cwd), tool_progress(directory) if directory is not None else 0

    async def rollout(self, task, *, trial_prompt=None, session=None, roles=None, record=True, before_prompt=None):
        from ars.agent_workflows_verified.flows.teacher_student.rollout import rollout
        return await rollout(self, task, roles=roles or ('recon' if trial_prompt is not None else 'teacher+student'),
                             record=record, trial_prompt=trial_prompt, session=session, before_prompt=before_prompt)

    async def close(self):
        if not hasattr(self, 'cleanup_task'):self.cleanup_task = asyncio.create_task(self._close())
        cleanup = self.cleanup_task
        try:await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise

    async def _close(self):
        self.closed = True
        episode = self.startup.episode
        worker_dir = Path(self.startup.owner.worker.ready['access_file']).parent if self.startup.owner else None
        try:
            if episode.active and self.stage.reason:
                await episode.finish('failed' if self.stage.blocked is not None else 'budget',
                    self.stage.reason, episode.coord(), episode.usage())
            elif self.stage.blocked is not None:
                for session in self.service.running():
                    await self.service.interrupt(session.number, if_running=True)
                    await self.service.stop(session.number)
            if hasattr(self, 'lease_task'):
                self.lease_task.cancel()
                with suppress(asyncio.CancelledError):await self.lease_task
        finally:
            try:
                await self.runner.cleanup()  # stops the editor's worker, also when finishing the episode failed
            finally:
                if episode.outcome is not None:
                    outcome_path = self.directory/f'episode-{episode.id}-outcome.json'
                    if not any(o['outcome_path'] == str(outcome_path) for o in self.stage.outcomes):
                        self.stage.outcomes.append(dict(outcome=read(outcome_path),
                            outcome_path=str(outcome_path), run_dir=str(self.directory)))
        if worker_dir is not None and episode.outcome is not None:
            target = self.directory/'worker'
            target.mkdir(exist_ok=True)
            for path in worker_dir.glob('operations.sqlite*'):shutil.copy2(path, target/path.name)
        self.stage.sample(self.identity, self.service)
        self.service.log.listeners.discard(self.event)
        self.stage.services.pop(self.identity, None)


@asynccontextmanager
async def open_editor(run, stage, scene, cwd, *, plan=None, review_root=None):
    """An editor on `scene` for the stage's agent sessions, in the agent terminal's environment (cwd, sandbox, plan
    store, review root, rendered instruction docs, knowledge scope); closed on exit."""
    settings = dict(ARS_AGENT_TERMINAL='1', ARS_AGENT_TERMINAL_CWD=str(cwd),
        ARS_AGENT_TERMINAL_APPROVAL='never', ARS_AGENT_TERMINAL_SANDBOX='workspace-write',
        ARS_STEP_PACING='off', ARS_AGENT_PLAN_STORE=str(plan) if plan else None, ARS_AGENT_PLAN_ID=None,
        ARS_AGENT_REVIEW_ROOT=str(review_root) if review_root else None,
        ARS_AGENT_ROUTE_CONFIG=str(cwd/'route-config.json') if (cwd/'route-config.json').is_file() else None,
        ARS_KNOWLEDGE_SCOPED=None,
        # The instruction docs the build session wrote into cwd/agent (agent_workflows_verified.assemble), for ars_docs_read.
        **{docs_index.ENV: str(cwd/'agent') if (cwd/'agent'/docs_index.INDEX).is_file() else None})
    settings.update(agent_sandbox()[0])
    settings.update(run.agent.editor_env())  # scoped knowledge queries only; none without the knowledge tree
    editor = Editor(run, stage, scene, cwd, plan=plan)
    with environment(settings):
        try:
            await editor.open()
            if run.run_profile:editor.service.log.listeners.add(run.run_profile.listener(editor.service))
            yield editor
        finally:
            if hasattr(editor, 'runner'):await editor.close()


async def agent_turn(stage, editor, session, idle, problem, text):
    """One agent turn on a driver event; returns the stall count. STALL_TURNS turns without progress block the stage."""
    stalled(stage, problem, idle)
    before = editor.progress()
    await editor.turn(session, text)
    return 0 if editor.progress() != before else idle+1


async def repair_task(stage, editor, session, workspace, idle, problem, detail):
    """One agent turn to fix task.json; returns the stall count. STALL_TURNS turns without progress block the stage."""
    return await agent_turn(stage, editor, session, idle, problem,
        problem+'. '+detail+'\nRewrite '+str(workspace/'task.json')+' accordingly, then end your turn. '
        'Preserve the task intent, recorded inputs, actions, robot and cameras. '
        'The driver re-reads task.json before the trial; the task is frozen once validation passes.')


async def flush_edits(stage, editor, session, idle):
    """The agent's pending deferred scene edits (reloader.deferred) reload before the driver checks and reloads the
    committed scene (SceneTools.flush_scene). A failed reload reverted them: the agent gets one turn with the error
    instead of the trial-start reload failing the run. Returns (loaded, stall count)."""
    config = getattr(getattr(editor, 'startup', None), 'config', None)
    if config is not None:  # fitted collisions commit and the agent's background checks end first (no proof render)
        await pending_commits.settled(Path(config).parent, ('commit', 'checks'))
    reloader = getattr(getattr(editor, 'startup', None), 'reloader', None)
    if not isinstance(getattr(reloader, 'deferred', None), dict):
        return True, idle
    try:
        await editor.service.tools.flush_scene('the trial start')
        return True, idle
    except ValueError as error:  # the tools' ToolError
        return False, await agent_turn(stage, editor, session, idle, 'pending scene edits did not load',
            f'Your pending scene edits did not load before the trial: {error}. Fix the scene, then end your turn.')


async def reload(run, stage, editor, prefix, *, reuse=False):
    """Reload the editor on the committed scene (carry none). A failed reload is retried as an infrastructure error
    (infra_retry); an invalid scene stays the run's error as before, but a robot semantics hash mismatch (the robot
    pack cache, not the scene) is infrastructure. reuse: the reloader may reset the running worker in place (same
    physics, records-only commits); its lease then stays, so no scene_changed reconnect sets lease_ready."""
    while True:
        receipt = await editor.startup.reloader.reload(prefix+uuid.uuid4().hex, dict(carry='none'), origin='http',
                                                       **({'reuse': True} if reuse else {}))
        if receipt['status'] == 'RELOADED':
            if (receipt.get('lease') or {}).get('policy') == 'kept':editor.lease_ready.set()
            return receipt
        error = receipt.get('error') or {}
        if error.get('code') == 'SCENE_INVALID' and 'robot semantics hash mismatch' not in str(error):
            raise RuntimeError(str(receipt))
        await infra_retry(run, stage, 'scene reload', receipt)
        editor.lease_ready.clear()
