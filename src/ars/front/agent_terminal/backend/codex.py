"""Codex CLI backend: `codex app-server` (JSON-RPC 2.0 lines on stdio; written against codex-cli 0.164.0-alpha.11.1).

Only stable v2 methods are used (initialize, thread/start, turn/start, turn/interrupt and the item/turn
notifications). Unknown notifications and item types are counted, never fatal; server requests this
editor cannot answer get a JSON-RPC error so the agent continues instead of waiting forever.

With ARS tools (`ars`, see service.start) the thread gets per-thread config overrides: the editor's MCP endpoint as
server `ars` (bearer token from an environment variable of this process only, tools approved by the editor itself,
so each write asks once in the panel), the configured other MCP servers, plugins and app connectors disabled, and the
ARS rules as developer instructions. A Codex approval elicitation for an ARS tool is merged into the panel dialog.

With ARS_AGENT_TERMINAL_CODEX_BACKEND=api the app-server runs on the host's api (base/contracts/agent/codex_backend.py). Once api
failures have lasted the fallback window the session switches to the Codex account (error API_FALLBACK): a workflow
session's owner resumes its thread (resume() reopens on the account), a panel session restarts here on a fresh thread
and the lost turn ends failed. On a host without an account the turn is interrupted instead (error API_UNAVAILABLE)."""
import asyncio
import collections
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from ars.base.contracts.agent import codex_backend
from ars.base.contracts.scene.repo import GIT_ENV
from ars.base.project.references import catalogue_root

from .codex_items import CodexItems, sandbox_hint
from .codex_threads import CALL_MEMORY, CodexThreads
from .select import AgentBackend, stop_process
from ..session.config import CODEX_BACKEND_SWITCH
from .deny_read import HostSession, state_dir
from ..session.events import DECISIONS

CODEX_DECISIONS = {'accept': 'accept', 'accept_session': 'acceptForSession', 'decline': 'decline', 'cancel': 'cancel'}
LINE_LIMIT = 32 * 1024 * 1024
REQUEST_TIMEOUT = 60.
TURN_START_WAIT = 1.
# How long a stop waits for child-thread interrupts before it ends the app-server (which ends them too).
CHILD_STOP_S = 10.
# Hang guard above the detach interval, worker reply window and transport margin.
ARS_TOOL_TIMEOUT = 900
ELICITED_TOOL = re.compile(r'run tool "([^"]+)"')


# No git in the agent's sandbox (any tier). On Windows the folders holding these executables are left off the CLI's PATH
# (Git has folders of its own there); on POSIX git shares /usr/bin with the base tools, so PATH keeps every folder and a
# `git` shim (GIT_SHIM) goes first. A command can still name git by its full path; the sandbox, not this, is what
# limits what a command may do.
GIT_NAMES = ('git.exe', 'git.cmd', 'git.bat', 'git')
GIT_SHIM = '#!/bin/sh\necho "git: not available in ARS agent shells" >&2\nexit 127\n'
# Thread config of a session without shell (tier 3: it only needs its ARS tools): no shell tools, no web search.
NO_SHELL = {'features.shell_tool': False, 'features.unified_exec': False, 'tools.web_search': False}
# Built-in Codex permission profile a deny-read profile extends, per sandbox mode (config.DENY_READ_SWITCH).
PROFILE_BASES = {'workspace-write': ':workspace', 'read-only': ':read-only'}
# `model/list` pages read at most (the installed Codex's own list; nothing here names a model).
MODEL_PAGES = 10


def skill_overrides():
    # skills/list reads app-server launch config independently of thread/start.
    args = ['-c', 'skills.bundled.enabled=false']
    checkout = catalogue_root()
    if checkout is None:
        return args
    files = sorted((checkout.resolve() / '.agents' / 'skills').rglob('*/SKILL.md'))
    entries = [f'{{path={json.dumps(str(path), ensure_ascii=False)},enabled=false}}' for path in files]
    if entries:
        args.extend(['-c', 'skills.config=[' + ','.join(entries) + ']'])
    return args


def git_shim(folder=None):
    """None on Windows. On POSIX the folder (default <artifact root>/no-git, beside deny_read.state_dir()) whose `git` fails like a missing command
    (exit 127), written when missing or changed."""
    if os.name == 'nt':
        return None
    folder = Path(folder) if folder is not None else state_dir().parent / 'no-git'
    path = folder / 'git'
    if not (path.is_file() and os.access(path, os.X_OK) and path.read_text(encoding='utf-8') == GIT_SHIM):
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f'git.{os.getpid()}.tmp'
        tmp.write_text(GIT_SHIM, encoding='utf-8')
        os.chmod(tmp, 0o755)
        os.replace(tmp, path)
    return str(folder)


def without_git(environ, shim=None):
    """`environ` with git hidden from PATH lookups: `shim` (git_shim) first on PATH, or without one every PATH entry
    that holds a git executable removed. The git PATH held is kept as $ARS_GIT (unless set): the ARS processes the
    agent starts resolve git through it (base.contracts.scene.repo.git_executable), as the recon checker's do, for
    repositories outside its workspace such as the robot catalogue."""
    key = next((k for k in environ if k.upper() == 'PATH'), 'PATH')
    parts = [p for p in (environ.get(key) or '').split(os.pathsep) if p]
    found = [os.path.join(p, name) for p in parts if p != shim for name in GIT_NAMES
             if os.path.isfile(os.path.join(p, name))]
    if shim is not None:
        parts = [shim, *(p for p in parts if p != shim)]
    else:
        parts = [p for p in parts if not any(os.path.isfile(os.path.join(p, name)) for name in GIT_NAMES)]
    git = environ.get(GIT_ENV) or next(iter(found), None)
    return {**environ, key: os.pathsep.join(parts), **({GIT_ENV: git} if git else {})}


# Older app-servers supply only a message: stream loss, response decoding, or an HTTP status.
TRANSPORT_TEXT = re.compile(r'stream disconnected|error decoding response body|failed to decode (?:the )?response'
                            r'|(?:http(?:/\d(?:\.\d)?)?|(?:response )?status(?: code)?)\s*[:=]?\s*(?:429|5\d\d)\b', re.I)


def transport_error(error):
    info = error.get('codexErrorInfo')
    if isinstance(info, dict) and info:
        kind, details = next(iter(info.items()))
        status = details.get('httpStatusCode') if isinstance(details, dict) else None
        if status is not None:
            return status == 429 or 500 <= status < 600
        return kind in {'responseStreamDisconnected', 'responseStreamConnectionFailed'}
    if isinstance(info, str) and info != 'other':
        return info in {'rateLimitExceeded', 'serverOverloaded', 'internalServerError'}
    return bool(TRANSPORT_TEXT.search(error.get('message') or ''))


class RpcError(RuntimeError):
    def __init__(self, method, error):
        super().__init__(f"{method}: {error.get('message')}")
        self.code = error.get('code')
        self.data = error.get('data') or {}
        self.message = error.get('message') or ''


class CodexAppServer(CodexThreads, CodexItems, AgentBackend):
    name = 'codex'
    label = 'Codex CLI'
    images = True

    @classmethod
    def locate(cls, environ):
        """ARS_AGENT_TERMINAL_CODEX, else on the api backend the connection's `codex` when set, else `codex` on PATH."""
        explicit = environ.get('ARS_AGENT_TERMINAL_CODEX')
        if explicit:
            path = Path(explicit)
            if path.is_absolute() and path.is_file():
                return [str(path)], None
            return None, 'ARS_AGENT_TERMINAL_CODEX is not an existing absolute file'
        try:
            api = codex_backend.check(environ.get(CODEX_BACKEND_SWITCH)) == codex_backend.API
            configured = codex_backend.connection(environ).get('codex') if api else None
        except (OSError, ValueError) as exc:
            return None, str(exc)
        if configured:
            path = Path(configured)
            if path.is_absolute() and path.is_file():
                return [str(path)], None
            return None, f'codex_api.codex is not an existing absolute file: {configured}'
        found = shutil.which('codex')
        return ([found], None) if found else (None, 'codex is not on PATH; set ARS_AGENT_TERMINAL_CODEX')

    def __init__(self, config, argv, emit, ars=None):
        super().__init__(config, argv, emit, ars)
        self.agent_env = {}
        self.host = None
        self.persist_thread = False
        self.proc = None
        self.recorder = None
        self.config_requests = set()
        self.tasks = []
        self.write_lock = asyncio.Lock()
        self.next_id = 0
        self.pending = {}
        self.approvals = {}
        self.items = {}
        self.buffers = collections.defaultdict(str)
        self.thread = None
        self.turn = None
        self.turn_ready = asyncio.Event()
        self.completed_turn = None
        # Sum of every thread's usage below (the session thread and its Codex child threads); None before the first report.
        self.usage = None
        # thread id -> {parent, nickname, usage, turn}: the session thread (parent None) and the child threads Codex
        # spawns on its own (collaboration tools; Codex 0.177 cannot turn them off). Their notifications share this
        # connection and are told apart by threadId: only the session thread's turns drive `turn` and `done`.
        self.threads = {}
        self.item_threads = {}
        self.ars_calls = collections.defaultdict(lambda: collections.deque(maxlen=CALL_MEMORY))
        self.version = None
        self.stderr = collections.deque(maxlen=40)
        self.unknown = collections.Counter()
        self.closing = False
        self.servers = None
        self.side = set()
        # The model the user picked for this session (None: the Codex config's), and the one its thread started with.
        self.model = config.model
        self.thread_model = None
        self.info = None
        self.codex_backend = codex_backend.Backend(config.codex_backend, fallback_s=config.codex_api_fallback_s)
        self.api = self.codex_backend.name == codex_backend.API  # the session started on the api
        self.fallback = None  # the api fallback task
        # Every event names its thread; a child thread's also its parent and nickname (agent path).
        self.current_thread = None
        self.raw_emit, self.emit = self.emit, self._emit_thread

    async def _open(self):
        """Start `codex app-server` and initialize the connection (no thread yet)."""
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
        env = {**os.environ, **self.agent_env}
        if self.config.deny_read:  # the agent learns no editor switch or tree location from its environment
            env = {k: v for k, v in env.items() if not k.startswith(('ARS_AGENT_TERMINAL_', 'ARS_KNOWLEDGE_'))}
        options['env'] = without_git(env, git_shim())
        if self.ars is not None:
            options['env'].update(self.ars.get('env') or {})
            options['env'][self.ars['token_env']] = self.ars['token']
        exe, extra, options['env'] = self.codex_backend.launch(self.argv[0], options['env'])
        argv = [exe, *self.argv[1:], *extra, *skill_overrides(), 'app-server']
        self.proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=str(self.config.cwd), limit=LINE_LIMIT, **options)
        self.tasks = [asyncio.create_task(self._read()), asyncio.create_task(self._drain())]
        hello = await self._request('initialize', {'clientInfo': {'name': 'ars_editor', 'title': 'ARS editor', 'version': '0.1.0'}})
        match = re.search(r'/(\S+)', hello.get('userAgent') or '')
        self.version = match.group(1) if match else None
        await self._write({'method': 'initialized'})

    async def start(self):
        self.emit('session', state='starting', backend=self.name, agent_env_names=sorted(self.agent_env))
        self.host = HostSession(self.config.deny_read).open()  # refuses a session another deny set excludes
        try:
            await self._open()
            await self._start_thread()
        except BaseException:
            self.host.close()
            raise

    async def new_thread(self, instructions):
        """A fresh thread on this app-server for the session's next turn, with `instructions` as its ARS instructions:
        Codex reads an MCP server's tool list once per thread, so this is how a session gets a changed tool list. The
        old thread's history is not carried (the caller prefixes the next turn with what it carries over)."""
        if self.turn is not None:
            raise RuntimeError('a turn is running; a new thread starts between turns')
        if self.ars is not None:
            self.ars = dict(self.ars, instructions=instructions)
        await self._start_thread(fresh=True)

    async def resume(self):
        """Reconnect the workflow session, keeping its tier, tools and workspace."""
        self.closing = True
        try:
            await self._close_process()
        finally:
            self.closing = False
        self.turn = None
        await self._open()
        try:
            await self._start_thread(resume=True)
        except RpcError as exc:
            if transport_error(dict(exc.data, message=exc.message)):
                raise ConnectionError(exc.message) from exc
            if not re.search(r'(?:thread|session|rollout).*?(?:not found|does not exist)|no rollout found', exc.message, re.I):
                raise
            self.usage = None
            await self._start_thread(fresh=True)
            return exc.message
        return None

    async def _start_thread(self, fresh=False, resume=False):
        params = {'cwd': str(self.config.cwd), 'sandbox': self.config.sandbox, 'approvalPolicy': self.config.approval}
        if self.model is not None:
            params['model'] = self.model
        if self.ars is not None:
            params.update(config=await self._ars_config(), developerInstructions=self.ars['instructions'])
            if not self.ars.get('shell', True):
                # No shell at all (and a read-only sandbox for anything left).
                params['config'].update(NO_SHELL)
                params['sandbox'] = 'read-only'
        config = params.setdefault('config', {})
        network = self.config.tier == 1
        writable = [str(path) for path in self.config.writable_roots] if params['sandbox'] == 'workspace-write' else []
        if self.config.deny_read:
            # A Codex permission profile in place of the legacy sandbox mode (the two do not combine): the same base
            # access, writable roots and network, and no reads of these paths.
            base = PROFILE_BASES[params.pop('sandbox')]
            config.update(default_permissions='ars', permissions={'ars': {
                'extends': base, 'network': {'enabled': network},
                'filesystem': {**dict.fromkeys(writable, 'write'), **{str(path): 'deny' for path in self.config.deny_read}}}})
        else:
            config['sandbox_workspace_write.network_access'] = network
            if writable:
                config['sandbox_workspace_write.writable_roots'] = writable
        if self.config.tier == 1:
            config.setdefault('tools.web_search', True)
        if resume:
            started = await self._request('thread/resume', dict(params, threadId=self.thread, excludeTurns=True))
        else:
            started = await self._request('thread/start', dict(params, ephemeral=not self.persist_thread))
        if started['thread']['id'] != self.thread:
            # A new session thread: the old one's child threads ended with it (a resumed thread keeps its usage rows).
            self.threads, self.item_threads = {}, {}
            self.usage = None
        self.thread = started['thread']['id']
        self._thread(self.thread, path=started['thread'].get('path'))
        self.thread_model = started.get('model') or self.model
        # effort: what this session's turns use (the override, else the thread's effort from the user's Codex config).
        info = {'version': self.version, 'model': started.get('model'), 'cwd': str(started.get('cwd') or self.config.cwd),
                'sandbox': base if self.config.deny_read else params['sandbox'], 'approval': self.config.approval,
                'web_search': {True: 'on', False: 'off', None: 'inherited'}[params.get('config', {}).get('tools.web_search')],
                'effort': self.config.effort or started.get('reasoningEffort'), 'reasoning_summary': self.config.summary}
        if self.config.deny_read:
            info['deny_read'] = [str(path) for path in self.config.deny_read]
        if writable:
            info['writable_roots'] = writable
        if self.ars is not None:
            info['ars_tools'] = 'on'
            if not self.ars.get('shell', True):
                info['shell'] = 'off'
        if self.api:
            info['codex_backend'] = self.codex_backend.name
        checkout = catalogue_root()
        if checkout is not None and self.config.cwd.resolve().is_relative_to(checkout.resolve()):
            info['warning'] = f'Agent working directory is inside the ARS checkout: {self.config.cwd}'
        self.info = info
        self.emit('session', state='idle', backend=self.name, info=dict(info), **({'thread': 'new'} if fresh else {}))
        if self.ars is not None:
            self._spawn(self._check_servers())

    async def models(self):
        """The installed Codex's models (`model/list`, every page; hidden ones are omitted by the backend) and the model its
        config names (`config/read`), read on this backend's app-server."""
        found, cursor = [], None
        for _ in range(MODEL_PAGES):
            page = await self._request('model/list', {'cursor': cursor} if cursor else {})
            found += [m for m in page.get('data') or [] if isinstance(m, dict) and isinstance(m.get('id'), str)]
            cursor = page.get('nextCursor')
            if not cursor:
                break
        try:
            config = (await self._request('config/read', {'cwd': str(self.config.cwd), 'includeLayers': False})).get('config') or {}
        except (RuntimeError, asyncio.TimeoutError):
            config = {}
        rows = [{'id': m['id'], 'label': m.get('displayName') or m['id'], 'description': m.get('description') or '',
                 'default': bool(m.get('isDefault')), 'default_effort': m.get('defaultReasoningEffort'),
                 'efforts': [e.get('reasoningEffort') for e in m.get('supportedReasoningEfforts') or [] if isinstance(e, dict)]}
                for m in found]
        return {'models': rows, 'config_model': config.get('model') if isinstance(config.get('model'), str) else None}

    @classmethod
    async def list_models(cls, config, argv):
        """`models()` on a short-lived app-server of its own (no thread, so no sandbox use), for the panel before any
        session runs."""
        probe = cls(config, argv, lambda *args, **fields: None)
        try:
            await probe._open()
            return await probe.models()
        finally:
            await probe.close()

    async def set_model(self, model):
        """The model (an id) of this session's next turns: sent as `turn/start.model`, so it takes effect from the next
        turn; a running turn keeps its model."""
        if self.thread is None:
            raise RuntimeError('the agent session is not ready')
        self.model = model
        self.info = {**(self.info or {}), 'model': model}
        self.emit('session', state='busy' if self.turn is not None else 'idle', backend=self.name, info=dict(self.info))

    async def _ars_config(self):
        """Per-thread overrides: the ARS MCP server plus every other configured MCP server, plugin and app connector off."""
        overrides = {'mcp_servers.ars.url': self.ars['url'], 'mcp_servers.ars.bearer_token_env_var': self.ars['token_env'],
                     'mcp_servers.ars.tool_timeout_sec': ARS_TOOL_TIMEOUT, 'mcp_servers.ars.startup_timeout_sec': 20,
                     'mcp_servers.ars.default_tools_approval_mode': 'approve', 'features.apps': False,
                     # ARS calls run concurrently (the server orders them itself: tools.CONCURRENCY, the scene gate).
                     'mcp_servers.ars.supports_parallel_tool_calls': True}
        try:
            config = (await self._request('config/read', {'cwd': str(self.config.cwd), 'includeLayers': False})).get('config') or {}
        except (RuntimeError, asyncio.TimeoutError) as exc:
            self.unknown['config/read failed'] += 1
            self.emit('error', code='CONFIG_READ_FAILED', message=f'other Codex tools stay enabled: {exc}')
            config = {}
        for name in config.get('mcp_servers') or {}:
            if name != 'ars' and '.' not in name:
                overrides[f'mcp_servers.{name}.enabled'] = False
        for name in config.get('plugins') or {}:
            if '.' not in name:
                overrides[f'plugins.{name}.enabled'] = False
        return overrides

    async def _check_servers(self):
        """Record which MCP servers the thread really runs (diagnostics); a failed ARS server is reported once."""
        for _ in range(20):
            try:
                listed = await self._request('mcpServerStatus/list', {'threadId': self.thread})
            except (RuntimeError, asyncio.TimeoutError, ConnectionError):
                return
            self.servers = {row.get('name'): row.get('runtimeStatus') for row in listed.get('data') or []}
            if self.servers.get('ars') not in {None, 'starting'}:
                break
            await asyncio.sleep(.5)
        if self.servers.get('ars') != 'connected':
            self.emit('error', code='ARS_TOOLS_UNAVAILABLE', message=f"ARS MCP server status: {self.servers.get('ars')}")

    def _spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.side.add(task)
        task.add_done_callback(self.side.discard)

    async def send(self, text, image=None):
        if self.thread is None:
            raise RuntimeError('the agent session is not ready')
        if self.turn is not None:
            raise RuntimeError('a turn is already running; interrupt it or wait for it to finish')
        self.turn_ready.clear()
        items = self._input(text, image)
        params = {'threadId': self.thread, 'input': items, 'summary': self.config.summary}
        if self.config.effort is not None:
            params['effort'] = self.config.effort
        # Per turn, so a model picked in the panel takes effect from the next turn (and going back to the default works).
        model = self.model or self.thread_model
        if model is not None:
            params['model'] = model
        try:
            result = await self._request('turn/start', params)
        except RpcError as exc:
            if not self.persist_thread or not transport_error(dict(exc.data, message=exc.message)):
                raise
            self.emit('error', code='BACKEND_ERROR', message=exc.message, transport=True, retrying=False)
            raise ConnectionError(exc.message) from exc
        if self.turn is None and result.get('turn', {}).get('status') == 'inProgress' and result['turn']['id'] != self.completed_turn:
            self.turn = result['turn']['id']

    @staticmethod
    def _input(text, images):
        images = images if isinstance(images, list) else [images] if images is not None else []
        return [{'type': 'text', 'text': text, 'text_elements': []}, *({'type': 'image', 'url': image} for image in images)]

    async def steer(self, text, images=None, *, client_id):
        if self.turn is None:
            self.turn_ready.clear()
            try:
                await asyncio.wait_for(self.turn_ready.wait(), TURN_START_WAIT)
            except asyncio.TimeoutError:
                return {'state': 'queued', 'reason': 'turn did not start in time', 'turn': None}
        turn = self.turn
        if turn is None:
            return {'state': 'queued', 'reason': 'turn already ended', 'turn': None}
        try:
            result = await self._request('turn/steer', {'threadId': self.thread, 'expectedTurnId': turn,
                'clientUserMessageId': client_id, 'input': self._input(text, images)})
        except RpcError as exc:
            info = exc.data.get('codexErrorInfo')
            unavailable = info == 'activeTurnNotSteerable' or isinstance(info, dict) and 'activeTurnNotSteerable' in info
            stale = exc.message == 'no active turn to steer' or exc.message.startswith('expected active turn id `')
            if exc.code == -32600 and (unavailable or stale):
                return {'state': 'queued', 'reason': exc.message, 'turn': turn}
            raise
        except (asyncio.TimeoutError, ConnectionError) as exc:
            return {'state': 'unknown', 'reason': str(exc) or 'turn/steer timed out', 'turn': turn}
        return {'state': 'accepted', 'turn': result['turnId']}

    async def interrupt(self):
        if self.turn is None:
            raise RuntimeError('no turn is running')
        await self._interrupt_children('interrupt')
        await self._request('turn/interrupt', {'threadId': self.thread, 'turnId': self.turn})

    async def respond(self, approval, decision):
        if decision not in DECISIONS:
            raise ValueError('unknown decision ' + str(decision))
        request = self.approvals.pop(approval, None)
        if request is None:
            raise ValueError('approval is not pending')
        await self._write({'id': request, 'result': {'decision': CODEX_DECISIONS[decision]}})
        self.emit('approval_resolved', id=approval, decision=decision, by='user')

    async def close(self):
        if self.closing:
            return
        if self.fallback is not None:
            self.fallback.cancel()
        self.closing = True
        try:
            if self.proc is not None and self.proc.returncode is None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._interrupt_children('close'), CHILD_STOP_S)
            await self._close_process()
            if self.rollout_usage():
                self.emit('usage', cause='rollout', usage=self.usage, threads=self.thread_usage())
        finally:
            if self.host is not None:
                self.host.close()  # removes the deny ACEs this session added (deny_read.py)
        self.emit('session', state='closed', backend=self.name, info={'unknown': dict(self.unknown)})

    async def _close_process(self):
        await stop_process(self.proc)
        for task in [*self.tasks, *self.side]:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def diagnostics(self):
        found = {'version': self.version, 'unknown': dict(self.unknown), 'stderr_tail': list(self.stderr)[-5:], 'mcp_servers': self.servers,
                 'threads': self.thread_usage()}
        if self.api:
            found.update(codex_backend=self.codex_backend.name, backend_switches=list(self.codex_backend.switches))
        return found

    # ---------- api backend ----------
    def _api_failed(self, message):
        """A service-side failure of a turn on the api: counts towards the fallback window, which a watcher closes
        while the turn stays stuck (Codex keeps reconnecting to an unreachable service)."""
        wait, switch = self.codex_backend.failed(message, thread=self.thread)
        if switch:
            self._fall_back(switch)
        elif wait is not None and self.fallback is None:
            self.fallback = asyncio.create_task(self._fallback_watch(message, wait))

    async def _fallback_watch(self, message, wait):
        while self.turn is not None and self.codex_backend.failing_since is not None:
            await asyncio.sleep(wait)
            if self.turn is None or self.codex_backend.failing_since is None:
                break
            wait, switch = self.codex_backend.failed(message, thread=self.thread)
            if switch:
                return await self._switch(switch)
        self.fallback = None

    def _fall_back(self, switch):
        if self.fallback is not None:
            self.fallback.cancel()
        self.fallback = asyncio.create_task(self._switch(switch))  # not a side task: _close_process cancels those

    async def _switch(self, switch):
        after = f"{switch['after_s']} s"
        if switch['to'] != codex_backend.ACCOUNT:
            self.emit('error', code='API_UNAVAILABLE', transport=False, switch=switch,
                      message=f"Codex api unavailable for {after} and this host has no Codex account: {switch['reason']}")
            if self.turn is not None:
                with contextlib.suppress(Exception):
                    await self.interrupt()
            self.fallback = None
            return
        self.emit('error', code='API_FALLBACK', transport=True, switch=switch,
                  message=f"Codex api failing for {after}; the session continues on the Codex account: {switch['reason']}")
        if self.persist_thread:  # its owner resumes the thread, and resume() reopens on the account
            self.fallback = None
            return
        turn, self.turn = self.turn, None
        self.closing = True
        try:
            await self._close_process()
        finally:
            self.closing = False
        if turn is not None:
            self.emit('done', turn=turn, status='failed', error='switched to the Codex account; send the turn again',
                      transport=True, usage=self.usage)
        self.fallback = None
        await self._open()
        await self._start_thread(fresh=True)

    # ---------- JSON-RPC transport ----------
    async def _write(self, value):
        async with self.write_lock:
            if value.get('method') == 'config/read':
                self.config_requests.add(value['id'])
            if self.recorder is not None:
                self.recorder.rpc('out', value)
            self.proc.stdin.write((json.dumps(value, ensure_ascii=False) + '\n').encode('utf-8'))
            await self.proc.stdin.drain()

    async def _request(self, method, params):
        self.next_id += 1
        future = asyncio.get_running_loop().create_future()
        self.pending[self.next_id] = future
        await self._write({'id': self.next_id, 'method': method, 'params': params})
        reply = await asyncio.wait_for(future, REQUEST_TIMEOUT)
        if 'error' in reply:
            raise RpcError(method, reply['error'] or {})
        return reply.get('result') or {}

    @staticmethod
    async def _lines(stream):
        pending = bytearray()
        while chunk := await stream.read(65536):
            pending.extend(chunk)
            while (end := pending.find(b'\n')) >= 0:
                yield bytes(pending[:end + 1])
                del pending[:end + 1]
        if pending:
            yield bytes(pending)

    async def _drain(self):
        async for raw in self._lines(self.proc.stderr):
            if self.api:
                raw = codex_backend.redact(raw.decode('utf-8', 'replace')).encode('utf-8')
            if self.recorder is not None:
                self.recorder.stderr(raw)
            self.stderr.append(raw.decode('utf-8', 'replace').rstrip())

    async def _read(self):
        try:
            async for raw in self._lines(self.proc.stdout):
                try:
                    message = json.loads(raw)
                except ValueError:
                    if self.recorder is not None:
                        self.recorder.rpc('in', {'raw': raw.decode('utf-8', 'replace')})
                    self.unknown['<non-json line>'] += 1
                    continue
                config_reply = isinstance(message, dict) and 'method' not in message and message.get('id') in self.config_requests
                if config_reply:
                    self.config_requests.remove(message['id'])
                if self.recorder is not None:
                    if config_reply:
                        self.recorder.row('rpc.jsonl', {'dir': 'in', 'msg': None, 'request_id': message['id'],
                                                       'omitted': 'config/read response: configuration is not recorded'})
                    else:
                        self.recorder.rpc('in', message)
                if not isinstance(message, dict):
                    continue
                method = message.get('method')
                try:
                    if method is not None and 'id' in message:
                        await self._server_request(method, message['id'], message.get('params') or {})
                    elif method is not None:
                        self._notification(method, message.get('params') or {})
                    elif 'id' in message:
                        future = self.pending.pop(message['id'], None)
                        if future is not None and not future.done():
                            future.set_result(message)
                except (KeyError, TypeError, AttributeError, ValueError):
                    # A shape change in one message must not end the session.
                    self.unknown['malformed ' + str(method)] += 1
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(ConnectionError('codex app-server exited'))
            self.pending.clear()
            if not self.closing:
                code = await self.proc.wait()
                detail = '\n'.join(list(self.stderr)[-5:])
                hint = sandbox_hint(detail)
                self.turn = None
                self.emit('error', code='BACKEND_EXITED', transport=True, message=f'codex app-server exited ({code})', detail=detail, **({'hint': hint} if hint else {}))
                self.emit('session', state='reconnecting' if self.persist_thread else 'failed', backend=self.name)

    # ---------- protocol mapping ----------
    async def _server_request(self, method, request, params):
        if method == 'item/commandExecution/requestApproval':
            approval = f'codex-{request}'
            self.approvals[approval] = request
            self.emit('approval_request', id=approval, action='command', title=params.get('command') or '',
                      detail=params.get('reason'), cwd=params.get('cwd'), item=params.get('itemId'), options=list(DECISIONS))
        elif method == 'item/fileChange/requestApproval':
            approval = f'codex-{request}'
            self.approvals[approval] = request
            changes = self._changes(self.items.get(params.get('itemId'), {}))
            self.emit('approval_request', id=approval, action='file_change', title=', '.join(c['path'] for c in changes),
                      detail=params.get('reason') or params.get('grantRoot'), changes=changes, item=params.get('itemId'), options=list(DECISIONS))
        elif method == 'mcpServer/elicitation/request' and self._ars_elicitation(params):
            # Answered by the panel dialog, which may wait for the user: never block the read loop.
            self._spawn(self._elicit(request, params))
        else:
            self.unknown['request ' + method] += 1
            await self._write({'id': request, 'error': {'code': -32601, 'message': f'{method} is not supported by the ARS editor'}})
            self.emit('error', code='UNSUPPORTED_REQUEST', message=f'{method} is not supported by the ARS editor; it was declined')

    def _ars_elicitation(self, params):
        meta = params.get('_meta') or {}
        return (self.ars is not None and params.get('serverName') == 'ars' and meta.get('codex_approval_kind') == 'mcp_tool_call'
                and ELICITED_TOOL.search(params.get('message') or '') is not None)

    async def _elicit(self, request, params):
        tool = ELICITED_TOOL.search(params['message']).group(1)
        arguments = (params.get('_meta') or {}).get('tool_params') or {}
        try:
            accepted = await self.ars['preapprove'](tool, arguments)
        except Exception:
            accepted = False
        with contextlib.suppress(Exception):
            await self._write({'id': request, 'result': {'action': 'accept', 'content': {}} if accepted else {'action': 'decline', 'content': None}})

    def _notification(self, method, params):
        thread = params.get('threadId')
        if method == 'thread/started':
            started = params.get('thread') or {}
            if started.get('id') and started['id'] != self.thread:
                self._thread(started['id'], parent=started.get('parentThreadId'), path=started.get('path'))
            return
        if thread is not None and self.thread is not None and thread != self.thread:
            # A Codex child thread: its events carry its thread; its turns never end the session's turn.
            self.current_thread = thread
            try:
                self._child_notification(thread, method, params)
            finally:
                self.current_thread = None
            return
        if method == 'turn/started':
            self.turn = params['turn']['id']
            self.turn_ready.set()
            self.emit('session', state='busy', backend=self.name)
        elif method == 'turn/completed':
            turn = params['turn']
            error = turn.get('error') or {}
            self.completed_turn = turn['id']
            self.turn = None
            self.turn_ready.set()
            # A tool call cannot outlive its turn. Codex sends no item/completed for a call in flight when the turn is
            # interrupted, nor for an MCP call that returned an error: such a call ends here, abandoned.
            self._abandon(self.thread)
            self.emit('done', turn=turn['id'], status=turn.get('status'), error=error.get('message'), transport=transport_error(error), usage=self.usage)
            self.emit('session', state='idle', backend=self.name)
            if self.codex_backend.name == codex_backend.API:
                if codex_backend.failure(error.get('message')):
                    self._api_failed(error['message'])
                elif turn.get('status') == 'completed':
                    self.codex_backend.ok()
        elif method == 'serverRequest/resolved':
            approval = f"codex-{params['requestId']}"
            if self.approvals.pop(approval, None) is not None:
                self.emit('approval_resolved', id=approval, decision=None, by='backend')
        elif method == 'thread/tokenUsage/updated':
            self._thread(self.thread)['usage'] = self._usage(params)
            self._sum_usage()
        elif method == 'error':
            error = params.get('error') or {}
            message = error.get('message') or str(error)
            hint = sandbox_hint(message, error.get('additionalDetails'))
            self.emit('error', code='BACKEND_ERROR', message=message, transport=transport_error(error), retrying=bool(params.get('willRetry')), **({'hint': hint} if hint else {}))
            if self.codex_backend.name == codex_backend.API and codex_backend.failure(message):
                self._api_failed(message)
        elif not self._stream(method, params, self.thread):
            self.unknown[method] += 1






