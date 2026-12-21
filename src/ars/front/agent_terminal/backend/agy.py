"""Antigravity CLI backend: `agy acp` (Agent Client Protocol, JSON-RPC 2.0 lines on stdio; written against agy 1.5.30).

One ACP session per ARS session: `session/new` gets the editor's MCP endpoint as HTTP server `ars` (bearer token in a
header of this session only, never in agy's settings; the ARS rules lead the first prompt, ACP has no developer
prompt), the model is picked with `session/set_model`, each turn is one
`session/prompt` and `session/cancel` interrupts it. Usage comes from the prompt result and the `usage_update`
notifications (`_meta.antigravity.turnUsage`). Permission requests are approved only for calls of the `ars` server's
tools (the editor approves ARS writes itself) and for file edits inside the session cwd; everything else is rejected.

agy keeps its own data (conversations, brain, MCP tool schemas, ~1.6 MB per session) under its app data dir:
ARS_AGENT_TERMINAL_AGY_DATA (`--app-data-dir`; agy 1.5.30 refuses an absolute path and puts a relative name under
~/.gemini/) moves it; the login stays shared. agy reads files outside the cwd (its MCP schema cache) without asking."""
import asyncio
import collections
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from .select import AgentBackend, stop_process

LINE_LIMIT = 32 * 1024 * 1024
REQUEST_TIMEOUT = 120.
DEFAULT_MODEL = 'gemini-4-neon-medium'
STATUS = {'pending': 'running', 'in_progress': 'running', 'completed': 'completed', 'failed': 'failed'}
STOP = {'end_turn': 'completed', 'cancelled': 'interrupted', 'max_tokens': 'failed', 'max_turn_requests': 'failed',
        'refusal': 'failed'}
SERVER = 'ars'


def usage_row(turn):
    """ACP turn usage -> the ARS usage row (input counts cached reads too, as Codex reports it)."""
    cached = turn.get('cachedReadTokens') or 0
    return {'input': (turn.get('inputTokens') or 0) + cached, 'cached_input': cached, 'output': turn.get('outputTokens') or 0}


def add(a, b):
    return {k: (a or {}).get(k, 0) + (b or {}).get(k, 0) for k in ('input', 'cached_input', 'output')}


class AgyAcp(AgentBackend):
    name = 'agy'
    label = 'Antigravity CLI (ACP)'
    images = False

    @classmethod
    def locate(cls, environ):
        explicit = environ.get('ARS_AGENT_TERMINAL_AGY')
        if explicit:
            path = Path(explicit)
            if path.is_absolute() and path.is_file():
                return [str(path)], None
            return None, 'ARS_AGENT_TERMINAL_AGY is not an existing absolute file'
        found = shutil.which('agy')
        return ([found], None) if found else (None, 'agy is not on PATH; set ARS_AGENT_TERMINAL_AGY')

    def __init__(self, config, argv, emit, ars=None):
        super().__init__(config, argv, emit, ars)
        self.agent_env = {}
        self.persist_thread = False
        self.recorder = None
        self.proc = None
        self.tasks = []
        self.next_id = 0
        self.pending = {}
        self.write_lock = asyncio.Lock()
        self.thread = None  # the ACP session id
        self.turn = None
        self.prompt = None  # the running session/prompt task
        self.usage = None  # all finished turns plus the running turn's latest report
        self.done_usage = None
        self.turn_usage = None
        self.text = collections.defaultdict(str)  # message id -> text of the running turn
        self.calls = {}
        self.model = None
        self.info = {}
        self.version = None
        self.stderr = collections.deque(maxlen=40)
        self.unknown = collections.Counter()
        self.declined = []
        self.closing = False
        self.sent = False

    # ---------- process and RPC ----------
    async def start(self):
        self.emit('session', state='starting', backend=self.name, agent_env_names=sorted(self.agent_env))
        env = {**os.environ, **self.agent_env}
        argv = [*self.argv, 'acp', '--disable-telemetry']
        data = os.environ.get('ARS_AGENT_TERMINAL_AGY_DATA')
        if data:
            argv += ['--app-data-dir', data]
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {'start_new_session': True}
        self.proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=str(self.config.cwd), env=env, limit=LINE_LIMIT, **options)
        self.tasks = [asyncio.create_task(self._read()), asyncio.create_task(self._drain())]
        hello = await self._request('initialize', {'protocolVersion': 1, 'clientCapabilities': {
            'fs': {'readTextFile': False, 'writeTextFile': False}, 'terminal': False}})
        self.version = (hello.get('agentInfo') or {}).get('version')
        servers = []
        if self.ars is not None:
            servers.append({'type': 'http', 'name': SERVER, 'url': self.ars['url'],
                            'headers': [{'name': 'Authorization', 'value': 'Bearer ' + self.ars['token']}]})
        started = await self._request('session/new', {'cwd': str(self.config.cwd), 'mcpServers': servers})
        self.thread = started['sessionId']
        models = [m.get('modelId') for m in (started.get('models') or {}).get('availableModels') or []]
        wanted = next((m for m in (self.config.model, os.environ.get('ARS_AGENT_TERMINAL_AGY_MODEL'), DEFAULT_MODEL)
                       if m and m in models), None)
        if wanted is not None:
            await self._request('session/set_model', {'sessionId': self.thread, 'modelId': wanted})
        self.model = wanted or (started.get('models') or {}).get('currentModelId')
        self.info = {'version': self.version, 'model': self.model, 'cwd': str(self.config.cwd),
                     'ars_tools': 'on' if self.ars is not None else 'off'}
        self.emit('session', state='idle', backend=self.name, info=dict(self.info))

    async def _write(self, value):
        if self.proc is None or self.proc.stdin is None or self.proc.returncode is not None:
            raise ConnectionError('agy is not running')
        async with self.write_lock:
            if self.recorder is not None:
                self.recorder.rpc('out', value)
            self.proc.stdin.write((json.dumps(value) + '\n').encode('utf-8'))
            await self.proc.stdin.drain()

    async def _request(self, method, params, timeout=REQUEST_TIMEOUT):
        self.next_id += 1
        key = self.next_id
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            await self._write({'jsonrpc': '2.0', 'id': key, 'method': method, 'params': params})
            return await (asyncio.wait_for(future, timeout) if timeout else future)
        finally:
            self.pending.pop(key, None)

    async def _drain(self):
        while self.proc.stderr is not None:
            raw = await self.proc.stderr.readline()
            if not raw:
                return
            self.stderr.append(raw.decode('utf-8', 'replace').rstrip())

    async def _read(self):
        try:
            while True:
                raw = await self.proc.stdout.readline()
                if not raw:
                    break
                try:
                    message = json.loads(raw)
                except ValueError:
                    self.unknown['non-json'] += 1
                    continue
                if self.recorder is not None:
                    self.recorder.rpc('in', message)
                if 'method' in message and 'id' in message:
                    asyncio.create_task(self._server_request(message))
                elif 'method' in message:
                    self._notification(message['method'], message.get('params') or {})
                elif message.get('id') in self.pending:
                    future = self.pending[message['id']]
                    if 'error' in message:
                        error = message['error'] or {}
                        future.set_exception(RuntimeError(f"agy: {error.get('message')} ({error.get('code')})"))
                    elif not future.done():
                        future.set_result(message.get('result') or {})
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(ConnectionError('agy exited'))
            if not self.closing:
                self.emit('error', code='BACKEND_EXITED', transport=True, message='agy acp exited',
                          detail=list(self.stderr)[-5:])
                self.emit('session', state='failed', backend=self.name)

    # ---------- agent -> client ----------
    def _allowed(self, call):
        """True for a call of an `ars` MCP tool, or a file edit whose every location is inside the session cwd."""
        raw = call.get('rawInput') or {}
        if raw.get('ServerName') == SERVER and raw.get('ToolName'):
            return True
        if call.get('kind') == 'edit':
            root = Path(self.config.cwd).resolve()
            # agy writes Windows paths as /C:/...
            paths = [Path(str(loc.get('path') or '')[1:] if str(loc.get('path') or '')[2:3] == ':' else str(loc.get('path') or ''))
                     for loc in call.get('locations') or []]
            return bool(paths) and all(p.is_absolute() and root in (p.resolve(), *p.resolve().parents) for p in paths)
        return False

    async def _server_request(self, message):
        method, params = message['method'], message.get('params') or {}
        if method == 'session/request_permission':
            call = params.get('toolCall') or {}
            options = params.get('options') or []
            allow = self._allowed(call)
            kinds = ('allow_once', 'allow_always') if allow else ('reject_once', 'reject_always')
            option = next((o['optionId'] for k in kinds for o in options if o.get('kind') == k), None)
            if not allow:
                self.declined.append(call.get('title') or call.get('name'))
                self.emit('error', code='PERMISSION_DECLINED', message=f"agy asked for {call.get('title') or call.get('name')!r}; "
                          'only ARS tools and edits inside the session folder are allowed')
            result = {'outcome': {'outcome': 'selected', 'optionId': option}} if option else {'outcome': {'outcome': 'cancelled'}}
            await self._write({'jsonrpc': '2.0', 'id': message['id'], 'result': result})
        else:
            self.unknown['request ' + method] += 1
            await self._write({'jsonrpc': '2.0', 'id': message['id'],
                               'error': {'code': -32601, 'message': f'{method} is not supported by the ARS editor'}})

    def _notification(self, method, params):
        if method != 'session/update' or params.get('sessionId') != self.thread:
            self.unknown[method] += 1
            return
        update = params.get('update') or {}
        kind = update.get('sessionUpdate')
        if kind in ('agent_message_chunk', 'agent_thought_chunk'):
            text = (update.get('content') or {}).get('text') or ''
            role = 'assistant' if kind == 'agent_message_chunk' else 'reasoning'
            key = f'{self.turn}-{role}'
            self.text[key] += text
            self.emit('message', id=key, role=role, delta=text)
        elif kind in ('tool_call', 'tool_call_update'):
            key = update.get('toolCallId')
            call = {**self.calls.get(key, {}), **{k: v for k, v in update.items() if v is not None}}
            self.calls[key] = call
            raw = call.get('rawInput') or {}
            tool = f"{SERVER}/{raw['ToolName']}" if raw.get('ServerName') == SERVER and raw.get('ToolName') else call.get('name') or call.get('kind')
            status = STATUS.get(call.get('status'), call.get('status'))
            fields = dict(id=key, tool=tool, title=call.get('title'), status=status)
            if status in ('completed', 'failed'):
                fields['final'] = True
            self.emit('tool_call', **fields)
        elif kind == 'usage_update':
            turn = ((update.get('_meta') or {}).get('antigravity') or {}).get('turnUsage')
            if turn:
                self.turn_usage = usage_row(turn)
                self.usage = add(self.done_usage, self.turn_usage)
        else:
            self.unknown['update ' + str(kind)] += 1

    # ---------- turns ----------
    async def send(self, text, image=None):
        if self.thread is None:
            raise RuntimeError('the agent session is not ready')
        if self.turn is not None:
            raise RuntimeError('a turn is already running; interrupt it or wait for it to finish')
        self.turn = uuid.uuid4().hex
        self.turn_usage = None
        self.emit('message', id=f'{self.turn}-user', role='user', text=text, final=True, turn=self.turn)
        self.emit('session', state='busy', backend=self.name)
        if self.ars is not None and not self.sent:  # ACP has no developer prompt: the rules lead turn 1
            text = 'ARS rules for this session:\n' + self.ars['instructions'] + '\n\n' + text
        self.sent = True
        self.prompt = asyncio.create_task(self._prompt(self.turn, text))

    async def _prompt(self, turn, text):
        status, error, result = 'failed', None, {}
        try:
            result = await self._request('session/prompt', {'sessionId': self.thread,
                                                            'prompt': [{'type': 'text', 'text': text}]}, timeout=None)
            status = STOP.get(result.get('stopReason'), 'failed')
        except (RuntimeError, ConnectionError) as exc:
            error = str(exc)
        except asyncio.CancelledError:
            status, error = 'interrupted', 'closed'
        if result.get('usage'):
            self.turn_usage = usage_row(result['usage'])
        self.done_usage = add(self.done_usage, self.turn_usage) if self.turn_usage else self.done_usage
        self.usage, self.turn_usage = self.done_usage, None
        for key, call in self.calls.items():
            if STATUS.get(call.get('status'), call.get('status')) == 'running':
                self.emit('tool_call', id=key, status='abandoned', final=True)
        for role in ('assistant', 'reasoning'):
            key = f'{turn}-{role}'
            if self.text.get(key):
                self.emit('message', id=key, role=role, text=self.text.pop(key), final=True)
        self.calls = {}
        self.turn = None
        self.emit('done', turn=turn, status=status, error=error, usage=self.usage)
        self.emit('session', state='idle', backend=self.name)

    async def steer(self, text, images=None, *, client_id):
        return {'state': 'queued', 'reason': 'agy turns cannot be steered', 'turn': self.turn}

    async def interrupt(self):
        if self.turn is None:
            raise RuntimeError('no turn is running')
        await self._write({'jsonrpc': '2.0', 'method': 'session/cancel', 'params': {'sessionId': self.thread}})
        if self.prompt is not None:
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(self.prompt), 10)

    async def respond(self, approval, decision):
        raise ValueError('approval is not pending')

    async def new_thread(self, instructions):
        raise NotImplementedError('agy sessions keep one ACP session')

    async def close(self):
        if self.closing:
            return
        if self.turn is not None and self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                await self.interrupt()
        self.closing = True
        await stop_process(self.proc)
        for task in [*self.tasks, *([self.prompt] if self.prompt else [])]:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.emit('session', state='closed', backend=self.name, info={'unknown': dict(self.unknown)})

    def diagnostics(self):
        return {'version': self.version, 'model': self.model, 'unknown': dict(self.unknown),
                'stderr_tail': list(self.stderr)[-5:], 'declined': self.declined[-10:], 'usage': self.usage}
