"""Agent sessions of one editor server (at most MAX_SESSIONS at once); they belong to the server, so page reloads keep
them. Each session has its own CLI process, MCP token, tier, approvals and per-tool allowances; the event log is shared
and every event carries its session number (docs/specs/agent-tiers.md, "Several sessions, teacher and student")."""
import asyncio
from contextlib import nullcontext
import dataclasses
import functools
import hashlib
import hmac
import itertools
import json
import math
import secrets
import time

from ars.base.contracts.agent.usage import charged_tokens
from ..backend import policy as policies
from ..backend import tags
from ..backend import leak
from ..tools import annotate
from .agent_session import Session
from .budget import BudgetExceeded
from ..backend.agy import AgyAcp
from ..backend.codex import CodexAppServer
from .session_log import SessionLog, coord
from .config import check_model
from .delegate import MAX_WORKERS, Delegations, scoped_access
from .events import DECISIONS, TOOL_SESSION, EventLog, image_digest

# Registry of CLI backends: adding one is a new AgentBackend subclass here, never a page change.
BACKENDS = (CodexAppServer, AgyAcp)
STATUS_SCHEMA = 'ars.agent-terminal-status.v1'
MAX_SESSIONS = 2
# Legacy log roles are derived from the session tier.
TIER_ROLES = {1: 'user', 2: 'teacher', 3: 'student'}
WAITING = "waiting for the privileged session's control spec (ars.agent-policy.v1): no arm-control tools until one is set"
# Student events the teacher's ars_student_read returns, and how many per call; images kept per session for it.
PEER_KINDS = {'message': {'message'}, 'tool_call': {'tool_call'}, 'approval': {'approval_request', 'approval_resolved'},
              'done': {'done'}, 'error': {'error'}}
PEER_READ_LIMIT = 50
PEER_READ_RESERVE = 400  # what the tool layer may add to a page (RUNNING notes of finished calls)
# Images a session received (ARS tools and panel attachments) are kept for its teacher within this many bytes of
# image data; past it the oldest go, and every ars_student_read reports how many went (a resource limit, not a cap on
# what the teacher may read).
PEER_IMAGE_BYTES = 512 * 1024 * 1024
PEER_TEXT = 4000
# A fresh thread of a session starts with its last messages (agent_session.CARRY_MESSAGES), each cut to its tail.
CARRY_TEXT = 600
# Environment variable that carries the per-session MCP bearer token to the agent CLI process (and nowhere else).
TOKEN_ENV = 'ARS_AGENT_MCP_TOKEN'
ARS_DECISIONS = ('accept', 'decline', 'cancel')
# A session-allowable ARS write (tools.ToolSpec.session_allowable) also offers TOOL_SESSION.
ARS_SESSION_DECISIONS = ('accept', TOOL_SESSION, 'decline', 'cancel')
# An unanswered ARS approval is declined before the backend's own tool timeout ends the call.
ASK_TIMEOUT = 840.
PREAPPROVAL_TTL = 120.
# What a dialog's answer means for the waiting tool call: True runs it, anything else is the reason it did not run
# (tools.REFUSED). Only 'declined' is the user's refusal; a cancel is the user interrupting the turn.
OUTCOME = {'accept': True, TOOL_SESSION: True, 'decline': 'declined', 'cancel': 'interrupted', 'interrupted': 'interrupted',
           'withdrawn': 'withdrawn', 'timeout': 'timeout'}


def call_key(tool, arguments):
    return tool + ' ' + json.dumps(arguments, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)


class AgentTerminalService:
    def __init__(self, config, environ, tools=None, startup=None):
        self.config = config
        self.startup = startup or getattr(getattr(tools, 'bridge', None), 'startup', None)
        self.recorders = {}
        self.server_log = None
        self.tools = tools
        self.step_interrupt = None
        self.cancel_tools = None
        self.classes = {cls.name: cls for cls in BACKENDS}
        self.located = {cls.name: cls.locate(environ) for cls in BACKENDS}
        self.log = EventLog()
        # number -> Session; ended sessions stay listed until a new session needs the slot.
        self.sessions = {}
        self.count = 0
        self.lock = asyncio.Lock()
        # The ARS worker interpreter exposed to the agent as ARS_PYTHON (config.ars_cli; set by routes.attach), or None.
        # Only sessions with a shell get it (tags.Access.shell: never tier 3).
        self.ars_python = None
        self.ask_ids = itertools.count(1)
        # backend name -> the last model list read from the installed CLI (`models`), and the lock of that read.
        self.model_lists = {}
        self.model_lock = asyncio.Lock()
        self.log.listeners.add(self._track)
        self.log.listeners.add(self._record_event)
        # Delegated item workers (session/delegate.py); the editor port their MCP clients use; workers that start()
        # removed from `sessions`, kept for their usage (usage_sessions).
        self.delegations = Delegations(self)
        self.port = None
        self.retired = []
        if tools is not None:
            tools.guard, tools.observe, tools.peer = self.guard, self.observe, self

    # ---------- the latest session (single-session callers and the status `session` field) ----------
    @property
    def latest(self):
        """The newest session that is not a delegated worker (workers are always named by number)."""
        numbers = [n for n, s in self.sessions.items() if s.worker is None]
        return self.sessions[max(numbers)] if numbers else None

    def _latest_or_new(self):
        if not self.sessions:
            self.count += 1
            self.sessions[self.count] = Session(self.count, self._access(self.config.tier))
        return self.latest

    def _access(self, tier, role='user'):
        """tags.access without the classes this editor withholds from every session (config.without)."""
        access = tags.access(tier, role)
        return access._replace(classes=access.classes - self.config.without)

    def _alias(name, default=None):
        def get(self):
            latest = self.latest
            return default if latest is None else getattr(latest, name)

        def put(self, value):
            setattr(self._latest_or_new(), name, value)
        return property(get, put)

    backend = _alias('backend')
    state = _alias('state')
    token = _alias('token')
    instructions = _alias('instructions')
    access = property(lambda self: self.latest.access if self.sessions else self._access(self.config.tier),
                      lambda self, value: setattr(self._latest_or_new(), 'access', value))
    allowed = property(lambda self: self.latest.allowed if self.sessions else {})
    del _alias

    @property
    def asks(self):
        """Open ARS dialogs of every session (approval ids are unique across sessions)."""
        return {k: v for s in self.sessions.values() for k, v in s.asks.items()}

    def _record_event(self, event):
        context = getattr(self.startup, 'context', None)
        if context is None or not hasattr(context, 'path'):
            return
        number = event.get('session')
        if number is None:
            if self.server_log is None and event.get('code') == 'AGENT_LOG_WRITE_FAILED':
                return
            if self.server_log is None:
                loop = asyncio.get_running_loop()
                emit = lambda kind, **fields: loop.call_soon_threadsafe(functools.partial(self.log.emit, kind, **fields))
                self.server_log = SessionLog(context.path, None, emit)
            self.server_log.event(event)
        elif number in self.recorders:
            self.recorders[number].event(event)

    def _start_recording(self, number):
        context = getattr(self.startup, 'context', None)
        if context is None or not hasattr(context, 'path'):
            return None
        roots = {'cwd': self.config.cwd}
        loop = asyncio.get_running_loop()
        emit = lambda kind, **fields: loop.call_soon_threadsafe(functools.partial(self.log.emit, kind, **fields))
        recorder = SessionLog(context.path, number, emit, roots)
        self.recorders[number] = recorder
        recorder.scan('baseline')
        return recorder

    def published_sample(self):
        owner = getattr(self.startup, 'owner', None)
        sample = getattr(owner, 'published_sample', None)
        if sample is None or sample['session_id'] != owner.worker.ready['session_id']:
            return None
        return sample['session_id'], sample['state']

    def _record_manifest(self, session, recorder):
        backend = session.backend
        info = getattr(backend, 'info', {})
        recorder.manifest(backend=backend.name, backend_version=getattr(backend, 'version', None),
                          model=info.get('model', getattr(backend, 'model', None)),
                          effort=info.get('effort', self.config.effort), tier=session.access.tier,
                          role=session.access.role, policy=session.access.policy, instructions=session.instructions,
                          tool_surface=[] if session.instructions is None else self.tools.catalogue(session.access),
                          thread_id=getattr(backend, 'thread', None), resumed_from=session.resumed_from)

    # ---------- events ----------
    def _track(self, event):
        number = event.get('session')
        session = self.latest if number is None else self.sessions.get(number)
        if session is None:
            return
        if event['kind'] == 'session':
            session.state = event['state']
            if event['state'] == 'idle':
                self._schedule_queue(session)
            if event['state'] in {'closed', 'failed'}:
                if self.cancel_tools is not None:asyncio.create_task(self.cancel_tools(session.number))
                self._drop_asks(session, 'session ended', 'withdrawn')
                self._end_allowances(session, 'session_end')
        elif event['kind'] == 'done':
            # A finished or interrupted turn cannot use an answer any more.
            self._drop_asks(session, 'turn ended', 'interrupted' if event.get('status') == 'interrupted' else 'withdrawn')
            usage = event.get('usage') or {}
            total = charged_tokens(usage)
            amount = max(0, total - session.token_usage)
            session.token_usage = total
            student = self._student()
            if student is not None and amount:
                asyncio.create_task(self._charge(student, tokens=amount))

    def _emit(self, number, tier, kind, **fields):
        """A backend's event, numbered with its session; session events also carry the session's tier and role, the
        user message of a turn the teacher started is marked `origin: teacher`, and approvals name who started the turn."""
        session = self.sessions.get(number)
        if session is not None and session.worker is not None:
            fields.setdefault('delegate', session.worker['id'])  # drivers keep a worker's errors out of the parent's turn
        if kind == 'session':
            fields.setdefault('tier', tier)
            fields.setdefault('role', session.access.role if session else 'user')
            if session is not None and session.access.tier == 3:
                fields.setdefault('policy', self.policy_view(session))
        elif session is not None and kind == 'message' and fields.get('role') == 'user':
            client_id = fields.get('client_id')
            inputs = [session.inputs[client_id]] if client_id in session.inputs else session.next_inputs if not client_id else []
            if inputs:
                if not client_id:
                    session.next_inputs = []
                fields['client_ids'] = [entry['client_id'] for entry in inputs]
                fields['origins'] = [{'origin': entry['origin'], 'origin_session': entry['origin_session']} for entry in inputs]
                if len(inputs) == 1 and inputs[0]['origin'] != 'user':
                    fields['origin'] = inputs[0]['origin']
                    fields['origin_session'] = inputs[0]['origin_session']
                for entry in inputs:
                    self._input_event(session, entry, 'committed', thread=fields.get('thread'), turn=fields.get('turn'), item_id=fields['id'])
            session.next_origin = None
        elif session is not None and kind == 'approval_request':
            fields.setdefault('origin', session.turn_origin)
        recorder = self.recorders.get(number)
        if recorder is not None and session is not None:
            if kind == 'session' and fields.get('state') in {'idle', 'busy'}:
                self._record_manifest(session, recorder)
                turn = getattr(session.backend, 'turn', None)
                if turn is not None and recorder.turn != turn:
                    recorder.begin_turn(turn, self.published_sample(), {str(number): session.policy_version})
            elif kind == 'done':
                recorder.end_turn(self.published_sample(), {str(number): session.policy_version})
            elif kind in {'tool_call', 'file_change'} and 'id' in fields and recorder.turn is not None:
                # ARS MCP actions are recorded by ArsTools.call with their receipts.
                if not (fields.get('tool') or '').startswith('ars/'):
                    published = self.published_sample()
                    position = None if published is None else coord(*published)
                    item = fields['id']
                    if fields.get('final'):
                        recorder.action(item_id=item, before=recorder.items.pop(item, position), after=position)
                    else:
                        recorder.items.setdefault(item, position)
        return self.log.emit(kind, session=number, **fields)

    # ---------- status ----------
    def _session_status(self, session):
        return {'number': session.number, 'backend': session.backend.name, 'state': session.state, 'tier': session.access.tier,
                'role': session.access.role, 'shell': session.access.shell, 'model': getattr(session.backend, 'model', None),
                'policy': self.policy_view(session),
                'diagnostics': self.diagnostics(session), 'allowances': self.allowances(session)}

    def status(self):
        sessions = [self._session_status(s) for _, s in sorted(self.sessions.items()) if s.backend is not None]
        latest = self.latest
        return {'schema': STATUS_SCHEMA, 'enabled': True,
                'backends': [{'name': cls.name, 'label': cls.label, 'available': self.located[cls.name][0] is not None,
                              'reason': self.located[cls.name][1], 'images': cls.images} for cls in BACKENDS],
                'policy': {'cwd': str(self.config.cwd), 'sandbox': self.config.sandbox, 'approval': self.config.approval,
                           'ars_tools': self.tools is not None, 'effort': self.config.effort,
                           'reasoning_summary': self.config.summary, 'model': self.config.model, 'tier': self.config.tier,
                           'max_sessions': MAX_SESSIONS},
                'session': sessions[-1] if sessions and latest is not None and latest.backend is not None else None,
                'sessions': sessions,
                'decisions': list(DECISIONS), 'allowances': self.allowances(latest) if latest else [], 'seq': self.log.seq}

    @staticmethod
    def policy_view(session):
        """A tier 3 session's policy as the panel and the event log show it: state (applied / waiting), source, robot,
        action space, the whole effective policy and the run file it was recorded in; None below tier 3."""
        if session.access.tier != 3:
            return None
        policy = session.access.policy
        pending = session.policy_pending and {k: session.policy_pending[k] for k in ('version', 't', 'record')}
        common = {'version': session.policy_version, 'pending': pending, 'history': [dict(h) for h in session.policy_history]}
        if policy is None:
            return {'state': 'waiting', 'source': None, 'note': WAITING, **common}
        return {'state': 'applied', 'source': session.policy_source, 'robot': policy['robot'],
                'action_space': policy['action_space'], 'effective': policy, 'record': session.policy_record, **common}

    def _record_policy(self, session, policy, source, version):
        """Write one policy version of a session to the editor's run directory (agent-policy-<session>-v<version>.json),
        so the run says what the session acted under; skipped when there is no run directory (tests, no tools)."""
        context = getattr(getattr(getattr(self.tools, 'bridge', None), 'startup', None), 'context', None)
        if context is None or not hasattr(context, 'write'):
            return None
        record = {'schema': 'ars.agent-policy-record.v1', 'session': session.number, 'role': session.access.role,
                  'source': source, 'version': version, 't': round(time.time(), 3), 'policy': policy}
        try:
            return str(context.write(f'agent-policy-{session.number:03d}-v{version:02d}.json', record))
        except (OSError, ValueError):
            return None

    def _new_policy(self, session, policy, source):
        """Number, record and log one policy of `session`: (version, record path)."""
        session.policy_count += 1
        version = session.policy_count
        record = self._record_policy(session, policy, source, version)
        session.policy_history.append({'version': version, 'source': source, 't': round(time.time(), 3), 'record': record,
                                       'state': 'pending' if source == 'teacher' else 'applied'})
        return version, record

    def _scene_robots(self):
        return sorted({r['instance'] for r in self.tools.bridge.manifest().get('robots') or []})

    def diagnostics(self, session=None):
        session = session or self.latest
        out = dict(session.backend.diagnostics())
        if self.tools is not None:
            # Result fields of tier 1 calls that no tag covers (tags.py): a tool that lacks a tag (all sessions).
            out['untagged'] = dict(sorted(self.tools.untagged.items()))
        return out

    def call_thread(self, number, name, arguments):
        """{thread, parent, nickname} of the backend thread of session `number` that made this ARS tool call, or None."""
        claim = getattr(getattr(self.sessions.get(number), 'backend', None), 'claim_call', None)
        return claim(name, arguments) if claim is not None else None

    def _active(self):
        latest = self.latest
        return latest is not None and latest.active

    def running(self):
        """Running sessions other than delegated workers (MAX_SESSIONS counts these)."""
        return [s for _, s in sorted(self.sessions.items()) if s.active and s.worker is None]

    def workers(self, parent=None):
        return [s for _, s in sorted(self.sessions.items()) if s.active and s.worker is not None
                and parent in (None, s.worker['parent'])]

    def active_sessions(self):
        return [s for _, s in sorted(self.sessions.items()) if s.active]

    def usage_sessions(self):
        """Every session whose backend usage a driver may sample: running, ended and retired workers included (a worker
        can end between two samples; its final usage must still count)."""
        return [*self.retired, *(s for _, s in sorted(self.sessions.items()) if s.backend is not None)]

    # ---------- session lifecycle ----------
    async def start(self, name, port=None, tier=None, role=None, policy=None, model=None, *, resumed_from=None, task_text='', agent_env: dict[str, str] | None = None, persist_thread=False, without=(), worker=None, delegation=None, cwd=None):
        """Start a session; at most MAX_SESSIONS run, with at most one privileged and one policy session.
        A policy session needs a policy file unless a privileged session runs; then it may wait for its control spec.
        Legacy `role` must match the tier-derived role and does not select the tier.
        `model` is the session's model id (None: ARS_AGENT_TERMINAL_MODEL, else the CLI config's).
        `without` names capability classes (tags.CLASSES) that this session alone does not get ('all': every class); a call to one is refused.
        `worker` ({id, parent, item}; session/delegate.py): a delegated item worker, build tier with tags.WORKER_CLASSES and
        item-scoped scene writes, outside MAX_SESSIONS (at most MAX_WORKERS). `delegation` (a build session only): the
        delegate config that gives this session the delegate tools. `cwd`: the CLI working folder (default config.cwd)."""
        model = check_model(model)
        async with self.lock:
            if worker is None and len(self.running()) >= MAX_SESSIONS:
                raise ValueError(f'{MAX_SESSIONS} agent sessions are already running; end one first')
            if worker is not None and len(self.workers()) >= MAX_WORKERS:
                raise ValueError(f'{MAX_WORKERS} delegated workers are already running')
            tier = tags.access(self.config.tier if tier is None else tier).tier
            derived_role = TIER_ROLES[tier]
            if role is not None and role != derived_role:
                raise ValueError(f'legacy role {role!r} does not match {tags.TIER_NAMES[tier]} tier (role {derived_role!r})')
            role = derived_role
            access = self._access(tier, role)
            without = frozenset(tags.CLASSES if without == 'all' else without)
            if without - tags.CLASSES.keys():
                raise ValueError(f'without names unknown capability classes {sorted(without - tags.CLASSES.keys())}')
            if without:
                access = access._replace(classes=access.classes - without, withheld=without)
            access = scoped_access(access, worker, delegation)
            rollout = getattr(getattr(self.startup, 'episode', None), 'rollout', None)
            if tier == 2 and rollout is not None and rollout.roles == 'teacher+student':
                access = access._replace(classes=access.classes - {'robot-write'})
            if tier != 1 and any(s.access.tier == tier for s in self.running()):
                raise ValueError(f'a {tags.TIER_NAMES[tier]} session is already running')
            source = None
            if tier == 3:
                if self.tools is None:
                    raise ValueError('a policy session needs the ARS tools (ARS_AGENT_MCP)')
                path, source = (policy, 'start') if policy else (self.config.policy, 'env') if self.config.policy else (None, None)
                if path is None and not any(s.access.tier == 2 for s in self.running()):
                    raise ValueError('a policy session needs a policy file (ars.agent-policy.v1): give `policy` or set ARS_AGENT_TERMINAL_POLICY')
                if path is not None:
                    checked = policies.load(path)
                    if checked['robot'] not in self._scene_robots():
                        raise ValueError(f'the policy robot {checked["robot"]!r} is not a robot of this scene')
                    access = access._replace(policy=checked)
            elif policy is not None:
                raise ValueError('only a policy session takes a policy')
            cls = self.classes.get(name)
            if cls is None:
                raise ValueError('unknown agent backend ' + str(name))
            argv, reason = self.located[name]
            if argv is None:
                raise ValueError(reason)
            for number, old in list(self.sessions.items()):
                if not old.active:
                    if old.backend is not None:
                        await old.backend.close()
                    if number in self.recorders:
                        self.recorders.pop(number).close()
                    if old.worker is not None:
                        self.retired = [*self.retired, old][-32:]
                    del self.sessions[number]
            self.count += 1
            session = Session(self.count, access._replace(session=self.count))
            if tier == 3:
                session.articulation = await self.tools.bridge.articulation()
            session.resumed_from = resumed_from
            session.task_text = task_text
            session.worker, session.delegation = worker, delegation
            if port is not None:
                self.port = port
            self.sessions[session.number] = session
            recorder = self._start_recording(session.number)
            if access.policy is not None:
                session.policy_source = source
                session.policy_version, session.policy_record = self._new_policy(session, access.policy, source)
                self.log.emit('policy', session=session.number, version=session.policy_version, state='applied', source=source,
                              policy=access.policy, record=session.policy_record)
            ars = None
            if self.tools is not None and port is not None:
                # A fresh token per session: another or a previous session's CLI can never use it.
                session.token = secrets.token_urlsafe(32)
                from ..tools.core import rules
                python = self.ars_python if session.access.shell else None
                session.instructions = rules(session.access, python)
                if len(self.running()) == 0:
                    self.tools.untagged.clear()
                ars = dict(url=f'http://127.0.0.1:{port}/agent/mcp', token_env=TOKEN_ENV, token=session.token,
                           instructions=session.instructions, preapprove=functools.partial(self.preapprove, session=session),
                           shell=session.access.shell, env={'ARS_PYTHON': python} if python else {})
            config = dataclasses.replace(self.config, tier=session.access.tier, model=model if model is not None else self.config.model,
                                         **({'cwd': cwd} if cwd is not None else {}),
                                         # a worker's sandbox writes only its own item folder (its cwd)
                                         **({'writable_roots': (), 'sandbox': 'read-only' if self.config.sandbox == 'read-only'
                                             else 'workspace-write'} if worker is not None else {}))
            session.backend = cls(config, argv, functools.partial(self._emit, session.number, access.tier), ars=ars)
            session.backend.persist_thread = persist_thread
            session.backend.agent_env = dict(agent_env or {})
            session.backend.recorder = recorder
            try:
                await session.backend.start()
            except Exception as exc:
                self.log.emit('error', session=session.number, code='START_FAILED', message=f'{type(exc).__name__}: {exc}')
                await session.backend.close()
                self.log.emit('session', session=session.number, state='failed', backend=name, tier=access.tier, role=role)
                if recorder is not None:
                    recorder.close()
                raise ValueError('agent session failed to start: ' + str(exc)) from None
            if tier == 3:
                session.budget_watch = asyncio.create_task(self._watch_budget(session))
            return session.number

    def _pick(self, number=None):
        """The running session `number`, or the only running one when `number` is None."""
        if number is not None:
            session = self.sessions.get(number)
            if session is None or not session.active:
                raise ValueError(f'agent session {number} is not running')
            return session
        running = self.running()
        if not running:
            raise ValueError('no agent session is running')
        if len(running) > 1:
            raise ValueError('more than one agent session is running; name the session')
        return running[0]

    def _require(self):
        return self._pick().backend

    def _input_event(self, session, entry, state, **fields):
        entry['state'] = state
        self.log.emit('input', session=session.number, client_id=entry['client_id'], mode=entry['mode'], state=state,
                      origin=entry['origin'], origin_session=entry['origin_session'],
                      thread=fields.pop('thread', getattr(session.backend, 'thread', None)),
                      turn=fields.pop('turn', getattr(session.backend, 'turn', None)),
                      **({'text': entry['text'], 'images': int(entry['image'] is not None)} if state == 'requested' else {}), **fields)

    def busy(self, target):
        return target.starting_turn or target.state in {'starting', 'busy', 'reconnecting'} or getattr(target.backend, 'turn', None) is not None

    async def send(self, text, image=None, session=None, origin='user', client_id=None, origin_session=None, annotations=None):
        target = self._pick(session)
        if image is not None and not target.backend.images:
            raise ValueError(f'{target.backend.label} does not accept images')
        async with target.input_lock:
            entry = dict(text=text, image=image, annotations=annotations, origin=origin, origin_session=origin_session,
                         client_id=client_id or secrets.token_hex(16), mode='steer' if self.busy(target) or target.queued else 'start')
            # A repeated client id never sends twice, including an unknown acknowledgement.
            if entry['client_id'] in target.inputs:
                return {'state': target.inputs[entry['client_id']]['state'], 'client_id': entry['client_id']}
            target.inputs[entry['client_id']] = entry
            self._input_event(target, entry, 'requested')
            if origin == 'user' and target.access.role == 'student' and not target.task_text:
                target.task_text = text
            if origin == 'teacher' and target.access.role == 'student':
                result = await self._check_input(target, entry)
                if result is not None:
                    return result
            if entry['mode'] == 'steer':
                return await self._steer(target, entry)
            await self._start_inputs(target, [entry])
            student = self._student()
            return {'state': 'budget' if student is not None and student.budget_ended else entry['state'],
                    'client_id': entry['client_id']}

    async def _steer(self, target, entry):
        try:
            if target.queued:
                result = {'state': 'queued', 'reason': 'earlier input is queued'}
            else:
                result = await target.backend.steer(entry['text'], entry['image'], client_id=entry['client_id'])
        except (ValueError, RuntimeError) as exc:
            self._input_event(target, entry, 'rejected', reason=str(exc))
            raise
        state = result['state']
        # The userMessage notification can precede the RPC acknowledgement.
        committed = entry['state'] == 'committed'
        if not committed or state == 'accepted':
            self._input_event(target, entry, **result)
        if committed:
            entry['state'] = 'committed'
        if state == 'queued':
            target.queued.append(entry)
            self._schedule_queue(target)
        if state == 'accepted':
            self._remember_input(target, entry)
        return {'state': entry['state'], 'client_id': entry['client_id']}

    def _remember_input(self, target, entry):
        target.inbox.append((entry['origin'], entry['text']))
        if entry['image'] is not None:
            head, _, data = entry['image'].partition(',')
            self._keep_image(target, 'panel', head[5:].split(';')[0] or 'image/jpeg', data)

    async def _start_inputs(self, target, entries):
        student = self._student()
        if student is not None and not await self._charge(student, turns=1):
            for entry in entries:
                self._input_event(target, entry, 'rejected', reason='episode budget exceeded')
            return
        target.starting_turn = True
        previous = target.turn_origin, target.next_origin
        target.turn_origin = entries[0]['origin']
        target.next_inputs = entries
        try:
            prefix = '\n\n'.join(filter(None, [await self._apply_pending(target, texts := [e['text'] for e in entries]), target.task_due(texts)]))
            text = entries[0]['text'] if len(entries) == 1 and entries[0]['mode'] == 'start' else '\n\n'.join(
                f"[origin={e['origin']}, session={e['origin_session']}]\n{e['text']}" for e in entries)
            images = [e['image'] for e in entries if e['image'] is not None]
            await target.backend.send(prefix + '\n\n' + text if prefix else text,
                                      images if len(images) > 1 else images[0] if images else None)
        except (asyncio.TimeoutError, ConnectionError) as exc:
            for entry in entries:
                if entry['state'] != 'committed':
                    self._input_event(target, entry, 'unknown', reason=str(exc) or 'turn/start timed out')
        except Exception as exc:
            target.turn_origin, target.next_origin = previous
            target.next_inputs, target.task_thread = [], 0
            for entry in entries:
                self._input_event(target, entry, 'rejected', reason=str(exc))
            raise
        else:
            for entry in entries:
                self._remember_input(target, entry)
                if entry['state'] != 'committed':
                    self._input_event(target, entry, 'accepted')
        finally:
            target.starting_turn = False
            self._schedule_queue(target)

    def _schedule_queue(self, target):
        if target.queued and target.active and not self.busy(target) and (target.drain_task is None or target.drain_task.done()):
            target.drain_task = asyncio.create_task(self._drain_queue(target))

    async def _drain_queue(self, target):
        async with target.input_lock:
            if not target.active or self.busy(target):
                return
            entries = list(target.queued)
            target.queued.clear()
            checked = []
            context = None
            for entry in entries:
                if entry['origin'] == 'teacher' and target.access.role == 'student':
                    if context is None:
                        context = await self._leak_context(target)
                    if await self._check_input(target, entry, context=context, queued=True) is not None:
                        continue
                checked.append(entry)
            if not checked:
                return
            try:
                await self._start_inputs(target, checked)
            except (ValueError, RuntimeError, OSError):
                pass  # _start_inputs recorded the rejection for each input.

    def _python(self, access):
        return self.ars_python if access.shell else None

    def fresh_thread(self, before, after):
        """Whether going from access `before` to `after` needs a fresh CLI thread: True when the tool list or the
        instructions a thread is given at its start differ (tools.surface); a limits-only change keeps the thread."""
        from ..tools.core import surface
        return surface(before, self._python(before)) != surface(after, self._python(after))

    async def _apply_pending(self, session, sending=()):
        """Make the session's pending policy (the teacher's last write) its policy, on a fresh thread when its tool list
        or instructions change; the text the turn starts with (notice, and on a fresh thread the earlier
        messages that are not in `sending`, the texts of this turn), or ''."""
        pending = session.policy_pending
        if pending is None:
            return ''
        from ..tools.core import rules
        before, updated = session.access, session.access.policy is not None
        after = before._replace(policy=pending['policy'])
        fresh = self.fresh_thread(before, after)
        carried = [(origin, message) for origin, message in session.inbox if message not in (*sending, session.task)]
        if fresh:
            instructions = rules(after, self._python(after))
            # The CLI reads the MCP tool list and server instructions while it starts the thread (codex.new_thread),
            # so the session answers with the new access before; a thread that cannot start restores the old one.
            previous = session.access, session.instructions
            session.access, session.instructions = after, instructions
            try:
                # Raises (the policy stays pending) when the CLI cannot start a thread.
                await session.backend.new_thread(instructions)
            except BaseException:
                session.access, session.instructions = previous
                raise
            session.token_usage = 0
            session.backend.usage = None
            session.instructions = instructions
            session.threads += 1
        session.access = after
        session.policy_source, session.policy_record, session.policy_version = 'teacher', pending['record'], pending['version']
        session.policy_pending = None
        for entry in session.policy_history:
            if entry['version'] == pending['version']:
                entry.update(state='applied', thread='new' if fresh else 'same')
        self.log.emit('policy', session=session.number, version=pending['version'], state='applied', source='teacher',
                      policy=pending['policy'], record=pending['record'], thread='new' if fresh else 'same',
                      carried=len(carried) if fresh else 0)
        text = (f"[ARS notice] The privileged session {'updated' if updated else 'wrote'} your control policy (v{pending['version']}), in effect from this turn: "
                f"{policies.summary(pending['policy'])}. Read it in full with ars_policy_spec.")
        if not fresh:
            return text
        text += ' The available tools change with it; this is a new conversation thread.'
        if carried:
            lines = [f"- {'privileged session' if origin == 'teacher' else 'user'}: {message[-CARRY_TEXT:]}" for origin, message in carried]
            text += f'\nThe last {len(carried)} messages sent to you before (previous thread):\n' + '\n'.join(lines)
        return text

    async def interrupt(self, session=None, *, if_running=False):
        target = self._pick(session)
        if self.step_interrupt is not None:await self.step_interrupt(target.number)
        if if_running and getattr(target.backend, 'turn', None) is None:return
        await target.backend.interrupt()

    async def respond(self, approval, decision, session=None):
        owner = next((s for s in self.sessions.values() if approval in s.asks), None)
        if owner is not None:
            tool, options = owner.ask_info.get(approval, (None, ARS_DECISIONS))
            if decision not in options:
                raise ValueError('this ARS action accepts ' + ', '.join(options))
            owner.ask_info.pop(approval, None)
            future = owner.asks.pop(approval)
            if not future.done():
                future.set_result(decision)
            self.log.emit('approval_resolved', session=owner.number, id=approval, decision=decision, by='user')
            if decision == TOOL_SESSION:
                self._allow(owner, tool)
            if decision == 'cancel' and owner.active and getattr(owner.backend, 'turn', None) is not None:
                await owner.backend.interrupt()
            return
        await self._pick(session).backend.respond(approval, decision)

    async def set_model(self, model, session=None):
        """The user's model choice for a running session (panel only, never an agent tool): from its next turn on."""
        model = check_model(model)
        if model is None:
            raise ValueError('model must be a model id')
        await self._pick(session).backend.set_model(model)

    async def models(self, name='codex', refresh=False):
        """The installed CLI's model list (cached; `refresh` reads it again): read on a running session of that backend,
        else on a short-lived CLI process. A failed read is reported (`error`), never cached, and the panel then takes
        a typed model id."""
        cls = self.classes.get(name)
        if cls is None:
            raise ValueError('unknown agent backend ' + str(name))
        argv, reason = self.located[name]
        async with self.model_lock:
            if name in self.model_lists and not refresh:
                return self.model_lists[name]
            out = {'backend': name, 'default_model': self.config.model}
            try:
                if argv is None:
                    raise RuntimeError(reason)
                running = next((s for s in self.running() if s.backend.name == name and getattr(s.backend, 'thread', None)), None)
                listed = await (running.backend.models() if running else cls.list_models(self.config, argv))
            except (NotImplementedError, RuntimeError, OSError, ConnectionError, asyncio.TimeoutError, KeyError) as exc:
                return {**out, 'models': [], 'config_model': None, 'error': f'{type(exc).__name__}: {exc}'}
            self.model_lists[name] = {**out, **listed, 't': round(time.time(), 3)}
            return self.model_lists[name]

    async def stop(self, session=None):
        async with self.lock:
            target = self._pick(session)
            await self.delegations.stop_children(target.number, 'parent stopped')
            for worker in self.workers(target.number):  # started without the delegate tools (a driver's own)
                await self.delegations.end_worker(worker.number)
            if self.step_interrupt is not None:await self.step_interrupt(target.number)
            if self.cancel_tools is not None:await self.cancel_tools(target.number)
            await target.backend.close()
            if target.number in self.recorders:
                self.recorders[target.number].close()

    async def close(self):
        async with self.lock:
            await self.delegations.stop_children(None, 'editor closed')
            # Every session's open questions are answered and all their calls cancelled before any wait: a fit of one
            # session commits under the scene gate, which a call (or a question) of another may hold.
            for session in self.sessions.values():
                self._drop_asks(session, 'editor closed', 'withdrawn')
            if self.cancel_tools is not None:await self.cancel_tools(*(s.number for s in self.sessions.values()))
            for session in self.active_sessions():
                await session.backend.close()
            for recorder in self.recorders.values():
                recorder.close()
            if self.server_log is not None:
                self.server_log.close()

    # ---------- MCP access ----------
    def valid_token(self):
        """The bearer of the latest running session started with ARS tools (single-session callers)."""
        latest = self.latest
        return latest.token if latest is not None and latest.active and latest.token else None

    def mcp_session(self, authorization):
        """(access, instructions) of the running session whose bearer token this Authorization header carries, or None."""
        presented = authorization.encode()
        for session in self.active_sessions():
            if session.token and hmac.compare_digest(presented, ('Bearer ' + session.token).encode()):
                return session.access, session.instructions
        return None

    def _caller(self):
        """The session of the MCP call being answered (tools.CALL_ACCESS), else the only/latest one."""
        from ..tools.core import CALL_ACCESS
        access = CALL_ACCESS.get()
        if access is not None and access.session in self.sessions:
            return self.sessions[access.session]
        return self.latest

    # ---------- teacher and student ----------
    def _student(self):
        return next((s for s in self.running() if s.access.role == 'student'), None)

    def guard(self, name, arguments, access):
        """tools.ArsTools.guard: the student session holds the arm while it runs; a teacher's robot write is refused."""
        from ..tools.core import TOOLS
        if TOOLS[name].cls == 'robot-write' and access.role == 'teacher' and self._student() is not None:
            return f'{name}: the arm is held by the student session; nothing was changed'
        return None

    @staticmethod
    def _keep_image(session, source, mime, data, **info):
        """Keep one image of `session` for its teacher; evict the oldest past PEER_IMAGE_BYTES (counted, reported)."""
        if not data:
            return
        size = len(data) * 3 // 4
        session.images[f'img-{session.number}-{next(session.image_ids)}'] = dict(
            source=source, mime=mime, data=data, bytes=size, t=round(time.time(), 3), digest=image_digest(data),
            **{k: v for k, v in info.items() if v is not None})
        session.image_bytes += size
        while session.image_bytes > PEER_IMAGE_BYTES and len(session.images) > 1:
            _, old = session.images.popitem(last=False)
            session.image_bytes -= old['bytes']
            session.images_evicted += 1

    def image(self, number, digest):
        """The kept image of session `number` whose data has this digest (events.image_digest), or None."""
        session = self.sessions.get(number)
        return next((item for item in session.images.values() if item['digest'] == digest), None) if session else None

    def observe(self, access, name, content):
        """tools.ArsTools.observe: keep every image an ARS tool returned to a session, for the teacher."""
        session = self.sessions.get(access.session)
        if session is None:
            return
        info = {}
        for block in content:
            if block.get('type') == 'text':
                try:
                    meta = json.loads(block['text'])
                except ValueError:
                    meta = {}
                if isinstance(meta, dict):
                    info = {k: meta.get(k) for k in ('step', 'width', 'height', 'camera', 'view')}
        for block in content:
            if block.get('type') == 'image':
                self._keep_image(session, name, block.get('mimeType'), block.get('data'), **info)

    def _peer_student(self, access):
        from ..tools.core import ToolError
        if access is None or access.role != 'teacher':
            raise ToolError('only a privileged session drives a policy session')
        student = self._student()
        if student is None:
            raise ToolError('no policy session is running')
        return student

    @staticmethod
    def _nudge(student):
        """The one line a teacher's peer results carry while its student has no control spec (none applied or pending)."""
        if student.access.policy is None and student.policy_pending is None:
            return {'policy_needed': 'the student has no control spec yet, so no arm tools: write one '
                                     'with ars_student_policy_write; ars_student_read `policy.draft` is a scene-prefilled draft'}
        return {}

    async def _watch_budget(self, student):
        while student.active and not student.budget_ended:
            await asyncio.sleep(1.)
            if not student.active:
                return
            tokens = 0
            for session in self.running():
                if session.access.role not in {'teacher', 'student'}:
                    continue
                usage = getattr(session.backend, 'usage', None) or {}
                total = charged_tokens(usage)
                tokens += max(0, total - session.token_usage)
                session.token_usage = total
            await self._charge(student, tokens=tokens)

    async def _charge(self, student, **amounts):
        if student.budget_ended:
            return False
        elapsed = time.monotonic() - student.budget_started
        try:
            student.budget.charge('wall_s', max(0., elapsed - student.budget.used['wall_s']))
            for kind, amount in amounts.items():
                student.budget.charge(kind, amount)
        except BudgetExceeded as exc:
            student.budget_ended = True
            sessions = [s for s in self.running() if s.access.role in {'teacher', 'student'}]
            for session in sessions:
                for entry in list(session.queued):
                    self._input_event(session, entry, 'rejected', reason='episode budget exceeded')
                session.queued.clear()
                self._drop_asks(session, 'episode budget exceeded', 'interrupted')
            self.log.emit('error', session=student.number, code='EPISODE_BUDGET_EXCEEDED',
                          message=str(exc), reason='budget', budget=exc.kind, used=exc.used,
                          amount=exc.amount, cap=exc.cap, sessions=[s.number for s in sessions])
            for session in sessions:
                await self.interrupt(session.number, if_running=True)
            return False
        return True

    async def _leak_context(self, student):
        state = await self.tools.bridge.state()
        sections = self.tools.bridge.manifest()
        instances = set(self._scene_robots())
        robots = state.get('model_robots') or []
        robot = {'names': sorted(instances), 'joints': [], 'actuators': []}
        names, values = set(), []
        for name, pose in zip(state.get('body_names') or [], state.get('body_q') or []):
            if name.split('/')[0] in instances:
                robot['names'].append(name)
            else:
                names.update((name, name.split('/')[0]))
                values.extend({'name': name, 'value': v, 'unit': 'm'} for v in pose[:3])
                values.append({'name': name, 'value': 2 * math.acos(min(1., abs(pose[6]))), 'unit': 'rad'})
        for name, pose in (state.get('static_poses') or {}).items():
            names.add(name)
            values.extend({'name': name, 'value': v, 'unit': 'm'} for v in pose[:3])
            values.append({'name': name, 'value': 2 * math.acos(min(1., abs(pose[6]))), 'unit': 'rad'})
        names.update(sections.get('static_entities') or [])
        for row in robots:
            if row['instance'] in instances:
                robot['joints'].extend(row.get('coordinates') or {})
                robot['actuators'].extend(row.get('inputs') or {})
            else:
                names.add(row['instance'])
                names.update(row.get('coordinates') or {})
                names.update(row.get('inputs') or {})
        for row in sections.get('robots') or []:
            if row['instance'] in instances:
                robot['names'].append(row['tcp'])
        for entity in student.articulation.get('entities', []):
            own = entity['entity_id'] in instances
            if not own:
                names.add(entity['entity_id'])
            for actuator in entity['actuators']:
                if own:
                    robot['actuators'].append(actuator['label'])
                else:
                    names.add(actuator['label'])
            for joint in entity['joints']:
                if own:
                    robot['joints'].append(joint['label'])
                else:
                    names.add(joint['label'])
                    if joint['type'] in {'REVOLUTE', 'PRISMATIC'}:
                        values.append({'name': joint['label'], 'value': state['joint_q'][joint['q_start']],
                                       'unit': 'rad' if joint['type'] == 'REVOLUTE' else 'm'})
        return {'task_text': student.task_text, 'robot': robot, 'structure_names': sorted(names), 'world_values': values,
                'plan_texts': self.tools.plan_texts()}

    async def _check_input(self, student, entry, *, context=None, queued=False):
        context = context if context is not None else await self._leak_context(student)
        result = leak.check(entry['text'], context)
        annotations = entry.get('annotations')
        labels = []
        source = None
        if annotations is not None:
            source = student.images.get(annotations['image_id'])
            camera = (source or {}).get('camera') or {}
            if (source is None or source['source'] != 'ars_camera_capture' or not camera.get('id')
                    or camera.get('follows_user') or camera['id'] == 'user-view' or source.get('view') == 'user'):
                result['hits'].append({'rule': 'image_source', 'why': 'Use a designated camera image from this student session.'})
            for index, shape in enumerate(annotations['shapes']):
                label = shape.get('text', '')
                labels.append(label)
                result['hits'].extend(dict(hit, shape=index) for hit in leak.check(label, context)['hits'])
        elif entry['image'] is not None:
            result['hits'].append({'rule': 'image_source', 'why': 'Teacher images require student camera annotations.'})
        result['ok'] = not result['hits']
        body = dict(session=student.number, teacher_session=entry['origin_session'], client_id=entry['client_id'],
                    text_sha=hashlib.sha256(entry['text'].encode('utf-8')).hexdigest(), hits=result['hits'],
                    image_id=annotations['image_id'] if annotations is not None else None, annotations=annotations,
                    t=time.time(), phase='delivery' if queued else 'attempt', allowed=result['ok'])
        recorder = self.recorders.get(entry['origin_session']) or self.recorders.get(student.number)
        if recorder is not None:
            recorder._disk(lambda: recorder.store.put_record('ars.intervention.v1', body))
        charged = await self._charge(student, **({} if queued else {
            'messages': 1, 'characters': len(entry['text']) + sum(map(len, labels)), 'steers': int(entry['mode'] == 'steer')}))
        if not charged or not result['ok']:
            state = 'blocked' if charged else 'budget'
            self._input_event(student, entry, 'rejected', reason=state, hits=result['hits'])
            if queued:
                self.log.emit('error', session=entry['origin_session'], code='TEACHER_INPUT_BLOCKED',
                              message='Queued input was not sent; rewrite using student-visible terms.',
                              client_id=entry['client_id'], hits=result['hits'])
            return {'state': state, 'client_id': entry['client_id'], 'hits': result['hits']}
        if annotations is not None and not queued:
            entry['image'] = annotate.render(source['data'], annotations['shapes'])
        return None

    async def peer_send(self, access, text, annotations=None):
        from ..tools.core import ToolError
        student = self._peer_student(access)
        student.sent_seq = self.log.seq
        try:
            result = await self.send(text, None, student.number, origin='teacher', origin_session=access.session, annotations=annotations)
        except (ValueError, RuntimeError) as exc:
            raise ToolError(f'the student did not accept the input: {exc}') from None
        if result['state'] in {'blocked', 'budget'}:
            return {'status': result['state'].upper(), 'session': student.number, 'hits': result.get('hits', [])}
        mode = student.inputs[result['client_id']]['mode']
        status = {'queued': 'QUEUED', 'unknown': 'UNKNOWN'}.get(result['state'], 'STEERED' if mode == 'steer' else 'STARTED')
        return {'status': status, 'session': student.number, **self._nudge(student)}

    async def peer_policy_write(self, access, policy):
        """The teacher's control spec for its student: checked (schema, hard caps, a robot of this scene), numbered,
        recorded in the run directory and logged; it applies from the student's next turn (a later write replaces a
        pending one). No approval, like the teacher's messages (7c)."""
        from ..tools.core import ToolError
        student = self._peer_student(access)
        if not await self._charge(student, policy_writes=1):
            raise ToolError('episode ended: teacher budget exceeded', 'meta')
        try:
            checked = policies.check(policy)
        except ValueError as exc:
            raise ToolError(f'policy refused, nothing was changed: {exc}') from None
        robots = self._scene_robots()
        if checked['robot'] not in robots:
            raise ToolError(f'policy refused, nothing was changed: robot {checked["robot"]!r} is not a robot of this scene; '
                            f'robots: {robots}', 'structure')
        # Decided against the student's policy now (a pending one is replaced): reported to the teacher, applied next turn.
        thread = 'new' if self.fresh_thread(student.access, student.access._replace(policy=checked)) else 'same'
        version, record = self._new_policy(student, checked, 'teacher')
        if student.policy_pending is not None:
            for entry in student.policy_history:
                if entry['version'] == student.policy_pending['version']:
                    entry['state'] = 'replaced'
        student.policy_pending = {'version': version, 'policy': checked, 'record': record, 't': round(time.time(), 3)}
        self.log.emit('policy', session=student.number, version=version, state='pending', source='teacher', policy=checked,
                      record=record)
        return {'status': 'PENDING', 'session': student.number, 'version': version, 'applies': "from the student's next turn",
                'thread': thread, 'policy': checked, 'record': record}

    def _peer_policy(self, student):
        """The student's policy for the teacher: its view (state, version, effective, pending, history) and a
        scene-prefilled draft (policy.draft) to start from."""
        out = dict(self.policy_view(student) or {})
        if student.policy_pending is not None:
            out['pending'] = dict(out['pending'], policy=student.policy_pending['policy'])
        try:
            out['draft'] = policies.draft(self._scene_robots())
        except ValueError as exc:
            out['draft_error'] = str(exc)
        return out

    def _student_turn(self, student):
        """(done event, last assistant message event) of the student after the teacher's last message."""
        later = [e for e in reversed(self.log.events) if e.get('session') == student.number and e['seq'] > student.sent_seq]
        return (next((e for e in later if e['kind'] == 'done'), None),
                next((e for e in later if e['kind'] == 'message' and e.get('role') == 'assistant' and e.get('final')), None))

    async def peer_wait(self, access, timeout_s):
        student = self._peer_student(access)
        end = time.monotonic() + max(1., min(timeout_s, 600.))
        while True:
            done, reply = self._student_turn(student)
            if done is not None or not student.active or time.monotonic() >= end:
                break
            await asyncio.sleep(.2)
        status = 'CLOSED' if not student.active else 'IDLE' if done is not None else 'TIMEOUT'
        sample = (self.published_sample() or (None, {}))[1]
        out = {'status': status, 'session': student.number, **{k: sample[k] for k in ('step', 'time_s') if k in sample},
               **self._nudge(student)}
        if done is not None:
            out['turn'] = {k: done.get(k) for k in ('status', 'error') if done.get(k) is not None}
        # A wait that timed out gives a reply once: an old one read again looks like news.
        if reply is not None and (done is not None or reply['seq'] > student.reply_seq):
            out['reply'], student.reply_seq = (reply.get('text') or '')[-PEER_TEXT:], reply['seq']
        return out

    @staticmethod
    def _peer_event(e):
        kind = e['kind']
        base = {'seq': e['seq'], 'kind': kind}
        if kind == 'message':
            return {**base, 'role': e.get('role'), 'text': (e.get('text') or '')[-PEER_TEXT:], **({'origin': e['origin']} if e.get('origin') else {})}
        if kind == 'tool_call':
            return {**base, **{k: e.get(k) for k in ('tool', 'title', 'status', 'exit_code') if e.get(k) is not None},
                    'output': (e.get('output') or '')[-PEER_TEXT:]}
        if kind in {'approval_request', 'approval_resolved'}:
            return {**base, **{k: e.get(k) for k in ('id', 'action', 'tool', 'title', 'decision', 'by') if e.get(k) is not None}}
        if kind == 'done':
            return {**base, **{k: e.get(k) for k in ('status', 'error') if e.get(k) is not None}}
        return {**base, **{k: e.get(k) for k in ('code', 'message') if e.get(k) is not None}}

    async def peer_read(self, access, since=0, kinds=None, image_count=None, image_range=None, image_ids=None, text_only=False):
        from ..tools.core import RESULT_LIMIT, McpContent, compact
        student = self._peer_student(access)
        newest = list(reversed(student.images.items()))
        listed = [{'index': i, 'id': key, **{k: v for k, v in item.items() if k not in {'data', 'digest'}}} for i, (key, item) in enumerate(newest)]
        chosen = [] if text_only else student.chosen_images(image_count, image_range, image_ids)
        wanted = set().union(*(PEER_KINDS[k] for k in kinds)) if kinds else set().union(*PEER_KINDS.values())
        # Final events only (streaming deltas are folded into them).
        picked = [e for e in self.log.events if e.get('session') == student.number and e['seq'] > (since or 0)
                  and e['kind'] in wanted and not ('delta' in e and not e.get('final'))
                  and not (e['kind'] in {'message', 'tool_call'} and not e.get('final'))]
        out = {'session': student.number, 'state': student.state, 'events': [], 'next': since or 0, 'more': len(picked), 'images': listed, 'returned': [key for key, _ in chosen],
               'budget': {'bytes': student.image_bytes, 'limit_bytes': PEER_IMAGE_BYTES, 'evicted_oldest': student.images_evicted},
               'policy': self._peer_policy(student), **self._nudge(student)}
        # A page is cut between events, so the result is whole JSON within RESULT_LIMIT and its `next` is never lost.
        size = len(compact(out, None)) + PEER_READ_RESERVE
        for e in picked[:PEER_READ_LIMIT]:
            event = self._peer_event(e)
            size += len(compact(event, None)) + 1
            if out['events'] and size > RESULT_LIMIT:
                break
            out['events'].append(event)
            out['next'], out['more'] = e['seq'], out['more'] - 1
        if not chosen:
            return out
        # One image block per selected image (in the order selected), then the JSON text.
        return McpContent([{'type': 'image', 'data': item['data'], 'mimeType': item['mime']} for _, item in chosen]
                          + [{'type': 'text', 'text': compact(out)}])

    async def peer_interrupt(self, access):
        student = self._peer_student(access)
        if getattr(student.backend, 'turn', None) is None and student.state != 'busy':
            return {'status': 'IDLE', 'session': student.number}
        await self.interrupt(student.number)
        return {'status': 'INTERRUPTED', 'session': student.number}

    # ---------- ARS tool approvals ----------
    async def ask(self, tool, title, detail, arguments):
        """One approval per ARS write: True when the user accepts in the panel (or allowed the tool for the session), the
        CLI's own approval of this exact call was already merged into the panel dialog (preapprove), or the policy never
        asks; otherwise the reason it may not run: 'declined', 'interrupted', 'withdrawn' or 'timeout'."""
        session = self._caller()
        if session is None:
            return 'withdrawn'
        expiry = session.preapproved.pop(call_key(tool, arguments), None)
        if expiry is not None and expiry >= time.monotonic():
            return True
        return await self._dialog(session, tool, title, detail)

    def _allowable(self, tool):
        return self.tools is not None and tool in self.tools.names() and self.tools.session_allowable(tool)

    async def _dialog(self, session, tool, title, detail):
        if self.config.approval == 'never':
            return True
        if not session.active:
            return 'withdrawn'
        if tool in session.allowed and self._allowable(tool):
            return True
        approval = f'ars-{next(self.ask_ids)}'
        options = ARS_SESSION_DECISIONS if self._allowable(tool) else ARS_DECISIONS
        future = asyncio.get_running_loop().create_future()
        session.asks[approval] = future
        session.ask_info[approval] = (tool, options)
        self.log.emit('approval_request', session=session.number, id=approval, action='ars_tool', tool=tool, title=title,
                      detail=detail, options=list(options), origin=session.turn_origin)
        try:
            gate = getattr(self.tools, 'scene_gate', None)  # the call's scene gate hold waits outside (tools.CONCURRENCY)
            async with (gate().suspended() if gate is not None else nullcontext()):
                decision = await asyncio.wait_for(asyncio.shield(future), ASK_TIMEOUT)  # other calls run meanwhile
        except asyncio.TimeoutError:
            decision = 'timeout'
            session.ask_info.pop(approval, None)
            if session.asks.pop(approval, None) is not None:
                self.log.emit('approval_resolved', session=session.number, id=approval, decision='decline', by='timeout')
        except asyncio.CancelledError:
            # The MCP request went away (client disconnect): withdraw the dialog.
            session.ask_info.pop(approval, None)
            if session.asks.pop(approval, None) is not None:
                self.log.emit('approval_resolved', session=session.number, id=approval, decision=None, by='backend')
            raise
        return OUTCOME.get(decision, 'declined')

    # ---------- per-tool session allowances ----------
    @staticmethod
    def allowances(session):
        return [dict(entry) for _, entry in sorted(session.allowed.items())] if session else []

    def _allow(self, session, tool):
        """Every later write of `tool` in this session runs without a dialog; its other open dialogs are accepted."""
        if not session.active or not self._allowable(tool):
            return
        session.allowed[tool] = {'tool': tool, 'since': round(time.time(), 3)}
        self.log.emit('allowance', session=session.number, tool=tool, state='granted', by='user')
        for approval, (other, _) in list(session.ask_info.items()):
            future = session.asks.pop(approval, None) if other == tool else None
            if future is None:
                continue
            session.ask_info.pop(approval, None)
            if not future.done():
                future.set_result('accept')
            self.log.emit('approval_resolved', session=session.number, id=approval, decision='accept', by='allowance')

    def revoke(self, tool=None, session=None):
        """End the allowance of one tool, or of every tool when `tool` is None; its next write asks again."""
        target = self._pick(session) if session is not None or len(self.running()) > 1 else self.latest
        if target is None or (tool is not None and tool not in target.allowed):
            raise ValueError(f'{tool} is not allowed for this session')
        for name in sorted(target.allowed) if tool is None else [tool]:
            del target.allowed[name]
            self.log.emit('allowance', session=target.number, tool=name, state='revoked', by='user')

    def _end_allowances(self, session, by):
        for name in sorted(session.allowed):
            self.log.emit('allowance', session=session.number, tool=name, state='revoked', by=by)
        session.allowed.clear()

    async def preapprove(self, tool, arguments, session=None):
        """Backend hook for a CLI that asks its own approval before an ARS tool call: reads and auto-approved write
        forms (tools.ToolSpec.auto_approve) pass, any other write gets the same single dialog here and a one-shot
        pre-approval, so the tool call that follows does not ask again. A call outside the session's tier is refused."""
        session = session or self.latest
        if self.tools is None or session is None or tool not in self.tools.names():
            return False
        if self.tools.refusal(tool, arguments, session.access) is not None or self.guard(tool, arguments, session.access) is not None:
            # Outside the session's tier: the tool call itself is refused, so nothing to ask.
            return False
        if not self.tools.is_write(tool) or self.tools.auto_approved(tool, arguments):
            return True
        title, detail = self.tools.describe(tool, arguments)
        if await self._dialog(session, tool, title, detail) is not True:
            return False
        now = time.monotonic()
        session.preapproved = {k: v for k, v in session.preapproved.items() if v >= now}
        session.preapproved[call_key(tool, arguments)] = now + PREAPPROVAL_TTL
        return True

    def _drop_asks(self, session, reason, outcome):
        for approval, future in list(session.asks.items()):
            session.asks.pop(approval, None)
            session.ask_info.pop(approval, None)
            if not future.done():
                future.set_result(outcome)
            self.log.emit('approval_resolved', session=session.number, id=approval, decision=None, by='backend', reason=reason)
        session.preapproved.clear()
