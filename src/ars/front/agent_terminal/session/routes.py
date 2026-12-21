"""HTTP/WS routes of the agent panel, mounted on the editor app only when ARS_AGENT_TERMINAL=1."""
import asyncio
import base64
import binascii
import contextlib
import json
import re
import time

from .config import read_config
from .events import DECISIONS, TOOL_SESSION
from .service import AgentTerminalService
from .delegate import DEFAULTS as DELEGATION_DEFAULTS

DELEGATION_KEYS = frozenset({*DELEGATION_DEFAULTS, 'prompt'})

# A send may carry the user's current view as one image, so a request is bounded by the image size.
IMAGE_LIMIT = 4 * 1024 * 1024
MESSAGE_LIMIT = IMAGE_LIMIT + 65536
TEXT_LIMIT = 32768
SOCKET_LIMIT = 4
QUEUE_LIMIT = 4096
IMAGE_URL = re.compile(r'data:image/(png|jpeg);base64,([A-Za-z0-9+/]+={0,2})')
# Required fields, then optional ones; anything else is rejected.
# `session` names the agent session a request is for; it may be left out while only one session runs.
FIELDS = {'start': ({'backend'}, {'tier', 'role', 'policy', 'model', 'agent_env', 'delegation'}), 'send': ({'text'}, {'image', 'session', 'client_id'}), 'interrupt': (set(), {'session'}),
          'approval': ({'approval', 'decision'}, {'session'}), 'revoke': (set(), {'tool', 'session'}), 'stop': (set(), {'session'}),
          # The user's model choice (only here, never an agent tool): the installed CLI's list, and a running session's model.
          'models': (set(), {'backend', 'refresh'}), 'model': ({'model'}, {'session'}),
          # Vision (vision.py): the page's camera report, and its answer to a server `capture` request. No reply.
          'view': ({'camera'}, {'visible'}),
          'capture_result': ({'capture'}, {'image', 'camera', 'width', 'height', 'step', 'time_s', 'renderer', 'frame_step', 'error'})}
SILENT = {'view', 'capture_result'}


def check_image(value):
    """The page's view capture: one PNG/JPEG data URL of at most IMAGE_LIMIT characters with a valid header."""
    match = IMAGE_URL.fullmatch(value) if isinstance(value, str) and len(value) <= IMAGE_LIMIT else None
    if match is None:
        raise ValueError(f'image must be a PNG or JPEG data URL of at most {IMAGE_LIMIT} characters')
    try:
        head = base64.b64decode(match.group(2)[:24], validate=True)
    except binascii.Error:
        head = b''
    if not head.startswith(b'\x89PNG' if match.group(1) == 'png' else b'\xff\xd8\xff'):
        raise ValueError('image data does not match its type')
    return value


def _agent_cwd(environ, startup):
    """Build mode: with the panel on and no ARS_AGENT_TERMINAL_CWD, an editor started from a scene repository runs the
    agent in that repository's git-ignored .agent/ (created here) with the sandbox workspace-write, so the agent writes
    only there; read-only is kept, danger-full-access is refused. Otherwise the environment is
    used unchanged."""
    from .config import switch_enabled
    config = getattr(startup, 'config', None)
    if config is None or environ.get('ARS_AGENT_TERMINAL_CWD') or not switch_enabled(environ):
        return environ
    from ars.base.project.scene_repo import SceneRepo, SceneRepoError
    try:
        repo = SceneRepo.open(config)
    except (SceneRepoError, OSError):
        return environ
    sandbox = (environ.get('ARS_AGENT_TERMINAL_SANDBOX') or '').strip() or 'workspace-write'
    if sandbox not in {'workspace-write', 'read-only'}:
        raise ValueError(f'build mode keeps the agent inside the scene repository .agent/: ARS_AGENT_TERMINAL_SANDBOX must be '
                         f'workspace-write (default) or read-only, got {sandbox!r}')
    try:
        folder = repo.prepare_agent_dir()
    except (SceneRepoError, OSError):
        return environ
    return {**environ, 'ARS_AGENT_TERMINAL_CWD': str(folder), 'ARS_AGENT_TERMINAL_SANDBOX': sandbox}


def attach(app, environ, startup=None, control=None):
    """Register /agent/status, /agent/ws, /agent/image (and /agent/mcp with ARS tools); returns the service, or None
    with nothing registered when the switch is off.

    `startup` (the editor's startup state) and `control` (coroutine sending one command through the page that holds
    the control lease) enable the ARS tools when ARS_AGENT_MCP is on; without them the panel runs without tools.
    Must run before the editor's static catch-all route. The editor's loopback Host/Origin middleware covers
    these routes as well, and the server only listens on 127.0.0.1."""
    config = read_config(_agent_cwd(environ, startup))
    if config is None:
        return None
    from aiohttp import web, WSMsgType
    tools = bridge = vision = None
    if config.tools and startup is not None and control is not None:
        from ..tools.core import ArsTools, WorkerBridge
        from ..tools.vision import ViewHub
        bridge = WorkerBridge(startup, control)
        vision = ViewHub()
        tools = ArsTools(bridge, None, vision)
    service = AgentTerminalService(config, environ, tools, startup=startup)
    if tools is not None:
        tools.ask = service.ask
        service.step_interrupt = tools.interrupt_steps
        service.cancel_tools = tools.cancel_runs
        interpreter = getattr(startup, 'interpreter', None)
        if config.ars_cli and interpreter:
            from ..tools import warm_python
            service.ars_python = warm_python.interpreter(interpreter, environ)
    sockets = set()
    port = []

    async def dispatch(value, ws=None):
        kind = value.get('type')
        fields = set(value) - {'type', 'id'}
        if kind not in FIELDS or not FIELDS[kind][0] <= fields <= FIELDS[kind][0] | FIELDS[kind][1]:
            raise ValueError('invalid agent request')
        if kind in SILENT:
            if vision is None:
                return
            if kind == 'view':
                vision.report(ws, value['camera'], value.get('visible', True))
            else:
                if 'image' in value:
                    check_image(value['image'])
                vision.resolve(ws, value)
            return
        session = value.get('session')
        if session is not None and (type(session) is not int or session < 1):
            raise ValueError('session must be a session number')
        if kind == 'start':
            if 'policy' in value and not isinstance(value['policy'], str):
                raise ValueError('policy must be the absolute path of a policy file')
            delegation = value.get('delegation')
            if delegation is not None and (not isinstance(delegation, dict) or set(delegation) - DELEGATION_KEYS):
                raise ValueError(f'delegation must be an object with keys among {sorted(DELEGATION_KEYS)}')
            return {'session': await service.start(value['backend'], port[0] if port else None, value.get('tier'), value.get('role'),
                                                   value.get('policy'), value.get('model'), agent_env=value.get('agent_env'),
                                                   delegation=delegation)}
        elif kind == 'models':
            return await service.models(value.get('backend') or 'codex', value.get('refresh') is True)
        elif kind == 'model':
            await service.set_model(value['model'], session)
        elif kind == 'send':
            text = value['text']
            if not isinstance(text, str) or not text.strip() or len(text) > TEXT_LIMIT:
                raise ValueError(f'text must be 1..{TEXT_LIMIT} characters')
            client_id = value.get('client_id')
            if client_id is not None and (not isinstance(client_id, str) or not 1 <= len(client_id) <= 128):
                raise ValueError('client_id must be 1..128 characters')
            return await service.send(text, check_image(value['image']) if 'image' in value else None, session, client_id=client_id)
        elif kind == 'interrupt':
            await service.interrupt(session)
        elif kind == 'approval':
            if value['decision'] not in (*DECISIONS, TOOL_SESSION) or not isinstance(value['approval'], str):
                raise ValueError('invalid approval decision')
            await service.respond(value['approval'], value['decision'], session)
        elif kind == 'revoke':
            if 'tool' in value and not isinstance(value['tool'], str):
                raise ValueError('tool must be a tool name')
            service.revoke(value.get('tool'), session)
        else:
            await service.stop(session)

    async def status(request):
        return web.json_response(service.status())

    async def image(request):
        # A tool image the session got, by the digest its tool_call event carries (the panel's debug thumbnails).
        number = request.match_info['session']
        item = service.image(int(number), request.match_info['digest']) if number.isdigit() else None
        if item is None:
            raise web.HTTPNotFound(text='no such agent image (never kept, or evicted)')
        return web.Response(body=base64.b64decode(item['data']), content_type=item['mime'] or 'image/jpeg',
                            headers={'Cache-Control': 'private, max-age=3600'})

    async def socket(request):
        if len(sockets) >= SOCKET_LIMIT:
            raise web.HTTPServiceUnavailable(text='agent panel connection limit')
        ws = web.WebSocketResponse(max_msg_size=MESSAGE_LIMIT, heartbeat=15)
        if not port:
            # The editor's own listening port: the agent CLI reaches /agent/mcp on it.
            port.append(request.transport.get_extra_info('sockname')[1])
        await ws.prepare(request)
        sockets.add(ws)
        queue = asyncio.Queue(QUEUE_LIMIT)
        send_lock = asyncio.Lock()
        async def send(value):
            async with send_lock:
                await asyncio.wait_for(ws.send_json(value), 3)
        if vision is not None:
            vision.connect(ws, send)
        overflow = []
        def listen(event):
            # A page that cannot keep up is closed; on reconnect it gets the full snapshot again.
            if overflow:
                return
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                overflow.append(event['seq'])
                asyncio.ensure_future(ws.close(code=1013, message=b'agent event backlog'))
        async def pump():
            while True:
                await send({'type': 'event', 'event': await queue.get()})
        events = list(service.log.events)
        service.log.listeners.add(listen)
        pumping = None
        try:
            await send({'type': 'snapshot', 'status': service.status(), 'events': events})
            pumping = asyncio.create_task(pump())
            window, count = time.monotonic(), 0
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    break
                if time.monotonic() - window >= 1:
                    window, count = time.monotonic(), 0
                count += 1
                rid = None
                try:
                    if count > 20:
                        raise ValueError('agent request rate exceeds 20 per second')
                    value = json.loads(message.data)
                    if not isinstance(value, dict):
                        raise ValueError('invalid agent request')
                    rid = value.get('id')
                    extra = await dispatch(value, ws)
                    if value.get('type') not in SILENT:
                        await send({'type': 'reply', 'id': rid, 'ok': True, **(extra or {})})
                except (ValueError, TypeError, RuntimeError, OSError, asyncio.TimeoutError) as exc:
                    await send({'type': 'reply', 'id': rid, 'ok': False, 'error': str(exc)})
        finally:
            if vision is not None:
                vision.disconnect(ws)
            service.log.listeners.discard(listen)
            if pumping:
                pumping.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pumping
            sockets.discard(ws)
            with contextlib.suppress(Exception):
                await ws.close()
        return ws

    async def shutdown(app):
        await asyncio.gather(*(ws.close(code=1001, message=b'server shutdown') for ws in list(sockets)), return_exceptions=True)
        await service.close()
        if bridge is not None:
            await bridge.close()

    app.router.add_get('/agent/status', status)
    app.router.add_get('/agent/ws', socket)
    app.router.add_get('/agent/image/{session}/{digest}', image)
    if tools is not None:
        from .mcp import handler
        endpoint = handler(tools, service.mcp_session)
        app.router.add_route('*', '/agent/mcp', endpoint)
    app.on_shutdown.append(shutdown)
    return service
