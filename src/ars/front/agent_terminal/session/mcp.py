"""POST /agent/mcp: the ARS tools as a vendor-neutral MCP server (streamable HTTP transport, JSON responses only).

The agent CLI started by this editor is the only client: it receives the URL and the name of an environment variable
holding a per-session random bearer token (secrets.token_urlsafe, never written to a file or log). Requests without
the exact token of a running session get 401. The token also names the session, and with it the session's tier
(tags.Access): the agent cannot claim a tier. The editor's loopback Host/Origin middleware covers this route as well."""
import json

from .common import unexpected_error
from .session_log import MCP_META, MCP_REQUEST
from ..backend import tags

PROTOCOLS = ('2025-06-18', '2025-03-26', '2024-11-05')
BODY_LIMIT = 1024 * 1024
SERVER_INFO = {'name': 'ars', 'title': 'ARS editor', 'version': '0.1.0'}


def rpc_error(rid, code, message):
    return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': code, 'message': message}}


async def answer(tools, message, instructions, access=tags.FULL):
    """One JSON-RPC message -> its response dict, or None for a notification/response. `access` is the calling session's."""
    if not isinstance(message, dict) or message.get('jsonrpc', '2.0') != '2.0':
        return rpc_error(None, -32600, 'invalid JSON-RPC message')
    rid, method, params = message.get('id'), message.get('method'), message.get('params') or {}
    if method is None or 'id' not in message:
        return None
    if not isinstance(params, dict):
        return rpc_error(rid, -32602, 'params must be an object')
    if method == 'initialize':
        asked = params.get('protocolVersion')
        result = {'protocolVersion': asked if asked in PROTOCOLS else PROTOCOLS[0], 'capabilities': {'tools': {'listChanged': False}},
                  'serverInfo': SERVER_INFO, 'instructions': instructions}
    elif method == 'ping':
        result = {}
    elif method == 'tools/list':
        result = {'tools': tools.catalogue(access)}
    elif method == 'tools/call':
        name, arguments = params.get('name'), params.get('arguments') or {}
        if not isinstance(name, str):
            return rpc_error(rid, -32602, 'tools/call needs a tool name')
        token = MCP_REQUEST.set(rid)
        meta = params.get('_meta')
        meta_token = MCP_META.set(sorted(meta) if isinstance(meta, dict) else None)
        try:
            text, failed = await tools.call(name, arguments, access)
        except Exception as exc:  # noqa: BLE001 - a tool error never aborts the agent's request (HTTP 500)
            text, failed = unexpected_error(name, exc, access), True
        finally:
            MCP_REQUEST.reset(token)
            MCP_META.reset(meta_token)
        # A tool answers one JSON text, or its own content blocks (the vision tools: an image plus its text).
        content = list(text) if isinstance(text, list) else [{'type': 'text', 'text': text}]
        result = {'content': content, 'isError': failed}
    elif method in {'resources/list', 'resources/templates/list', 'prompts/list'}:
        result = {'resources/list': {'resources': []}, 'resources/templates/list': {'resourceTemplates': []},
                  'prompts/list': {'prompts': []}}[method]
    else:
        return rpc_error(rid, -32601, f'{method} is not supported by the ARS MCP server')
    return {'jsonrpc': '2.0', 'id': rid, 'result': result}


def handler(tools, lookup):
    """`lookup(authorization header)` is (access, instructions) of the running session whose bearer token it carries, or
    None (then the request is 401): no session, a stale token or none."""
    from aiohttp import web

    async def mcp(request):
        found = lookup(request.headers.get('Authorization', ''))
        if found is None:
            raise web.HTTPUnauthorized(text='ARS MCP token required')
        access, instructions = found
        if request.method != 'POST':
            # No server-initiated stream (GET) and no session to delete (DELETE).
            raise web.HTTPMethodNotAllowed(request.method, ['POST'])
        if (request.content_length or 0) > BODY_LIMIT:
            raise web.HTTPRequestEntityTooLarge(max_size=BODY_LIMIT, actual_size=request.content_length)
        try:
            body = json.loads(await request.text())
        except ValueError:
            return web.json_response(rpc_error(None, -32700, 'parse error'), status=400)
        batch = isinstance(body, list)
        replies = [r for r in [await answer(tools, m, instructions, access) for m in (body if batch else [body])] if r is not None]
        if not replies:
            return web.Response(status=202)
        return web.json_response(replies if batch else replies[0], dumps=lambda v: json.dumps(v, ensure_ascii=False))
    return mcp


from aiohttp import web


@web.middleware
async def local_only(request,handler):
    local=request.transport.get_extra_info('sockname')
    port=local[1]
    if request.host not in {f'127.0.0.1:{port}',f'localhost:{port}'}:raise web.HTTPForbidden(text='invalid local Host')
    origin=request.headers.get('Origin')
    if origin and origin not in {f'http://127.0.0.1:{port}',f'http://localhost:{port}'}:raise web.HTTPForbidden(text='cross-origin access denied')
    response=await handler(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers.setdefault('Cache-Control','no-store')
    return response
