"""Scripted stand-in for `codex app-server` (stdio JSON-RPC lines), shaped like a codex-cli 0.164.0-alpha.11.1 capture.

One turn: user echo (the turn/start input, images included), an unknown notification, a streamed reasoning summary, a streamed assistant message,
a command that needs approval,
a file change that needs approval, an unsupported server request, an unknown item type, then turn/completed.
Every client line is appended to $FAKE_CODEX_LOG (JSON lines) when set.

With ARS tools in the thread/start config and $FAKE_CODEX_ARS=1 the turn is instead an ARS tool run over the editor's MCP
endpoint (HTTP, bearer from the configured environment variable): a request without the token, initialize, tools/list,
a read, a write announced by an approval elicitation (as Codex does for a server in default approval mode), and a
write without one; each result becomes an mcpToolCall item."""
import json
import os
import sys
import urllib.error
import urllib.request

# The real CLI speaks UTF-8 JSON lines whatever the console code page is (the ARS rules are partly Chinese).
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
log = open(os.environ['FAKE_CODEX_LOG'], 'a', encoding='utf-8') if os.environ.get('FAKE_CODEX_LOG') else None
# $FAKE_CODEX_API_DOWN=1: a launch with the ARS api provider (base/contracts/agent/codex_backend.py) never reaches its service,
# and every launch logs its arguments.
API_DOWN = bool(os.environ.get('FAKE_CODEX_API_DOWN')) and 'model_provider="ars_api"' in sys.argv
if log and os.environ.get('FAKE_CODEX_API_DOWN'):
    log.write(json.dumps({'argv': sys.argv[1:]}) + '\n')
    log.flush()
THREAD, TURN = 'thr-1', 'turn-1'
ARS = {}
# `model/list` in two pages (shaped like the 0.164 reply, trimmed), so the client must follow nextCursor.
MODELS = ([{'id': 'fake-model', 'model': 'fake-model', 'displayName': 'Fake Model', 'description': 'The default one.', 'hidden': False,
            'supportedReasoningEfforts': [{'reasoningEffort': 'low', 'description': ''}, {'reasoningEffort': 'high', 'description': ''}],
            'defaultReasoningEffort': 'low', 'isDefault': True}],
          [{'id': 'fake-mini', 'model': 'fake-mini', 'displayName': 'Fake Mini', 'description': 'A small one.', 'hidden': False,
            'supportedReasoningEfforts': [{'reasoningEffort': 'medium', 'description': ''}], 'defaultReasoningEffort': 'medium',
            'isDefault': False}])


def send(value):
    if os.environ.get('FAKE_CODEX_SERVER_LOG'):
        with open(os.environ['FAKE_CODEX_SERVER_LOG'], 'a', encoding='utf-8') as sent:
            sent.write(json.dumps(value) + '\n')
    sys.stdout.write(json.dumps(value) + '\n')
    sys.stdout.flush()


def note(method, **params):
    send({'method': method, 'params': {'threadId': THREAD, 'turnId': TURN, **params}})


def receive():
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    message = json.loads(line)
    if log:
        log.write(json.dumps(message) + '\n')
        log.flush()
    return message


def steering(message):
    if message.get('method') != 'turn/steer':
        return False
    params = message['params']
    outcome = os.environ.get('FAKE_CODEX_STEER', 'accepted')
    errors = {
        'mismatch': {'code': -32600, 'message': 'expected active turn id `stale` but found `turn-1`'},
        'inactive': {'code': -32600, 'message': 'no active turn to steer'},
        'review': {'code': -32600, 'message': 'cannot steer a review turn',
                   'data': {'codexErrorInfo': {'activeTurnNotSteerable': {'turnKind': 'review'}}}},
        'invalid': {'code': -32602, 'message': 'input too large'},
    }
    if outcome in errors:
        send({'id': message['id'], 'error': errors[outcome]})
    else:
        send({'id': message['id'], 'result': {'turnId': TURN}})
        user = {'type': 'userMessage', 'id': params['clientUserMessageId'], 'clientId': params['clientUserMessageId'],
                'content': params['input']}
        note('item/started', item=user)
        note('item/completed', item=user)
    return True


class Interrupted(Exception):pass


def ask(rid, method, **params):
    send({'id': rid, 'method': method, 'params': {'threadId': THREAD, 'turnId': TURN, **params}})
    while True:
        reply = receive()
        if reply.get('method') == 'turn/interrupt' and os.environ.get('FAKE_CODEX_INTERRUPT_DONE'):
            send({'id': reply['id'], 'result': {}})
            note('turn/completed', turn={'id': TURN, 'status': 'interrupted', 'items': []})
            raise Interrupted()
        if steering(reply):
            continue
        if reply.get('id') == rid and 'method' not in reply:
            return reply


def turn(content):
    note('turn/started', turn={'id': TURN, 'status': 'inProgress', 'items': []})
    user = {'type': 'userMessage', 'id': 'u1', 'content': content}
    note('item/started', item=user)
    note('item/completed', item=user)
    note('future/unknownThing', anything=True)
    note('item/started', item={'type': 'reasoning', 'id': 'r1', 'summary': [], 'content': []})
    for index, deltas in enumerate((('Think', 'ing'), ('Done',))):
        note('item/reasoning/summaryPartAdded', itemId='r1', summaryIndex=index)
        for delta in deltas:
            note('item/reasoning/summaryTextDelta', itemId='r1', delta=delta, summaryIndex=index)
    note('item/completed', item={'type': 'reasoning', 'id': 'r1', 'summary': ['Thinking', 'Done'], 'content': []})
    note('item/started', item={'type': 'agentMessage', 'id': 'm1', 'text': '', 'phase': 'commentary'})
    for delta in ('Hel', 'lo'):
        note('item/agentMessage/delta', itemId='m1', delta=delta)
    note('item/completed', item={'type': 'agentMessage', 'id': 'm1', 'text': 'Hello', 'phase': 'commentary'})
    command = {'type': 'commandExecution', 'id': 'c1', 'command': 'echo hi', 'cwd': 'C:\\work', 'commandActions': [], 'status': 'inProgress'}
    note('item/started', item=command)
    decision = ask(100, 'item/commandExecution/requestApproval', itemId='c1', command='echo hi', cwd='C:\\work', startedAtMs=0)['result']['decision']
    send({'method': 'serverRequest/resolved', 'params': {'threadId': THREAD, 'requestId': 100}})
    if decision in {'accept', 'acceptForSession'}:
        output = 'x' * 200000 if os.environ.get('FAKE_CODEX_LONG') else 'hi\n'
        note('item/commandExecution/outputDelta', itemId='c1', delta=output)
        note('item/completed', item={**command, 'status': 'completed', 'aggregatedOutput': output, 'exitCode': 0, 'durationMs': 5})
    else:
        note('item/completed', item={**command, 'status': 'declined', 'aggregatedOutput': None, 'exitCode': None})
    change = {'type': 'fileChange', 'id': 'f1', 'status': 'inProgress',
              'changes': [{'path': 'C:\\work\\hello.txt', 'kind': {'type': 'add'}, 'diff': 'hi\n'}]}
    note('item/started', item=change)
    decision = ask(101, 'item/fileChange/requestApproval', itemId='f1', startedAtMs=0, reason=None, grantRoot=None)['result']['decision']
    note('item/completed', item={**change, 'status': 'completed' if decision.startswith('accept') else 'declined'})
    reply = ask(102, 'item/tool/requestUserInput', itemId='q1', questions=[])
    assert 'error' in reply, reply
    note('item/started', item={'type': 'futureItem', 'id': 'x1'})
    note('item/completed', item={'type': 'futureItem', 'id': 'x1'})
    send({'method': 'thread/tokenUsage/updated', 'params': {'threadId': THREAD, 'turnId': TURN,
          'tokenUsage': {'total': {'inputTokens': 120, 'cachedInputTokens': 100, 'outputTokens': 7}}}})
    note('turn/completed', turn={'id': TURN, 'status': 'completed', 'items': [], 'error': None})


def mcp(rid, method, params, token=None):
    """One JSON-RPC call to the ARS MCP endpoint; (HTTP status, body)."""
    token = os.environ.get(ARS['mcp_servers.ars.bearer_token_env_var'], '') if token is None else token
    request = urllib.request.Request(ARS['mcp_servers.ars.url'], method='POST',
                                     data=json.dumps({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params}).encode(),
                                     headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
                                              'Accept': 'application/json, text/event-stream'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=60) as response:
            return response.status, json.loads(response.read() or b'null')
    except urllib.error.HTTPError as exc:
        return exc.code, None


def tool_item(key, tool, arguments, result):
    item = {'type': 'mcpToolCall', 'id': key, 'server': 'ars', 'tool': tool, 'arguments': arguments, 'status': 'inProgress'}
    note('item/started', item=item)
    failed = (result or {}).get('isError')
    note('item/completed', item={**item, 'status': 'failed' if failed else 'completed', 'result': result})


def ars_turn():
    note('turn/started', turn={'id': TURN, 'status': 'inProgress', 'items': []})
    status, _ = mcp(1, 'tools/list', {}, token='wrong')
    note('item/completed', item={'type': 'agentMessage', 'id': 'm0', 'text': f'unauthorized={status}', 'phase': 'commentary'})
    hello = mcp(2, 'initialize', {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'fake', 'version': '0'}})[1]
    names = [t['name'] for t in mcp(3, 'tools/list', {})[1]['result']['tools']]
    note('item/completed', item={'type': 'agentMessage', 'id': 'm1', 'phase': 'commentary',
                                 'text': json.dumps({'server': hello['result']['serverInfo']['name'], 'tools': names})})
    tool_item('t1', 'ars_scene', {}, mcp(4, 'tools/call', {'name': 'ars_scene', 'arguments': {}})[1]['result'])
    reply = ask(103, 'mcpServer/elicitation/request', serverName='ars', mode='form', message='Allow the ars MCP server to run tool "ars_play"?',
                requestedSchema={'type': 'object', 'properties': {}},
                _meta={'codex_approval_kind': 'mcp_tool_call', 'persist': ['session', 'always'], 'tool_params': {'speed': 1}})
    if reply['result']['action'] == 'accept':
        tool_item('t2', 'ars_play', {'speed': 1}, mcp(5, 'tools/call', {'name': 'ars_play', 'arguments': {'speed': 1}})[1]['result'])
    tool_item('t3', 'ars_pause', {}, mcp(6, 'tools/call', {'name': 'ars_pause', 'arguments': {}})[1]['result'])
    note('turn/completed', turn={'id': TURN, 'status': 'completed', 'items': [], 'error': None})


while True:
    message = receive()
    method, rid = message.get('method'), message.get('id')
    if method == 'initialize':
        send({'id': rid, 'result': {'userAgent': 'ars_editor/0.0.0-fake (test)', 'codexHome': 'C:\\fake', 'platformFamily': 'windows', 'platformOs': 'windows'}})
    elif method == 'config/read':
        send({'id': rid, 'result': {'config': {'model': 'fake-model', 'mcp_servers': {'node_repl': {'enabled': True}},
                                               'plugins': {'browser@openai-bundled': {'enabled': True}}}}})
    elif method == 'model/list':
        second = (message.get('params') or {}).get('cursor') == 'page-2'
        send({'id': rid, 'result': {'data': MODELS[1] if second else MODELS[0], 'nextCursor': None if second else 'page-2'}})
    elif method == 'mcpServerStatus/list':
        send({'id': rid, 'result': {'data': [{'name': 'ars', 'runtimeStatus': 'connected', 'tools': []},
                                             {'name': 'node_repl', 'runtimeStatus': 'disabled', 'tools': []}]}})
    elif method in {'thread/start', 'thread/resume'}:
        ARS.update((message['params'].get('config') or {}) if os.environ.get('FAKE_CODEX_ARS') == '1' else {})
        send({'id': rid, 'result': {'thread': {'id': THREAD}, 'model': message['params'].get('model') or 'fake-model', 'cwd': message['params']['cwd'],
                                    'approvalPolicy': message['params']['approvalPolicy'], 'sandbox': {'type': 'workspaceWrite'},
                                    'reasoningEffort': 'medium'}})
    elif method == 'turn/start' and API_DOWN:  # launched on the api, which is unreachable: Codex keeps reconnecting
        send({'id': rid, 'result': {'turn': {'id': TURN, 'status': 'inProgress', 'items': []}}})
        note('turn/started', turn={'id': TURN, 'status': 'inProgress', 'items': []})
        note('error', error={'message': 'Reconnecting... waiting for network (error sending request)'}, willRetry=True)
    elif method == 'turn/start':
        failure = os.environ.get('FAKE_CODEX_FAILURE')
        if failure:
            send({'id': rid, 'result': {'turn': {'id': TURN, 'status': 'inProgress'}}})
            if failure == 'once' and message['params']['input'][0]['text'].startswith('Continue from where you stopped'):
                note('turn/completed', turn={'id': TURN, 'status': 'completed'})
                continue
            error = ({'message': 'stream disconnected before completion'} if failure != 'agent' else
                     {'message': 'invalid agent request', 'codexErrorInfo': 'badRequest'})
            note('error', error=error, willRetry=False)
            note('turn/completed', turn={'id': TURN, 'status': 'failed', 'error': error})
            sys.exit(1)
        if os.environ.get('FAKE_CODEX_STEER'):
            TURN = 'turn-' + str(int(TURN.split('-')[1]) + 1)
        send({'id': rid, 'result': {'turn': {'id': TURN, 'status': 'inProgress', 'items': []}}})
        try:ars_turn() if ARS else turn(message['params']['input'])
        except Interrupted:pass
    elif method == 'turn/interrupt':
        send({'id': rid, 'result': {}})
        if os.environ.get('FAKE_CODEX_INTERRUPT_DONE'):
            note('turn/completed', turn={'id': TURN, 'status': 'interrupted', 'items': []})
    elif rid is not None:
        send({'id': rid, 'error': {'code': -32601, 'message': 'unknown method'}})
