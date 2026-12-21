"""Scripted stand-in for `agy acp` (ACP stdio JSON-RPC lines), shaped like agy 1.5.30 captures.

initialize; session/new (two models); session/set_model. A prompt: usage_update, an `ars` MCP tool call that asks
permission, a shell command that asks permission, an assistant message, then end_turn with usage. A prompt containing
SLOW waits for session/cancel and ends cancelled with usage. Every client line goes to $FAKE_AGY_LOG when set."""
import json
import os
import sys

sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
log = open(os.environ['FAKE_AGY_LOG'], 'a', encoding='utf-8') if os.environ.get('FAKE_AGY_LOG') else None
SID = 'sess-1'


def send(message):
    sys.stdout.write(json.dumps(message) + '\n')
    sys.stdout.flush()


def read():
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    message = json.loads(line)
    if log:
        log.write(json.dumps(message) + '\n')
        log.flush()
    return message


def update(value):
    send({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'sessionId': SID, 'update': value}})


def turn_usage(inp, cached, out):
    return {'inputTokens': inp, 'outputTokens': out, 'cachedReadTokens': cached, 'cachedWriteTokens': 0,
            'thoughtTokens': 0, 'totalTokens': inp + cached + out}


def ask(key, call):
    send({'jsonrpc': '2.0', 'id': key, 'method': 'session/request_permission', 'params': {'sessionId': SID, 'toolCall': call,
          'options': [{'optionId': 'proceed', 'kind': 'allow_once', 'name': 'Allow'},
                      {'optionId': 'no', 'kind': 'reject_once', 'name': 'Reject'}]}})
    while True:
        message = read()
        if message.get('id') == key and 'method' not in message:
            return message


while True:
    message = read()
    method, key, params = message.get('method'), message.get('id'), message.get('params') or {}
    if method == 'initialize':
        send({'jsonrpc': '2.0', 'id': key, 'result': {'protocolVersion': 1, 'agentInfo': {'name': 'fake', 'version': '1.5.30'}}})
    elif method == 'session/new':
        send({'jsonrpc': '2.0', 'id': key, 'result': {'sessionId': SID, 'models': {'currentModelId': 'gemini-4-neon-high',
              'availableModels': [{'modelId': 'gemini-4-neon-high'}, {'modelId': 'gemini-4-neon-medium'}]}}})
    elif method == 'session/set_model':
        send({'jsonrpc': '2.0', 'id': key, 'result': {}})
    elif method == 'session/prompt':
        text = params['prompt'][0]['text']
        if 'SLOW' in text:
            update({'sessionUpdate': 'usage_update', '_meta': {'antigravity': {'turnUsage': turn_usage(50, 10, 5)}}})
            update({'sessionUpdate': 'tool_call', 'toolCallId': 'c9', 'name': 'run_command', 'kind': 'execute', 'status': 'in_progress'})
            while read().get('method') != 'session/cancel':
                pass
            send({'jsonrpc': '2.0', 'id': key, 'result': {'stopReason': 'cancelled', 'usage': turn_usage(60, 10, 7)}})
            continue
        update({'sessionUpdate': 'usage_update', '_meta': {'antigravity': {'turnUsage': turn_usage(100, 20, 3)}}})
        ars = {'toolCallId': 'c1', 'name': 'call_mcp_tool', 'kind': 'execute', 'status': 'pending', 'title': 'MCP Tool ars_scene',
               'rawInput': {'ServerName': 'ars', 'ToolName': 'ars_scene', 'Arguments': {}}}
        update(dict(ars, sessionUpdate='tool_call'))
        answer = ask('p1', ars)
        update({'sessionUpdate': 'tool_call_update', 'toolCallId': 'c1', 'status': 'completed'})
        shell = {'toolCallId': 'c2', 'name': 'run_command', 'kind': 'execute', 'status': 'pending', 'title': 'rm -rf x',
                 'rawInput': {'CommandLine': 'rm -rf x'}}
        update(dict(shell, sessionUpdate='tool_call'))
        refused = ask('p2', shell)
        update({'sessionUpdate': 'tool_call_update', 'toolCallId': 'c2', 'status': 'failed'})
        update({'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': 'answers: '}})
        update({'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': json.dumps(
            [answer['result']['outcome'].get('optionId'), refused['result']['outcome'].get('optionId')])}})
        send({'jsonrpc': '2.0', 'id': key, 'result': {'stopReason': 'end_turn', 'usage': turn_usage(200, 40, 9)}})
    elif key is not None:
        send({'jsonrpc': '2.0', 'id': key, 'error': {'code': -32601, 'message': 'no'}})
