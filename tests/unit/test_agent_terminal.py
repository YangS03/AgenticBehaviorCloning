import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from ars.front.agent_terminal.backend.codex import CodexAppServer
from ars.front.agent_terminal.session.config import read_config, switch_enabled
from ars.front.agent_terminal.session.events import SCHEMA, EventLog, clip
from ars.front.agent_terminal.session.routes import IMAGE_LIMIT, check_image

FAKE = Path(__file__).resolve().parents[1] / 'fixtures' / 'agent_terminal' / 'fake_codex_app_server.py'
PNG = 'data:image/png;base64,' + base64.b64encode(b'\x89PNG\r\n\x1a\n' + bytes(32)).decode()
JPEG = 'data:image/jpeg;base64,' + base64.b64encode(b'\xff\xd8\xff\xe0' + bytes(32)).decode()


def fake_locate(cls, environ):
    # The fake replies to the same `app-server` argument the real CLI gets.
    return [sys.executable, str(FAKE)], None


class Startup:
    attempt_id = 'attempt'; status = 'LOADING'; cancel_event = threading.Event()
    def snapshot(self): return dict(attempt_id=self.attempt_id, status=self.status)
    async def close(self): pass


async def wait_for(events, predicate, timeout=20):
    async def poll():
        while not any(predicate(e) for e in events):
            await asyncio.sleep(.02)
        return next(e for e in events if predicate(e))
    return await asyncio.wait_for(poll(), timeout)


class SwitchTests(unittest.TestCase):
    def test_default_off_and_strict_values(self):
        for value in (None, '', ' ', '0'):
            environ = {} if value is None else {'ARS_AGENT_TERMINAL': value}
            self.assertFalse(switch_enabled(environ))
            self.assertIsNone(read_config(environ))
        self.assertTrue(switch_enabled({'ARS_AGENT_TERMINAL': '1'}))
        for value in ('true', 'on', '2', 'yes'):
            with self.assertRaises(ValueError):
                switch_enabled({'ARS_AGENT_TERMINAL': value})

    def test_policy_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            self.assertEqual((config.cwd, config.sandbox, config.approval), (Path(folder).resolve(), 'workspace-write', 'untrusted'))
            # Effort unset inherits the user's Codex config; the summary mode defaults to auto.
            self.assertEqual((config.effort, config.summary), (None, 'auto'))
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_TERMINAL_EFFORT': ' xhigh ',
                                  'ARS_AGENT_TERMINAL_REASONING_SUMMARY': 'none'})
            self.assertEqual((config.effort, config.summary), ('xhigh', 'none'))
            # The model: unset inherits the Codex config; a model id is kept (trimmed); anything else refuses startup.
            self.assertIsNone(config.model)
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_TERMINAL_MODEL': ' test-model '})
            self.assertEqual(config.model, 'test-model')
            for bad in ('gpt 6', 'model;rm', '-x', 'x' * 129):
                with self.assertRaises(ValueError):
                    read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, 'ARS_AGENT_TERMINAL_MODEL': bad})
            for key, value in [('ARS_AGENT_TERMINAL_CWD', 'relative'), ('ARS_AGENT_TERMINAL_CWD', str(Path(folder) / 'missing')),
                               ('ARS_AGENT_TERMINAL_SANDBOX', 'everything'), ('ARS_AGENT_TERMINAL_APPROVAL', 'always'),
                               ('ARS_AGENT_TERMINAL_EFFORT', 'extreme'), ('ARS_AGENT_TERMINAL_EFFORT', 'High'),
                               ('ARS_AGENT_TERMINAL_REASONING_SUMMARY', 'brief'), ('ARS_AGENT_TERMINAL_WITHOUT', 'knowledge'),
                               ('ARS_AGENT_TERMINAL_DENY_READ', 'relative')]:
                with self.assertRaises(ValueError):
                    read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, key: value})

    def test_codex_locate_explicit_path(self):
        self.assertEqual(CodexAppServer.locate({'ARS_AGENT_TERMINAL_CODEX': str(FAKE)}), ([str(FAKE)], None))
        argv, reason = CodexAppServer.locate({'ARS_AGENT_TERMINAL_CODEX': 'codex.exe'})
        self.assertIsNone(argv); self.assertIn('absolute', reason)

    def test_codex_locate_api_uses_the_connection_codex(self):
        with tempfile.TemporaryDirectory() as folder:
            api = Path(folder) / 'api.json'
            conn = dict(base_url='https://api.example.test/v1', wire_api='responses', key_file=str(Path(folder) / 'api.key'))
            api.write_text(json.dumps(dict(conn, codex=str(FAKE))), encoding='utf-8')
            environ = {'ARS_AGENT_TERMINAL_CODEX_BACKEND': 'api', 'ARS_CODEX_API': str(api)}
            with patch.dict(os.environ, {'PATH': folder}):
                self.assertEqual(CodexAppServer.locate(environ), ([str(FAKE)], None))
                self.assertEqual(CodexAppServer.locate({**environ, 'ARS_AGENT_TERMINAL_CODEX': sys.executable}),
                                 ([sys.executable], None))
                api.write_text(json.dumps(dict(conn, codex='codex')), encoding='utf-8')
                argv, reason = CodexAppServer.locate(environ)
        self.assertIsNone(argv); self.assertIn('codex_api.codex', reason)


class EventLogTests(unittest.TestCase):
    def test_numbering_bound_and_delta_compaction(self):
        log = EventLog(limit=5); seen = []
        log.listeners.add(seen.append)
        log.emit('message', id='m', role='assistant', delta='a')
        log.emit('message', id='m', role='assistant', delta='b')
        log.emit('tool_call', id='m', delta='other kind stays')
        final = log.emit('message', id='m', role='assistant', text='ab', final=True)
        self.assertEqual([e['seq'] for e in seen], [1, 2, 3, 4])
        self.assertEqual(final['schema'], SCHEMA)
        self.assertEqual([e['seq'] for e in log.events], [3, 4])
        for _ in range(10):
            log.emit('error', code='X', message='x')
        self.assertEqual(len(log.events), 5); self.assertEqual(log.events[-1]['seq'], 14)
        with self.assertRaises(ValueError):
            log.emit('surprise')

    def test_clip_keeps_tail(self):
        self.assertIsNone(clip(None)); self.assertEqual(clip('abc', 5), 'abc'); self.assertEqual(clip('abcdef', 3), '…def')

    def test_view_image_validation(self):
        self.assertEqual(check_image(PNG), PNG); self.assertEqual(check_image(JPEG), JPEG)
        too_big = 'data:image/png;base64,' + base64.b64encode(b'\x89PNG' + bytes(IMAGE_LIMIT)).decode()
        for bad in [None, 42, 'https://example.invalid/x.png', 'data:image/gif;base64,R0lGODlh', PNG.replace('png', 'jpeg', 1),
                    'data:image/png;base64,' + base64.b64encode(bytes(40)).decode(), PNG + '!', too_big]:
            with self.assertRaises(ValueError):
                check_image(bad)


class CodexBackendTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self, decisions, image=None, environ=None):
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder, **(environ or {})})
            log = EventLog(); events = []
            log.listeners.add(events.append)
            with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
                await backend.start()
            try:
                await backend.send('make hello.txt', image)
                for number, decision in enumerate(decisions):
                    request = await wait_for(events, lambda e, n=number: e['kind'] == 'approval_request' and e['id'] == f'codex-{100 + n}')
                    await backend.respond(request['id'], decision)
                await wait_for(events, lambda e: e['kind'] == 'done')
                with self.assertRaises(ValueError):
                    await backend.respond('codex-100', 'accept')
            finally:
                await backend.close()
                await backend.close()
            client = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
            return events, client, backend

    async def test_session_skill_overrides(self):
        import tomllib
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            skills = [root / '.agents/skills' / name / 'SKILL.md' for name in ('first skill', 'group/second')]
            for skill in skills:
                skill.parent.mkdir(parents=True)
                skill.touch()
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], EventLog().emit)
            with patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(root)}), patch(
                    'asyncio.create_subprocess_exec', wraps=asyncio.create_subprocess_exec) as launch:
                try:
                    await backend.start()
                finally:
                    await backend.close()
            argv = launch.call_args.args
            settings = tomllib.loads('\n'.join(argv[i + 1] for i, arg in enumerate(argv) if arg == '-c'))
            self.assertEqual(settings['skills'], {'bundled': {'enabled': False},
                             'config': [{'path': str(p), 'enabled': False} for p in skills]})

    async def test_checkout_cwd_warning(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / 'checkout'
            nested = root / 'nested'
            nested.mkdir(parents=True)
            for repo in (root, nested):
                (repo / '.git').mkdir()
            for cwd in (root, nested, root.parent):
                with self.subTest(cwd=cwd), patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(root)}):
                    log = EventLog()
                    config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(cwd)})
                    backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
                    try:
                        await backend.start()
                    finally:
                        await backend.close()
                    idle = next(e for e in log.events if e.get('state') == 'idle')
                    expected = None if cwd == root.parent else f'Agent working directory is inside the ARS checkout: {cwd}'
                    self.assertEqual(idle['info'].get('warning'), expected)

    async def test_agent_env_is_child_only_and_event_names_only(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from test_agent_tools import make_tools
        agent_env = {'HTTPS_PROXY': 'http://127.0.0.1:17990', 'ARS_TEST_AGENT_ONLY': 'child-secret'}
        code = (f'import os, runpy; assert all(os.environ[k] == v for k, v in {agent_env!r}.items()); '
                f'runpy.run_path({str(FAKE)!r}, run_name="__main__")')
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            tools, _, _ = make_tools()
            with patch.object(CodexAppServer, 'locate', return_value=([sys.executable, '-c', code], None)):
                before = dict(os.environ)
                service = AgentTerminalService(config, {}, tools=tools)
                try:
                    for port in (None, 9):
                        number = await service.start('codex', port=port, agent_env=agent_env)
                        self.assertEqual(dict(os.environ), before)
                        event = next(e for e in service.log.events
                                     if e['kind'] == 'session' and e['session'] == number and e['state'] == 'starting')
                        self.assertEqual(event['agent_env_names'], sorted(agent_env))
                        for value in agent_env.values():
                            self.assertNotIn(value, json.dumps(service.log.events))
                        await service.stop(number)
                finally:
                    await service.close()

    async def test_network_and_web_search_thread_config_by_session_tier(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from test_agent_tools import make_tools
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            tools, _, _ = make_tools()
            with patch.object(CodexAppServer, 'locate', classmethod(fake_locate)), patch.dict(os.environ,
                    {'FAKE_CODEX_LOG': str(log_path)}):
                service = AgentTerminalService(config, {}, tools=tools)
                try:
                    build = await service.start('codex', port=9, tier=1)
                    await service.stop(build)
                    await service.start('codex', port=9, tier=2)
                    await service.start('codex', port=9, tier=3)
                    idle = [e for e in service.log.events if e['kind'] == 'session' and e['state'] == 'idle']
                    self.assertEqual([e['info']['web_search'] for e in idle], ['on', 'inherited', 'off'])
                finally:
                    await service.close()
            client = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
            starts = [m['params'] for m in client if m.get('method') == 'thread/start']
            self.assertEqual([p['config']['sandbox_workspace_write.network_access'] for p in starts], [True, False, False])
            self.assertIs(starts[0]['config']['tools.web_search'], True)
            self.assertNotIn('tools.web_search', starts[1]['config'])
            self.assertIs(starts[2]['config']['tools.web_search'], False)

    async def test_rpc_stream_is_recorded_verbatim(self):
        from ars.front.agent_terminal.session.session_log import SessionLog
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            log = EventLog(); events = []
            log.listeners.add(events.append)
            recorder = SessionLog(root / 'run', 1, log.emit)
            log.listeners.add(recorder.event)
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
            backend.recorder = recorder
            with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(root / 'client.jsonl'),
                                         'FAKE_CODEX_SERVER_LOG': str(root / 'server.jsonl'), 'FAKE_CODEX_LONG': '1'}):
                await backend.start()
            try:
                await backend.send('make hello.txt', PNG)
                for number in range(2):
                    request = await wait_for(events, lambda e, n=number: e['kind'] == 'approval_request' and e['id'] == f'codex-{100 + n}')
                    await backend.respond(request['id'], 'accept')
                await wait_for(events, lambda e: e['kind'] == 'done')
            finally:
                await backend.close()
                recorder.close()
            recorded = [json.loads(line) for line in (recorder.path / 'rpc.jsonl').read_text(encoding='utf-8').splitlines()]
            for direction, name in [('out', 'client'), ('in', 'server')]:
                expected = [json.loads(line) for line in (root / (name + '.jsonl')).read_text(encoding='utf-8').splitlines()]
                self.assertEqual([row['msg'] for row in recorded if row['dir'] == direction], expected)
            incoming = [row['msg'] for row in recorded if row['dir'] == 'in']
            command = next(msg['params']['item'] for msg in incoming if msg.get('method') == 'item/completed'
                           and msg['params']['item']['type'] == 'commandExecution')
            self.assertEqual(command['aggregatedOutput'], 'x' * 200000)
            user = next(msg['params']['item'] for msg in incoming if msg.get('method') == 'item/completed'
                        and msg['params']['item']['type'] == 'userMessage')
            self.assertEqual(user['content'][1]['url'], PNG)

    async def test_new_thread_starts_a_fresh_thread_with_new_instructions(self):
        # A tier 3 policy that changes the tool list moves the session to a fresh thread on the same app-server.
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            log = EventLog(); events = []
            log.listeners.add(events.append)

            async def yes(*args, **kwargs):
                return True
            ars = dict(url='http://127.0.0.1:9/agent/mcp', token_env='ARS_AGENT_MCP_TOKEN', token='t0ken', instructions='first rules',
                       preapprove=yes, shell=False, env={})
            with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit, ars=ars)
                await backend.start()
                try:
                    process = backend.proc.pid
                    await backend.new_thread('second rules')
                    self.assertEqual(backend.proc.pid, process)
                finally:
                    await backend.close()
            client = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
            starts = [m['params'] for m in client if m.get('method') == 'thread/start']
            self.assertEqual([s['developerInstructions'] for s in starts], ['first rules', 'second rules'])
            self.assertEqual(starts[1]['sandbox'], 'read-only'); self.assertFalse(starts[1]['config']['features.shell_tool'])
            idle = [e for e in events if e['kind'] == 'session' and e['state'] == 'idle']
            self.assertEqual([e.get('thread') for e in idle], [None, 'new'])

    async def test_turn_maps_to_unified_events(self):
        events, client, backend = await self.run_turn(['accept', 'decline'])
        kinds = [e['kind'] for e in events]
        self.assertEqual(events[0]['state'], 'starting'); self.assertEqual(events[1]['state'], 'idle')
        self.assertEqual(events[1]['info']['version'], '0.0.0-fake'); self.assertEqual(events[1]['info']['model'], 'fake-model')
        self.assertTrue(all(e['schema'] == SCHEMA for e in events))
        user = next(e for e in events if e['kind'] == 'message' and e['role'] == 'user')
        self.assertEqual(user['text'], 'make hello.txt'); self.assertNotIn('images', user)
        self.assertEqual([e['delta'] for e in events if e['kind'] == 'message' and e['role'] == 'assistant' and 'delta' in e], ['Hel', 'lo'])
        self.assertEqual(next(e for e in events if e.get('id') == 'm1' and e.get('final'))['text'], 'Hello')
        # Reasoning summaries stream like assistant messages, with role reasoning; summary parts are separated by newlines.
        reasoning = [e for e in events if e['kind'] == 'message' and e['role'] == 'reasoning']
        self.assertEqual([e['delta'] for e in reasoning if 'delta' in e], ['Think', 'ing', '\n', 'Done'])
        self.assertEqual([e['text'] for e in reasoning if e.get('final')], ['Thinking\nDone'])
        # Effort unset: turn/start carries no effort and the session reports the thread's (from the Codex config).
        self.assertEqual((events[1]['info']['effort'], events[1]['info']['reasoning_summary']), ('medium', 'auto'))
        command = [e for e in events if e['kind'] == 'approval_request' and e['action'] == 'command'][0]
        self.assertEqual((command['title'], command['cwd'], command['options']), ('echo hi', 'C:\\work', ['accept', 'accept_session', 'decline', 'cancel']))
        shell = [e for e in events if e['kind'] == 'tool_call' and e.get('final')][0]
        self.assertEqual((shell['tool'], shell['status'], shell['output'], shell['exit_code']), ('shell', 'completed', 'hi\n', 0))
        change = [e for e in events if e['kind'] == 'approval_request' and e['action'] == 'file_change'][0]
        self.assertEqual(change['changes'], [{'path': 'C:\\work\\hello.txt', 'kind': 'add', 'move_path': None, 'diff': 'hi\n'}])
        self.assertEqual([e['status'] for e in events if e['kind'] == 'file_change' and e.get('final')], ['declined'])
        resolved = [(e['id'], e['by'], e['decision']) for e in events if e['kind'] == 'approval_resolved']
        # The user answer comes first; the backend's later serverRequest/resolved for the same request is not repeated.
        self.assertEqual(resolved, [('codex-100', 'user', 'accept'), ('codex-101', 'user', 'decline')])
        self.assertEqual([e['code'] for e in events if e['kind'] == 'error'], ['UNSUPPORTED_REQUEST'])
        done = next(e for e in events if e['kind'] == 'done')
        self.assertEqual((done['turn'], done['status'], done['usage']), ('turn-1', 'completed', {'input': 120, 'cached_input': 100, 'output': 7}))
        self.assertEqual(kinds[-1], 'session'); self.assertEqual(events[-1]['state'], 'closed')
        self.assertEqual(events[-1]['info']['unknown'], {'future/unknownThing': 1, 'request item/tool/requestUserInput': 1, 'item futureItem': 2})
        # Client side of the protocol, in order.
        self.assertEqual([m.get('method') for m in client if 'method' in m], ['initialize', 'initialized', 'thread/start', 'turn/start'])
        turn_start = next(m for m in client if m.get('method') == 'turn/start')['params']
        self.assertEqual(turn_start['input'], [{'type': 'text', 'text': 'make hello.txt', 'text_elements': []}])
        self.assertEqual(turn_start['summary'], 'auto'); self.assertNotIn('effort', turn_start)
        start = next(m for m in client if m.get('method') == 'thread/start')['params']
        # Model unset: the thread starts with the Codex config's model, and every turn names that model.
        self.assertNotIn('model', start); self.assertEqual(turn_start['model'], 'fake-model')
        self.assertEqual((start['sandbox'], start['approvalPolicy'], start['ephemeral']), ('workspace-write', 'untrusted', True))
        answers = [m for m in client if 'method' not in m]
        self.assertEqual([(m['id'], m.get('result', {}).get('decision')) for m in answers], [(100, 'accept'), (101, 'decline'), (102, None)])
        self.assertEqual(answers[2]['error']['code'], -32601)
        self.assertIsNotNone(backend.proc.returncode)

    async def test_open_tool_calls_end_abandoned_with_their_turn(self):
        """A tool item Codex started and never completed gets a final abandoned tool_call before the turn's done."""
        events = []
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], lambda kind, **fields: events.append((kind, fields)))
        call = {'type': 'mcpToolCall', 'id': 'c1', 'server': 'ars', 'tool': 'ars_step', 'arguments': {'steps': 5}, 'status': 'inProgress'}
        backend._notification('item/started', {'item': call})
        backend._notification('item/started', {'item': {'type': 'agentMessage', 'id': 'm1', 'text': ''}})
        backend._notification('turn/completed', {'turn': {'id': 'turn-1', 'status': 'interrupted'}})
        self.assertEqual([(kind, fields.get('status')) for kind, fields in events[1:3]], [('tool_call', 'abandoned'), ('done', 'interrupted')])
        self.assertEqual(events[1][1], dict(id='c1', tool='ars/ars_step', title='{"steps": 5}', status='abandoned', output=None, final=True))
        self.assertNotIn('c1', backend.items)

    async def test_effort_and_summary_are_sent_with_every_turn(self):
        environ = {'ARS_AGENT_TERMINAL_EFFORT': 'high', 'ARS_AGENT_TERMINAL_REASONING_SUMMARY': 'detailed'}
        events, client, _ = await self.run_turn(['accept', 'accept'], environ=environ)
        turn_start = next(m for m in client if m.get('method') == 'turn/start')['params']
        self.assertEqual((turn_start['effort'], turn_start['summary']), ('high', 'detailed'))
        self.assertNotIn('effort', next(m for m in client if m.get('method') == 'thread/start')['params'])
        self.assertEqual((events[1]['info']['effort'], events[1]['info']['reasoning_summary']), ('high', 'detailed'))

    async def test_model_from_the_environment(self):
        events, client, backend = await self.run_turn(['accept', 'accept'], environ={'ARS_AGENT_TERMINAL_MODEL': 'fake-mini'})
        self.assertEqual(next(m for m in client if m.get('method') == 'thread/start')['params']['model'], 'fake-mini')
        self.assertEqual(next(m for m in client if m.get('method') == 'turn/start')['params']['model'], 'fake-mini')
        self.assertEqual((events[1]['info']['model'], backend.model), ('fake-mini', 'fake-mini'))

    async def test_model_change_applies_from_the_next_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            log = EventLog(); events = []
            log.listeners.add(events.append)
            with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
                with self.assertRaises(RuntimeError):
                    await backend.set_model('fake-mini')
                await backend.start()
            try:
                listed = await backend.models()
                await backend.set_model('fake-mini')
                changed = events[-1]
                await backend.send('hi')
                for number in range(2):
                    request = await wait_for(events, lambda e, n=number: e['kind'] == 'approval_request' and e['id'] == f'codex-{100 + n}')
                    await backend.respond(request['id'], 'decline')
                await wait_for(events, lambda e: e['kind'] == 'done')
            finally:
                await backend.close()
            client = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
        # Both model/list pages, then the config's model; the panel gets ids, labels and efforts, never raw Codex rows.
        self.assertEqual([m['id'] for m in listed['models']], ['fake-model', 'fake-mini'])
        self.assertEqual(listed['models'][0], {'id': 'fake-model', 'label': 'Fake Model', 'description': 'The default one.', 'default': True,
                                               'default_effort': 'low', 'efforts': ['low', 'high']})
        self.assertEqual(listed['config_model'], 'fake-model')
        # The change is a session event with the new model (the shown info line follows it) and goes with the next turn.
        self.assertEqual((changed['kind'], changed['state'], changed['info']['model']), ('session', 'idle', 'fake-mini'))
        self.assertEqual(changed['info']['version'], '0.0.0-fake')
        self.assertNotIn('model', next(m for m in client if m.get('method') == 'thread/start')['params'])
        self.assertEqual(next(m for m in client if m.get('method') == 'turn/start')['params']['model'], 'fake-mini')

    async def test_model_list_without_a_session(self):
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / 'client.jsonl'
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            with patch.dict(os.environ, {'FAKE_CODEX_LOG': str(log_path)}):
                listed = await CodexAppServer.list_models(config, [sys.executable, str(FAKE)])
            client = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual([m['id'] for m in listed['models']], ['fake-model', 'fake-mini'])
        # No thread is started, so the Codex sandbox is never used by the list read.
        self.assertEqual([m.get('method') for m in client], ['initialize', 'initialized', 'model/list', 'model/list', 'config/read'])
        self.assertEqual(client[3]['params'], {'cursor': 'page-2'})

    async def test_session_decision_and_view_image(self):
        events, client, _ = await self.run_turn(['accept_session', 'accept'], image=JPEG)
        self.assertEqual(next(m for m in client if m.get('method') == 'turn/start')['params']['input'][1], {'type': 'image', 'url': JPEG})
        user = next(e for e in events if e['kind'] == 'message' and e['role'] == 'user')
        # The image is counted, never copied into the event log.
        self.assertEqual(user['images'], 1); self.assertNotIn(JPEG, json.dumps(events))
        self.assertEqual([m['result']['decision'] for m in client if 'result' in m], ['acceptForSession', 'accept'])
        self.assertEqual([e['status'] for e in events if e['kind'] == 'file_change' and e.get('final')], ['completed'])

    async def test_conditional_interrupt_natural_done_keeps_real_backend_thread(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        with tempfile.TemporaryDirectory() as folder:
            config=read_config({'ARS_AGENT_TERMINAL':'1','ARS_AGENT_TERMINAL_CWD':folder})
            with patch.object(CodexAppServer,'locate',classmethod(fake_locate)), patch.dict(os.environ,{'FAKE_CODEX_INTERRUPT_DONE':'1','FAKE_CODEX_STEER':'accepted'}):
                service=AgentTerminalService(config,{})
                events=[]
                service.log.listeners.add(events.append)
                number=await service.start('codex')
                await wait_for(events,lambda e:e['kind']=='session' and e['state']=='idle')
            backend=service.sessions[number].backend
            thread=backend.thread
            try:
                await service.send('build',session=number)
                await wait_for(events,lambda e:e['kind']=='approval_request' and e['id']=='codex-100')
                async def finish_during_step_interrupt(session):
                    for n in range(2):
                        await wait_for(events,lambda e,n=n:e['kind']=='approval_request' and e['id']==f'codex-{100+n}')
                        await backend.respond(f'codex-{100+n}','decline')
                    await wait_for(events,lambda e:e['kind']=='done')
                service.step_interrupt=finish_during_step_interrupt
                await service.interrupt(number,if_running=True)
                self.assertIsNone(backend.turn)
                self.assertFalse(backend.closing)
                self.assertEqual(backend.thread,thread)
                service.step_interrupt=None
                events.clear()
                await service.send('trial',session=number)
                await wait_for(events,lambda e:e['kind']=='approval_request')
                await service.interrupt(number,if_running=True)
                await wait_for(events,lambda e:e['kind']=='done' and e['status']=='interrupted')
                self.assertIsNone(backend.turn)
                self.assertEqual(backend.thread,thread)
                from unittest.mock import AsyncMock
                backend.turn='active'
                with patch.object(backend,'interrupt',AsyncMock(side_effect=RuntimeError('transport failed'))):
                    with self.assertRaisesRegex(RuntimeError,'transport failed'):
                        await service.interrupt(number,if_running=True)
            finally:await service.close()

    async def test_steer_rpc_and_queue_outcomes(self):
        from ars.front.agent_terminal.session.service import AgentTerminalService
        for outcome in ('accepted', 'mismatch', 'inactive', 'review', 'invalid'):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as folder:
                log_path = Path(folder) / 'client.jsonl'
                config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
                with patch.object(CodexAppServer, 'locate', classmethod(fake_locate)), patch.dict(os.environ,
                        {'FAKE_CODEX_LOG': str(log_path), 'FAKE_CODEX_STEER': outcome}):
                    service = AgentTerminalService(config, {})
                    events = []
                    service.log.listeners.add(events.append)
                    number = await service.start('codex')
                    await wait_for(events, lambda e: e['kind'] == 'session' and e['state'] == 'idle')
                backend = service.sessions[number].backend
                try:
                    await service.send('first', session=number)
                    await wait_for(events, lambda e: e['kind'] == 'approval_request' and e['id'] == 'codex-100')
                    turn = backend.turn
                    if outcome == 'invalid':
                        with self.assertRaisesRegex(RuntimeError, 'input too large'):
                            await service.send('extra', PNG, number, client_id='steer-1')
                    else:
                        result = await service.send('extra', PNG, number, client_id='steer-1')
                        self.assertIn(result['state'], ('accepted', 'committed') if outcome == 'accepted' else ('queued',))
                    self.assertIn('codex-100', backend.approvals)
                    self.assertEqual(backend.turn, turn)
                    queued = outcome in {'mismatch', 'inactive', 'review'}
                    self.assertEqual(bool(service.sessions[number].queued), queued)
                    if queued:
                        await service.send('later', JPEG, number, origin='teacher', origin_session=9, client_id='steer-2')
                    for n in range(2):
                        await wait_for(events, lambda e, n=n: e['kind'] == 'approval_request' and e['id'] == f'codex-{100+n}')
                        await backend.respond(f'codex-{100+n}', 'decline')
                    await wait_for(events, lambda e: e['kind'] == 'done')
                    if queued:
                        await wait_for(events, lambda e: e['kind'] == 'input' and e.get('client_id') == 'steer-2' and e['state'] == 'committed')
                    elif outcome == 'accepted':
                        await wait_for(events, lambda e: e['kind'] == 'input' and e.get('client_id') == 'steer-1' and e['state'] == 'committed')
                    else:
                        self.assertTrue(any(e['kind'] == 'input' and e['state'] == 'rejected' for e in events))
                finally:
                    await service.close()
                client = [json.loads(line) for line in log_path.read_text().splitlines()]
                starts = [m for m in client if m.get('method') == 'turn/start']
                steers = [m for m in client if m.get('method') == 'turn/steer']
                self.assertEqual(len(steers), 1)
                self.assertEqual(steers[0]['params'], {'threadId': 'thr-1', 'expectedTurnId': turn,
                    'clientUserMessageId': 'steer-1', 'input': [{'type': 'text', 'text': 'extra', 'text_elements': []}, {'type': 'image', 'url': PNG}]})
                self.assertEqual(len(starts), 2 if queued else 1)
                if queued:
                    content = starts[1]['params']['input']
                    self.assertEqual(content[0]['text'], '[origin=user, session=None]\nextra\n\n[origin=teacher, session=9]\nlater')
                    self.assertEqual([part['url'] for part in content[1:]], [PNG, JPEG])

    async def test_backend_exit_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            log = EventLog(); events = []
            log.listeners.add(events.append)
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
            await backend.start()
            try:
                backend.proc.stdin.close()
                await wait_for(events, lambda e: e['kind'] == 'session' and e['state'] == 'failed')
                self.assertEqual([e['code'] for e in events if e['kind'] == 'error'], ['BACKEND_EXITED'])
            finally:
                await backend.close()

    @unittest.skipIf(os.name == 'nt', 'Windows drops the Git folders instead (test_agent_tiers test_cli_path_has_no_git)')
    async def test_cli_path_keeps_base_tools_and_hides_git(self):
        # POSIX: git shares /usr/bin with ls and the other base tools, so that folder stays on the CLI's PATH and `git`
        # finds a shim that fails like a missing command (exit 127).
        with tempfile.TemporaryDirectory() as folder:
            tools = Path(folder) / 'bin'
            tools.mkdir()
            for name in ('git', 'ls'):
                (tools / name).write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
                (tools / name).chmod(0o755)
            config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            seen = {}

            async def spawn(*argv, env, **options):
                seen.update(env)
                raise ConnectionAbortedError
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], lambda *a, **k: None)
            with patch.dict(os.environ, {'PATH': str(tools), 'LOCALAPPDATA': folder}), \
                    patch('ars.front.agent_terminal.backend.codex.asyncio.create_subprocess_exec', spawn):
                with self.assertRaises(ConnectionAbortedError):
                    await backend._open()
            self.assertEqual(shutil.which('ls', path=seen['PATH']), str(tools / 'ls'))
            git = shutil.which('git', path=seen['PATH'])
            self.assertNotIn(git, (None, str(tools / 'git')))
            self.assertEqual(subprocess.run([git, 'status'], capture_output=True).returncode, 127)

    async def api_session(self, folder, account=True, **environ):
        """A panel session on an unreachable api (fake), with a 0.3 s fallback window: (backend, events, client log)."""
        root, key = Path(folder), 'sk-test-0123456789'
        (root / 'api.key').write_text(key, encoding='utf-8')
        (root / 'api.json').write_text(json.dumps(dict(base_url='https://api.example.test/v1', wire_api='responses',
                                                       key_file=str(root / "api.key"), account_fallback=account)), encoding='utf-8')
        (root / 'ws').mkdir()
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(root / 'ws'),
                              'ARS_AGENT_TERMINAL_CODEX_BACKEND': 'api', 'ARS_AGENT_TERMINAL_CODEX_API_FALLBACK_S': '0.3'})
        log = EventLog(); events = []
        log.listeners.add(events.append)
        with patch.dict(os.environ, {'ARS_CODEX_API': str(root / 'api.json'), 'FAKE_CODEX_API_DOWN': '1',
                                     'FAKE_CODEX_LOG': str(root / 'client.jsonl'), **environ}):
            backend = CodexAppServer(config, [sys.executable, str(FAKE)], log.emit)
            await backend.start()
            await backend.send('hi')
        return backend, events, root / 'client.jsonl', key

    async def test_api_failures_switch_the_session_to_the_account(self):
        with tempfile.TemporaryDirectory() as folder:
            backend, events, client, key = await self.api_session(folder)
            try:
                with patch.dict(os.environ, {'FAKE_CODEX_API_DOWN': '1', 'FAKE_CODEX_LOG': str(client)}):
                    switched = await wait_for(events, lambda e: e.get('code') == 'API_FALLBACK')
                    await wait_for(events, lambda e: e['kind'] == 'session' and e.get('thread') == 'new')
                diagnostics = backend.diagnostics()
            finally:
                await backend.close()
            launches = [row['argv'] for row in map(json.loads, client.read_text(encoding='utf-8').splitlines()) if 'argv' in row]
        self.assertEqual(['model_provider="ars_api"' in argv for argv in launches], [True, False])
        self.assertEqual((switched['switch']['to'], switched['transport']), ('account', True))
        done = next(e for e in events if e['kind'] == 'done')
        self.assertEqual((done['status'], done['transport']), ('failed', True))
        self.assertEqual((backend.codex_backend.name, diagnostics['backend_switches']), ('account', [switched['switch']]))
        self.assertNotIn(key, json.dumps([events, diagnostics]))

    async def test_without_an_account_the_api_turn_is_interrupted(self):
        with tempfile.TemporaryDirectory() as folder:
            backend, events, client, _ = await self.api_session(folder, account=False, FAKE_CODEX_INTERRUPT_DONE='1')
            try:
                gave_up = await wait_for(events, lambda e: e.get('code') == 'API_UNAVAILABLE')
                done = await wait_for(events, lambda e: e['kind'] == 'done')
            finally:
                await backend.close()
            launches = [row for row in map(json.loads, client.read_text(encoding='utf-8').splitlines()) if 'argv' in row]
        self.assertEqual((gave_up['switch']['to'], gave_up['transport'], done['status']), ('none', False, 'interrupted'))
        self.assertEqual((len(launches), backend.codex_backend.name), (1, 'api'))

    def test_codex_backend_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            base = {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}
            config = read_config(base)
            self.assertEqual((config.codex_backend, config.codex_api_fallback_s), ('account', 300))
            for key, value in [('ARS_AGENT_TERMINAL_CODEX_BACKEND', 'relay'), ('ARS_AGENT_TERMINAL_CODEX_API_FALLBACK_S', 'soon'),
                               ('ARS_AGENT_TERMINAL_CODEX_API_FALLBACK_S', '-1')]:
                with self.assertRaises(ValueError):
                    read_config({**base, key: value})


class EditorRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_switch_off_registers_nothing(self):
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.editor.server import create_app
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'ARS_AGENT_TERMINAL': ''}):
            app = create_app(folder, Startup())
            self.assertFalse([r for r in app.router.resources() if (r.canonical or '').startswith('/agent')])
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                self.assertEqual((await client.get('/agent/status')).status, 404)

    async def test_invalid_switch_refuses_startup(self):
        from ars.front.editor.server import create_app
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'ARS_AGENT_TERMINAL': 'yes'}):
            with self.assertRaises(ValueError):
                create_app(folder, Startup())

    async def test_status_and_socket_session(self):
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.editor.server import create_app
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(os.environ, {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}), \
                patch.object(CodexAppServer, 'locate', classmethod(fake_locate)):
            async with TestClient(TestServer(create_app(folder, Startup()), host='127.0.0.1')) as client:
                status = await (await client.get('/agent/status')).json()
                self.assertEqual(status['schema'], 'ars.agent-terminal-status.v1')
                self.assertEqual(status['backends'][0], {'name': 'codex', 'label': 'Codex CLI', 'available': True, 'reason': None, 'images': True})
                self.assertEqual([b['name'] for b in status['backends']], ['codex', 'agy'])
                self.assertEqual(status['policy'], {'cwd': str(Path(folder).resolve()), 'sandbox': 'workspace-write', 'approval': 'untrusted',
                                                    'ars_tools': True, 'effort': None, 'reasoning_summary': 'auto', 'model': None,
                                                    'tier': 1, 'max_sessions': 2})
                self.assertIsNone(status['session'])
                self.assertEqual((await client.get('/agent/status', headers={'Origin': 'https://other.invalid'})).status, 403)
                ws = await client.ws_connect('/agent/ws')
                events = []
                async def receive_until(predicate):
                    while True:
                        message = await asyncio.wait_for(ws.receive_json(), 20)
                        if message['type'] == 'event':
                            events.append(message['event'])
                        if predicate(message):
                            return message
                try:
                    snapshot = await ws.receive_json()
                    self.assertEqual((snapshot['type'], snapshot['events']), ('snapshot', []))
                    for bad in [{'type': 'send', 'id': 1}, {'type': 'send', 'text': '  ', 'id': 2}, {'type': 'shell', 'id': 3}, [1],
                                {'type': 'send', 'text': 'look', 'image': 'data:image/png;base64,AAAA', 'id': 4},
                                {'type': 'start', 'backend': 'codex', 'image': PNG, 'id': 5}]:
                        await ws.send_json(bad)
                        reply = await receive_until(lambda m: m['type'] == 'reply')
                        self.assertFalse(reply['ok'])
                    await ws.send_json({'type': 'send', 'text': 'hi', 'id': 4})
                    self.assertIn('no agent session', (await receive_until(lambda m: m['type'] == 'reply'))['error'])
                    # The model list of the installed CLI, before any session (a short-lived app-server), then cached.
                    await ws.send_json({'type': 'models', 'id': 'm1'})
                    listed = await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 'm1')
                    self.assertEqual(([m['id'] for m in listed['models']], listed['config_model'], listed['default_model']),
                                     (['fake-model', 'fake-mini'], 'fake-model', None))
                    await ws.send_json({'type': 'models', 'id': 'm2'})
                    self.assertEqual((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 'm2'))['t'], listed['t'])
                    for bad in [{'type': 'start', 'backend': 'codex', 'model': 'no spaces please', 'id': 'b1'},
                                {'type': 'start', 'backend': 'codex', 'model': 5, 'id': 'b2'},
                                {'type': 'model', 'model': 'fake-mini', 'id': 'b3'}]:
                        await ws.send_json(bad)
                        self.assertFalse((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == bad['id']))['ok'])
                    await ws.send_json({'type': 'start', 'backend': 'codex', 'id': 5,
                                        'agent_env': {'ARS_TEST_AGENT_ONLY': 'socket-child'}})
                    self.assertEqual((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 5))['session'], 1)
                    starting = next(e for e in events if e['kind'] == 'session' and e['state'] == 'starting')
                    self.assertEqual(starting['agent_env_names'], ['ARS_TEST_AGENT_ONLY'])
                    self.assertNotIn('socket-child', json.dumps(events))
                    # A second session may run next to it (MAX_SESSIONS = 2), with its own model; a third is refused.
                    await ws.send_json({'type': 'start', 'backend': 'codex', 'tier': 2, 'model': 'fake-mini', 'id': 6})
                    self.assertEqual((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 6))['session'], 2)
                    started = await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] == 'session'
                                                  and m['event']['session'] == 2 and m['event']['state'] == 'idle')
                    self.assertEqual(started['event']['info']['model'], 'fake-mini')
                    status = await (await client.get('/agent/status')).json()
                    self.assertEqual([(s['number'], s['model']) for s in status['sessions']], [(1, None), (2, 'fake-mini')])
                    # A running session's model changes from its next turn; only a model id is accepted, and only here.
                    await ws.send_json({'type': 'model', 'model': None, 'session': 1, 'id': 'b4'})
                    self.assertFalse((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 'b4'))['ok'])
                    await ws.send_json({'type': 'model', 'model': 'fake-mini', 'session': 1, 'id': 'm3'})
                    self.assertTrue((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 'm3'))['ok'])
                    status = await (await client.get('/agent/status')).json()
                    self.assertEqual([(s['number'], s['model']) for s in status['sessions']], [(1, 'fake-mini'), (2, 'fake-mini')])
                    await asyncio.sleep(1.1)  # stay under the socket's 20 requests per second
                    await ws.send_json({'type': 'start', 'backend': 'codex', 'id': 8})
                    self.assertIn('already running', (await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 8))['error'])
                    # With two sessions a request names its session.
                    await ws.send_json({'type': 'send', 'text': 'hi', 'id': 9})
                    self.assertIn('name the session', (await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 9))['error'])
                    await ws.send_json({'type': 'send', 'text': 'make hello.txt', 'image': PNG, 'session': 1, 'id': 7})
                    for number in range(2):
                        request = (await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] == 'approval_request'))['event']
                        self.assertEqual(request['session'], 1)
                        await ws.send_json({'type': 'approval', 'approval': request['id'], 'decision': 'reject', 'session': 1, 'id': 10 + number})
                        self.assertFalse((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 10 + number))['ok'])
                        await ws.send_json({'type': 'approval', 'approval': request['id'], 'decision': 'decline', 'session': 1, 'id': 20 + number})
                        self.assertTrue((await receive_until(lambda m: m['type'] == 'reply' and m['id'] == 20 + number))['ok'])
                    await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] == 'done')
                    self.assertEqual([e.get('images') for e in events if e['kind'] == 'message' and e['role'] == 'user'], [1])

                    # A second page (or a reload) gets the history so far as a snapshot.
                    late = await client.ws_connect('/agent/ws')
                    replay = await late.receive_json()
                    self.assertEqual([(s['number'], s['state'], s['tier']) for s in replay['status']['sessions']], [(1, 'idle', 1), (2, 'idle', 2)])
                    self.assertIn('done', [e['kind'] for e in replay['events']])
                    await late.close()
                    for number in (1, 2):
                        await ws.send_json({'type': 'stop', 'session': number, 'id': 30 + number})
                        await receive_until(lambda m: m['type'] == 'event' and m['event']['kind'] == 'session'
                                            and m['event']['state'] == 'closed' and m['event']['session'] == number)
                finally:
                    await ws.close()
            self.assertEqual(sorted({e['session'] for e in events}), [1, 2])
            self.assertEqual({e['tier'] for e in events if e['kind'] == 'session' and e['session'] == 2}, {2})


    async def test_vision_messages_on_the_socket(self):
        """The page's camera report and capture answers are silent when valid and refused when malformed."""
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.editor.server import create_app
        camera = dict(perspective=True, position=[1, -1, 1], target=[0, 0, 0], up=[0, 0, 1], fov=45, width=800, height=400)
        with tempfile.TemporaryDirectory() as folder, \
                patch.dict(os.environ, {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder}), \
                patch.object(CodexAppServer, 'locate', classmethod(fake_locate)):
            async with TestClient(TestServer(create_app(folder, Startup()), host='127.0.0.1')) as client:
                ws = await client.ws_connect('/agent/ws')
                try:
                    self.assertEqual((await ws.receive_json())['type'], 'snapshot')
                    await ws.send_json({'type': 'view', 'camera': camera, 'visible': True})
                    await ws.send_json({'type': 'view', 'camera': dict(camera, position=[1, 2]), 'id': 'bad-camera'})
                    reply = await asyncio.wait_for(ws.receive_json(), 10)
                    self.assertEqual((reply['id'], reply['ok']), ('bad-camera', False))   # the valid report got no reply
                    await ws.send_json({'type': 'capture_result', 'capture': 'view-9', 'image': JPEG, 'id': 'unknown'})
                    reply = await asyncio.wait_for(ws.receive_json(), 10)
                    self.assertEqual((reply['id'], reply['ok']), ('unknown', False))
                    await ws.send_json({'type': 'capture_result', 'capture': 'view-9', 'image': 'data:image/jpeg;base64,AAAA', 'id': 'bad-image'})
                    self.assertIn('image', (await asyncio.wait_for(ws.receive_json(), 10))['error'])
                    await ws.send_json({'type': 'view', 'camera': camera, 'zoom': 2, 'id': 'extra'})
                    self.assertEqual((await asyncio.wait_for(ws.receive_json(), 10))['error'], 'invalid agent request')
                finally:
                    await ws.close()

    async def test_panel_reads_a_kept_tool_image_by_its_event_digest(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.agent_terminal.backend.codex_items import without_images
        from ars.front.agent_terminal.session.routes import attach
        from ars.front.agent_terminal.session.service import Session
        data = JPEG.partition(',')[2]
        with tempfile.TemporaryDirectory() as folder:
            app = web.Application()
            service = attach(app, {'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': folder})
            service.sessions[1] = Session(1, None)
            service._keep_image(service.sessions[1], 'ars_view_render', 'image/jpeg', data)
            digest = without_images({'type': 'image', 'data': data, 'mimeType': 'image/jpeg'})['digest']
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                found = await client.get(f'/agent/image/1/{digest}')
                self.assertEqual((found.status, found.content_type, await found.read()), (200, 'image/jpeg', base64.b64decode(data)))
                for path in (f'/agent/image/2/{digest}', '/agent/image/1/0000', f'/agent/image/x/{digest}'):
                    self.assertEqual((await client.get(path)).status, 404)


class ModelChoiceIsUserOnlyTests(unittest.TestCase):
    def test_no_agent_tool_reads_or_sets_the_model(self):
        # The model is chosen in the panel (WS `start.model` / `model`), never through an ARS tool of any tier.
        import inspect
        from ars.front.agent_terminal.tools import core as tools
        for name, spec in tools.TOOLS.items():
            self.assertNotIn('model', (spec.schema or {}).get('properties') or {}, name)
        self.assertNotIn('set_model', inspect.getsource(tools))


class HostSessionTests(unittest.TestCase):
    """Windows deny ACEs are host-wide: one deny set at a time; removed when its last session closes or after a crash."""

    def test_deny_sets_do_not_mix_and_aces_are_removed(self):
        from ars.front.agent_terminal.backend import deny_read
        root = Path(tempfile.mkdtemp(prefix='host-sessions-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(__import__('shutil').rmtree, root, True)
        tree, removed = root / 'tree', []
        tree.mkdir()
        with patch.object(deny_read, 'HOST_WIDE', True), patch.object(deny_read, 'state_dir', return_value=root / 'state'), \
                patch.object(deny_read, 'remove_ace', removed.append):
            b0, twin = deny_read.HostSession([tree]).open(), deny_read.HostSession([tree]).open()
            with self.assertRaisesRegex(RuntimeError, 'different deny sets'):
                deny_read.HostSession([]).open()
            b0.close()
            self.assertEqual(removed, [])  # the twin still denies it
            twin.close()
            self.assertEqual(removed, [str(tree)])
            (root / 'state/1-dead.json').write_text(json.dumps(dict(pid=1, deny_read=[str(tree)])), encoding='utf-8')
            deny_read.HostSession([]).open().close()  # a crashed session's ACEs go when the next session starts
        self.assertEqual(removed, [str(tree)] * 2)
        self.assertEqual(list((root / 'state').glob('*.json')), [])


if __name__ == '__main__':
    unittest.main()
