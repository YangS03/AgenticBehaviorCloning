"""Real TCP/WS: the editor pushes each worker publish at once and never waits behind a running command."""
import asyncio, contextlib, io, json, queue, socketserver, statistics, threading, time, unittest
from pathlib import Path
from unittest import mock
import aiohttp
from aiohttp import web
from ars.front.editor import server as editor_server
from ars.front.editor.server import AttachedStartup, create_app
from ars.app.runtime.session.bus import SimBus
from ars.app.runtime.session.worker import _display_result


VIEW = dict(schema='ars.render-view.v1', enabled=True, seq=1, renderer='nyx_fast', width=8, height=6,
            intrinsics=dict(fx=10., fy=10., cx=4., cy=3.), world_from_optical=[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
            quality=80, fps_cap=30)


class Peer(socketserver.StreamRequestHandler):
    # The worker protocol slice the editor uses; `display` is the real worker implementation on a real SimBus.
    def send(self, v): self.wfile.write(json.dumps(v).encode() + b'\n'); self.wfile.flush()
    def handle(self):
        try:
            json.loads(self.rfile.readline()); self.send({'status': 'CONNECTED', 'client_id': 'c'})
            while raw := self.rfile.readline():
                v = json.loads(raw); kind = v['kind']
                if self.server.frozen is not None and self.server.preparing.is_set(): self.server.frozen.wait(10); return
                if kind == 'view': result = {'status': 'ACCEPTED'}
                elif kind == 'frame':
                    result = {'status': 'PREPARING', 'renderer': 'nyx_fast', 'stage': 'startup', 'elapsed_s': 0.}
                    self.server.preparing.set()
                elif kind == 'manifest': result = {'status': 'READY', 'data': {}}
                elif kind == 'display' and self.server.legacy:
                    self.server.displays.append(time.perf_counter())
                    result = ({'status': 'REJECTED', 'error': 'payload required only by view/frame'} if 'payload' in v
                              else {'status': 'READY', 'data': self.server.bus.snapshot})
                elif kind == 'display': result = _display_result(self.server.bus, v.get('payload'))
                elif kind == 'command' and v['command']['name'] == 'step':
                    self.server.entered.set(); self.server.release.wait(10)
                    result = {'status': 'APPLIED', 'request_id': v['command']['request_id']}
                elif kind == 'command':
                    # Like the worker, a dispatched command publishes once even while paused (same step, new content).
                    self.server.history += 1
                    self.server.owner.publish(0, v['command']['name'], history_version=self.server.history)
                    result = {'status': 'APPLIED', 'request_id': v['command']['request_id']}
                else: result = {'status': 'ACQUIRED'}
                self.send({'id': v['id'], 'session_id': 's', 'result': result})
        except (OSError, ValueError): pass


class Owner:
    # SimBus.publish must stay on one owner thread, as in the worker loop.
    def __init__(self, bus):
        self.bus = bus; self.jobs = queue.Queue(); self.sent = {}
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        while (state := self.jobs.get()) is not None:
            self.sent[state['marker']] = time.perf_counter(); self.bus.publish(state)
    def publish(self, step, marker, **extra):
        self.jobs.put({'generation': 0, 'step': step, 'marker': marker, **extra})


class StatePush(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Peer)
        self.server.daemon_threads = True; self.server.bus = SimBus(); self.server.entered = threading.Event(); self.server.release = threading.Event()
        self.server.legacy = False; self.server.displays = []; self.server.history = 0
        self.server.frozen = None; self.server.preparing = threading.Event()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.owner = self.server.owner = Owner(self.server.bus); self.owner.publish(0, 'start')
        access = {'schema': 'ars.worker-access.v1', 'host': '127.0.0.1', 'port': self.server.server_address[1], 'session_id': 's', 'token': 't'}
        self.runner = web.AppRunner(create_app(Path('.'), AttachedStartup(access, 's')))
        await self.runner.setup(); site = web.TCPSite(self.runner, '127.0.0.1', 0); await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.release.set(); self.owner.jobs.put(None)
        await self.runner.cleanup(); await asyncio.to_thread(self.server.shutdown); self.server.server_close()

    async def next_state(self, ws, timeout=5):
        async with asyncio.timeout(timeout):
            while True:
                value = json.loads((await ws.receive()).data)
                if value['type'] == 'state': return time.perf_counter(), value['state']

    async def connect(self, http):
        ws = await http.ws_connect(f'http://127.0.0.1:{self.port}/ws')
        await ws.send_json({'schema': 'ars.editor-hello.v2'})
        self.assertEqual((await ws.receive_json())['type'], 'startup'); self.assertEqual((await ws.receive_json())['type'], 'hello')
        return ws

    async def test_each_publish_is_pushed_at_once(self):
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            self.assertEqual((await self.next_state(ws))[1]['marker'], 'start')
            latencies = []
            for step in range(1, 41):
                self.owner.publish(step, f's{step}')
                received, state = await self.next_state(ws)
                self.assertEqual(state['marker'], f's{step}')
                latencies.append(received - self.owner.sent[state['marker']])
                await asyncio.sleep(.01)
            # The old transport polled every 100 ms; a push arrives within a few ms on loopback.
            self.assertLess(statistics.median(latencies), .03, latencies)

    async def test_state_is_pushed_while_a_command_is_running(self):
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            await self.next_state(ws)
            await ws.send_json({'schema': 'ars.editor-request.v1', 'id': 'e', 'session_id': 's', 'kind': 'command',
                'command': {'schema': 'ars.command.v1', 'request_id': 'b', 'generation': 0, 'name': 'step', 'payload': {'count': 1}}})
            self.assertTrue(await asyncio.to_thread(self.server.entered.wait, 5))
            self.owner.publish(1, 'during-command')
            self.assertEqual((await self.next_state(ws, timeout=2))[1]['marker'], 'during-command')
            self.server.release.set()
            async with asyncio.timeout(5):
                while (value := json.loads((await ws.receive()).data))['type'] != 'result': pass
            self.assertEqual(value['result']['status'], 'APPLIED')

    async def test_paused_changes_are_pushed_and_identical_publishes_are_not_resent(self):
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            await self.next_state(ws)
            # Same step, new content (e.g. a command while paused): pushed. Same content again: skipped.
            self.owner.publish(0, 'paused', history_version=1)
            self.assertEqual((await self.next_state(ws))[1]['history_version'], 1)
            self.owner.publish(0, 'paused', history_version=1)
            with self.assertRaises(TimeoutError): await self.next_state(ws, timeout=.5)
            self.owner.publish(0, 'after', history_version=2)
            state = (await self.next_state(ws))[1]
            self.assertEqual((state['marker'], state['history_version']), ('after', 2))

    async def test_a_command_while_paused_is_pushed(self):
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            await self.next_state(ws)
            await ws.send_json({'schema': 'ars.editor-request.v1', 'id': 'e', 'session_id': 's', 'kind': 'command',
                'command': {'schema': 'ars.command.v1', 'request_id': 'n', 'generation': 0, 'name': 'pause', 'payload': {}}})
            state = (await self.next_state(ws, timeout=2))[1]
            self.assertEqual((state['marker'], state['step'], state['history_version']), ('pause', 0, 1))

    async def test_a_worker_without_the_long_poll_falls_back_to_polling(self):
        self.server.legacy = True
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            self.assertEqual((await self.next_state(ws))[1]['marker'], 'start')
            self.owner.publish(1, 'polled')
            self.assertEqual((await self.next_state(ws, timeout=2))[1]['marker'], 'polled')
            await asyncio.sleep(.5)
            self.assertFalse(ws.closed)
        polls = self.server.displays[1:]  # the first display is the rejected long-poll
        gaps = [b - a for a, b in zip(polls, polls[1:])]
        self.assertGreater(len(gaps), 3)
        self.assertGreaterEqual(statistics.median(gaps), .08, 'the fallback keeps the old 100 ms poll, not a busy loop')

    async def test_a_silent_worker_is_reported_before_the_page_is_closed(self):
        # A frozen worker (every thread stuck) used to end the page after 35 s without a word.
        self.server.frozen = threading.Event(); self.addCleanup(self.server.frozen.set)
        stderr = io.StringIO()
        with mock.patch.multiple(editor_server, STATE_WAIT_S=.2, STATE_SILENT_S=.8), contextlib.redirect_stderr(stderr):
            async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
                await ws.send_json({'schema': 'ars.editor-request.v1', 'id': 'v', 'session_id': 's', 'kind': 'view', 'view': VIEW})
                messages = []
                async with asyncio.timeout(10):
                    while (message := await ws.receive()).type == aiohttp.WSMsgType.TEXT:
                        messages.append(json.loads(message.data))
        self.assertEqual(ws.close_code, 1011)
        error = [m for m in messages if m['type'] == 'error'][-1]
        self.assertEqual((error['status'], error['renderer'], error['stage'], error['silent_s']), ('WORKER_SILENT', 'nyx_fast', 'startup', 1.))
        self.assertIn('last step: nyx_fast startup', error['error'])
        self.assertIn(error['error'], stderr.getvalue())

    async def test_closing_a_page_during_a_long_poll_does_not_stall_the_server(self):
        gaps = []; stop = asyncio.Event()
        async def heartbeat():
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(.01); now = time.perf_counter(); gaps.append(now - last); last = now
        beat = asyncio.create_task(heartbeat())
        async with aiohttp.ClientSession() as http:
            ws = await self.connect(http); await self.next_state(ws)
            await asyncio.sleep(.1); await ws.close()  # the push thread is now inside a 5 s long-poll
            await asyncio.sleep(.5)
        stop.set(); await beat
        # Windows does not interrupt a blocked socket read on shutdown; closing it on the event loop froze the server.
        self.assertLess(max(gaps), .25, max(gaps))

    async def test_idle_worker_keeps_the_connection_open(self):
        from ars.front.editor import server as editor_server
        saved, editor_server.STATE_WAIT_S = editor_server.STATE_WAIT_S, .2  # several UNCHANGED long-polls in a row
        self.addCleanup(setattr, editor_server, 'STATE_WAIT_S', saved)
        async with aiohttp.ClientSession() as http, await self.connect(http) as ws:
            await self.next_state(ws)
            with self.assertRaises(TimeoutError):await self.next_state(ws, timeout=1)
            self.assertFalse(ws.closed)
            self.owner.publish(1, 'later')
            self.assertEqual((await self.next_state(ws))[1]['marker'], 'later')


if __name__ == '__main__': unittest.main()
