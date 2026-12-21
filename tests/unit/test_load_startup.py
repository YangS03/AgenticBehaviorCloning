"""Exercise startup cancellation/budgets with real owned child processes, without an engine."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from ars.app.runtime.session import startup_wait
from ars.app.runtime.session.process import WorkerProcess

def remove_tree(path,attempts=10):
    """Windows keeps a killed child's working directory (the run's tmp) in use for a moment after it exits."""
    for attempt in range(attempts):
        if not os.path.exists(path):return
        try:shutil.rmtree(path);return
        except OSError:
            if attempt==attempts-1:raise
            time.sleep(.2)

class ProcessStartupTests(unittest.TestCase):
    def setUp(self):
        # The tests write into the start's own cache; a shared kernel cache would be watched instead.
        shared = patch.dict(os.environ, ARS_SHARED_KERNEL_CACHE='0'); shared.start(); self.addCleanup(shared.stop)
    def run_child(self,script,*,cancel=False,budget=.4,started=None,**limits):
        """started(folder, attempt path): true once the child is up and did its first step; the limits count from then
        on, however long a loaded machine needs to start a process."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'runs' / 'candidate' / 'attempt'
            path.mkdir(parents=True)
            context=SimpleNamespace(candidate_commit='0'*40, path=path, cache=Path(folder), temporary=Path(folder))
            original_popen=subprocess.Popen;children=[]
            def popen(command,**kwargs):
                if 'worker' not in command:return original_popen(command,**kwargs)
                child=original_popen([sys.executable,'-I','-B','-u','-c',script,command[command.index('--startup-file')+1]],**kwargs);children.append(child)
                if timer:timer.start()
                deadline=time.monotonic()+120
                while started and child.poll() is None and not started(Path(folder),path):
                    if time.monotonic()>deadline:raise AssertionError('the child did not start')
                    time.sleep(.01)
                return child
            event=threading.Event();timer=threading.Timer(.15,event.set) if cancel else None
            try:
                with patch.object(WorkerProcess,'_probe'),patch('ars.app.runtime.session.process.subprocess.Popen',popen):
                    with self.assertRaises((TimeoutError,RuntimeError)) as raised:
                        WorkerProcess(sys.executable,{'definition':'unused','config_sha256':'a'*64},context,device='cpu',index=0,stall_s=budget,cancel=event,**limits)
                self.assertEqual(len(children),1);self.assertIsNotNone(children[0].poll())
                return str(raised.exception)
            finally:
                if timer:timer.cancel()
                for child in children:
                    if child.poll() is None:child.kill();child.wait()
                remove_tree(folder)
    def test_cancel_confirms_owned_child_exit(self):
        self.assertIn('STARTUP_CANCELLED',self.run_child('import time;time.sleep(60)',cancel=True,budget=120))
    def test_stall_after_the_last_stage(self):
        script = ("import sys,time,json\nout=open(sys.argv[1],'a')\nfor i in range(6):\n"
                  " print(json.dumps(dict(schema='ars.startup-stage.v1',stage=str(i))),file=out,flush=True)\n"
                  "time.sleep(600)")
        message = self.run_child(script, started=lambda folder, path: any('"5"' in f.read_text() for f in path.glob('*-startup.jsonl')))
        self.assertIn('STARTUP_STALLED', message)
        self.assertIn('"stage": "5"', message)
    # A worker that is silent for longer than the limit while Warp builds a module in its kernel cache, then exits with 7.
    SLOW_COMPILE = ("import os,sys,time\nfrom pathlib import Path\ncache=Path(sys.argv[1]).parents[3]/'warp'/'1.0'\n"
                    "build=cache/f'wp_collide_1_p{os.getpid()}_t1';build.mkdir(parents=True);time.sleep(%s)\n"
                    "build.rename(cache/'wp_collide_1');os._exit(7)")
    @staticmethod
    def compiling(folder, path):
        return any(folder.glob('warp/1.0/wp_collide_1*'))
    def test_running_kernel_compile_is_progress(self):
        self.assertIn('exited before ready (7)', self.run_child(self.SLOW_COMPILE % 3, budget=.8, started=self.compiling))
    def test_total_limit_names_the_compile(self):
        message = self.run_child(self.SLOW_COMPILE % 600, budget=.8, total_s=2.5, started=self.compiling)
        self.assertIn('STARTUP_TOO_LONG', message)
        self.assertIn('waiting for startup stage worker_starting, compiling kernel module wp_collide_1', message)
    def test_stall_names_the_last_log_line_and_ignores_an_old_build(self):
        script = ("import os,sys,time\nfrom pathlib import Path\nold=Path(sys.argv[1]).parents[3]/'warp'/'wp_old_1_p1_t1'\n"
                  "old.mkdir(parents=True);os.utime(old,(1,1));print('loading robot',file=sys.stderr,flush=True);time.sleep(600)")
        message = self.run_child(script, budget=1., started=lambda folder, path: any('robot' in f.read_text() for f in path.glob('*-stderr.log')))
        self.assertIn('STARTUP_STALLED no progress for', message)
        self.assertIn('waiting for startup stage worker_starting; last log line: loading robot', message)
    def test_stage_log_line_and_new_module_are_progress(self):
        clock = SimpleNamespace(now=100.)
        with tempfile.TemporaryDirectory() as folder, patch.object(startup_wait, 'time', SimpleNamespace(
                monotonic=lambda: clock.now, time=time.time)):
            log = Path(folder, 'stderr.log'); log.touch()
            wait = startup_wait.StartupWait(log, folder, stall_s=10., total_s=1000.)
            def pass_time(seconds):
                clock.now += seconds
                wait.check()
            pass_time(3.)
            for i in range(3):
                wait.reached(f'stage-{i}'); pass_time(9.)
                log.write_text('line\n' * (i + 1)); pass_time(9.)
                Path(folder, 'warp', f'wp_module_{i}').mkdir(parents=True); pass_time(9.)
            with self.assertRaisesRegex(TimeoutError, 'STARTUP_STALLED no progress for 11 s'):
                pass_time(11.)
    def test_child_exit_is_distinct(self):
        self.assertIn('exited before ready (7)',self.run_child('raise SystemExit(7)',budget=120))
    def test_child_failure_reason_precedes_log_path(self):
        # The editor shows the text before '; see ' (editor_server); the worker's own FAIL reason must be in it.
        reason="ValueError: scene declares IK objectives for ['arm']; start the worker with --allow-ik-objectives"
        script="import json,sys\nprint('heartbeat',file=sys.stderr)\nprint(json.dumps({'status':'FAIL','error':%r}),file=sys.stderr)\nraise SystemExit(2)"%reason
        message=self.run_child(script,budget=120)
        self.assertEqual(message.split('; see ')[0],'worker exited before ready (2): '+reason)
    def test_failure_reason_parsing(self):
        from ars.app.runtime.session.process import startup_failure
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'stderr.log'
            self.assertIsNone(startup_failure(path))
            path.write_bytes(b'Traceback...\n{"status": "FAIL", "error": "A: first"}\nnoise {\n{"status": "FAIL", "error": "B:  x\\n y; see z"}\n')
            self.assertEqual(startup_failure(path),'B: x y; see z')
            path.write_bytes(b'{"status": "PASS"}\n{not json\n')
            self.assertIsNone(startup_failure(path))

class StartupPermissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_stops_after_controller_releases_lease(self):
        from aiohttp.test_utils import TestClient, TestServer
        from aiohttp.web import WebSocketResponse
        from ars.front.editor.server import create_app
        order = []
        close_socket = WebSocketResponse.close
        async def close(ws, **kwargs):
            if kwargs.get('message') == b'server shutdown':
                order.append('socket close')
            return await close_socket(ws, **kwargs)
        page = Mock(session_id='session', client_id='page')
        def exchange(kind, *args):
            if kind == 'manifest':return dict(status='READY', data={})
            if kind == 'release':order.append('release')
            return dict(status={'acquire':'ACQUIRED', 'release':'RELEASED', 'display':'UNCHANGED'}[kind])
        page.exchange.side_effect = exchange
        startup = Mock()
        del startup.config  # no scene file, like an AttachedStartup
        startup.snapshot.return_value = dict(status='READY')
        startup.owner.worker.ready = dict(session_id='session')
        async def stop():order.append('stop')
        startup.close = stop
        with tempfile.TemporaryDirectory() as folder, patch('ars.front.editor.server.WorkerClient', return_value=page):
            server = TestServer(create_app(folder, startup), host='127.0.0.1')
            async with TestClient(server) as client:
                ws = await client.ws_connect('/ws')
                await ws.send_json(dict(schema='ars.editor-hello.v2'))
                while (await ws.receive_json())['type'] != 'hello':pass
                await ws.send_json(dict(schema='ars.editor-request.v1', id='lease', session_id='session', kind='acquire'))
                self.assertEqual((await ws.receive_json())['result']['status'], 'ACQUIRED')
                with patch.object(WebSocketResponse, 'close', close):
                    closing = asyncio.create_task(server.close())
                    await ws.receive()
                    await closing
        self.assertEqual(order, ['release', 'socket close', 'stop'])

    async def test_cancel_stale_attempt_and_foreign_origin(self):
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.editor.server import create_app
        class Startup:
            attempt_id='attempt';status='LOADING';cancel_event=threading.Event()
            def snapshot(self):return dict(attempt_id=self.attempt_id,status=self.status)
            def update(self,**values):self.status=values['status']
            async def close(self):pass
        with tempfile.TemporaryDirectory() as folder:
            startup=Startup();app=create_app(folder,startup)
            async with TestClient(TestServer(app,host='127.0.0.1')) as client:
                # Any local page may cancel; there is no page token or startup owner any more.
                headers={}
                response=await client.post('/startup/cancel',headers=headers,json={'attempt_id':'old'});self.assertEqual(response.status,409)
                for _ in range(2):
                    response=await client.post('/startup/cancel',headers=headers,json={'attempt_id':'attempt'});self.assertEqual(response.status,200)
                    self.assertEqual((await response.json())['status'],'CANCELLING')
                self.assertTrue(startup.cancel_event.is_set())
                response=await client.get('/startup',headers={**headers,'Origin':'https://other.invalid'});self.assertEqual(response.status,403)


    async def test_pending_pages_cannot_start_or_control_worker(self):
        from aiohttp.test_utils import TestServer, TestClient
        from ars.front.editor.server import create_app
        class Startup:
            attempt_id='attempt';status='LOADING'
            def snapshot(self):return dict(attempt_id=self.attempt_id,status=self.status)
            def begin(self):raise AssertionError('page attachment must not start a worker')
            async def close(self):pass
        with tempfile.TemporaryDirectory() as folder:
            startup=Startup()
            async with TestClient(TestServer(create_app(folder,startup),host='127.0.0.1')) as client:
                first=await client.ws_connect('/ws');second=await client.ws_connect('/ws')
                try:
                    # A legacy client may still send a token field; it is ignored.
                    for ws,hello in [(first,{'schema':'ars.editor-hello.v2'}),(second,{'schema':'ars.editor-hello.v2','token':'legacy'})]:
                        await ws.send_json(hello)
                        self.assertEqual((await ws.receive_json())['type'],'startup')
                    await first.send_json({'kind':'command','command':{'name':'play'}})
                    for _ in range(5):
                        message=await first.receive_json()
                        if message['type']=='error':break
                    self.assertEqual(message['status'],'NOT_READY')
                    await second.close()
                    response=await client.get('/startup')
                    self.assertEqual((await response.json())['status'],'LOADING')
                finally:await first.close();await second.close()
