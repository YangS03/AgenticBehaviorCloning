import json
import queue
import sys
import unittest
from unittest.mock import patch

from ars.base.process.watched import start_watched, watched_run
from test_worker_owner_pipe import alive


class WatchedRunTests(unittest.TestCase):
    def child(self, script, stall_s=1, **kwargs):
        return watched_run([sys.executable, '-S', '-u', '-c', script], stall_s=stall_s, **kwargs)

    def test_output_extends_run(self):
        result = self.child("import sys,time\nfor i in range(15):\n"
                            " print('x'*9000);print('y'*9000,file=sys.stderr);time.sleep(.2)")
        self.assertEqual((result.returncode, result.ended), (0, None))
        self.assertEqual((len(result.stdout.splitlines()), len(result.stderr.splitlines())), (15, 15))

    def test_wall_budget_with_progress(self):
        result = self.child("import time\nwhile True: print('step'); time.sleep(.05)", wall_s=.5)
        self.assertEqual(result.ended['reason'], 'budget')
        self.assertIn('step', result.stdout)

    def test_step_budget_starts_after_startup(self):
        event = dict(schema='ars.progress.v1', stage='step', done=1, total=2, active=True, stepping_s=.02)
        result = self.child(f"import time;time.sleep(.35);print('ARS_PROGRESS '+{json.dumps(event)!r});time.sleep(10)",
                            step_budget_s=.2)
        self.assertEqual(result.ended['reason'], 'step_budget')
        self.assertEqual(result.ended['last_progress'], event)

    def test_silent_child_stalls(self):
        result = self.child("import time;print('ready');time.sleep(30)")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), 'ready')
        self.assertEqual(result.ended['reason'], 'stalled')
        self.assertGreaterEqual(result.ended['idle_s'], 1)

    def test_stall_kills_grandchild(self):
        script = "import os,time;print(os.getpid(),flush=True);time.sleep(30)"
        result = self.child(f"import sys,subprocess,time;subprocess.Popen([sys.executable,'-S','-c',{script!r}]);time.sleep(30)", stall_s=3)
        self.assertEqual(result.ended['reason'], 'stalled')
        self.assertFalse(alive(int(result.stdout)))

    def test_exit_between_queue_timeout_and_poll(self):
        child = start_watched([sys.executable, '-S', '-c', "print('true')"])
        get = queue.Queue.get

        def timeout(events, **kwargs):
            if child.returncode is not None:
                return get(events, **kwargs)
            child.wait()
            raise queue.Empty

        with patch.object(queue.Queue, 'get', timeout):
            self.assertEqual(watched_run(child).stdout, 'true\n')

    def test_nonzero_exit(self):
        result = self.child("raise SystemExit(7)")
        self.assertEqual((result.returncode, result.ended), (7, None))

    def test_progress(self):
        event = dict(schema='ars.progress.v1', stage='step', done=1, total=3, elapsed_s=.2)
        events = []
        result = self.child(f"import sys;print('ARS_PROGRESS '+{json.dumps(event)!r},file=sys.stderr)", on_progress=events.append)
        self.assertEqual((events, result.returncode), ([event], 0))
