"""Warm ARS Python (ars.front.agent_terminal.tools.warm_python): a call through the thin venv's interpreter gives what
the real interpreter gives (output, exit status, argv, sys.path, cwd, environment), with or without a worker."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.front.agent_terminal.tools import warm_python


def _options(args):
    """The worker options (pool) of a call with these arguments (warm_python_hook._options; no PYTHON* variables)."""
    letters = set()
    for arg in args:
        if not arg.startswith('-') or arg in ('-', '-c', '-m'):
            break
        letters |= set(arg[1:])
    flags = 'I' if 'I' in letters else ''.join(c for c in 'EsP' if c in letters)
    flags += ''.join(c for c in 'Bq' if c in letters)
    return '-' + flags if flags else ''


def _venv():
    return sys.prefix != sys.base_prefix and (Path(sys.prefix) / 'pyvenv.cfg').is_file()


@unittest.skipUnless(_venv(), 'the warm interpreter is built over a venv interpreter')
class WarmPythonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = warm_python.WarmPython(sys.executable, preload=('json',))
        cls.addClassCleanup(cls.server.close)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON') and k != 'ARS_WARM_PYTHON'}
        (self.tmp / 'script.py').write_text(textwrap.dedent('''
            import os, sys
            print('file', __file__, 'argv', sys.argv[1:], 'path0', sys.path[0], 'cwd', os.getcwd())
        '''), encoding='utf-8')
        (self.tmp / 'tool.py').write_text('import sys\nprint("tool", sys.argv[1:], __name__)\nraise SystemExit(4)\n',
                                          encoding='utf-8')

    def run_with(self, python, args, env=None, **kwargs):
        if 'input' not in kwargs:
            kwargs.setdefault('stdin', subprocess.DEVNULL)  # not a console (Windows: a console stdin runs cold)
        done = subprocess.run([python, *args], capture_output=True, text=True, cwd=kwargs.pop('cwd', self.tmp), timeout=120,
                              env=self.env if env is None else env, **kwargs)
        return done.returncode, done.stdout, done.stderr

    def ready(self, env, count=1, options='', server=None):
        """Wait for idle workers of the pool (`env`, `options`): a first call in a pool starts one."""
        server = server or self.server
        key = (warm_python.env_key(env), options)
        deadline = time.monotonic() + 120
        slots = [(key, 0), (key, 1)]
        while sum(slot in server.idle for slot in slots) < count:
            if not any(slot in server.starting for slot in slots):
                self.run_with(server.python, [*filter(None, [options]), '-c', 'pass'], env)
            self.assertLess(time.monotonic(), deadline, 'no worker started')
            time.sleep(.1)

    def own_server(self):
        server = warm_python.WarmPython(sys.executable, preload=('json',))
        self.addCleanup(server.close)
        return server

    def test_back_to_back(self):
        server = self.own_server()
        self.ready(self.env, 2, server=server)
        before = server.counts['warm']
        for _ in range(2):
            self.assertEqual(self.run_with(server.python, ['-c', 'print(42)']), (0, '42\n', ''))
        self.assertEqual(server.counts['warm'], before + 2)

    def warm(self, args, env=None, **kwargs):
        """Run through a worker (asserted)."""
        env = self.env if env is None else env
        self.ready(env, options=_options(args))
        before = self.server.counts['warm']
        result = self.run_with(self.server.python, args, env, **kwargs)
        self.assertEqual(self.server.counts['warm'], before + 1, result)
        return result

    def same(self, args, **kwargs):
        expected = self.run_with(sys.executable, args, **kwargs)
        self.assertEqual(self.warm(args, **kwargs), expected)
        return expected

    def test_calls_give_what_the_real_interpreter_gives(self):
        code, out, _ = self.same(['-c', 'import sys, os; print(sys.argv, sys.path[0] == "", os.getcwd()); sys.exit(3)',
                                  'a', 'b c'])
        self.assertEqual(code, 3)
        self.assertIn("['-c', 'a', 'b c']", out)
        self.same(['-c', '1/0'])
        self.same(['-c', 'import sys; sys.exit("bye")'])
        self.same(['-c', 'import sys; print(sys.executable, sys.prefix, sys.flags.dont_write_bytecode)'])
        self.same(['-B', '-c', 'import sys; print(sys.dont_write_bytecode)'])
        self.same(['script.py', 'x', '--y'])
        self.same(['-I', str(self.tmp / 'script.py'), 'x'])
        self.same(['-m', 'tool', 'z'])  # found in the working directory (sys.path[0])
        self.same(['-I', '-m', 'tool'])  # -I: not found
        self.same(['-I', '-m', 'json.tool'], input='{"a": [1, 2]}')
        self.same(['-'], input='import sys\nprint("stdin", sys.argv)\n')
        self.same(['-u', '-c', 'import sys; print(1); print(2, file=sys.stderr)'])
        self.same(['-c', 'import os; print(os.environ.get("ARS_TEST_WARM_VALUE"))'],
                  env={**self.env, 'ARS_TEST_WARM_VALUE': 'v1'})
        self.same(['-c', 'f = open("unclosed.txt", "w"); f.write("kept")'])
        self.assertEqual((self.tmp / 'unclosed.txt').read_text(), 'kept')
        self.same(['-c', 'import atexit, threading, time; atexit.register(print, "atexit");'
                         'threading.Thread(target=lambda: (time.sleep(.2), print("thread"))).start()'])

    def test_calls_share_no_state(self):
        args = ['-c', 'import json, sys; print(hasattr(json, "marker")); json.marker = 1; sys.modules["x_marker"] = json']
        self.assertEqual(self.warm(args)[1], 'False\n')
        self.assertEqual(self.warm(args)[1], 'False\n')
        self.assertEqual(self.warm(['-c', 'import sys; print("x_marker" in sys.modules)'])[1], 'False\n')

    def test_cold_when_a_worker_could_differ(self):
        """Options a worker cannot take, a package the call's sys.path finds elsewhere, or switched off: the call runs
        in its own interpreter, with the same result as the real one."""
        before = self.server.counts['warm']
        for args in (['-O', '-c', 'print(__debug__)'], ['-W', 'error', '-c', 'import warnings'], ['-X', 'utf8', '-c', 'pass']):
            self.assertEqual(self.run_with(self.server.python, args), self.run_with(sys.executable, args))
        shadow = self.tmp / 'shadow' / 'json'
        shadow.mkdir(parents=True)
        (shadow / '__init__.py').write_text('print("shadow json")\n', encoding='utf-8')
        env = {**self.env, 'PYTHONPATH': str(shadow.parent)}
        self.ready(env)  # a worker for this environment ...
        refused = self.server.counts['refused']
        args = ['-c', 'import json']
        self.assertEqual(self.run_with(self.server.python, args, env), self.run_with(sys.executable, args, env))
        self.assertEqual(self.server.counts['refused'], refused + 1)  # ... that refuses: its json is another one
        off = {**self.env, 'ARS_WARM_PYTHON': '0'}
        args = ['-c', 'import sys; print(sys.path, sys.executable, sys.prefix)']
        self.assertEqual(self.run_with(self.server.python, args, off)[1:], self.run_with(sys.executable, args, off)[1:])
        self.assertEqual(self.server.counts['warm'], before)

    def test_flags_are_a_fresh_interpreters(self):
        """A worker starts with the call's -I/-E/-s/-P/-B options: sys.flags are a fresh interpreter's (-B: the
        preload writes no .pyc either)."""
        for options in ('', '-B', '-I', '-IB', '-sP', '-E'):
            with self.subTest(options):
                self.same([*filter(None, [options]), '-c', 'import sys; print(tuple(sys.flags), sys.dont_write_bytecode)'])

    def test_a_module_found_elsewhere_or_run_as_main_runs_cold(self):
        """A file in the working directory named like a module the worker has loaded (json imports re), or -m of a
        loaded module: the worker refuses and stays as it was (its own working directory)."""
        (self.tmp / 're.py').write_text('print("local re")\n', encoding='utf-8')
        for args in (['-c', 'import re'], ['-m', 'json.decoder']):
            with self.subTest(args):
                self.ready(self.env)
                refused = self.server.counts['refused']
                self.assertEqual(self.run_with(self.server.python, args), self.run_with(sys.executable, args))
                self.assertEqual(self.server.counts['refused'], refused + 1)
        if sys.platform.startswith('linux'):
            idle = [w for w in self.server.idle.values() if w.key[0] == (warm_python.env_key(self.env), '')]
            self.assertTrue(idle)
            self.assertEqual({os.readlink(f'/proc/{w.pid}/cwd') for w in idle}, {str(self.server.dir)})

    def test_a_refused_worker_is_kept_only_with_room(self):
        server = object.__new__(warm_python.WarmPython)
        server.lock, server.closed, server.starting = __import__('threading').Lock(), False, {}
        dropped = []

        def worker(key):
            return SimpleNamespace(key=key, drop=lambda: dropped.append(key))
        server.idle = {(('other', ''), slot): worker(None) for slot in range(warm_python.MAX_WORKERS)}
        server._keep(worker('full'))
        server.idle.popitem()
        server.starting = {(('env', ''), 0): worker(None)}
        server._keep(worker((('env', ''), 0)))  # its slot is starting again
        server.starting = {}
        server._keep(worker((('env', ''), 0)))
        self.assertEqual((dropped, (('env', ''), 0) in server.idle), (['full', (('env', ''), 0)], True))

    def test_two_pools_in_turn_start_one_worker_per_call(self):
        """Calls of two pools in turn (SceneTools._ars and an agent shell) run warm; each starts its replacement
        only, no idle worker is killed."""
        server = self.own_server()
        envs = [{**self.env, 'ARS_TEST_POOL': name} for name in 'ab']
        for env in envs:
            self.ready(env, server=server)
        spawned, dropped = [], []
        popen, drop = subprocess.Popen, warm_python.Worker.drop

        def counted(args, **kwargs):
            if warm_python.WORKER in args:
                spawned.append(args)
            return popen(args, **kwargs)
        with patch.object(warm_python.subprocess, 'Popen', counted), \
                patch.object(warm_python.Worker, 'drop', lambda w: (dropped.append(w.key), drop(w))):
            for calls, env in enumerate(envs * 3, 1):
                self.ready(env, server=server)
                before = server.counts['warm']
                self.assertEqual(self.run_with(server.python, ['-c', 'print(1)'], env), (0, '1\n', ''))
                self.assertEqual(server.counts['warm'], before + 1)
                deadline = time.monotonic() + 60
                while len(spawned) < calls and time.monotonic() < deadline:
                    time.sleep(.05)
            time.sleep(.5)
        self.assertEqual((len(spawned), dropped), (6, []))
        self.assertLessEqual(len(server.idle) + len(server.starting), warm_python.MAX_WORKERS)

    def test_a_broken_first_slot_hands_the_call_to_the_second(self):
        server = self.own_server()
        self.ready(self.env, 2, server=server)
        key = (warm_python.env_key(self.env), '')
        with server.lock:
            first = server.idle[(key, 0)]
            first.conn.close()  # the worker's connection is gone
        before = server.counts['warm']
        self.assertEqual(self.run_with(server.python, ['-c', 'print(7)']), (0, '7\n', ''))
        self.assertEqual(server.counts['warm'], before + 1)
        first.proc.wait(timeout=30)  # dropped

    def test_a_folder_made_after_a_check_is_seen(self):
        """A PYTHONPATH folder absent at one call's check and made before the next: the next call is checked against
        it (no cached finder that finds nothing)."""
        server = self.own_server()
        later, here = self.tmp / 'later', self.tmp / 'here'
        here.mkdir()
        (here / 're.py').write_text('print("re here")\n', encoding='utf-8')
        env = {**self.env, 'PYTHONPATH': str(later)}
        self.ready(env, server=server)
        args = ['-c', 'import re']
        for cwd in (here, self.tmp):  # refused for here/re.py; then for later/re.py
            with self.subTest(str(cwd)):
                if cwd == self.tmp:
                    later.mkdir()
                    (later / 're.py').write_text('print("re later")\n', encoding='utf-8')
                refused = server.counts['refused']
                self.assertEqual(self.run_with(server.python, args, env, cwd=cwd),
                                 self.run_with(sys.executable, args, env, cwd=cwd))
                self.assertEqual(server.counts['refused'], refused + 1)

    def test_closing_while_a_worker_takes_a_call_runs_it_cold(self):
        server = self.own_server()
        self.ready(self.env, server=server)
        take, taken = server._take, []

        def take_then_close(key):
            taken.append(take(key))
            with server.lock:
                server.closed = True  # close() runs now: the taken worker is in none of the lists it kills
            return taken[-1]
        with patch.object(server, '_take', take_then_close):
            self.assertEqual(self.run_with(server.python, ['-c', 'print(5)']), (0, '5\n', ''))
        self.assertEqual((len(taken), server.counts['warm'], server.running), (1, 0, set()))
        taken[0].proc.wait(timeout=30)  # killed, not running the call
        server.closed = False  # the cleanup closes it

    def test_a_pool_whose_calls_are_refused_keeps_no_worker(self):
        """A PYTHONPATH that every call is refused for (its json is another one): after REFUSED refusals in a row the
        pool holds no worker."""
        server = self.own_server()
        shadow = self.tmp / 'shadow' / 'json'
        shadow.mkdir(parents=True)
        (shadow / '__init__.py').write_text('print("shadow json")\n', encoding='utf-8')
        env = {**self.env, 'PYTHONPATH': str(shadow.parent)}
        key = (warm_python.env_key(env), '')
        args = ['-c', 'import json']
        for _ in range(warm_python.REFUSED + 3):
            deadline = time.monotonic() + 60
            while any((key, slot) in server.starting for slot in range(2)) and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual(self.run_with(server.python, args, env), self.run_with(sys.executable, args, env))
        time.sleep(.5)
        self.assertGreaterEqual(server.refused[key], warm_python.REFUSED)
        self.assertEqual([k for k in [*server.idle, *server.starting] if k[0] == key], [])

    def test_start_output_variables_run_cold(self):
        """PYTHONVERBOSE (like PYTHONDEVMODE, PYTHONWARNINGS, ...): a fresh start prints what a worker printed while
        preloading, so the call runs in its own interpreter."""
        counts = dict(self.server.counts)
        code, _, err = self.run_with(self.server.python, ['-c', 'pass'], {**self.env, 'PYTHONVERBOSE': '1'})
        self.assertEqual((code, self.server.counts), (0, counts))
        self.assertIn('import ', err)

    def test_killing_the_caller_kills_the_program(self):
        pid_file = self.tmp / 'pid'
        self.ready(self.env)
        proc = subprocess.Popen([self.server.python, '-c', f'import os, time; open({str(pid_file)!r}, "w").write('
                                 f'str(os.getpid())); time.sleep(120)'], cwd=self.tmp, env=self.env)
        deadline = time.monotonic() + 60
        while not pid_file.exists() or not pid_file.read_text():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.05)
        pid = int(pid_file.read_text())
        self.assertNotEqual(pid, proc.pid)  # it ran in a worker
        proc.kill()
        proc.wait()
        deadline = time.monotonic() + 30
        while _alive(pid):
            self.assertLess(time.monotonic(), deadline, 'the program outlived its caller')
            time.sleep(.1)

    @unittest.skipIf(os.name == 'nt', 'POSIX signals')
    def test_signals_reach_the_program(self):
        """Signals are passed on; inherited dispositions (an ignored SIGINT under nohup) are the program's too."""
        show = ['-c', 'import signal; print([signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)])']
        for ignored in (signal.SIGINT, signal.SIGHUP):
            self.same(show, preexec_fn=lambda: signal.signal(ignored, signal.SIG_IGN))
        self.same(show, preexec_fn=_default_signals)
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signum):
                ready = self.tmp / f'ready-{signum}'
                self.ready(self.env)
                proc = subprocess.Popen([self.server.python, '-c', f'import time; open({str(ready)!r}, "w").close();'
                                         'time.sleep(60)'], cwd=self.tmp, env=self.env, stderr=subprocess.PIPE, text=True,
                                        preexec_fn=_default_signals)
                deadline = time.monotonic() + 60
                while not ready.exists():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.05)
                proc.send_signal(signum)
                _, err = proc.communicate(timeout=30)
                self.assertEqual(proc.returncode, -signum)
                if signum == signal.SIGINT:
                    self.assertIn('KeyboardInterrupt', err)

    def test_switched_off_gives_the_real_interpreter(self):
        self.assertEqual(warm_python.interpreter(sys.executable, {'ARS_WARM_PYTHON': '0'}), sys.executable)


def _default_signals():
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, signal.SIG_DFL)


def _alive(pid):
    if os.name == 'nt':
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie of the worker counts as gone
        with open(f'/proc/{pid}/stat') as f:
            return f.read().split(') ')[1][0] != 'Z'
    except OSError:
        return True


if __name__ == '__main__':
    unittest.main()
