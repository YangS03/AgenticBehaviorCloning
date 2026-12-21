"""Warm ARS Python for agent scripts: `interpreter(real)` is the interpreter path to give agents instead of `real`.

An agent script started with the real interpreter imports numpy, MuJoCo and ARS again each time (4-6 s of a 6 s
`native_scene` script). The path returned here is the interpreter of a thin venv in a temporary folder whose packages
are the real interpreter's; its site hook (warm_python_hook.py, copied there) hands each call to a worker this server
keeps ready: a fresh interpreter started with the call's environment (without PYTHONPATH: preloading runs no code of
the call's own folders) and the call's -I/-E/-s/-P/-B/-q options, so its sys.flags are the call's, that has already
imported PRELOAD. The worker
runs the call with the caller's stdin/stdout/stderr, working directory, arguments and sys.path and exits with the
call's status; each worker runs one call and is replaced. Anything a worker could do differently (see the hook's
docstring) and every failure here make the call run in its own interpreter as before, so the agent sees the same
interpreter, only sooner. The editor's own `python -I -B -m ars ...` calls (SceneTools._ars: asset pack/check, robots,
video, inspect) go through it as well. Works on Linux and Windows (no fork: workers are spawned processes; std handles go to the
worker as descriptors over the Unix socket, or as handles the server copies into it on Windows).

Workers are pooled by (environment, options). The first call in a new pool starts a worker, and a second one for
consecutive calls when that evicts no other pool's worker: two pools in turn (SceneTools._ars and agent shells) each
start one worker per call, none is killed unused. At most MAX_WORKERS are idle or starting across pools (a first
worker of a pool evicts the least recently used pool's). ARS_WARM_PYTHON=0 turns it off
(here: `interpreter` returns `real`; in a call's environment: that call runs cold). One server per (process, real
interpreter); it ends with the process (workers and folder go with it)."""
import atexit
import json
import marshal
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from ars.base.process.watched import kill_tree

# What agent scripts import (h2s run H09: numpy, mujoco, scipy, PIL, native_scene) and asset checks (trimesh); none
# initialises a device.
PRELOAD = ('numpy', 'mujoco', 'scipy.optimize', 'PIL.Image', 'trimesh', 'ars.world.scene.native_scene')
MAX_WORKERS = 3  # about 210 MiB each with PRELOAD
REFUSED, RETRY = 3, 10  # after REFUSED refusals in a row a pool keeps no worker; it tries one every RETRY-th call
HOOK = Path(__file__).with_name('warm_python_hook.py')
PROBE = ('import json, site, sys; print(json.dumps(dict(prefix=sys.prefix, exec_prefix=sys.exec_prefix, '
         'base_prefix=sys.base_prefix, executable=sys.executable, base_executable=getattr(sys, "_base_executable", '
         'sys.executable), sites=site.getsitepackages(), path=sys.path)))')
WORKER = 'import runpy, sys; runpy.run_path(sys.argv[1], run_name="_ars_warm_python_worker")'


def _probe(python, env=None):
    done = subprocess.run([str(python), '-I', '-c', PROBE], capture_output=True, text=True, timeout=120, env=env)
    if done.returncode:
        raise RuntimeError(f'{python} -I -c PROBE exited {done.returncode}: {done.stderr[-500:]}')
    return json.loads(done.stdout)


def env_key(env):
    return json.dumps(sorted(env.items()))


def _send(conn, obj):
    conn.send_bytes(marshal.dumps(obj))


def _receive(conn):
    return marshal.loads(conn.recv_bytes())


def _copy_handles(source_pid, handles, target_pid):
    """Windows: `handles` of process `source_pid` copied into process `target_pid` (their values there)."""
    import _winapi
    source = _winapi.OpenProcess(_winapi.PROCESS_DUP_HANDLE, False, source_pid)
    try:
        target = _winapi.OpenProcess(_winapi.PROCESS_DUP_HANDLE, False, target_pid)
        try:
            return [_winapi.DuplicateHandle(source, h, target, 0, False, _winapi.DUPLICATE_SAME_ACCESS)
                    for h in handles]
        finally:
            _winapi.CloseHandle(target)
    finally:
        _winapi.CloseHandle(source)


class Worker:
    def __init__(self, key, proc):
        self.key, self.proc, self.conn = key, proc, None
        self.token, self.pid = secrets.token_hex(8), None  # pid: the interpreter's (on Windows a venv launcher's child)

    def kill(self):
        if self.proc.poll() is None:
            kill_tree(self.proc.pid)

    def drop(self):
        """Kill a worker no call is using and close its connection."""
        self.kill()
        if self.conn is not None:
            self.conn.close()


class WarmPython:
    """The thin venv, its listener and the worker pool for one real interpreter."""

    def __init__(self, real, *, preload=PRELOAD, root=None):
        self.real, self.preload = str(real), list(preload)
        self.lock = threading.Lock()
        self.idle, self.starting, self.used = {}, {}, {}  # (env key, slot) -> Worker; last call per env
        self.running = set()
        self.refused = {}  # pool -> its calls refused in a row (then cold calls since)
        self.closed = False
        self.counts = dict(warm=0, cold=0, refused=0)
        info = _probe(self.real)
        cfg = Path(info['prefix']) / 'pyvenv.cfg'
        if info['prefix'] == info['base_prefix'] or not cfg.is_file():
            raise RuntimeError(f'{real} is not a venv interpreter')
        lines = cfg.read_text(encoding='utf-8').splitlines()
        if any(l.replace(' ', '').lower() == 'include-system-site-packages=true' for l in lines):
            raise RuntimeError(f'{real}: system site packages')
        if os.name == 'nt':
            # mkdtemp's 0o700 is an owner-only DACL on Windows (Python >= 3.12.4); the Codex sandbox runs the thin
            # interpreter as another user (CodexSandboxOffline/Online), so the folder inherits its parent's ACL like the
            # real environment does. Nothing in it is hidden from the sandbox anyway: the hook reads the key from it.
            self.dir = Path(root or tempfile.gettempdir()) / f'ars-warm-python-{secrets.token_hex(8)}'
            self.dir.mkdir()
        else:
            self.dir = Path(tempfile.mkdtemp(prefix='ars-warm-python-', dir=root))
        self.listener = None
        try:
            self._build(info, lines)
        except BaseException:
            if self.listener is not None:
                self.listener.close()
            shutil.rmtree(self.dir, True)
            raise

    def _build(self, info, lines):
        from multiprocessing.connection import Listener
        prefix = Path(info['prefix'])
        (self.dir / 'pyvenv.cfg').write_text('\n'.join(l for l in lines if not l.startswith('command')) + '\n',
                                             encoding='utf-8')
        real = Path(os.path.abspath(self.real))
        python = self.dir / real.relative_to(prefix) if real.is_relative_to(prefix) else None
        if python is None:
            raise RuntimeError(f'{real} lies outside its prefix {prefix}')
        python.parent.mkdir(parents=True)
        if os.name == 'nt':
            shutil.copy2(real, python)  # the venv launcher: it starts the base interpreter for this folder
        else:
            python.symlink_to(os.path.realpath(real))
        own = [s for s in info['sites'] if Path(s).is_relative_to(prefix) and Path(s) != prefix]
        if not own:
            raise RuntimeError(f'{real}: no site-packages under {prefix}')
        site = self.dir / Path(own[0]).relative_to(prefix)
        site.mkdir(parents=True, exist_ok=True)
        self.hook = site / '_ars_warm_python.py'
        shutil.copy2(HOOK, self.hook)
        (site / 'zz-ars-warm-python.pth').write_text('import _ars_warm_python\n', encoding='utf-8')
        self.python = str(python)
        self.authkey = secrets.token_bytes(32)
        if os.name == 'nt':
            address = rf'\\.\pipe\ars-warm-python-{os.getpid()}-{secrets.token_hex(8)}'
        else:
            address = str(self.dir / 's')
            if len(address) > 100:  # sun_path limit: a Linux abstract socket (the key still guards it)
                if not sys.platform.startswith('linux'):
                    raise RuntimeError(f'socket path too long: {address}')
                address = f'\0ars-warm-python-{os.getpid()}-{secrets.token_hex(8)}'
        self.listener = Listener(address)  # authentication: the first message is the key (_serve)
        if os.name != 'nt' and not address.startswith('\0'):
            os.chmod(address, 0o600)
        config = dict(executable=info['executable'], prefix=info['prefix'], exec_prefix=info['exec_prefix'],
                      address=address, authkey=self.authkey.hex(), pid=os.getpid())
        # The hook gives the real interpreter's view: the thin venv must give exactly the real sys.path.
        self._write_config({**config, 'address': None})
        thin = _probe(self.python, env={**os.environ, 'ARS_WARM_PYTHON': '0'})
        for key in ('path', 'executable', 'prefix', 'exec_prefix'):
            if thin[key] != info[key]:
                raise RuntimeError(f'thin venv differs from {self.real} in {key}: {thin[key]} != {info[key]}')
        self._write_config(config)
        threading.Thread(target=self._accept, daemon=True, name='ars-warm-python').start()

    def _write_config(self, config):
        path = self.dir / 'ars-warm-python.cfg'  # marshal: the hook reads it without importing json
        temp = path.with_suffix('.tmp')
        temp.write_bytes(marshal.dumps(config))
        if os.name != 'nt':
            os.chmod(temp, 0o600)
        os.replace(temp, path)

    # ------------------------------------------------------------------------------------------------ pool

    def _full(self):
        return len(self.idle) + len(self.starting) >= MAX_WORKERS

    def _spawn(self, key, env, evict):
        """Fill the empty worker slot `key` ((pool, slot)) for `env`, evicting another pool's idle worker if `evict`
        (caller holds the lock)."""
        if self.closed or key in self.idle or key in self.starting:
            return
        while self._full():
            old = min((k for k in self.idle if k[0] != key[0]), key=lambda k: self.used[k[0]], default=None)
            if old is None or not evict:
                return
            self.idle.pop(old).drop()
        flags = 0x08000000 | 0x00000200 if os.name == 'nt' else 0  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        options = [key[0][1]] if key[0][1] else []
        env = {k: v for k, v in env.items() if k != 'PYTHONPATH'}
        try:
            proc = subprocess.Popen([self.real, *options, '-c', WORKER, str(self.hook)], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=self.dir,
                                    start_new_session=os.name != 'nt', creationflags=flags)
        except OSError:
            return
        worker = self.starting[key] = Worker(key, proc)
        setup = dict(preload=self.preload, address=self.listener.address, authkey=self.authkey.hex(), key=key,
                     token=worker.token)
        try:
            proc.stdin.write(marshal.dumps(setup))
            proc.stdin.close()
        except OSError:
            pass
        threading.Thread(target=self._reap_starting, args=(worker,), daemon=True).start()

    def _reap_starting(self, worker):
        worker.proc.wait()
        with self.lock:
            if self.starting.get(worker.key) is worker:
                del self.starting[worker.key]
            if self.idle.get(worker.key) is worker:
                del self.idle[worker.key]
                worker.drop()  # a worker that died idle; a running one's connection is its call's

    def _replace(self, key, env):
        """Refill the slots of pool `key` once the current call is on its way: the second only with a free place."""
        def spawn():
            with self.lock:
                for slot in range(2):
                    self._spawn((key, slot), env, evict=slot == 0)
        threading.Thread(target=spawn, daemon=True).start()

    def _take(self, key):
        with self.lock:
            for slot in range(2):
                worker = self.idle.pop((key, slot), None)
                if worker is not None:
                    if worker.proc.poll() is None:
                        return worker
                    worker.drop()
            return None

    def _warming(self, key):
        """Whether a cold call refills pool `key`: not after REFUSED refusals in a row (a PYTHONPATH or working
        directory every call of the pool is refused for), except every RETRY-th cold call since."""
        with self.lock:
            refused = self.refused.get(key, 0)
            if refused < REFUSED:
                return True
            self.refused[key] = refused + 1
            return (refused + 1) % RETRY == 0

    def _keep(self, worker):
        """Put back a worker that refused a call (still good for other calls of its pool) if its slot is free and the
        pool has room; else drop it."""
        with self.lock:
            if self.closed or worker.key in self.idle or worker.key in self.starting or self._full():
                worker.drop()
            else:
                self.idle[worker.key] = worker

    # ------------------------------------------------------------------------------------------------ server

    def _accept(self):
        while not self.closed:
            try:
                conn = self.listener.accept()
            except Exception:
                if self.closed:
                    return
                time.sleep(.05)  # a failed accept (a client gone before it connected)
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        import hmac
        try:
            if not hmac.compare_digest(conn.recv_bytes(256), self.authkey):
                raise OSError('authentication')
            message = _receive(conn)
        except (EOFError, OSError, ValueError, TypeError):
            conn.close()
            return
        if 'worker' in message:
            with self.lock:
                worker = self.starting.get(message['worker'])
                if worker is None or worker.token != message.get('token') or self.closed:
                    conn.close()
                    return
                worker.conn, worker.pid = conn, message['pid']
                del self.starting[worker.key]
                if worker.key in self.idle:  # a worker that refused a call is still idle for this pool
                    worker.drop()
                    return
                self.idle[worker.key] = worker
            return
        try:
            self._call(conn, message['call'])
        except (EOFError, OSError, KeyError):
            pass
        finally:
            conn.close()

    def _call(self, conn, call):
        from multiprocessing.connection import wait
        from multiprocessing.reduction import recv_handle, send_handle
        key = (env_key(call['env']), call['options'])  # the pool
        with self.lock:
            self.used[key] = time.monotonic()
        answer = None
        while answer is None:
            worker = self._take(key)
            if worker is None:
                self.counts['cold'] += 1
                _send(conn, 'cold')
                if self._warming(key):
                    self._replace(key, call['env'])
                return
            try:
                _send(worker.conn, call)
                answer = _receive(worker.conn)
            except (EOFError, OSError):  # a worker gone since it registered: the pool's next one
                worker.drop()
        if answer != 'accept':
            with self.lock:
                self.refused[key] = self.refused.get(key, 0) + 1
                give_up = self.refused[key] >= REFUSED
            if give_up:
                worker.drop()
            else:
                self._keep(worker)
            self.counts['refused'] += 1
            _send(conn, 'cold')
            return
        with self.lock:
            self.refused.pop(key, None)
            if self.closed:  # closed while the worker took the call: it is in no list close() saw
                worker.drop()
                worker = None
            else:
                self.running.add(worker)
        if worker is None:
            _send(conn, 'cold')
            return
        self.counts['warm'] += 1
        self._replace(key, call['env'])
        try:
            if os.name == 'nt':
                _send(worker.conn, _copy_handles(call['pid'], call['handles'], worker.pid))
                _send(conn, 'go')
            else:
                _send(conn, 'go')
                for _ in range(3):
                    handle = recv_handle(conn)
                    try:
                        send_handle(worker.conn, handle, worker.pid)
                    finally:
                        os.close(handle)
            while True:
                ready = wait([conn, worker.conn])
                if worker.conn in ready:
                    try:
                        worker.conn.recv_bytes()
                    except (EOFError, OSError):
                        break  # the worker ended
                if conn in ready:
                    try:
                        signal = _receive(conn).get('signal')
                    except (EOFError, OSError):
                        worker.kill()  # the caller was killed (timeout, cancel)
                        break
                    self._signal(worker, signal)
            code = worker.proc.wait()
            try:
                _send(conn, dict(exit=code))
            except OSError:
                pass
        except (EOFError, OSError):
            worker.kill()
            raise
        finally:
            with self.lock:
                self.running.discard(worker)
            worker.conn.close()

    @staticmethod
    def _signal(worker, signum):
        if os.name == 'nt':
            worker.kill()
            return
        try:
            os.kill(worker.pid, int(signum))
        except (OSError, ValueError, TypeError):
            pass

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            workers = [*self.idle.values(), *self.starting.values()]
            running = list(self.running)
            self.idle.clear()
            self.starting.clear()
        for worker in workers:
            worker.drop()
        for worker in running:
            worker.kill()
        try:
            self.listener.close()
        except OSError:
            pass
        shutil.rmtree(self.dir, True)


_servers = {}
_guard = threading.Lock()


def interpreter(real, environ=None, *, preload=PRELOAD):
    """The interpreter to give agents for `real`: the warm one, or `real` when it is off (ARS_WARM_PYTHON=0 in
    `environ` or os.environ) or cannot be set up."""
    real = str(real)
    if '0' in (os.environ.get('ARS_WARM_PYTHON'), (environ or {}).get('ARS_WARM_PYTHON')):
        return real
    with _guard:
        server = _servers.get(real)
        if server is None:
            try:
                server = WarmPython(real, preload=preload)
            except Exception as exc:
                print(f'ARS warm python off for {real}: {type(exc).__name__}: {exc}', file=sys.stderr)
                server = False
            _servers[real] = server
            if server:
                atexit.register(server.close)
    return server.python if server else real


def close_all():
    with _guard:
        servers = [s for s in _servers.values() if s]
        _servers.clear()
    for server in servers:
        server.close()
