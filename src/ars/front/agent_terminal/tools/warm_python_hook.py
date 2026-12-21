"""Warm ARS Python, the halves that run in the agent's interpreter: the call side (a site hook) and the worker.

Standard library only, no `ars` import: warm_python.py copies this file as _ars_warm_python.py into the site-packages
of a thin venv whose interpreter the agent is given (ARS_PYTHON, env.json ars_python). That venv's packages are the
real interpreter's (a .pth adds its site directories), so without a server the interpreter is the real one: the hook
puts sys.path, sys.executable and sys.prefix back to the real interpreter's and returns.

With a server, the hook (run while `site` starts, before the program) hands the call to an idle worker: a fresh
interpreter that the server started with the same environment and that has already imported numpy, MuJoCo and ARS.
The worker takes the call's stdin/stdout/stderr handles, working directory, sys.argv and sys.path, runs the program
the way `python` would (-c, -m, a script file, or a program on stdin), and exits; the hook exits with the worker's
exit status (a signal stays a signal). The hook forwards SIGINT/SIGTERM/SIGHUP to the worker; when the hook's process
dies (a timeout or a cancel kills it) the server kills the worker's process tree. Each worker runs one call.

The hook runs the program itself (returns from the hook) whenever a worker could differ from a fresh interpreter: no
server or no idle worker for this exact environment, an option the worker cannot take (-O, -W, -X, -i, -d, -v, -x,
-b, long options), different interpreter flags or warning/X options, a console (Windows) or a terminal stdin for a
program read from stdin, PYTHON* variables a fresh start would read (PYTHONHASHSEED, ...), a -m program the worker has
loaded, or a module the worker has loaded (or sitecustomize) that the call's sys.path would find elsewhere (a file of
the same name in the working directory, another checkout on PYTHONPATH)."""
import os
import sys

CONFIG = 'ars-warm-python.cfg'  # marshal data, written by warm_python.py
# Variables a fresh interpreter reads at start (unless -E/-I) whose effect a preloaded worker cannot give: per-process
# state set before the preload, or output at start and while importing (the worker's went to its own stderr).
STARTUP_VARIABLES = ('PYTHONHASHSEED', 'PYTHONHOME', 'PYTHONFAULTHANDLER', 'PYTHONTRACEMALLOC', 'PYTHONMALLOC',
                     'PYTHONMALLOCSTATS', 'PYTHONNODEBUGRANGES', 'PYTHONPLATLIBDIR', 'PYTHONCASEOK', 'PYTHONEXECUTABLE',
                     'PYTHONLEGACYWINDOWSFSENCODING', 'PYTHONLEGACYWINDOWSSTDIO', 'PYTHONPERFSUPPORT',
                     'PYTHONPROFILEIMPORTTIME', 'PYTHONINSPECT', 'PYTHONSTARTUP', 'PYTHONVERBOSE', 'PYTHONDEBUG',
                     'PYTHONDEVMODE', 'PYTHONWARNINGS', 'PYTHONWARNDEFAULTENCODING', 'PYTHONDUMPREFS',
                     'PYTHONSHOWREFCOUNT')
FORWARDED = ('SIGINT', 'SIGTERM', 'SIGHUP', 'SIGQUIT')  # POSIX signals the hook passes on to the worker
LAUNCHER = '__PYVENV_LAUNCHER__'  # set by the Windows venv launcher: the real one's path, not the thin venv's
STATUS_CONTROL_C_EXIT = 0xC000013A


def _flags():
    return {name: getattr(sys.flags, name) for name in dir(sys.flags)
            if not name.startswith('_') and isinstance(getattr(sys.flags, name), int)}


def _options():
    """The options that start a worker with this interpreter's -I/-E/-s/-P/-B/-q flags (the others come from the
    environment, or the call runs cold)."""
    f = sys.flags
    letters = 'I' if f.isolated else ''.join(c for c, on in (('E', f.ignore_environment), ('s', f.no_user_site),
                                                              ('P', f.safe_path)) if on)
    letters += ''.join(c for c, on in (('B', f.dont_write_bytecode), ('q', f.quiet)) if on)
    return '-' + letters if letters else ''


# ---------------------------------------------------------------------------------------------------- call side


def _stdlib_only(fn, *args):
    """fn(*args) importing only from the standard library, leaving sys.path and sys.modules as they were: the hook's
    own imports neither pick up a module of the same name on PYTHONPATH nor stay loaded for the program."""
    base = tuple(os.path.normcase(os.path.abspath(p)) + os.sep for p in {sys.base_prefix, sys.base_exec_prefix})
    path, modules = list(sys.path), set(sys.modules)
    sys.path[:] = [p for p in path if p and (os.path.normcase(os.path.abspath(p)) + os.sep).startswith(base)
                   and 'site-packages' not in p.lower()]
    try:
        return fn(*args)
    finally:
        sys.path[:] = path
        for name in set(sys.modules) - modules:
            del sys.modules[name]


def _mode(argv):
    """(mode, value, rest) of a python command line: mode 'c', 'm', 'script' or 'stdin'; None for options the worker
    cannot take."""
    args, i = argv[1:], 0
    while i < len(args):
        arg = args[i]
        if arg == '-':
            return 'stdin', None, args[i + 1:]
        if not arg.startswith('-'):
            return 'script', arg, args[i + 1:]
        if arg.startswith('--'):
            return None
        for j in range(1, len(arg)):
            c = arg[j]
            if c in 'cm':
                if arg[j + 1:]:
                    return c, arg[j + 1:], args[i + 1:]
                if i + 1 >= len(args):
                    return None
                return c, args[i + 1], args[i + 2:]
            if c not in 'BEIPqsu':
                return None
        i += 1
    return 'stdin', None, []


def _console(stream):
    """Whether a std stream is a Windows console (its handles cannot be given to another process)."""
    raw = getattr(getattr(stream, 'buffer', None), 'raw', getattr(stream, 'buffer', None))
    return type(raw).__name__ == '_WindowsConsoleIO'


def _stdio(stream):
    import io
    return dict(encoding=stream.encoding, errors=stream.errors, line_buffering=stream.line_buffering,
                write_through=stream.write_through, raw=not isinstance(stream.buffer, io.BufferedIOBase))


def _path0(mode, value):
    """What `python` puts first on sys.path for this call ('' for -c and stdin, the working directory for -m, the
    script's directory), or None (-P/-I, or a script that is a directory or zip file)."""
    if sys.flags.safe_path:
        return False
    if mode in ('c', 'stdin'):
        return ''
    if mode == 'm':
        return os.getcwd()
    if os.path.isdir(value) or not os.path.isfile(value) or value.endswith(('.pyc', '.pyz', '.zip')):
        return None
    full = os.path.abspath(value) if os.name == 'nt' else os.path.realpath(value)
    return os.path.dirname(full)


def _call():
    """The call to hand over, or None when the worker could differ from a fresh interpreter."""
    mode = _mode(list(getattr(sys, 'orig_argv', [])))
    if mode is None or sys.flags.interactive or sys.flags.inspect or sys.warnoptions or sys._xoptions:
        return None
    mode, value, _ = mode
    streams = (sys.stdin, sys.stdout, sys.stderr)
    if any(s is None or not hasattr(s, 'buffer') for s in streams):
        return None
    if os.name == 'nt' and any(_console(s) for s in streams):
        return None
    if mode == 'stdin' and sys.stdin.isatty():
        return None  # an interactive interpreter
    if not sys.flags.ignore_environment and any(os.environ.get(name) for name in STARTUP_VARIABLES):
        return None
    path0 = _path0(mode, value)
    if path0 is None:
        return None
    path = list(sys.path) if path0 is False else [path0, *sys.path]
    env = dict(os.environ)
    env.pop(LAUNCHER, None)
    return dict(mode=mode, value=value, signals=_dispositions(), argv=list(sys.argv), orig_argv=list(sys.orig_argv), cwd=os.getcwd(), env=env,
                path=path, flags=_flags(), options=_options(), dont_write_bytecode=sys.dont_write_bytecode,
                pycache_prefix=sys.pycache_prefix, stdio=[_stdio(s) for s in streams])


def _dispositions():
    """The forwarded signals' handling at start: 'ignore' (inherited SIG_IGN), 'default' or 'python' (SIGINT's
    KeyboardInterrupt handler)."""
    if os.name == 'nt':
        return {}
    import signal
    names = {signal.SIG_IGN: 'ignore', signal.SIG_DFL: 'default', signal.default_int_handler: 'python'}
    return {name: names.get(signal.getsignal(getattr(signal, name)), 'default') for name in FORWARDED}


def _exit(code):
    """End this process with a worker's exit status (Popen.returncode)."""
    if code < 0 and os.name != 'nt':
        import signal
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    os._exit(code - (1 << 32) if code >= 1 << 31 else code)


class _Link:
    """The call side's connection to the server, built on builtin modules only (multiprocessing would cost 0.2 s of
    imports on Windows): messages are marshal data framed as multiprocessing.connection frames them (a named pipe
    message on Windows, a 4-byte length on a Unix socket); the first message is the authentication key."""

    def __init__(self, address, authkey):
        if os.name == 'nt':
            import _winapi
            self.w = _winapi
            while True:
                try:
                    self.h = _winapi.CreateFile(address, _winapi.GENERIC_READ | _winapi.GENERIC_WRITE, 0,
                                                _winapi.NULL, _winapi.OPEN_EXISTING, 0, _winapi.NULL)
                    break
                except OSError as exc:
                    if exc.winerror != 231:  # ERROR_PIPE_BUSY: the listener is between two accepts
                        raise
                    _winapi.WaitNamedPipe(address, 1000)
            _winapi.SetNamedPipeHandleState(self.h, _winapi.PIPE_READMODE_MESSAGE, None, None)
        else:
            import _socket
            self.s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
            self.s.connect(address)
        self._send(authkey)

    def _send(self, data):
        if os.name == 'nt':
            self.w.WriteFile(self.h, data)
        else:
            self.s.sendall(len(data).to_bytes(4, 'big') + data)

    def send(self, obj):
        import marshal
        self._send(marshal.dumps(obj))

    def ready(self):
        """Whether a message waits (Windows; raises OSError when the server is gone)."""
        return self.w.PeekNamedPipe(self.h)[0] > 0

    def recv(self):
        import marshal
        if os.name == 'nt':
            data, err = self.w.ReadFile(self.h, 4096)
            while err == 234:  # ERROR_MORE_DATA
                more, err = self.w.ReadFile(self.h, self.w.PeekNamedPipe(self.h, 0)[1])
                data += more
            return marshal.loads(data)
        size = int.from_bytes(self._exact(4), 'big', signed=True)
        if size == -1:
            size = int.from_bytes(self._exact(8), 'big')
        return marshal.loads(self._exact(size))

    def _exact(self, n):
        data = b''
        while len(data) < n:
            chunk = self.s.recv(n - len(data))
            if not chunk:
                raise EOFError
            data += chunk
        return data

    def send_fd(self, fd):
        """One descriptor as multiprocessing.reduction.recv_handle takes it."""
        import _socket
        self.s.sendmsg([b'\x01'], [(_socket.SOL_SOCKET, _socket.SCM_RIGHTS, fd.to_bytes(4, sys.byteorder))])

    def close(self):
        if os.name == 'nt':
            self.w.CloseHandle(self.h)
        else:
            self.s.close()


def _handoff(config, call):
    """The worker's exit status, or None when no worker took the call (the hook then runs it itself)."""
    if os.name == 'nt':  # the server copies these handles of this process into the worker
        import msvcrt
        call['pid'], call['handles'] = os.getpid(), [msvcrt.get_osfhandle(fd) for fd in (0, 1, 2)]
    try:
        conn = _Link(config['address'], bytes.fromhex(config['authkey']))
        conn.send(dict(call=call))
        if conn.recv() != 'go':
            conn.close()
            return None
    except (OSError, EOFError, ValueError):
        return None
    if os.name != 'nt':
        try:
            for fd in (0, 1, 2):
                conn.send_fd(fd)
        except (OSError, ValueError):
            sys.stderr.write('ARS warm python: the server ended while taking the call\n')
            os._exit(1)
        import signal

        def forward(signum, frame):
            try:
                conn.send(dict(signal=signum))
            except (OSError, ValueError):
                pass
        for name, handling in call['signals'].items():
            if handling != 'ignore':  # an ignored one stays ignored here and in the worker
                signal.signal(getattr(signal, name), forward)
    import time
    while True:
        try:
            if os.name == 'nt' and not conn.ready():
                time.sleep(.05)  # Ctrl+C interrupts a sleep, not a pipe read
                continue
            reply = conn.recv()
        except KeyboardInterrupt:  # Windows Ctrl+C: the worker stops like a fresh interpreter would
            try:
                conn.send(dict(signal='ctrl_c'))
            except (OSError, ValueError):
                pass
            continue
        except InterruptedError:
            continue
        except (OSError, EOFError, ValueError):
            sys.stderr.write('ARS warm python: the server ended during the call\n')
            os._exit(1)
        if 'exit' in reply:
            return reply['exit']


class _AtSitecustomize:
    """A meta path entry that hands the call over when `site` imports sitecustomize: sys.path is complete then."""

    def __init__(self, config):
        self.config = config

    def find_spec(self, name, path=None, target=None):
        if name != 'sitecustomize':
            return None
        sys.meta_path.remove(self)
        call = _call()
        if call is not None:
            code = _stdlib_only(_handoff, self.config, call)
            if code is not None:
                _exit(code)
        return None


def _config(path):
    import marshal
    try:
        with open(path, 'rb') as f:
            return marshal.load(f)
    except (OSError, ValueError, EOFError, TypeError):
        return None


def hook():
    """Run from the thin venv's .pth while `site` adds the thin venv's site-packages.

    The real interpreter's view: no thin-venv entries on sys.path, its executable and its prefix. `site` reads
    sys.prefix right after this to know the venv's site-packages (site.venv: PREFIXES = [sys.prefix]); its next pass
    over them (addsitepackages) then adds and processes the real interpreter's site-packages like the real interpreter
    does. The handover waits for that: it runs when `site` imports sitecustomize."""
    config = _stdlib_only(_config, os.path.join(sys.prefix, CONFIG))
    if config is None:
        return
    thin = os.path.normcase(os.path.abspath(sys.prefix))
    sys.path[:] = [p for p in sys.path
                   if not (os.path.normcase(os.path.abspath(p or '.')) + os.sep).startswith(thin + os.sep)]
    sys.executable = config['executable']
    sys.prefix, sys.exec_prefix = config['prefix'], config['exec_prefix']
    if LAUNCHER in os.environ:
        os.environ[LAUNCHER] = config['executable']
    if os.environ.get('ARS_WARM_PYTHON', '1') == '0' or not config.get('address'):
        return
    sys.meta_path.insert(0, _AtSitecustomize(config))


# ---------------------------------------------------------------------------------------------------- worker


def _found(names, path):
    """{name: (origin, package folders) or None}: where `path` finds each top-level module name."""
    import importlib.machinery
    found = {}
    for name in names:
        try:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
        except (ImportError, ValueError):
            spec = None
        found[name] = (spec.origin, list(spec.submodule_search_locations or ())) if spec is not None else None
    return found


def _refusal(call, found):
    """Why this worker would differ from a fresh interpreter for `call`, or '': other flags, a -m program that is a
    loaded module, or a top-level module name (of a loaded module, sitecustomize, usercustomize) that the call's sys.path
    finds elsewhere than the worker's did (`found`): a file of the same name in the working directory or script
    folder, another checkout on PYTHONPATH. On refusal the worker is as it was."""
    if call['flags'] != _flags():
        return 'flags'
    if call['mode'] == 'm' and any(name in sys.modules and not hasattr(sys.modules[name], '__path__')
                                   for name in (call['value'], call['value'] + '.__main__')):
        return 'a loaded module'
    here = os.getcwd()
    os.chdir(call['cwd'])  # '' on the call's sys.path is its working directory
    sys.path_importer_cache.clear()  # folders made since an earlier call's check (a cached None finds nothing)
    if _found(found, call['path']) != found:
        os.chdir(here)
        return 'a module found elsewhere'
    return ''


def _take_handles(conn):
    """The caller's stdin/stdout/stderr as fds 0-2 (on Windows the server has copied the handles into this process)."""
    import marshal
    if os.name == 'nt':
        handles = marshal.loads(conn.recv_bytes())
    else:
        from multiprocessing.reduction import recv_handle
        handles = [recv_handle(conn) for _ in range(3)]
    for fd, handle in enumerate(handles):
        if os.name == 'nt':
            import ctypes
            import msvcrt
            temp = msvcrt.open_osfhandle(handle, os.O_RDONLY if fd == 0 else os.O_WRONLY)
            os.dup2(temp, fd)
            os.close(temp)
            ctypes.windll.kernel32.SetStdHandle((-10, -11, -12)[fd], msvcrt.get_osfhandle(fd))
        else:
            os.dup2(handle, fd)
            os.close(handle)


def _stream(fd, spec):
    import io
    newline = None if os.name == 'nt' else '\n'
    raw = io.FileIO(fd, 'rb' if fd == 0 else 'wb', closefd=False)
    raw.name = ('<stdin>', '<stdout>', '<stderr>')[fd]
    buffer = raw if spec['raw'] else (io.BufferedReader(raw) if fd == 0 else io.BufferedWriter(raw))
    text = io.TextIOWrapper(buffer, encoding=spec['encoding'], errors=spec['errors'], newline=newline,
                            line_buffering=spec['line_buffering'], write_through=spec['write_through'])
    text.mode = 'r' if fd == 0 else 'w'
    return text


def _trim(tb):
    """A traceback without this file's frames (a fresh interpreter's starts at the program)."""
    while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
        tb = tb.tb_next
    return tb


def _exit_code(code):
    if code is None or isinstance(code, int):
        return code or 0
    try:
        sys.stderr.write(f'{code}\n')
    except Exception:
        pass
    return 1


def _run(call):
    """Run the call's program like `python` would; returns the exit code."""
    import builtins
    import importlib
    import importlib.machinery
    import types
    sys.path[:] = call['path']
    sys.path_importer_cache.clear()  # new finders, fresh directory listings (importlib.invalidate_caches() would also
    # import importlib.metadata, 0.2 s on Windows, and leave it loaded)
    sys.argv, sys.orig_argv = list(call['argv']), list(call['orig_argv'])
    sys.dont_write_bytecode, sys.pycache_prefix = call['dont_write_bytecode'], call['pycache_prefix']
    main = types.ModuleType('__main__')
    main.__builtins__ = builtins
    sys.modules['__main__'] = main
    mode, value = call['mode'], call['value']
    try:
        if mode == 'm':
            import runpy
            runpy._run_module_as_main(value, alter_argv=True)
        else:
            if mode == 'c':
                main.__loader__ = importlib.machinery.BuiltinImporter
                source, filename = value, '<string>'
            else:
                if mode == 'script':
                    filename = os.path.abspath(value)
                    with open(filename, 'rb') as f:
                        source = f.read()
                else:
                    filename, source = '<stdin>', sys.stdin.buffer.read()
                main.__file__, main.__cached__ = filename, None
                main.__loader__ = importlib.machinery.SourceFileLoader('__main__', filename)
            code = compile(source, filename, 'exec')
            del source
            exec(code, main.__dict__)
    except SystemExit as exc:
        return _exit_code(exc.code)
    except BaseException as exc:
        tb = _trim(exc.__traceback__)
        try:
            sys.excepthook(type(exc), exc.with_traceback(tb), tb)
        except Exception:
            pass
        if isinstance(exc, KeyboardInterrupt):
            if os.name == 'nt':
                return STATUS_CONTROL_C_EXIT
            import atexit
            import signal
            atexit._run_exitfuncs()
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:
                    pass
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGINT)
        return 1
    return 0


def _finish(code):
    """End the worker the way interpreter shutdown ends a program, without tearing down the preloaded modules (about
    1 s for ARS): join non-daemon threads, run atexit callbacks, drop the program's globals (unclosed files close),
    collect, flush stdout/stderr (a failing flush exits 120, as Python does)."""
    import atexit
    import gc
    import threading
    try:
        threading._shutdown()
    except BaseException:
        pass
    atexit._run_exitfuncs()
    main = sys.modules.get('__main__')
    if main is not None:
        main.__dict__.clear()
    gc.collect()
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.closed:
                stream.flush()
        except Exception:
            code = code or 120
    os._exit(code)


def worker():
    """A pool worker: preload, register, take one call, run it, exit with its status."""
    import marshal
    from multiprocessing.connection import Client
    setup = marshal.loads(sys.stdin.buffer.read())
    for name in setup['preload']:  # warm_python.PRELOAD: dotted module names (an import statement each)
        if all(part.isidentifier() for part in name.split('.')):
            try:
                exec(f'import {name}', {})
            except Exception:
                pass
    found = _found({name.partition('.')[0] for name in sys.modules} | {'sitecustomize', 'usercustomize'}, sys.path)
    import gc
    gc.freeze()  # the preloaded objects: the program's collections (and the one at its end) skip them
    warp = sys.modules.get('warp._src.context')
    if warp is not None and getattr(warp, 'runtime', None) is not None:
        return 3  # a preload initialised a device: the calls must do that themselves
    conn = Client(setup['address'])
    conn.send_bytes(bytes.fromhex(setup['authkey']))
    conn.send_bytes(marshal.dumps(dict(worker=setup['key'], token=setup['token'], pid=os.getpid())))
    while True:
        try:
            call = marshal.loads(conn.recv_bytes())
        except (EOFError, OSError):
            return 0
        reason = _refusal(call, found)
        conn.send_bytes(marshal.dumps(reason or 'accept'))
        if not reason:
            break
    _take_handles(conn)
    sys.stdin, sys.stdout, sys.stderr = (_stream(fd, spec) for fd, spec in enumerate(call['stdio']))
    sys.__stdin__, sys.__stdout__, sys.__stderr__ = sys.stdin, sys.stdout, sys.stderr
    if call['signals']:
        import signal
        handlers = dict(ignore=signal.SIG_IGN, default=signal.SIG_DFL, python=signal.default_int_handler)
        for name, handling in call['signals'].items():
            signal.signal(getattr(signal, name), handlers[handling])
    launcher = os.environ.get(LAUNCHER)
    os.environ.clear()
    os.environ.update(call['env'])
    if launcher is not None:
        os.environ[LAUNCHER] = launcher
    del setup, marshal, Client
    return _run(call)  # the connection stays open until the process ends: the server reads the exit from that


if __name__ == '_ars_warm_python':
    hook()
elif __name__ == '_ars_warm_python_worker':
    _finish(worker())
