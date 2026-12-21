"""Run agent code in a private Linux filesystem, PID and network namespace: a controller module (argv), or one shell
command of an evaluated agent (Shell). Only the paths mounted here exist inside; the runner (controller_child.py)
adds the system call filter before any agent code starts.

Shell keeps nothing on the host: the workspace files travel through the runner's stdin and stdout, the command works
on a copy in memory, and the caller stores what comes back. A systemd user scope bounds memory and process count for
everything the command starts; the runner is PID 1 of the namespace, so its exit ends every process left behind."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
import sysconfig

MEMORY_BYTES = 2 << 30     # processes and files of one command together
TASKS = 96                 # processes and threads
CPUS = 2
WALL_S = 120               # longest command
FILES, FILE_BYTES = 2000, 256 << 20   # workspace limits after a command
OUTPUT_CHARS = 16000
PACKAGES = dict(numpy='numpy', scipy='scipy', PIL='pillow', cv2='opencv_python_headless')   # module -> its .libs folder
TOOLS = ('awk base64 basename bash bc cat chmod cmp comm cp cut date diff dirname echo env expr false find fold grep gzip head join '
         'ln ls md5sum mkdir mktemp mv nl od paste printf pwd readlink realpath rm rmdir sed seq sh sha256sum sleep sort '
         'split stat tac tail tar tee test timeout touch tr true uniq wc xargs').split()


def _namespace(child, python):
    bwrap = shutil.which('bwrap')
    if sys.platform != 'linux' or not bwrap:
        raise ValueError('controller sandbox unavailable')
    return [bwrap, '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
            '--clearenv', '--ro-bind', '/usr/lib', '/usr/lib', '--symlink', 'usr/lib', '/lib',
            '--ro-bind-try', '/usr/lib64', '/usr/lib64', '--symlink', 'usr/lib64', '/lib64',
            '--ro-bind', str(python), str(python), '--ro-bind', str(child), '/runner.py']


def _system_python():
    # Use the distribution interpreter: the worker venv and checkout stay outside.
    return Path('/usr/bin/python3').resolve(strict=True)


def argv(child, directory):
    python = _system_python()
    return [*_namespace(child, python), '--ro-bind', str(directory), '/work', '--chdir', '/work', '--remount-ro', '/',
            str(python), '-I', '-B', '-S', '/runner.py', '--restricted']


def packages():
    """The Python packages a command can import: {name in the sandbox: folder on the host}."""
    found = {}
    for module, project in PACKAGES.items():
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            continue
        folder = Path(spec.origin).parent
        found[module] = folder.resolve(strict=True)
        libs = folder.parent/f'{project}.libs'
        if libs.is_dir():
            found[libs.name] = libs.resolve(strict=True)
    return found


def command_argv(child):
    """The sandbox of one shell command: system libraries, the utilities named in TOOLS, this interpreter's standard
    library and packages() read-only; /workspace and /tmp in memory. No /proc, /sys, /etc, home or network."""
    python = _system_python()
    out = [*_namespace(child, python), '--as-pid-1', '--uid', '1000', '--gid', '1000', '--hostname', 'sandbox',
           '--symlink', 'usr/bin', '/bin']
    for name in TOOLS:
        file = Path('/usr/bin', name)
        if file.exists():
            out += ['--ro-bind', str(file.resolve(strict=True)), str(file)]
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    library = Path(sysconfig.get_path('stdlib')).resolve(strict=True)
    out += ['--ro-bind', str(Path(sys.executable).resolve(strict=True)), f'/opt/python/bin/{version}',
            '--ro-bind', str(library), f'/opt/python/lib/{version}']
    if (library/'site-packages').is_dir():
        out += ['--tmpfs', f'/opt/python/lib/{version}/site-packages', '--remount-ro', f'/opt/python/lib/{version}/site-packages']
    for name in ('python', 'python3'):
        out += ['--symlink', f'/opt/python/bin/{version}', f'/usr/bin/{name}']
    for name, folder in packages().items():
        out += ['--ro-bind', str(folder), f'/opt/packages/{name}']
    environment = dict(PATH='/usr/bin', HOME='/workspace', LANG='C.UTF-8', PYTHONPATH='/opt/packages', TMPDIR='/tmp',
                       PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS=str(CPUS))
    for key, value in environment.items():
        out += ['--setenv', key, value]
    return [*out, '--dev', '/dev', '--tmpfs', '/dev/shm', '--remount-ro', '/dev', '--tmpfs', '/tmp', '--tmpfs', '/workspace',
            '--chdir', '/workspace', '--remount-ro', '/', str(python), '-I', '-B', '-S', '/runner.py', '--command']


def _limited(argv):
    """`argv` in its own systemd user scope with hard memory and process limits, and the environment that needs."""
    runner = shutil.which('systemd-run')
    if runner is None:
        raise ValueError('command sandbox unavailable: no systemd-run')
    runtime = f'/run/user/{os.getuid()}'
    scope = [runner, '--user', '--scope', '--quiet', '--collect', '-p', f'MemoryMax={MEMORY_BYTES}', '-p', 'MemorySwapMax=0',
             '-p', f'TasksMax={TASKS}', '--', *argv]
    return scope, dict(PATH='/usr/bin:/bin', XDG_RUNTIME_DIR=runtime, DBUS_SESSION_BUS_ADDRESS=f'unix:path={runtime}/bus')


def _check_limits(pid):
    """Refuse a scope whose limits the kernel does not hold (a host without delegated memory or pids control)."""
    entry = next((line for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if line.startswith('0::')), None)
    if entry is None:
        raise ValueError('command sandbox unavailable: no unified cgroup')
    group = Path('/sys/fs/cgroup')/entry[3:].lstrip('/')
    for name, limit in (('memory.max', MEMORY_BYTES), ('memory.swap.max', 0), ('pids.max', TASKS)):
        text = (group/name).read_text().strip()
        if text == 'max' or int(text) > limit:
            raise ValueError(f'command sandbox unavailable: {name} is not enforced')


class Shell:
    """One command at a time on a copy of the caller's files."""

    def __init__(self, child):
        self.child = child

    async def run(self, command, timeout_s, files, folders=()):
        """`files`: {relative path: bytes}, `folders`: relative paths. (report, changed {path: bytes}, removed [path],
        folders [path]); report holds exit_code, timed_out, wall_s, output and skipped. ValueError: the sandbox could not run it or a limit was exceeded; the
        workspace is then unchanged."""
        argv, environment = _limited(command_argv(self.child))
        cores = sorted(os.sched_getaffinity(0))
        cores = ','.join(map(str, random.sample(cores, min(CPUS, len(cores)))))
        proc = await asyncio.create_subprocess_exec(
            '/usr/bin/taskset', '-c', cores, *argv, env=environment, cwd='/', stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=16 << 20)
        try:
            async with asyncio.timeout(timeout_s + 30):
                if await proc.stdout.readline() != b'ready\n':
                    raise ValueError('command sandbox unavailable: it did not start')
                _check_limits(proc.pid)
                names = list(files)
                proc.stdin.write(json.dumps(dict(command=command, timeout_s=timeout_s, output_chars=OUTPUT_CHARS,
                                                 max_files=FILES, max_bytes=FILE_BYTES, folders=list(folders),
                                                 files=[[name, len(files[name])] for name in names])).encode() + b'\n')
                for name in names:
                    proc.stdin.write(files[name])
                    await proc.stdin.drain()
                await proc.stdin.drain()
                line = await proc.stdout.readline()
                if not line.endswith(b'\n'):
                    raise ValueError(f'the command was stopped: it exceeded the memory limit of {MEMORY_BYTES >> 20} MiB '
                                     '(files in /workspace and /tmp count too); the workspace is unchanged')
                report = json.loads(line)
                if 'error' in report:
                    raise ValueError(report['error'])
                rows = report.pop('changed')
                if len(rows) > FILES or sum(size for _, size in rows) > FILE_BYTES:
                    raise ValueError('the command returned more files than allowed')
                changed = {}
                for name, size in rows:
                    changed[name] = await proc.stdout.readexactly(size)
                return report, changed, report.pop('removed'), report.pop('folders')
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            raise ValueError('the command was stopped and the workspace is unchanged') from None
        finally:
            if proc.returncode is None:
                proc.kill()   # bwrap: --die-with-parent ends the namespace with it
            await proc.wait()
