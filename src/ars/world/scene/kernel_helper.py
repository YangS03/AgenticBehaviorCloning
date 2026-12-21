"""Compile the kernels of a cold single-world CUDA start on several cores (``compile_scene`` uses it).

ARS_KERNEL_HELPER: 0 is off, a number is the most compile processes to use; unset, the free cores and memory decide (on
Windows, where it is not tested yet, unset is off).

Warp compiles a module when one of its kernels is first launched, one after the other. The first time the start has to
compile, ``assisted`` starts a helper process that builds the same scene with every kernel launch skipped: that names the
modules in a few seconds, and a pool of compile processes builds them, largest first, into the same kernel cache.
(Processes, not Warp's own ``max_workers`` threads: concurrent compiles in one process slow each other down.)

The real start is not changed: it launches the same kernels in the same order and only finds more of them in the cache.
Both sides claim a module (one file per module in a directory of this start) before they compile it, so neither repeats
the other's work; the start waits for a module the helper has claimed. Warp publishes modules by rename as always, so
other processes may share the cache. A helper that fails, ends or never starts costs only the speed-up.
"""
from contextlib import contextmanager
import heapq
import itertools
import os
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

ENV = 'ARS_KERNEL_HELPER'
MAX_WORKERS = 8
GIB = 1 << 30
# Free memory for the helper (measured: 1.2 GiB), for each compile process (up to 0.45 GiB) and for the start itself (1.6 GiB).
HELPER_BYTES, WORKER_BYTES, RESERVE_BYTES = 2 * GIB, GIB // 2, 3 * GIB
GPU_FREE_BYTES = 6 * GIB  # the helper allocates the scene a second time while it looks for the modules
TEMP_PATH_CHARS = 120      # NVRTC on Linux fails with a temporary directory path above 125 characters
MAX_PASSES = 6            # searches of a scene build that reads back what its launches computed
STALL_S, STALL_CPU_S = 20., 1.  # no finished module and less processor time than this in 20 s: the helper is given up
WAIT_S = 240.             # longest wait for one module where processor time cannot be read (Windows)
_BOOT = ('import struct,sys,pickle;s=sys.stdin.buffer;sys.path[:]=pickle.loads(s.read(struct.unpack("<Q",s.read(8))[0]));'
         'from ars.world.scene.kernel_helper import _helper_main;_helper_main(s)')


def worker_limit(environ=None):
    """Most compile processes ARS_KERNEL_HELPER allows."""
    value = ((os.environ if environ is None else environ).get(ENV) or '').strip()
    if not value:
        return 0 if os.name == 'nt' else MAX_WORKERS
    if not value.isdecimal():
        raise ValueError(f'{ENV} must be a number of processes (0: off), got {value!r}')
    return int(value)


# ---- resources ---------------------------------------------------------------------------------------------------------
def _cgroups():
    """This process's cgroup v2 directory and its parents (limits apply at every level)."""
    try:
        entry = next(line for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    except (OSError, StopIteration):
        return []
    root = Path('/sys/fs/cgroup')
    here = root / entry[3:].lstrip('/')
    return [p for p in (here, *here.parents) if p == root or root in p.parents]


def free_memory():
    """Bytes this process and its children may still take: the host's available memory, or less under a cgroup limit."""
    if os.name == 'nt':
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                'total', 'available', 'total_page', 'available_page', 'total_virtual', 'available_virtual', 'extended')]
        status = Status(length=ctypes.sizeof(Status))
        if not ctypes.WinDLL('kernel32').GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return min(status.available, status.available_page)
    try:
        rows = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        free = int(rows['MemAvailable'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return 0
    for group in _cgroups():
        try:
            limit = (group / 'memory.max').read_text().strip()
            if limit != 'max':
                stat = dict(line.split() for line in (group / 'memory.stat').read_text().splitlines())
                used = int((group / 'memory.current').read_text()) - int(stat.get('inactive_file', 0))
                free = min(free, int(limit) - used)
        except (OSError, ValueError):
            continue
    return max(0, free)


def free_cores():
    """Cores this process may use that are not busy now."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    for group in _cgroups():
        try:
            quota, period = (group / 'cpu.max').read_text().split()
            if quota != 'max':
                cores = min(cores, int(quota) // int(period))
        except (OSError, ValueError):
            continue
    def times():
        with open('/proc/stat') as stat:
            row = [int(v) for v in stat.readline().split()[1:9]]
        return sum(row), row[3] + row[4]  # all, idle and waiting for a disk
    try:
        before = times()
        time.sleep(.1)
        total, idle = (now - then for now, then in zip(times(), before))
        cores = min(cores, round((os.cpu_count() or 1) * idle / max(1, total)))
    except (OSError, ValueError):
        pass
    return cores


def worker_count(limit, cores, memory, gpu_memory):
    """Compile processes for these free resources (one core stays with the start); 0: no helper."""
    if gpu_memory < GPU_FREE_BYTES:
        return 0
    count = min(limit, cores - 1, (memory - HELPER_BYTES - RESERVE_BYTES) // WORKER_BYTES)
    return int(count) if count >= 1 else 0


# ---- claims ------------------------------------------------------------------------------------------------------------
def claim(directory, name):
    """True for the first caller, in any process, that claims module file ``name``."""
    try:
        os.close(os.open(os.path.join(directory, name), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False
    except FileNotFoundError:  # the helper has ended and removed the directory
        return True


def _log(text):
    print(f'ARS kernel helper: {text}', file=sys.stderr, flush=True)


def child_cpu_seconds(pid):
    """Processor time used so far by the child processes of ``pid``; None where /proc does not tell."""
    if not os.path.isdir('/proc/self'):
        return None
    ticks = 0
    for entry in os.scandir('/proc'):
        if entry.name.isdecimal():
            try:
                fields = Path(entry.path, 'stat').read_text().rpartition(')')[2].split()
            except OSError:  # ended meanwhile
                continue
            if int(fields[1]) == pid:
                ticks += int(fields[11]) + int(fields[12])
    return ticks / os.sysconf('SC_CLK_TCK')


# ---- the start's side --------------------------------------------------------------------------------------------------
class _Assist:
    def __init__(self, request, limit):
        self.limit = limit
        self.request, self.process, self.claims, self.tried = request, None, None, False
        self.cache_dirs = set()
        self.own = 0

    def start(self, device):
        self.tried = True
        try:
            workers = worker_count(self.limit, free_cores(), free_memory(), device.free_memory)
            if not workers:
                return
            import warp as wp
            settings = {k: v for k, v in vars(wp.config).items() if not k.startswith('_') and k != 'kernel_cache_dir'
                        and isinstance(v, (bool, int, float, str, type(None)))}
            self.claims = tempfile.mkdtemp(prefix='ars-kernels-')
            scratch = os.path.join(self.claims, 'tmp')  # what the compilers and the helper's solvers write
            os.mkdir(scratch)
            if len(scratch) > TEMP_PATH_CHARS:
                raise OSError(f'the path of the temporary directory is too long for the CUDA compiler: {tempfile.gettempdir()}')
            env = {**os.environ, ENV: '0', 'TMPDIR': scratch, 'TEMP': scratch, 'TMP': scratch}
            payload = [pickle.dumps(sys.path), pickle.dumps(dict(self.request, claims=self.claims, workers=workers,
                                                                 warp_config=settings))]
            flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            with open(os.path.join(self.claims, 'log.txt'), 'wb') as log:
                self.process = subprocess.Popen([sys.executable, '-B', '-c', _BOOT], stdin=subprocess.PIPE, stdout=log,
                                                stderr=log, env=env, creationflags=flags)
            for part in payload:
                self.process.stdin.write(struct.pack('<Q', len(part)) + part)
            self.process.stdin.flush()  # stays open: the helper ends when it closes, also when this process dies
            _log(f'cold kernel cache, compiling with {workers} processes ({ENV}=0 turns this off)')
        except Exception as error:  # noqa: BLE001 - the start goes on without a helper
            _log(f'not used ({type(error).__name__}: {error})')
            self.stop()

    def wait(self, name, files):
        """Wait for the module the helper claimed, as long as its compile processes make progress; False when the start
        has to compile it."""
        begin = checked = time.monotonic()
        before = self.progress()
        failed = os.path.join(self.claims, name + '.failed')
        while True:
            alive = self.process.poll() is None
            if all(os.path.exists(f) for f in files):
                return True
            if not alive or os.path.exists(failed):
                return False
            now = time.monotonic()
            if now - checked >= STALL_S:
                checked, (done, cpu), after = now, before, self.progress()
                if now - begin >= WAIT_S if cpu is None else after[0] == done and after[1] - cpu < STALL_CPU_S:
                    break
                before = after
            time.sleep(.01)
        _log(f'stopped, no progress while the start waited for {name}; the start goes on without it')
        self.stop()
        return False

    def progress(self):
        """(finished modules, processor seconds of the compile processes or None)."""
        return sum(1 for _ in Path(self.claims).glob('*.done')), child_cpu_seconds(self.process.pid)

    def stop(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.kill()
            process.wait()
            for directory in self.cache_dirs:  # what Warp was building there when the helper ended
                for left in Path(directory).glob(f'wp_*_p{process.pid}_t*'):
                    shutil.rmtree(left, ignore_errors=True)
        if self.claims is not None:
            shutil.rmtree(self.claims, ignore_errors=True)
            self.claims = None


@contextmanager
def assisted(config, *, device, cache, **options):
    """Help the cold compiles of the scene build in the body; ``options`` are its other compile_scene arguments."""
    limit = worker_limit()
    if not limit or not str(device).startswith('cuda'):
        yield None
        return
    from warp._src import context
    assist = _Assist(dict(config=config, device=device, cache=str(cache), options=options), limit)
    compile_module = context.Module._compile

    def compile_or_wait(module, device=None, output_dir=None, output_name=None, output_arch=None, use_ptx=None, options=None):
        def compile_here():
            return compile_module(module, device, output_dir, output_name, output_arch, use_ptx, options)
        if device is None or not device.is_cuda or not (output_dir and output_name and options):
            return compile_here()
        meta = module._get_meta_name(block_dim=options['block_dim'])
        files = [os.path.join(output_dir, output_name), os.path.join(output_dir, meta)]
        if all(os.path.exists(f) for f in files):
            return compile_here()
        if not assist.tried:
            assist.start(device)
        if assist.process is not None:
            assist.cache_dirs.add(os.path.dirname(output_dir))
            if not claim(assist.claims, output_name) and assist.wait(output_name, files):
                return True
        assist.own += 1
        return compile_here()

    context.Module._compile = compile_or_wait
    try:
        yield assist
    finally:
        context.Module._compile = compile_module
        if assist.process is not None:
            code = assist.process.poll()
            _log(f'{assist.own} modules compiled by the start, the others by the helper'
                 + (f'; the helper ended early (exit code {code})' if code else ''))
        assist.stop()


# ---- the helper's side -------------------------------------------------------------------------------------------------
class _Skip(Exception):
    """A launch whose module is being compiled: the helper does not run it."""


class _Claimed(Exception):
    """The start compiles this module itself."""


class _LargestFirst:
    """Compile slots; a free one goes to the waiting module with the largest source."""

    def __init__(self):
        self.free, self.waiting, self.changed, self.count = 0, [], threading.Condition(), itertools.count()

    def release(self, *_):
        with self.changed:
            self.free += 1
            self.changed.notify_all()

    def acquire(self, size):
        with self.changed:
            entry = -size, next(self.count)
            heapq.heappush(self.waiting, entry)
            self.changed.wait_for(lambda: self.free and self.waiting[0] == entry)
            heapq.heappop(self.waiting)
            self.free -= 1
            self.changed.notify_all()


def _end_with(wait, directory=None):
    """End this process at once when ``wait`` returns; remove ``directory`` first."""
    def watch():
        try:
            wait()
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)
        finally:
            os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _worker_init():
    import multiprocessing
    _end_with(multiprocessing.parent_process().join)
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    wp.init()


def _worker_ready():
    time.sleep(.05)


def _worker_build(claims, name, args, kwargs):
    if not claim(claims, name):
        return False
    from warp._src import build
    # Every module would write its own precompiled header of 75 MB, which no other module can use.
    build.build_cuda(*args, **dict(kwargs, use_precompiled_headers=False, pch_dir=None))
    return True


def _helper_main(stream):
    request = pickle.loads(stream.read(struct.unpack('<Q', stream.read(8))[0]))
    _end_with(stream.read, request['claims'])
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    # The compile processes need no GPU: they are started without one.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    builders = ProcessPoolExecutor(request['workers'], mp_context=multiprocessing.get_context('spawn'), initializer=_worker_init)
    slots = _LargestFirst()
    for _ in range(request['workers']):
        builders.submit(_worker_ready).add_done_callback(slots.release)
    if visible is None:
        del os.environ['CUDA_VISIBLE_DEVICES']
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = visible
    try:
        _search(request, builders, slots, ThreadPoolExecutor(512))
    except BaseException:  # noqa: BLE001 - modules found so far are still compiled
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
    for future in _jobs.values():
        future.exception()
    shutil.rmtree(request['claims'], ignore_errors=True)  # the start may be killed later
    os._exit(0)


_jobs = {}


def _search(request, builders, slots, threads):
    """Build the scene with launches skipped; every module it needs is handed to ``builders``."""
    import warp as wp
    from warp._src import build, context
    for name, value in request['warp_config'].items():
        setattr(wp.config, name, value)
    claims, local = request['claims'], threading.local()
    load, launch, suggested = context.Module.load, context.launch, context.get_suggested_block_size

    def build_cuda(cu_path, arch, output_path, **kwargs):
        name = os.path.basename(output_path)
        local.generated.set()
        slots.acquire(os.path.getsize(cu_path))
        try:
            built = builders.submit(_worker_build, claims, name, (cu_path, arch, output_path), kwargs).result()
        except Exception:
            Path(claims, name + '.failed').touch()
            raise
        finally:
            slots.release()
        if not built:
            raise _Claimed(name)
        Path(claims, name + '.done').touch()

    def compile_job(module, device, block_dim, generated):
        local.generated = generated
        name = None
        try:
            module.get_module_hash(block_dim)
            name = module._get_compile_output_name(device, block_dim=block_dim)
            if os.path.exists(os.path.join(claims, name)):
                return
            directory = os.path.join(wp.config.kernel_cache_dir, module.get_module_identifier(block_dim))
            module._compile(device, directory, name, module._get_compile_arch(device), options=module.resolved_options[block_dim])
        except _Claimed:
            shutil.rmtree(f'{directory}_p{os.getpid()}_t{threading.get_ident()}', ignore_errors=True)
        finally:
            generated.set()

    def load_module(module, device, block_dim=None, *args, **kwargs):
        device = context.runtime.get_device(device)
        if not device.is_cuda or args or kwargs:
            return load(module, device, block_dim, *args, **kwargs)
        block_dim = block_dim if block_dim is not None else module.options['block_dim']
        key = module, module.get_module_hash(block_dim), block_dim
        if key not in _jobs:
            generated = threading.Event()
            _jobs[key] = threads.submit(compile_job, module, device, block_dim, generated)
            generated.wait()  # the source is written before the scene build can add kernels to the module
        if getattr(local, 'launching', 0):
            raise _Skip
        # Not a launch (a recorded command, for example): this one needs the compiled module now, from either side.
        _jobs[key].result()
        name = module._get_compile_output_name(device, block_dim=block_dim)
        directory = Path(wp.config.kernel_cache_dir, module.get_module_identifier(block_dim))
        deadline = time.monotonic() + WAIT_S
        while not ((directory / name).exists() and (directory / module._get_meta_name(block_dim=block_dim)).exists()):
            if time.monotonic() > deadline:
                raise TimeoutError(f'module {name} was not compiled')
            time.sleep(.01)
        return load(module, device, block_dim)

    launches, real = 0, 0

    def skip_launch(*args, **kwargs):
        nonlocal launches
        launches += 1
        if launches <= real or kwargs.get('record_cmd') or len(args) > 10 and args[10]:
            return launch(*args, **kwargs)
        local.launching = getattr(local, 'launching', 0) + 1
        try:
            return launch(*args, **kwargs)
        except _Skip:
            return None
        finally:
            local.launching -= 1

    def block_size(kernel, device=None):
        """The real answer needs the compiled kernel. It only sizes launches, so a typical one does; where a solver bakes
        it into another kernel, a wrong guess costs one unused module."""
        device = context.runtime.get_device(device)
        if not device.is_cuda or launches < real:
            return suggested(kernel, device)
        local.launching = getattr(local, 'launching', 0) + 1
        try:
            load_module(kernel.module, device)
        except _Skip:
            pass
        finally:
            local.launching -= 1
        return 256, 256

    build.build_cuda = build_cuda
    context.Module.load = load_module
    context.launch = wp.launch = skip_launch
    context.get_suggested_block_size = wp.get_suggested_block_size = block_size
    from ars.world.scene.compiler import compile_scene
    passes = 1
    while True:
        launches = 0
        try:
            compile_scene(request['config'], device=request['device'], cache=request['cache'], **request['options'])
            return
        except Exception as error:  # noqa: BLE001 - whatever the scene build raised
            # The build read back what a skipped launch computes. Build again, with the launches up to here run.
            if launches <= real or passes == MAX_PASSES:
                raise
            _log(f'search restarted after {launches} launches ({type(error).__name__}: {error})')
            real, passes = launches, passes + 1
