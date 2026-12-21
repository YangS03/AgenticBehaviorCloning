"""Host-wide locks shared by tools/dev/windows_gate.py and tools/dev/perf_guard.py.

Every lock is an OS file lock (msvcrt on Windows, fcntl elsewhere) on <dir>/<name>.lock, so it is released when
the holding process exits, however it exits; a killed gate never leaves a stale lock. <name>.owner next to it
says who holds it (informational only).

- test-<i>.lock  the test phase of a gate holds one of N slots (a semaphore of N concurrent test phases);
- perf.lock      the perf phase of a gate holds it exclusively;
- perfwait-<i>.lock  a perf phase that wants the host holds one from its request until it releases the perf lock
                 (writer-preferring priority): while any is held, NEW test phases wait; running ones finish, then the
                 perf phase measures on a host without test phases;
- perf_guard samples the test slots while it measures: a slot held across two consecutive samples means another
                 gate's tests overlapped; a slot held in one sample only is a momentary probe (transient), not a test.
- a test phase waiting behind a perf request never touches a test slot: it checks the requests first and takes a slot
                 only when none is pending (then checks once more, so a perf phase never misses it).

Heavy jobs outside windows_gate use the same slots through heavy_job() (a full `compare_test_results.py record`)
and perf_job() (a standalone `perf_guard.py measure`), so every tool gets the semaphore, the perf priority and the
contamination check for free. They are on by default on Windows hosts (the shared Windows test host; Linux
records are queued by their own runner); ARS_HOST_LOCKS=1 / 0 forces them on / off. The number of test slots is
ARS_HOST_TEST_SLOTS when set, else 3.
"""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

DEFAULT_TEST_SLOTS = 3  # conservative default for shared workstations
WAITING_REPEAT_S = 600  # a waiting caller is told the current holders again at most this often


def test_slots(environ=None):
    """Host test slots: ARS_HOST_TEST_SLOTS when set, else 3."""
    value = (os.environ if environ is None else environ).get('ARS_HOST_TEST_SLOTS', '').strip()
    return int(value) if value else DEFAULT_TEST_SLOTS


class FileLock:
    def __init__(self, path):
        self.path = Path(path)
        self.handle = None

    def try_acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, 'a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self.handle = handle
        return True

    def release(self):
        if self.handle is None:
            return
        try:
            if os.name == 'nt':
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self.handle.close()
            self.handle = None


def _owner(lock, owner):
    try:
        lock.path.with_suffix('.owner').write_text(json.dumps(dict(owner or {}, pid=os.getpid(), since=time.strftime('%Y-%m-%dT%H:%M:%S'))),
                                                   encoding='utf-8')
    except OSError:
        pass


def held_locks(directory, prefix):
    """{lock file name: owner record} of the currently held <prefix>*.lock files (probe: a lock that can be taken is
    free). The owner record is the last one written for that file: informational, it may name an earlier holder."""
    held = {}
    for path in sorted(Path(directory).glob(f'{prefix}*.lock')):
        lock = FileLock(path)
        if lock.try_acquire():
            lock.release()
            continue
        try:
            held[path.name] = json.loads(path.with_suffix('.owner').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            held[path.name] = {'lock': path.name}
    return held


def holders(directory, prefix):
    """Owner records of the currently held <prefix>*.lock files."""
    return list(held_locks(directory, prefix).values())


def pid_alive(pid):
    """Whether a process with this pid exists (an owner record of a dead process is stale)."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire(directory, prefix, count, *, owner=None, poll=5., timeout=None, waiting=None):
    """Take one of <prefix>-0..count-1 (count 1 = an exclusive lock). Returns (lock, waited seconds), or (None, waited)
    after `timeout` seconds. waiting(holders) is called when the first try finds every slot taken and again every
    WAITING_REPEAT_S seconds while it waits, with the holders of that moment."""
    started = time.monotonic()
    told = None
    while True:
        for index in range(count):
            lock = FileLock(Path(directory) / f'{prefix}-{index}.lock')
            if lock.try_acquire():
                if owner is not False:  # False: the caller writes the owner record itself
                    _owner(lock, owner)
                return lock, time.monotonic() - started
        if waiting is not None and (told is None or time.monotonic() - told >= WAITING_REPEAT_S):
            waiting(holders(directory, prefix + '-'))
            told = time.monotonic()
        if timeout is not None and time.monotonic() - started >= timeout:
            return None, time.monotonic() - started
        time.sleep(poll)


PERF_REQUESTS = 16  # perfwait-<i> slots: perf phases that may wait for the host at once


def acquire_test_slot(directory, count, *, owner=None, priority=True, poll=5., timeout=None, waiting=None, yielding=None):
    """A test slot that yields to waiting perf phases: while any perfwait lock is held a new test phase does not start
    (priority=False ignores them: the emergency escape hatch). Pending requests are checked before any slot is touched,
    so a waiting test phase never holds a slot, not even for a moment, while a perf phase measures. After a slot is
    taken the requests are checked once more, so a perf phase that sees no test slot held never misses a test phase
    about to start. Returns (lock or None after timeout, waited seconds, of which yielded to perf seconds)."""
    started, yielded, told = time.monotonic(), 0., False

    def pending_perf():
        if not priority:
            return []
        # A perf lock holder counts too unless it says priority False (--no-perf-priority); an owner record without the
        # key is a gate from before perf priority, which never registered a perfwait request.
        found = holders(directory, 'perfwait-') + [h for h in holders(directory, 'perf-') if h.get('priority', True)]
        return list({(h.get('work'), h.get('pid')): h for h in found}.values())  # perfwait + perf of one phase

    while True:
        pending = pending_perf()
        lock = None
        if not pending:
            left = None if timeout is None else max(0., timeout - (time.monotonic() - started))
            lock, _ = acquire(directory, 'test', count, owner=False, poll=poll, timeout=left, waiting=None if told else waiting)
            if lock is None:
                return None, time.monotonic() - started, yielded
            pending = pending_perf()
            if not pending:
                _owner(lock, owner)  # only a slot that is kept gets an owner record (a yielding attempt leaves none)
                return lock, time.monotonic() - started, yielded
            lock.release()
        if yielding is not None and not told:
            yielding(pending)
        told = True
        paused = time.monotonic()
        time.sleep(poll)
        yielded += time.monotonic() - paused
        if timeout is not None and time.monotonic() - started >= timeout:
            return None, time.monotonic() - started, yielded


class PerfHold:
    """The perf phase's locks and timings: lock_wait_s (for the exclusive perf lock), drain_s (running test phases
    finishing), drained, and after release() run_s and tests_blocked_s (request to release: how long new test phases
    were held back by this perf phase)."""

    def __init__(self, intent, lock, requested, lock_wait_s, drain_s, drained):
        self.intent, self.lock, self.requested = intent, lock, requested
        self.lock_wait_s, self.drain_s, self.drained = lock_wait_s, drain_s, drained
        self.started = time.monotonic()
        self.run_s = self.tests_blocked_s = None

    def release(self):
        if self.lock is None:
            return
        self.lock.release()
        if self.intent is not None:
            self.intent.release()
        now = time.monotonic()
        self.run_s = now - self.started
        self.tests_blocked_s = now - self.requested if self.intent is not None else 0.
        self.lock = self.intent = None

    def timings(self):
        return dict(perf_wait_s=self.lock_wait_s, perf_drain_s=self.drain_s, perf_drained=self.drained,
                    perf_run_s=self.run_s, tests_blocked_s=self.tests_blocked_s)


def acquire_perf(directory, *, owner=None, priority=True, poll=5., drain_timeout=7200., waiting=None, draining=None):
    """Perf phase: register the request (priority), take the exclusive perf lock, then wait up to drain_timeout for the
    running test phases to finish (priority). Without priority it only takes the perf lock."""
    requested = time.monotonic()
    owner = dict(owner or {}, priority=bool(priority))
    intent = acquire(directory, 'perfwait', PERF_REQUESTS, owner=owner, poll=poll)[0] if priority else None
    lock, lock_wait = acquire(directory, 'perf', 1, owner=owner, poll=poll, waiting=waiting)
    drain_started, drained, told = time.monotonic(), True, False
    while priority:
        running = holders(directory, 'test-')
        if not running:
            break
        if draining is not None and not told:
            draining(running)
            told = True
        if time.monotonic() - drain_started >= drain_timeout:
            drained = False
            break
        time.sleep(poll)
    return PerfHold(intent, lock, requested, lock_wait, time.monotonic() - drain_started, drained)


class GpuLease:
    """Host-wide shared/exclusive lease on one GPU, across every process of the host (both records of a gate pair).

    Ordinary CUDA test processes hold it shared, so they run together as before; a process whose peak would not fit
    beside the others (exclusive GPU modules or the serial retry of an out-of-memory failure) holds it
    exclusively. Writer-preferring: an exclusive request holds the turnstile <key>.turn while it waits, so new shared
    holders queue behind it and the running ones drain. fcntl.flock on <dir>/gpu-<key>.lock, released when the holder
    exits however it exits. A no-op on Windows (one record per GPU there) and with ARS_GPU_LEASE=0."""

    def __init__(self, directory, key):
        self.lock = Path(directory) / f'gpu-{key}.lock'
        self.turn = Path(directory) / f'gpu-{key}.turn'

    @staticmethod
    def active(environ=None):
        value = (os.environ if environ is None else environ).get('ARS_GPU_LEASE', '').strip().lower()
        return os.name != 'nt' and value not in ('0', 'off', 'false', 'no')

    @contextlib.contextmanager
    def hold(self, exclusive):
        """Yields the seconds waited."""
        import fcntl
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with open(self.turn, 'a+b') as turn, open(self.lock, 'a+b') as lock:
            fcntl.flock(turn.fileno(), fcntl.LOCK_EX)
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            finally:
                fcntl.flock(turn.fileno(), fcntl.LOCK_UN)
            try:
                yield time.monotonic() - started
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def enabled(environ=None):
    """ARS_HOST_LOCKS 1/on/true/yes forces the host locks on, 0/off/false/no off; unset: on for Windows hosts."""
    value = (os.environ if environ is None else environ).get('ARS_HOST_LOCKS', '').strip().lower()
    if value in ('1', 'on', 'true', 'yes'):
        return True
    if value in ('0', 'off', 'false', 'no'):
        return False
    return os.name == 'nt'


def default_lock_dir():
    """ARS_HOST_LOCK_DIR, else <ArtifactRoot>/locks/windows-gate resolved like the launchers (tools/launch/artifact_root.py)."""
    if os.environ.get('ARS_HOST_LOCK_DIR'):
        return Path(os.environ['ARS_HOST_LOCK_DIR'])
    import importlib.util
    spec = importlib.util.spec_from_file_location('ars_artifact_root', Path(__file__).resolve().parents[2] / 'tools/launch/artifact_root.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Path(module.resolve()['path']) / 'locks' / 'windows-gate'


def _say(message):
    print(message, file=sys.stderr, flush=True)


@contextlib.contextmanager
def heavy_job(name, *, lock_dir=None, slots=None, priority=True, use=None, poll=5., log=_say):
    """Hold one test slot for a heavy job, honouring perf priority exactly like windows_gate's test phase.
    Yields {enabled, lock_dir, wait_s, yield_s}; enabled False (no locks) when use is False or the host locks are off."""
    if not (enabled() if use is None else use):
        yield dict(enabled=False)
        return
    directory = Path(lock_dir) if lock_dir else default_lock_dir()
    slots = slots or test_slots()
    names = lambda held: ', '.join(str(h.get('work', h.get('lock', '?'))) for h in held)
    slot, waited, yielded = acquire_test_slot(
        directory, slots, owner=dict(work=name, phase='heavy'), priority=priority, poll=poll,
        waiting=lambda held: log(f'host locks: waiting for a test slot ({len(held)} of {slots} held: {names(held)})'),
        yielding=lambda held: log(f'host locks: waiting, a perf phase has priority ({names(held)})'))
    info = dict(enabled=True, lock_dir=str(directory), slots=slots, wait_s=round(waited, 1), yield_s=round(yielded, 1))
    log(f'host locks: test slot taken after {waited:.0f} s ({yielded:.0f} s yielding to perf)')
    try:
        yield info
    finally:
        slot.release()


@contextlib.contextmanager
def perf_job(name, *, lock_dir=None, priority=True, use=None, poll=5., drain_timeout=7200., log=_say):
    """The exclusive perf lock, with priority over new test phases, for a standalone perf measurement (windows_gate's
    perf phase calls acquire_perf itself). Yields {enabled, lock_dir, perf_wait_s, perf_drain_s, ...}."""
    if not (enabled() if use is None else use):
        yield dict(enabled=False)
        return
    directory = Path(lock_dir) if lock_dir else default_lock_dir()
    hold = acquire_perf(directory, owner=dict(work=name, phase='perf'), priority=priority, poll=poll, drain_timeout=drain_timeout,
                        waiting=lambda held: log('host locks: waiting for the perf lock'),
                        draining=lambda held: log('host locks: perf lock taken; waiting for running test phases to finish'))
    info = dict(enabled=True, lock_dir=str(directory), **hold.timings())
    log(f'host locks: perf starts after {hold.lock_wait_s:.0f} s for the lock and {hold.drain_s:.0f} s of drain')
    try:
        yield info
    finally:
        hold.release()
        info.update(hold.timings())
