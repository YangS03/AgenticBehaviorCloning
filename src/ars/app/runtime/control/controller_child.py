"""Child process of ars_run_controller: one agent controller module, driven over JSON lines on stdin/stdout.

Standard library only, started as `python -I -B controller_child.py`; ARS itself is not importable here. Messages
(worker -> child, one reply each): {op: init, source, path, ctx} -> {ok} | {error};
{op: step, obs} -> {cmd, stop, child_ms} | {error}; {op: end} -> {mem} (then the child exits). The module's
print() goes to stderr, which the worker keeps as the run's log.

`--command` runs one shell command of an evaluated agent instead (controller_sandbox.Shell)."""
import json
import sys
import time
import traceback
import types

sys.modules['ars'] = None   # `import ars` raises ImportError: the controller gets plain data only


def _load_filter(default, rules):
    """Load a native-architecture seccomp filter: `rules` are (action, call name, comparison or None)."""
    import ctypes as c

    class Compare(c.Structure):
        _fields_ = [('arg', c.c_uint), ('op', c.c_int), ('a', c.c_uint64), ('b', c.c_uint64)]

    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint, c.POINTER(Compare)]
    lib.seccomp_load.argtypes = [c.c_void_p]
    lib.seccomp_release.argtypes = [c.c_void_p]
    ctx = lib.seccomp_init(default)
    if not ctx:
        raise RuntimeError('seccomp initialization failed')
    for action, name, compare in rules:
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and lib.seccomp_rule_add_array(ctx, action, nr, int(compare is not None),
                                                  c.byref(Compare(*compare)) if compare else None):
            raise RuntimeError('seccomp rule setup failed')
    if lib.seccomp_load(ctx):
        raise RuntimeError('seccomp activation failed')
    lib.seccomp_release(ctx)


ALLOW, REFUSE = 0x7fff0000, 0x00050000   # SCMP_ACT_ALLOW, SCMP_ACT_ERRNO(0)


def restrict_syscalls():
    """Install a native-architecture allowlist before compiling any agent source."""
    import errno
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    calls = ('read write close exit exit_group brk mmap mremap munmap mprotect madvise '
             'fstat newfstatat stat lstat statx openat open lseek getdents64 readlink readlinkat '
             'fcntl pread64 access faccessat getcwd clock_gettime gettimeofday time '
             'rt_sigaction rt_sigprocmask rt_sigreturn getpid gettid futex getrandom')
    _load_filter(REFUSE | errno.EPERM, [(ALLOW, name, None) for name in calls.split()])


def restrict_command():
    """A shell command starts programs, so its filter names what it may not do: reach other processes' memory, change
    namespaces, mounts or limits, load kernel code, or open anything but local sockets."""
    import errno
    calls = ('ptrace process_vm_readv process_vm_writev process_madvise pidfd_open pidfd_getfd pidfd_send_signal kcmp bpf '
             'perf_event_open keyctl add_key request_key mount umount2 pivot_root chroot move_mount fsopen fsconfig fsmount '
             'fspick open_tree mount_setattr unshare setns userfaultfd io_uring_setup io_uring_enter io_uring_register '
             'init_module finit_module delete_module kexec_load kexec_file_load reboot swapon swapoff syslog acct quotactl '
             'quotactl_fd open_by_handle_at name_to_handle_at iopl ioperm modify_ldt settimeofday clock_settime '
             'clock_adjtime adjtimex sethostname setdomainname personality shmget shmat msgget semget memfd_create '
             'memfd_secret fanotify_init lookup_dcookie vhangup sched_setaffinity sched_setscheduler sched_setattr '
             'setpriority ioprio_set move_pages migrate_pages mbind set_mempolicy')
    masked, unequal, local = 7, 1, 1   # SCMP_CMP_MASKED_EQ, SCMP_CMP_NE, AF_UNIX
    namespaces = (0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000)
    _load_filter(ALLOW, [*((REFUSE | errno.EPERM, name, None) for name in calls.split()),
                         (REFUSE | errno.ENOSYS, 'clone3', None),   # libc falls back to clone, whose flags are checked
                         *((REFUSE | errno.EPERM, 'clone', (0, masked, bit, bit)) for bit in namespaces),
                         (REFUSE | errno.EPERM, 'socket', (0, unequal, local, 0))])


def run_command():
    """One shell command as PID 1 of the sandbox. stdin: a JSON line {command, timeout_s, files, limits}, then the file
    bytes; stdout: `ready`, then a JSON line with the result, then the bytes of the new and changed files."""
    import hashlib
    import os
    import resource
    import select
    import signal
    import stat
    import subprocess
    root = '/workspace'
    source, sink = os.fdopen(os.dup(0), 'rb'), os.fdopen(os.dup(1), 'wb')
    sink.write(b'ready\n')
    sink.flush()
    job = json.loads(source.readline())
    given = {}
    for name, size in job['files']:
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = source.read(size)
        with open(path, 'xb') as stream:
            stream.write(data)
        given[name] = hashlib.sha256(data).digest()
    for name in job['folders']:
        os.makedirs(os.path.join(root, name), exist_ok=True)
    del source
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))   # 1, not 0: a crash then starts no core handler on the host
    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (job['max_bytes'], job['max_bytes']))
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
    restrict_command()
    reader, writer = os.pipe()
    started = time.monotonic()
    proc = subprocess.Popen(['/usr/bin/bash', '-c', job['command']], stdin=subprocess.DEVNULL, stdout=writer, stderr=writer,
                            cwd=root, start_new_session=True)
    os.close(writer)
    limit = job['output_chars'] // 2
    first, last, total, code = b'', b'', 0, None

    def drain(wait):
        nonlocal first, last, total
        if not select.select([reader], [], [], wait)[0]:
            return True
        data = os.read(reader, 65536)
        total += len(data)
        room = limit - len(first)
        first += data[:room]
        last = (last + data[room:] if room > 0 else last + data)[-limit:]
        return bool(data)

    def reap(flags):
        nonlocal code
        while True:
            try:
                pid, status = os.waitpid(-1, flags)
            except ChildProcessError:
                return True
            if pid == 0:
                return False
            if pid == proc.pid:
                code = os.waitstatus_to_exitcode(status)

    while code is None and time.monotonic() - started < job['timeout_s']:
        if not drain(.02):
            time.sleep(.02)
        reap(os.WNOHANG)
    timed_out = code is None
    wall = time.monotonic() - started
    while True:   # nothing outlives the call; a process forked while the signal goes out is caught by the next round
        try:
            os.kill(-1, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if reap(os.WNOHANG):
            break
        time.sleep(.005)
    while drain(0) and select.select([reader], [], [], 0)[0]:
        pass
    proc.returncode = code

    def text(data):
        return data.decode('utf-8', 'replace')

    output = text(first) + (f'\n[... {total - len(first) - len(last)} bytes left out ...]\n' if total > len(first) + len(last) else '') + text(last)
    report = dict(exit_code=None if timed_out else code, timed_out=timed_out, wall_s=round(wall, 3), output=output, skipped=[])

    def fail(reason):
        sink.write(json.dumps(dict(error=f'{reason}; the workspace is unchanged. Output: {output[-2000:]}')).encode() + b'\n')
        sink.flush()

    def shown(path):
        return os.path.relpath(path, root).encode('utf-8', 'replace').decode()

    changed, seen, count, size, folders, kept = [], set(), 0, 0, [root], []
    while folders:
        folder = folders.pop()
        try:
            os.chmod(folder, 0o700)
            entries = list(os.scandir(folder))
        except OSError:
            report['skipped'].append(shown(folder))
            continue
        if folder != root:
            kept.append(shown(folder))
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            relative = os.path.relpath(entry.path, root)
            count += 1
            if count > job['max_files']:
                return fail(f"the workspace holds more than {job['max_files']} files")
            if stat.S_ISDIR(info.st_mode) and len(entry.path) < 512:
                folders.append(entry.path)
                continue
            try:
                relative.encode('utf-8')
                if not stat.S_ISREG(info.st_mode) or len(relative) > 400:   # hard-linked names come back as separate copies
                    raise ValueError
                size += info.st_size
                if size > job['max_bytes']:
                    return fail(f"the workspace holds more than {job['max_bytes'] >> 20} MiB")
                os.chmod(entry.path, 0o600)
                digest = hashlib.sha256()
                with open(entry.path, 'rb') as stream:
                    while block := stream.read(1 << 20):
                        digest.update(block)
            except (OSError, ValueError):   # a link, a device, a pipe, or a name the caller could not store
                report['skipped'].append(shown(entry.path))
                continue
            seen.add(relative)
            if given.get(relative) != digest.digest():
                changed.append((relative, entry.path, info.st_size))
    report['skipped'] = report['skipped'][:50]
    report.update(folders=kept, changed=[[name, length] for name, _, length in changed], removed=sorted(set(given) - seen))
    sink.write(json.dumps(report).encode() + b'\n')
    for _, path, _ in changed:
        with open(path, 'rb') as stream:
            while block := stream.read(1 << 20):
                sink.write(block)
    sink.flush()


def main():
    if '--command' in sys.argv:
        return run_command()
    if '--restricted' in sys.argv:
        import os
        os.environ.clear()
        restrict_syscalls()
    protocol, sys.stdout = sys.stdout, sys.stderr
    module, mem = None, {}

    def send(message):
        protocol.write(json.dumps(message, default=repr) + '\n')
        protocol.flush()

    for line in sys.stdin:
        message = json.loads(line)
        op = message['op']
        if op == 'end':
            send(dict(mem=mem))
            return
        try:
            if op == 'init':
                module = types.ModuleType('controller')
                module.__file__ = message['path']
                exec(compile(message['source'], message['path'], 'exec'), module.__dict__)
                if not callable(getattr(module, 'step', None)):
                    raise TypeError('the module defines no step(obs, mem) function')
                init = getattr(module, 'init', None)
                start = init(message['ctx']) if callable(init) else None
                if isinstance(start, dict):
                    mem = start
                send(dict(ok=True))
            else:
                started = time.perf_counter()
                answer = module.step(message['obs'], mem)
                child_ms = (time.perf_counter() - started) * 1e3
                if answer is None:
                    answer = (None, None)
                if not isinstance(answer, (tuple, list)) or len(answer) != 2:
                    raise TypeError(f'step must return (cmd or None, stop_reason or None), not {type(answer).__name__}')
                cmd, stop = answer
                if stop is not None and not isinstance(stop, str):
                    raise TypeError('stop_reason must be a string or None')
                send(dict(cmd=cmd, stop=stop, child_ms=child_ms))
        except Exception:
            send(dict(error=traceback.format_exc(limit=8)))


if __name__ == '__main__':
    main()
