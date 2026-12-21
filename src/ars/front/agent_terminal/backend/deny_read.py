"""Host-wide record of the agent sessions on this host and the paths their sandboxes may not read (config.DENY_READ_SWITCH).

On Windows the Codex sandbox turns each denied path into a persistent DENY ACE for the CodexSandboxUsers group, which
every Codex sandbox on the host then has. So sessions with different deny sets (a session without one included) never
run at the same time on one host: the later one fails to start. A session removes the ACEs it added when it closes,
unless a live session denies the same path; a crashed session's are removed when the next session starts (its record
stays in state_dir()). Elsewhere a deny lasts only as long as the sandboxed process, and nothing is recorded.
"""
import json
import os
from pathlib import Path
import subprocess
import uuid

HOST_WIDE = os.name == 'nt'
GROUP = 'CodexSandboxUsers'


def state_dir():
    """<artifact root>/agent-sessions (ars.base.records.artifacts.artifact_home), beside ARS's other runtime state."""
    from ars.base.records.artifacts import artifact_home
    return artifact_home()['path'] / 'agent-sessions'


def remove_ace(path):
    subprocess.run(['icacls', str(path), '/remove:d', GROUP], check=True, capture_output=True)


def _lock(stream, wait=False):
    if os.name == 'nt':
        import msvcrt
        stream.seek(0)
        while True:  # LK_LOCK gives up after 10 s; another session may be removing ACEs from a large tree
            try:
                return msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            except OSError:
                if not wait:
                    raise
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))


def _unlock(stream):
    if os.name == 'nt':
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    stream.close()


def _live(lock):
    """Whether the session that holds `lock` still runs (a dead one's lock is free)."""
    with lock.open('a+b') as stream:
        try:
            _lock(stream)
        except OSError:
            return True
        _unlock(stream)
        return False


def _sweep(folder):
    """Remove the ACEs of every ended session that no live session shares, and its record; return the deny sets of the
    live sessions and of ended ones whose ACEs could not be removed."""
    records = {path: json.loads(path.read_text(encoding='utf-8'))['deny_read'] for path in folder.glob('*.json')}
    live = {path: deny for path, deny in records.items() if _live(path.with_suffix('.lock'))}
    held = {p for deny in live.values() for p in deny}
    kept = list(live.values())
    for path, deny in records.items():
        if path in live:
            continue
        try:
            for denied in sorted(set(deny) - held):
                if Path(denied).exists():
                    remove_ace(denied)
        except (OSError, subprocess.CalledProcessError):
            kept.append(deny)
            continue
        path.unlink()
        path.with_suffix('.lock').unlink(missing_ok=True)
    return kept


class HostSession:
    def __init__(self, deny_read):
        self.deny = sorted(map(str, deny_read))
        self.stream = None

    def _host(self, change):
        folder = state_dir()
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'host.lock').open('a+b') as host:
            _lock(host, wait=True)
            try:
                return change(folder)
            finally:
                _unlock(host)

    def open(self):
        if HOST_WIDE:
            self._host(self._register)
        return self

    def _register(self, folder):
        other = next((deny for deny in _sweep(folder) if deny != self.deny), None)
        if other is not None:
            raise RuntimeError(f'another agent session on this host has deny_read {other} and this one {self.deny}: '
                               'sessions with different deny sets do not run at the same time (see SETUP.md)')
        name = folder / f'{os.getpid()}-{uuid.uuid4().hex[:8]}'
        self.stream = name.with_suffix('.lock').open('a+b')
        _lock(self.stream)
        name.with_suffix('.json').write_text(json.dumps(dict(pid=os.getpid(), deny_read=self.deny)), encoding='utf-8')

    def close(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            self._host(lambda folder: (_unlock(stream), _sweep(folder)))
