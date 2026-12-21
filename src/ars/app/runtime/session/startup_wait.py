"""How long a worker start may take: as long as it makes progress, see StartupWait."""
import json
import os
from pathlib import Path
import re
import time
from ars.base.contracts.protocol.visual import LOAD_BUDGETS
from ars.base.process.watched import PROGRESS_STALL_S
from ars.base.records.artifacts import kernel_cache_root, shared_kernel_cache_enabled

STARTUP_TOTAL_S = LOAD_BUDGETS['startup_total_s']
SCAN_S = 5.  # between two looks at the kernel cache
BUILD_DIR = re.compile(r'(.+)_p\d+_t\d+')  # Warp builds a module in <module>_p<pid>_t<tid>, then renames it to <module>


class StartupWait:
    """The limit on one worker start, seen from the waiting side. Progress is a new startup stage, a longer worker log,
    a new compiled module, or a kernel compile that is still running (Warp prints nothing until a module is done, and
    one module can take many minutes on a loaded host). check() raises TimeoutError after `stall_s` without progress
    or after `total_s` in all; the message names what the start was waiting for."""
    def __init__(self, stderr_path, cache, *, stall_s=PROGRESS_STALL_S, total_s=STARTUP_TOTAL_S):
        self.stderr_path, self.stall_s, self.total_s = Path(stderr_path), stall_s, total_s
        self.kernels = kernel_cache_root() if shared_kernel_cache_enabled() else Path(cache) / 'warp'
        self.stage, self.compiling = 'worker_starting', []
        self.started = self.progressed = self.scanned = time.monotonic()
        self.started_at = time.time()
        self.seen = None

    def reached(self, stage):
        self.stage, self.progressed = stage, time.monotonic()

    def check(self):
        now = time.monotonic()
        if now - self.scanned >= min(SCAN_S, self.stall_s / 4):
            self._scan()
            self.scanned = now = time.monotonic()
        if now - self.progressed >= self.stall_s:
            raise TimeoutError(self._message('STARTUP_STALLED', now, f'no progress for {now - self.progressed:.0f} s '
                                             '(no new stage, log line or kernel compile)'))
        if now - self.started >= self.total_s:
            raise TimeoutError(self._message('STARTUP_TOO_LONG', now, f'not ready after {now - self.started:.0f} s in all'))

    def _scan(self):
        self.compiling, built = [], 0
        folders = [self.kernels]
        while folders:
            try:
                entries = list(os.scandir(folders.pop()))
            except OSError:
                continue
            for entry in entries:
                build = BUILD_DIR.fullmatch(entry.name)
                if build:
                    try:
                        if entry.stat().st_mtime >= self.started_at - 2.:  # an older one was left by a killed process
                            self.compiling.append(build[1])
                    except OSError:
                        pass  # just renamed: its module counts at the next scan
                elif entry.name.startswith('wp_'):
                    built += 1
                elif entry.name != 'lto' and entry.is_dir():
                    folders.append(entry.path)
        try:
            seen = built, self.stderr_path.stat().st_size
        except OSError:
            seen = built, 0
        if self.compiling or self.seen is not None and seen != self.seen:
            self.progressed = time.monotonic()
        self.seen = seen

    def _message(self, code, now, why):
        waiting = f'startup stage {self.stage}'
        if self.compiling:
            waiting += f", compiling kernel module {', '.join(sorted(self.compiling)[:3])}"
        last = self._last_log_line()
        detail = json.dumps(dict(stage=self.stage, idle_s=now - self.progressed, elapsed_s=now - self.started))
        return (f'{code} {why}; it was waiting for {waiting}' + (f'; last log line: {last}' if last else '')
                + f' {detail}; see {self.stderr_path}')

    def _last_log_line(self, limit=4096):
        try:
            with self.stderr_path.open('rb') as stream:
                stream.seek(max(0, stream.seek(0, os.SEEK_END) - limit)); tail = stream.read()
        except OSError:
            return None
        for line in reversed(tail.decode('utf-8', 'replace').splitlines()):
            if line.strip() and not line.startswith('ARS_STARTUP '):
                # The text before "; see " is what the editor shows.
                return ' '.join(line.split())[:200].replace('; see ', '; ')
        return None
