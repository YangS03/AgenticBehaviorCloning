"""Run child processes until exit or a gap in their output."""
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import NamedTuple


PROGRESS_STALL_S = 600


def emit_progress(stage, done, total, started, **fields):
    data = dict(schema='ars.progress.v1', stage=stage, done=done, elapsed_s=time.monotonic()-started, **fields)
    if total is not None:
        data['total'] = total
    forward_progress(data)


def forward_progress(data):
    print('ARS_PROGRESS ' + json.dumps(data), file=sys.stderr, flush=True)


def parse_progress(line):
    if line.startswith('ARS_PROGRESS '):
        try:
            data = json.loads(line.removeprefix('ARS_PROGRESS '))
        except ValueError:
            return None
        if isinstance(data, dict) and data.get('schema') == 'ars.progress.v1':
            return data


def stall_message(ended):
    if ended['reason'] == 'step_budget':
        progress = ended['last_progress']
        return f"partial: {ended['wall_s']:g}s stepping budget reached after {progress['done']}/{progress['total']} steps"
    if ended['reason'] == 'budget':
        progress = ended['last_progress']
        detail = f"last progress: {progress}" if progress else "no progress event received"
        return f"partial: wall budget {ended['wall_s']:g}s reached; {detail}"
    return f"stalled: no output for {ended['idle_s']:.0f}s after {ended['last_progress']}"


class Stalled(RuntimeError):
    pass


class RunResult(NamedTuple):
    returncode: int
    stdout: str
    stderr: str
    ended: dict | None

    def check_stall(self):
        if self.ended:
            raise Stalled(stall_message(self.ended))
        return self


def kill_tree(pid, *, job_owner=None):
    """Terminate a CLI process and every child it started (MCP servers, shells)."""
    if isinstance(job_owner, _JobProcess):
        job_owner.close_job(terminate=True)
    elif os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, check=False)
    else:
        import signal
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)


class _JobProcess(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        from ars.base.process.job import resume_in_job
        super().__init__(*args, **kwargs)
        self.job = resume_in_job(self)
        self.job_lock = threading.Lock()

    def close_job(self, *, terminate):
        from ars.base.process.job import close_job
        with self.job_lock:
            if self.job is not None:
                close_job(self.job, terminate=terminate)
                self.job = None


def _stop_group(pgid, proc=None):
    import signal
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    if proc is not None:
        proc.wait()
    deadline = time.monotonic() + 2.0
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() >= deadline:
            if proc is None:
                return
            # An orphaned zombie can keep the group ID alive until PID 1 reaps it.
            rows = subprocess.check_output(['ps', '-A', '-o', 'pgid=,stat='], text=True)
            if not any(group == str(pgid) and not state.startswith('Z')
                       for group, state in (row.split() for row in rows.splitlines())):
                return
            time.sleep(.05)
        else:
            time.sleep(.005)


@contextlib.contextmanager
def worker_group(cmd):
    """Run a worker with inherited logs and retire its descendants before leaving the scope."""
    windows = os.name == 'nt'
    proc = (_JobProcess(cmd, creationflags=subprocess.CREATE_NO_WINDOW | 0x4) if windows
            else subprocess.Popen(cmd, start_new_session=True))
    try:
        yield proc
    finally:
        if windows:
            proc.close_job(terminate=True)
            proc.wait()
        else:
            _stop_group(proc.pid, proc)


def start_watched(cmd, *, cwd=None, env=None, input=None, combined=False):
    windows = os.name == 'nt'
    popen = _JobProcess if windows else subprocess.Popen
    return popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE if input is not None else None,
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT if combined else subprocess.PIPE,
                 text=True, encoding='utf-8', errors='replace', start_new_session=not windows,
                 creationflags=(subprocess.CREATE_NO_WINDOW | 0x4) if windows else 0)  # CREATE_SUSPENDED


def watched_run(cmd, *, stall_s=PROGRESS_STALL_S, on_progress=None, cwd=None, env=None, input=None,
                on_line=None, combined=False, relay=False, wall_s=None, step_budget_s=None):
    proc = cmd if isinstance(cmd, subprocess.Popen) else start_watched(cmd, cwd=cwd, env=env, input=input, combined=combined)
    pgid = None
    if os.name != 'nt':
        with contextlib.suppress(ProcessLookupError):
            cand = os.getpgid(proc.pid)
            if cand == proc.pid and cand != os.getpgrp():
                pgid = cand
    events = queue.Queue()
    finished = threading.Event()
    buffers = [[], []]
    streams = [stream for stream in (proc.stdout, proc.stderr) if stream is not None]

    def drain(index, stream):
        with stream:
            for line in stream:
                if finished.is_set():
                    return
                events.put((index, line, time.monotonic()))
        events.put((index, None, time.monotonic()))

    for index, stream in enumerate(streams):
        threading.Thread(target=drain, args=(index, stream), daemon=True).start()
    if input is not None:
        def feed():
            with proc.stdin, contextlib.suppress(BrokenPipeError):
                proc.stdin.write(input)
        threading.Thread(target=feed, daemon=True).start()
    last = time.monotonic()
    progress = ended = None
    killed = False
    deadline = last + wall_s if wall_s is not None else None
    next_relay = last
    open_streams = len(streams)
    exited = None
    try:
        while open_streams or proc.poll() is None:
            now = time.monotonic()
            if deadline is not None and now >= deadline and ended is None:
                ended = dict(reason='budget', wall_s=wall_s, last_progress=progress)
                if step_budget_s is not None:
                    ended.update(reason='step_budget', wall_s=step_budget_s)
                killed = True
                kill_tree(proc.pid, job_owner=proc)
            idle = now - last
            try:
                index, line, received = events.get(timeout=.1 if ended or exited is not None else max(0, min(.1, stall_s - idle)))
            except queue.Empty:
                if proc.poll() is not None:
                    if exited is not None or not open_streams:
                        break
                    # The child can exit between the queue timeout and poll. Drain its final output.
                    exited = time.monotonic()
                    continue
                if idle >= stall_s and ended is None:
                    ended = dict(reason='stalled', idle_s=idle, last_progress=progress)
                    killed = True
                    kill_tree(proc.pid, job_owner=proc)
                continue
            if exited is None and proc.poll() is not None:
                exited = time.monotonic()
            if exited is not None and received > exited + .1:
                break  # a surviving descendant is still writing to an inherited pipe
            if line is None:
                open_streams -= 1
                continue
            last = max(last, received)
            buffers[index].append(line)
            if on_line:
                on_line(line)
            event = parse_progress(line)
            if relay and (event is not None or received >= next_relay):
                # Forward nested work to the outer watchdog without duplicating the entire captured log.
                print(line, file=sys.stderr, end='', flush=True)
                next_relay = received + 10
            if event is not None:
                if step_budget_s is not None and event.get('stage') == 'step':
                    deadline = None
                    if event.get('active'):
                        deadline = received + step_budget_s - event['stepping_s']
                progress = event
                if on_progress:
                    on_progress(event)
    finally:
        finished.set()
        if proc.poll() is None:
            killed = True
            kill_tree(proc.pid, job_owner=proc)
            proc.wait()
        if killed and pgid is not None:
            _stop_group(pgid)
        if isinstance(proc, _JobProcess):
            proc.close_job(terminate=False)
    return RunResult(proc.returncode, ''.join(buffers[0]), ''.join(buffers[1]), ended)
