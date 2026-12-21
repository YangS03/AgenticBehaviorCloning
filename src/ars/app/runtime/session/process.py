"""Own one local child worker; all physics remains inside its existing service."""
from ars.base.process.watched import PROGRESS_STALL_S
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from ars.app.runtime.session.startup_wait import STARTUP_TOTAL_S, StartupWait
from ars.app.runtime.session.worker_client import WorkerClient
from ars.base.contracts.protocol.commands import Command


def package_digest():
    root = Path(__file__).resolve().parents[3]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def current_interpreter():
    """This interpreter as the worker interpreter for a child of this process: absolute, symlinks NOT followed.

    A POSIX venv's bin/python is a symlink to its base interpreter. Resolving it starts the base interpreter, which
    has none of the venv's site-packages (ars, the main environment), so WorkerProcess's source probe failed with
    "worker/client installed Python sources differ". On Windows the venv python.exe is a copy and nothing changes."""
    return Path(os.path.abspath(sys.executable))


def write_startup(path, event):
    """Append one record to the owner's private startup channel."""
    with path.open('a', encoding='utf-8') as stream:
        print(json.dumps(event), file=stream)


def startup_failure(stderr_path, limit=65536):
    """The worker's own failure reason: the `error` of the last `{"status": "FAIL", ...}` stderr line, else None."""
    try:
        with Path(stderr_path).open('rb') as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - limit)); tail = stream.read()
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if not line.startswith(b'{'): continue
        try: event = json.loads(line)
        except ValueError: continue
        if isinstance(event, dict) and event.get('status') == 'FAIL' and isinstance(event.get('error'), str):
            return ' '.join(event['error'].split())[:500]
    return None


class RevisionWorkers:
    """Worker port for explicit revision workflows: prepare one revision, then start its worker."""
    def __init__(self, worker_python, context, *, device):
        self.worker_python, self.context, self.device = worker_python, context, device

    def start(self, config, index):
        from ars.base.project.revisions import prepare_revision
        revision = prepare_revision(config, self.context, index)
        return revision, WorkerProcess(self.worker_python, revision, self.context, device=self.device, index=index)


SPARE_ENV = 'ARS_SPARE_WORKER'  # editor spare worker (SparePool): on unless 0/false/off/no
SPARE_WAIT_S = 120.  # a spare still preloading after this long is closed and a fresh process starts


def spare_enabled(environ=None):
    return (os.environ if environ is None else environ).get(SPARE_ENV, '1').strip().lower() not in ('0', 'false', 'off', 'no')


class Spare:
    """One pre-started spare worker process (session/spare.py) of `interpreter` for the run `context`. Its stdin is the
    owner pipe; stdout/stderr go to <run>/worker-spare-NNNN-std{out,err}.log until it is assigned."""
    def __init__(self, interpreter, context, number, *, device):
        self.number = number
        self.interpreter, self.device = Path(interpreter), str(device)
        self.stdout_path = context.path / f"worker-spare-{number:04d}-stdout.log"
        self.stderr_path = context.path / f"worker-spare-{number:04d}-stderr.log"
        self.startup_path = context.path / f"worker-spare-{number:04d}-startup.jsonl"
        self.startup_path.touch(exist_ok=False)
        self.hello = None
        self._logs = [self.stdout_path.open("xb"), self.stderr_path.open("xb")]
        try:
            self.process = subprocess.Popen([str(interpreter), "-I", "-B", "-m", "ars.app.runtime.session.spare", "--device", str(device),
                                             "--startup-file", str(self.startup_path)],
                                            stdin=subprocess.PIPE, stdout=self._logs[0], stderr=self._logs[1],
                                            cwd=context.temporary, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except BaseException:
            for stream in self._logs:stream.close()
            raise

    def wait_ready(self, deadline, cancel=None):
        """The spare's hello ({schema, pid, package_sha256, preload_s}) once its preload is done; None when it exited,
        the deadline passed or `cancel` is set."""
        while self.hello is None and time.monotonic() < deadline and not (cancel is not None and cancel.is_set()):
            with self.startup_path.open("rb") as stream:
                line = stream.readline()
            if line.endswith(b"\n"):
                try:self.hello = json.loads(line)
                except ValueError:return None
                break
            if self.process.poll() is not None:
                return None
            time.sleep(.02)
        return self.hello if self.hello is not None and self.hello.get("schema") == "ars.worker-spare.v1" else None

    def assign(self, argv, stdout_path, stderr_path):
        """Make the spare the worker `ars <argv>`; it now writes to the worker's log files. The process is the caller's."""
        self.process.stdin.write(json.dumps({"argv": list(argv), "stdout": str(stdout_path), "stderr": str(stderr_path)}).encode() + b"\n")
        self.process.stdin.flush()
        for stream in self._logs:stream.close()
        return self.process

    def close(self):
        """An unassigned spare ends on stdin EOF; killed when it does not within 10 s. Empty logs are removed."""
        try:
            if self.process.stdin is not None:self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill(); self.process.wait(timeout=10)
        for stream in self._logs:stream.close()
        for path in (self.stdout_path, self.stderr_path):
            try:
                if path.stat().st_size == 0:path.unlink()
            except OSError:
                pass


class SparePool:
    """At most one spare worker for an editor (EditorStartup.spares when ARS_SPARE_WORKER is on). `start()` starts one
    when there is none (after READY and after each reload); `take()` hands it to the next WorkerProcess (None when
    there is none or it died); `close()` stops it. Thread-safe."""
    def __init__(self, interpreter, context, *, device):
        self.interpreter, self.context, self.device = Path(interpreter), context, device
        self.spare = None; self.count = 0; self.closed = False
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if self.closed or (self.spare is not None and self.spare.process.poll() is None):
                return
            old, self.spare = self.spare, None
            self.count += 1
            number = self.count
        if old is not None:old.close()
        spare = Spare(self.interpreter, self.context, number, device=self.device)
        with self.lock:
            if not self.closed and self.spare is None:
                self.spare = spare; spare = None
        if spare is not None:spare.close()

    def take(self):
        with self.lock:
            spare, self.spare = self.spare, None
        if spare is not None and spare.process.poll() is not None:
            spare.close(); spare = None
        return spare

    def close(self):
        with self.lock:
            self.closed = True
            spare, self.spare = self.spare, None
        if spare is not None:spare.close()


class WorkerProcess:
    def __init__(self, interpreter, revision, context, *, device, index, stall_s=PROGRESS_STALL_S, total_s=STARTUP_TOTAL_S, cancel=None, progress=None, use_cuda_graph=True, visual_publication=False, checkpoints=False, allow_ik_objectives=False, spare=None):
        started=time.monotonic()
        self.process = None
        self.client = None
        self.ready = None
        self._logs = []
        self._closed = None
        self._context = context
        self.use_cuda_graph = use_cuda_graph
        self.visual_publication = visual_publication
        self.allow_ik_objectives = allow_ik_objectives
        from ars.base.contracts.checkpoint import CheckpointMode
        self.checkpoint_mode = mode = CheckpointMode.parse(checkpoints)
        interpreter = Path(interpreter)
        if not interpreter.is_absolute():
            raise ValueError("worker interpreter must be absolute")
        if cancel is not None and cancel.is_set():raise RuntimeError('STARTUP_CANCELLED')
        # A spare (SparePool.take) of this interpreter and device that finished its preload with this checkout's sources
        # becomes the worker; any other spare is closed and a fresh process starts. Either way the worker is the same.
        self.spare = None
        if spare is not None:
            hello = spare.wait_ready(started + SPARE_WAIT_S, cancel)
            if (hello is not None and hello.get("package_sha256") == package_digest() and spare.interpreter == interpreter
                    and spare.device == str(device)):
                self.spare = spare
            else:
                spare.close()
        if self.spare is None:
            self._probe(interpreter, context, stall_s)
        self.stdout_path = context.path / f"worker-{index:04d}-stdout.log"
        self.stderr_path = context.path / f"worker-{index:04d}-stderr.log"
        try:
            startup_path = context.path / f"worker-{index:04d}-startup.jsonl"
            startup_path.touch(exist_ok=False)
            wait = StartupWait(self.stderr_path, context.cache, stall_s=stall_s, total_s=total_s)
            argv = ["worker", revision["definition"],
                    "--device", device, "--candidate", context.candidate_commit,
                    "--output-root", str(context.path.parents[2]), "--cache-root", str(context.cache), "--owner-stdin",
                    "--startup-file", str(startup_path)]
            if use_cuda_graph=='auto':argv.append('--graph-where-supported')
            elif not use_cuda_graph:argv.append('--eager')
            if visual_publication:argv.append('--visual-publication')
            if mode.barrier:argv.append('--checkpoints')
            elif mode.enabled:argv.append('--boundary-checkpoints')
            if allow_ik_objectives:argv.append('--allow-ik-objectives')
            if cancel is not None and cancel.is_set():raise RuntimeError('STARTUP_CANCELLED')
            if self.spare is not None:
                self.stdout_path.open("xb").close(); self.stderr_path.open("xb").close()
                if progress is not None:progress({"stage": "spare_assigned", "completed": None, "total": None})
                self.process = self.spare.assign(argv, self.stdout_path, self.stderr_path)
            else:
                stdout = self.stdout_path.open("xb"); self._logs.append(stdout)
                stderr = self.stderr_path.open("xb"); self._logs.append(stderr)
                # stdin is the owner pipe: only this process holds its write end, so it reaches EOF when close() closes it
                # or this process dies in any way (SIGKILL, a test timeout), and the worker then stops (worker.watch_owner).
                self.process = subprocess.Popen([str(interpreter), "-I", "-B", "-m", "ars", *argv], stdin=subprocess.PIPE,
                                                stdout=stdout, stderr=stderr, cwd=context.temporary,
                                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            offset=0;pending=b''
            while True:
                if cancel is not None and cancel.is_set():raise RuntimeError('STARTUP_CANCELLED')
                with startup_path.open('rb') as stream:
                    stream.seek(offset);chunk=stream.read();offset=stream.tell()
                pending+=chunk
                lines=pending.split(b'\n');pending=lines.pop()
                for event_line in lines:
                    event = json.loads(event_line)
                    if event['schema'] == 'ars.startup-stage.v1':
                        wait.reached(event['stage'])
                        if progress is not None:
                            progress(event)
                    else:
                        self.ready = event
                if self.ready is not None:
                    break
                if self.process.poll() is not None:
                    # The reason precedes "; see": editor_server shows the text before it in the UI.
                    reason = startup_failure(self.stderr_path)
                    raise RuntimeError(f"worker exited before ready ({self.process.returncode})"
                                       + (f": {reason.replace('; see ', '; ')}" if reason else '') + f"; see {self.stderr_path}")
                wait.check()
                time.sleep(.02)
            if self.ready.get("schema") != "ars.worker-ready.v1" or self.ready.get("config_sha256") != revision["config_sha256"] or self.ready.get("candidate_commit") != context.candidate_commit:
                raise ValueError("worker ready identity differs from prepared revision")
            ready_mode = self.ready.get('checkpoints',{})
            if ready_mode.get('enabled',False) != mode.enabled or (mode.enabled and ready_mode.get('mode','operations') != mode.protocol):
                raise ValueError('worker checkpoint mode negotiation failed')
            self.client = WorkerClient(self.ready["access_file"])
            if self.client.exchange("acquire").get("status") != "ACQUIRED":
                raise RuntimeError("candidate worker lease unavailable")
        except BaseException:
            closed=self.close()
            if closed.get('cleanup_error'):raise RuntimeError('STARTUP_CLEANUP_FAILED')
            raise

    @staticmethod
    def _probe(interpreter, context, timeout_s):
        probe = subprocess.run([str(interpreter), "-I", "-B", "-c",
                                "import sys; from ars.app.runtime.session.process import package_digest; "
                                "sys.exit(package_digest() != sys.argv[1])", package_digest()],
                               cwd=context.temporary, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_s)
        if probe.returncode:
            raise ValueError("worker/client installed Python sources differ or worker package is missing")

    def command(self, name, *, generation=0, payload=None, request_id=None):
        if self.client is None:
            raise RuntimeError("worker closed")
        command = Command.from_dict({"schema": "ars.command.v2" if self.checkpoint_mode.enabled or name in {"observe_cameras", "observe_designated_cameras", "observe_lidar"} else "ars.command.v1", "request_id": request_id or uuid.uuid4().hex,
                                     "generation": generation, "name": name, "payload": payload or {}})
        result = self.client.exchange("command", command.to_dict())
        if result.get("status") not in ("APPLIED", "INTERRUPTED"):
            raise RuntimeError(f"worker command failed: {result}")
        return result

    def close(self):
        if self._closed is not None:
            return self._closed
        forced = False
        if self.process is None and self.spare is not None:  # failed before the assignment: the spare stops unused
            self.spare.close()
        if self.ready is not None and (self.client is None or self.client._stream is None):
            try:self.client=WorkerClient(self.ready['access_file']);self.client.exchange('acquire')
            except (ValueError,OSError,RuntimeError):pass
        error = None
        if self.client is not None:
            try:
                if self.checkpoint_mode.enabled:self.client.exchange("acquire")
                result = self.client.exchange("stop")
                if result.get("status") != "STOPPING":
                    error = str(result)
            except (ValueError, OSError, RuntimeError) as exc:
                error = str(exc)
            finally:
                self.client.close(); self.client = None
        if self.process is not None:
            if self.process.stdin is not None:self.process.stdin.close()  # a worker that missed `stop` ends on the EOF
            try:
                self.process.wait(timeout=30 if self.ready is not None else .1)
            except subprocess.TimeoutExpired:
                forced = True
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(self.process.pid),'/T','/F'],capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
                else:self.process.terminate()
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait(timeout=10)
        for stream in self._logs:
            stream.close()
        cleanup_error=None
        cache_root=self._context.cache/'visual-v2'
        if self.visual_publication and cache_root.exists():
            try:
                from ars.app.runtime.session.visual_resources import cache_lock, resource_path
                with cache_lock(resource_path(self._context.cache,'0'*64).parent):pass
            except (OSError,ValueError) as exc:cleanup_error=str(exc)
        code = self.process.returncode if self.process is not None else None
        self._closed = {"status": "CLOSED" if code == 0 and not forced and error is None else "INCOMPLETE",
                        "returncode": code, "forced": forced, "error": error, "cleanup_error":cleanup_error}
        return self._closed
