"""Small performance guard for one checkout: the numbers a PR must not make slower on the user's machine.

measure  run in an interpreter that imports ars from --repo (a dev-venv); writes one JSON:
         step       cabinet + Franka scene (examples/dev/articulation-debug), step(100) batches on --device,
                    median ms per control step (CUDA graph on, as the editor runs it);
         startup    `ars editor` on --port until GET /startup reports READY: one cold launch (fresh cache root,
                    reported only) and --startup-runs warm launches (same cache root), median warm seconds;
         reload     warm scene reload: on one READY editor (same cache root as startup), POST /scene/reload
                    (carry unchanged) --reload-runs times; median seconds per reload until the RELOADED receipt
                    (NOT_AVAILABLE when the checkout has no /scene/reload);
         nyx_fast   Nyx Fast single camera through RenderStream, median render ms and fps (fps is bounded by the
                    stream's fps_cap; NOT_AVAILABLE without gs_nyx or CUDA).
         playback   playback speed while streaming: one worker process (as the editor starts it) plays at speed 1 for
                    --play-seconds with the viewport stream off, then on (nyx_fast, or newton_warp without gs_nyx/CUDA,
                    fixed view, fps_cap 20); realtime factors (simulated / wall seconds) and
                    playback_stream_slowdown = off / on (1.0 = streaming costs playback nothing; lower is better).
         Each measure call works in a fresh <work>/run-<n> directory.
compare  base.json head.json [...]: flags head slower than base by more than the gate (step 5 %, startup and
         reload 10 %, nyx_fast render 10 %, playback slowdown while streaming 5 %). Several files per side (rounds)
         are reduced to their best (minimum): background load only ever slows a round down, so the fastest round is
         the least noisy estimate.
         Exit 1 if flagged. When a slower metric's rounds disagree among themselves by more than its gate (another
         process used the GPU or CPU during one side), the result is NOISY instead, exit 2: rerun with more rounds
         while the machine is idle. Each measure records the GPU utilisation and clock seen just before it starts
         (gpu_before) so a noisy round can be traced.

Contention: measure samples the host test slots (tools/dev/host_locks.py: other gates' test phases, full records
and any other heavy job) once a second for its whole run and records `contention`; a round in which a slot stayed
held across two consecutive samples overlapped one and is contaminated, and compare reports NOISY (exit 2) whenever
any round is contaminated: a slowed base hides a regression as well as a slowed head shows a false one. A slot held
in a single sample only (a few ms: another tool probing the slots) makes the round transient, reported but not NOISY. Run standalone, measure first takes the exclusive perf
lock with priority (like a gate's perf phase); windows_gate holds it already and passes --perf-lock-held.
Host locks are on by default on Windows hosts (ARS_HOST_LOCKS=1/0; --no-host-lock for emergencies).

showcases  run every discovered showcase perf entry (examples/**/perf.py, or explicit --example paths)
           deterministically (fixed initial state + actions, <= 60 s sim) in an isolated subprocess per showcase,
           recording load_s, step_ms, render_ms (OVRTX / Nyx as declared by the scene, with explicit fallback note)
           and peak_vram_mib into the same ars.perf-guard.v1 schema; compared by `compare` with gates load +10 %,
           step +5 %, render +10 %, peak VRAM +10 %. Cross-host/GPU comparisons are refused (NOISY, exit 2):
           perf numbers are only taken on the perf host and never compared across hosts.

Paths come from arguments only. Ports: pass one your host reserves for you.
"""
import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PAIRED_METRICS = ('nyx_fast_render_ms',)
SCHEMA = 'ars.perf-guard.v1'
GATES = dict(step_ms=.05, startup_warm_s=.10, reload_warm_s=.10, nyx_fast_render_ms=.10, playback_stream_slowdown=.05)
MAX_SHOWCASE_SIM_S = 60.0
SHOWCASE_GATES = dict(load_s=.10, step_ms=.05, render_ms=.10, peak_vram_mib=.10)
SHOWCASE_MIN_ABS_DELTA = dict(load_s=0.0, step_ms=0.0, render_ms=0.0, peak_vram_mib=32.0)
SHOWCASE_METRICS = ('load_s', 'step_ms', 'render_ms', 'peak_vram_mib')
KNOWN_RENDERERS = ('ovrtx_reference', 'ovrtx_fast', 'nyx_reference', 'nyx_fast', 'newton_warp')
OVRTX_UNAVAILABLE_PREFIXES = (
    'NOT_REGISTERED', 'OVRTX_UNAVAILABLE', 'OVRTX_DISABLED',
    'CUDA_REQUIRED', 'OVRTX_VRAM_INSUFFICIENT', 'OVRTX_CACHE_CONFIG',
)
DEFAULT_SHOWCASE_SPEC = dict(renderer='ovrtx_fast', fallback_renderer=None, sim_seconds=5.0, warmup_steps=10,
                             render_frames=10, render_warmup=2, width=640, height=480, use_cuda_graph=None,
                             options={}, camera=None, camera_id=None, appearance=None,
                             per_step_timing=False, event_threshold_ms=None, event_label='one_off_event')


def _cabinet_scene(repo, out):
    import importlib.util
    candidates = (repo / 'examples/dev/articulation-debug/cabinet.py',
                  repo / 'examples/playground/articulation-debug/cabinet.py')
    cabinet = next((p for p in candidates if p.is_file()), candidates[-1])
    spec = importlib.util.spec_from_file_location('perf_cabinet', cabinet)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(out, repo)


def _visible_gpu_id():
    raw = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not raw or raw in ('-1', 'none', 'NoDevFiles'):
        return None
    first = raw.split(',')[0].strip()
    return first or None


def _nvidia_smi_query(fields):
    cmd = ['nvidia-smi']
    gpu_id = _visible_gpu_id()
    if gpu_id is not None:
        cmd += ['-i', gpu_id]
    cmd += [f'--query-gpu={fields}', '--format=csv,noheader,nounits']
    return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.splitlines()[0]


def gpu_name():
    try:
        return _nvidia_smi_query('name').strip() or None
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def gpu_snapshot():
    """Utilisation and graphics clock right before a measurement (another process using the GPU shows up here)."""
    try:
        out = _nvidia_smi_query('utilization.gpu,clocks.gr,memory.used')
        util, clock, memory = (float(x) for x in out.split(','))
        return dict(util_pct=util, clock_mhz=clock, memory_mib=memory)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def measure_step(scene, device, ctx, batches, steps):
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    t = time.perf_counter()
    execution = compile_scene(load_project(scene)[0], device=device, use_cuda_graph=str(device).startswith('cuda'),
                              cache=ctx.cache)
    compile_s = time.perf_counter() - t
    try:
        execution.step(20)
        wp.synchronize()
        samples = []
        for _ in range(batches):
            t = time.perf_counter()
            execution.step(steps)
            wp.synchronize()
            samples.append((time.perf_counter() - t) * 1000 / steps)
    finally:
        execution.close()
    return dict(status='MEASURED', step_ms=statistics.median(samples), samples_ms=samples, steps_per_batch=steps,
                compile_s=compile_s)


def measure_nyx(scene, device, ctx, seconds, size, warmup_s):
    import math
    import numpy as np
    from ars.base.project.loading import load_project
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import RENDERERS
    from ars.world.render.stream import RenderStream
    from ars.world.scene.compiler import compile_scene
    try:
        from ars.base.contracts.render.stream import STREAM_LIMITS
        fps_cap = STREAM_LIMITS['fps_cap'][1]
    except (ImportError, KeyError):
        fps_cap = 60
    if not str(device).startswith('cuda'):
        return dict(status='NOT_AVAILABLE', reason='CUDA device required')
    execution = compile_scene(load_project(scene)[0], device=device, use_cuda_graph=True, cache=ctx.cache)
    try:
        reason = RENDERERS['nyx_fast'].availability(execution) if hasattr(RENDERERS['nyx_fast'], 'availability') else None
        if reason:
            return dict(status='NOT_AVAILABLE', reason=str(reason))
        stream = RenderStream(execution, 'perf', workdir=ctx.temporary / 'nyx')
        width, height = size
        frames, seq, first = [], 0, None
        samples, sampler = [], None
        stop = threading.Event()

        def sample_gpu():
            while not stop.is_set():
                try:
                    out = subprocess.run(
                        ['nvidia-smi', '--query-gpu=clocks.gr,temperature.gpu,utilization.gpu',
                         '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
                    clock, temp, util = (float(x) for x in out.split(','))
                    samples.append((clock, temp, util))
                except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                    pass
                stop.wait(1)

        started = time.perf_counter()
        try:
            after, pending = 0, False
            # Like the editor's owner loop: service() as often as possible (it captures only when the view changed and
            # the render budget allows), poll the encoder without blocking, and move the camera after every frame.
            while time.perf_counter() - started < warmup_s + seconds + (first or 0):
                if not pending:
                    seq += 1
                    angle = seq * .02
                    eye = (2.2 * math.cos(angle), 2.2 * math.sin(angle), 1.3)
                    view = dict(schema='ars.render-view.v1', enabled=True, seq=seq, renderer='nyx_fast', width=width,
                                height=height, intrinsics=dict(fx=.9 * height, fy=.9 * height, cx=(width - 1) / 2,
                                                               cy=(height - 1) / 2),
                                world_from_optical=np.asarray(look_at_matrix(eye, (0., 0., .4))).tolist(), quality=85,
                                fps_cap=fps_cap)
                    accepted = stream.set_view('perf', view)
                    if accepted['status'] != 'ACCEPTED':
                        return dict(status='NOT_AVAILABLE', reason=str(accepted))
                    pending = True
                stream.service()
                result = stream.frame(after, wait_s=.002)
                if result['status'] == 'READY':
                    after, pending = result['header']['frame_seq'], False
                    if first is None:
                        first = time.perf_counter() - started  # Nyx scene build + first frame
                    elif time.perf_counter() - started >= first + warmup_s:
                        if sampler is None:
                            sampler = threading.Thread(target=sample_gpu, daemon=True)
                            sampler.start()
                        frames.append((time.perf_counter(), result['header'].get('render_ms')))
                elif result['status'] == 'FAILED':
                    return dict(status='FAILED', reason=str(result)[:500])
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
            stream.close()
    finally:
        execution.close()
    gpu_window = None
    if samples:
        clocks, temps, utils = zip(*samples)
        gpu_window = dict(samples=len(samples), clock_mhz=[min(clocks), statistics.median(clocks), max(clocks)],
                          temp_c=[min(temps), max(temps)], util_pct_median=statistics.median(utils))
    render = [ms for _, ms in frames if ms is not None]
    span = frames[-1][0] - frames[0][0] if len(frames) >= 2 else None
    if not render:
        return dict(status='NOT_MEASURED', frames=len(frames), first_frame_s=first, warmup_s=warmup_s, gpu_window=gpu_window)
    return dict(status='MEASURED', nyx_fast_render_ms=statistics.median(render), fps=(len(frames) - 1) / span if span else None,
                fps_cap=fps_cap, frames=len(frames), first_frame_s=first, size=[width, height],
                warmup_s=warmup_s, gpu_window=gpu_window)


def measure_playback(scene, device, ctx, seconds, size, timeout=300.):
    """Realtime factor of speed-1 playback with the stream off, then on (see the module docstring)."""
    import importlib.util
    import math
    import numpy as np
    from ars.base.project.loading import load_project
    from ars.base.project.revisions import prepare_revision
    from ars.app.runtime.session.process import WorkerProcess, current_interpreter
    from ars.world.render.cameras import look_at_matrix
    cuda = str(device).startswith('cuda')
    renderer = 'nyx_fast' if cuda and all(importlib.util.find_spec(m) for m in ('gs_nyx', 'torch')) else 'newton_warp'
    hz = load_project(scene)[0].control_hz
    worker = WorkerProcess(current_interpreter(), prepare_revision(scene, ctx, 0), ctx, device=device, index=0,
                           use_cuda_graph=cuda)
    client = worker.client
    try:
        generation = client.exchange('display')['data']['generation']
        if client.exchange('acquire').get('status') != 'ACQUIRED':
            return dict(status='FAILED', reason='worker lease not acquired')

        def command(name, payload):
            reply = client.exchange('command', dict(schema='ars.command.v1', request_id=f'perf-{name}-{time.monotonic_ns()}',
                                                    generation=generation, name=name, payload=payload))
            if reply.get('status') != 'APPLIED':
                raise RuntimeError(f'{name}: {json.dumps(reply)[:300]}')

        def newest_frame():
            reply = client.exchange('frame', payload=dict(after=0))
            return reply['data'] if reply.get('status') == 'READY' else None

        def realtime():
            before = client.exchange('display')['data']['step']
            t0 = time.perf_counter()
            time.sleep(seconds)
            t1 = time.perf_counter()
            return (client.exchange('display')['data']['step'] - before) / hz / (t1 - t0)

        command('play', dict(speed=1.))
        time.sleep(1.)
        off = realtime()
        width, height = size
        eye = (2.2 * math.cos(.3), 2.2 * math.sin(.3), 1.3)
        view = dict(schema='ars.render-view.v1', enabled=True, seq=1, renderer=renderer, width=width, height=height,
                    intrinsics=dict(fx=.9 * height, fy=.9 * height, cx=(width - 1) / 2, cy=(height - 1) / 2),
                    world_from_optical=np.asarray(look_at_matrix(eye, (0., 0., .4))).tolist(), quality=85, fps_cap=20)
        accepted = client.exchange('view', payload=view)
        if accepted.get('status') != 'ACCEPTED':
            return dict(status='NOT_AVAILABLE', reason=str(accepted)[:300], renderer=renderer)
        started = time.perf_counter()
        first = newest_frame()
        while first is None:  # renderer build and first frame are not part of the measurement
            if time.perf_counter() - started > timeout:
                return dict(status='FAILED', reason='no first frame', renderer=renderer)
            time.sleep(.2)
            first = newest_frame()
        first_s = time.perf_counter() - started
        time.sleep(1.)
        seq0 = newest_frame()['frame_seq']
        on = realtime()
        last = newest_frame()
        command('pause', {})
    finally:
        closed = worker.close().get('status')
    return dict(status='MEASURED', playback_stream_slowdown=off / on if on else None, realtime_off=off, realtime_on=on,
                renderer=renderer, stream_fps=(last['frame_seq'] - seq0) / seconds, last_render_ms=last.get('render_ms'),
                first_frame_s=first_s, seconds=seconds, fps_cap=20, size=[width, height], worker_close=closed)


def _kill_tree(process):
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
    else:
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(30)


def editor_startup(repo, scene, device, port, out, cache, timeout, candidate, after_ready=None):
    """Launch `ars editor`, wait for READY, run after_ready(port) on the live editor if given, then stop the tree."""
    command = [sys.executable, '-I', '-B', '-m', 'ars', 'editor', str(scene), '--worker-python', sys.executable,
               '--device', device, '--candidate', candidate, '--port', str(port), '--editor-root', str(repo / 'src/ars/front/editor/web'),
               '--output-root', str(out), '--cache-root', str(cache)]
    env = dict(os.environ, ARS_CACHE_ROOT=str(cache), ARS_DATA_ROOT=str(out / 'data'))
    out.mkdir(parents=True, exist_ok=True)
    log = (out / f'editor-{time.strftime("%H%M%S")}.log').open('wb')
    extra = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else dict(start_new_session=True)
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, **extra)
    status, seconds = 'TIMEOUT', None
    try:
        while time.perf_counter() - started < timeout:
            if process.poll() is not None:
                status = f'EXITED_{process.returncode}'; break
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/startup', timeout=2) as response:
                    value = json.loads(response.read())
                if value.get('status') == 'READY':
                    status, seconds = 'READY', time.perf_counter() - started
                    if after_ready is not None:
                        after_ready(port)
                    break
                if value.get('status') in ('FAILED', 'CANCELLED'):
                    status = value['status']; break
            except OSError:
                pass
            time.sleep(.1)
    finally:
        _kill_tree(process)
        log.close()
    return status, seconds, log.name


def measure_startup(repo, scene, device, port, work, runs, timeout, candidate):
    cache = work / 'editor-cache'
    cold = editor_startup(repo, scene, device, port, work / 'editor-cold', cache, timeout, candidate)
    if cold[0] != 'READY':
        return dict(status='FAILED', cold=cold)
    warm = [editor_startup(repo, scene, device, port, work / f'editor-warm-{i}', cache, timeout, candidate) for i in range(runs)]
    ok = [s for status, s, _ in warm if status == 'READY']
    if len(ok) != runs:
        return dict(status='FAILED', cold_s=cold[1], warm=warm)
    return dict(status='MEASURED', startup_warm_s=statistics.median(ok), warm_s=ok, cold_s=cold[1])


def measure_reload(repo, scene, device, port, work, runs, timeout, candidate):
    receipts, samples = [], []

    def reloads(port):
        try:
            for _ in range(runs):
                request = urllib.request.Request(f'http://127.0.0.1:{port}/scene/reload', data=b'{}', method='POST',
                                                 headers={'Content-Type': 'application/json'})
                started = time.perf_counter()
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        receipt = json.loads(response.read())
                except urllib.error.HTTPError as exc:
                    if exc.code in (404, 405):
                        receipts.append(dict(status='NOT_AVAILABLE', http=exc.code))
                        return
                    raise
                seconds = time.perf_counter() - started
                receipts.append(dict(status=receipt.get('status'), seconds=seconds,
                                     total_s=(receipt.get('timing') or {}).get('total_s'), error=receipt.get('error')))
                if receipt.get('status') != 'RELOADED':
                    return
                samples.append(seconds)
                time.sleep(3)  # the replaced worker retires in the background; let it go before the next reload
        except Exception as exc:  # reported, never raised: the editor still has to be stopped
            receipts.append(dict(status='FAILED', error=f'{type(exc).__name__}: {exc}'))

    status, startup_s, log = editor_startup(repo, scene, device, port, work / 'editor-reload', work / 'editor-cache', timeout,
                                            candidate, after_ready=reloads)
    if status != 'READY':
        return dict(status='FAILED', reason=f'editor {status}', log=log)
    if receipts and receipts[0]['status'] == 'NOT_AVAILABLE':
        return dict(status='NOT_AVAILABLE', reason='no /scene/reload in this checkout', receipts=receipts)
    if len(samples) != runs:
        return dict(status='FAILED', receipts=receipts, log=log)
    return dict(status='MEASURED', reload_warm_s=statistics.median(samples), samples_s=samples,
                receipt_total_s=[r['total_s'] for r in receipts], editor_ready_s=startup_s)


def _host_locks():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ars_host_locks', Path(__file__).resolve().parent / 'host_locks.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ContentionProbe:
    """Samples the test slots of tools/dev/host_locks.py in lock_dir every `interval` s from a background thread.

    A slot held in two consecutive samples is a test phase (or another heavy job) overlapping the measurement: the
    round is contaminated. A slot held in one sample only is momentary (another tool probing the slots, a few ms): the
    round is transient, which does not change the verdict. A holder whose owner record names a dead pid is reported as
    'unknown' (the record is left over from an earlier holder)."""

    def __init__(self, lock_dir, interval=1.):
        import importlib.util
        spec = importlib.util.spec_from_file_location('ars_host_locks', Path(__file__).resolve().parent / 'host_locks.py')
        self.locks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.locks)
        self.lock_dir, self.interval = Path(lock_dir), interval
        self.samples = self.busy = self.transient = 0
        self.previous = set()
        self.overlapping = set()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='perf-contention', daemon=True)

    def _name(self, owner):
        if 'pid' in owner and not self.locks.pid_alive(owner['pid']):
            return 'unknown'
        return owner.get('work', owner.get('lock', '?'))

    def _sample(self):
        held = self.locks.held_locks(self.lock_dir, 'test-')
        self.samples += 1
        sustained = {name: owner for name, owner in held.items() if name in self.previous}
        if sustained:
            self.busy += 1
            self.overlapping.update(self._name(owner) for owner in sustained.values())
        elif held:
            self.transient += 1
        self.previous = set(held)

    def _run(self):
        while not self.stop.is_set():
            self.stop.wait(self.interval)
            if not self.stop.is_set():
                self._sample()

    def __enter__(self):
        self._sample()  # the state at the start, so a slot held through a short measurement shows in two samples
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(10)
        self._sample()  # once more at the end

    def report(self):
        state = 'contaminated' if self.busy else 'transient' if self.transient else 'clean'
        return dict(lock_dir=str(self.lock_dir), samples=self.samples, busy_samples=self.busy,
                    transient_samples=self.transient, overlapping=sorted(self.overlapping), state=state,
                    contaminated=self.busy > 0)


def gpu_process_sample(device):
    output = subprocess.check_output(['nvidia-smi', 'pmon', '-i', device, '-c', '1'], text=True, timeout=10)
    owned = VramMonitor._process_tree_pids()
    fields = next(line[1:].split() for line in output.splitlines() if line.startswith('# gpu'))
    processes = []
    for line in output.splitlines():
        if line.startswith('#') or not line.strip():
            continue
        row = dict(zip(fields, line.split(None, len(fields) - 1)))
        if row['pid'] == '-':
            continue
        pid = int(row['pid'])
        processes.append(dict(pid=pid, type=row['type'], command=row['command'], sm=row['sm'],
                              mem=row['mem'], owned=pid in owned))
    return dict(t=time.perf_counter(), processes=processes)


def foreign_compute(sample):
    return any('C' in p['type'] and not p['owned'] for p in sample['processes'])


def idle_gpu_round(device, measure_round, *, wait_s=60., interval=1.):
    record = dict(device=device, preflight=[], samples=[], state='clean')
    def sample(target):
        try:
            result = gpu_process_sample(device)
        except (OSError, subprocess.SubprocessError, StopIteration, KeyError) as exc:
            record['state'] = 'telemetry_failed'
            record['error'] = str(exc)
            return False
        target.append(result)
        return True

    deadline = time.monotonic() + wait_s
    while sample(record['preflight']):
        if not foreign_compute(record['preflight'][-1]):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record['state'] = 'busy'
            return record
        time.sleep(min(interval, remaining))
    else:
        return record

    stop = threading.Event()
    def monitor():
        while not stop.wait(interval):
            if not sample(record['samples']):
                break

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        measure_round()
    finally:
        stop.set()
        thread.join()
    sample(record['samples'])
    if record['state'] == 'clean' and any(map(foreign_compute, record['samples'])):
        record['state'] = 'contaminated'
    return record


def finish_gpu_attempt(output, record):
    # perf_job.py retries both sides of a pair when a measurement has no round file.
    history = output.with_suffix('.gpu.jsonl')
    with history.open('a', encoding='utf-8') as f:
        print(json.dumps(record), file=f)
    attempts = [json.loads(line) for line in history.read_text().splitlines()]
    if record['state'] == 'clean':
        return 'accept', attempts
    failures = sum(attempt['state'] != 'clean' for attempt in attempts)
    return ('failed' if failures >= 3 else 'retry'), attempts


def measure(args):
    repo = args.repo.resolve()
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    n = 0
    while (root / f'run-{n}').exists():  # every measurement gets fresh dirs: the cold start stays cold
        n += 1
    work = root / f'run-{n}'
    work.mkdir()
    os.environ.setdefault('ARS_CACHE_ROOT', str(work / 'cache'))
    os.environ.setdefault('ARS_DATA_ROOT', str(work / 'data'))
    import ars
    if Path(ars.__file__).resolve().parents[2] != repo:
        raise SystemExit(f'ars is imported from {ars.__file__}, not from {repo}: use that checkout\'s dev-venv')
    from ars.base.records.artifacts import RunContext
    head = subprocess.check_output(['git', '-c', f'safe.directory={repo.as_posix()}', '-C', str(repo), 'rev-parse', 'HEAD'],
                                   text=True).strip()
    ctx = RunContext.create(task_id='perf-guard', candidate_commit=head, root=work / 'runs', cache=work / 'cache')
    scene = _cabinet_scene(repo, work / 'scene')
    report = dict(schema=SCHEMA, head=head, repo=str(repo), work=str(work), device=args.device,
                  host=socket.gethostname(), gpu_name=gpu_name() if str(args.device).startswith('cuda') else None,
                  created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), python=sys.executable, platform=sys.platform,
                  scene='articulation-debug cabinet + Franka', gates=GATES)
    skip = set(args.skip or ())
    report['gpu_before'] = gpu_snapshot()
    import contextlib
    if args.perf_lock_held:  # windows_gate's perf phase holds the perf lock for this measurement
        if args.lock_dir is None:
            raise SystemExit('--perf-lock-held needs --lock-dir')
        hold = contextlib.nullcontext(dict(enabled=True, lock_dir=str(args.lock_dir), held_by='caller'))
    else:
        hold = _host_locks().perf_job(f'perf_guard {repo.name} -> {args.output}', lock_dir=args.lock_dir,
                                      use=False if args.no_host_lock else None)
    with hold as locks:
        report['host_locks'] = locks
        probe = ContentionProbe(locks['lock_dir']) if locks.get('enabled') else None
        if probe:
            probe.__enter__()
        try:
            def run_sections():
                _sections(report, args, skip, repo, work, scene, ctx, head)
            if sys.platform == 'linux' and args.perf_lock_held and str(args.device).startswith('cuda'):
                device = _visible_gpu_id() or args.device.partition(':')[2] or '0'
                record = idle_gpu_round(device, run_sections)
                record['windows'] = report.get('metric_windows', {})
                for name, result in report.get('showcases', {}).items():
                    for metric, window in result.get('metric_windows', {}).items():
                        record['windows'][f'{name}/{metric}'] = window
                action, report['gpu_attempts'] = finish_gpu_attempt(args.output, record)
                if action == 'retry':
                    print('GPU round discarded:', record['state'], flush=True)
                    return 2
                report['gpu_round_state'] = record['state']
            else:
                run_sections()
        finally:
            if probe:
                probe.__exit__(None, None, None)
                report['contention'] = probe.report()
    args.output.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('step', 'nyx_fast', 'playback', 'startup', 'reload', 'showcases', 'contention') if k in report},
                     indent=1))
    return 0


def _sections(report, args, skip, repo, work, scene, ctx, head):
    def timed(section, fn, *params):
        start = time.perf_counter()
        value = fn(*params)
        report.setdefault('metric_windows', {})[section] = [start, time.perf_counter()]
        return value

    report['step'] = dict(status='SKIPPED') if 'step' in skip else timed('step', measure_step, scene, args.device, ctx, args.batches, args.steps)
    report['nyx_fast'] = dict(status='SKIPPED') if 'nyx' in skip else timed('nyx_fast', measure_nyx, scene, args.device, ctx, args.nyx_seconds,
                                                                                 (args.width, args.height), args.nyx_warmup_s)
    report['playback'] = dict(status='SKIPPED') if 'playback' in skip else timed('playback', measure_playback,
        scene, args.device, ctx, args.play_seconds, (args.width, args.height))
    report['startup'] = dict(status='SKIPPED') if 'startup' in skip else timed('startup', measure_startup,
        repo, scene, args.device, args.port, work, args.startup_runs, args.startup_timeout, head)
    report['reload'] = dict(status='SKIPPED') if 'reload' in skip else timed('reload', measure_reload,
        repo, scene, args.device, args.port, work, args.reload_runs, args.startup_timeout, head)
    if getattr(args, 'showcases', False):
        entries = discover_showcases(repo, getattr(args, 'example', None))
        report['showcases'] = run_showcase_entries(
            repo, work / 'showcases', entries, args.device,
            ovrtx_cache=getattr(args, 'ovrtx_cache', None),
        )
        report['showcase_gates'] = SHOWCASE_GATES



class VramMonitor:
    """Polls per-process GPU memory (MiB) via nvidia-smi across load, physics step and render."""

    def __init__(self, enabled=True, interval=.25):
        self.enabled = enabled
        self.interval = interval
        self.peak_mib = None
        self.samples = 0
        self.source = 'cpu' if not enabled else None
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

    @staticmethod
    def _process_tree_pids():
        root = os.getpid()
        pids = {root}
        queue = [root]
        while queue:
            pid = queue.pop()
            task_dir = Path(f'/proc/{pid}/task')
            if not task_dir.is_dir():
                continue
            for children_file in task_dir.glob('*/children'):
                try:
                    for tok in children_file.read_text(encoding='utf-8').split():
                        child = int(tok)
                        if child not in pids:
                            pids.add(child)
                            queue.append(child)
                except (OSError, ValueError):
                    pass
        return pids

    def _query_mib(self):
        if not self.enabled:
            return None, 'cpu'
        pids = self._process_tree_pids()
        try:
            out = subprocess.run(
                ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5).stdout
            total, matched = 0.0, False
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 2:
                    continue
                try:
                    pid = int(parts[0])
                    if pid in pids:
                        total += float(parts[1])
                        matched = True
                except ValueError:
                    continue
            if matched:
                return total, 'nvidia-smi-pid'
        except (OSError, subprocess.SubprocessError):
            pass
        torch = sys.modules.get('torch')
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 'torch-cuda'
            except Exception:
                pass
        return None, None

    def sample_now(self):
        mib, source = self._query_mib()
        if mib is not None:
            with self._lock:
                self.samples += 1
                self.source = source
                if self.peak_mib is None or mib > self.peak_mib:
                    self.peak_mib = mib
        return mib

    def _run(self):
        while not self._stop.is_set():
            self.sample_now()
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.enabled:
            self.sample_now()
            self._thread = threading.Thread(target=self._run, name='perf-vram', daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(5)
            self.sample_now()


def _showcase_name(path, repo):
    rel = path.resolve().relative_to((repo / 'examples').resolve())
    parts = rel.parts[:-1] if path.is_file() else rel.parts
    return '/'.join(parts) if parts else path.stem


def _perf_py_cases(perf_py):
    """Read optional top-level PERF_CASES (or PERF_SPECS keys) via AST without importing heavy runtime deps."""
    try:
        tree = ast.parse(Path(perf_py).read_text(encoding='utf-8'), filename=str(perf_py))
    except (OSError, SyntaxError):
        return []
    specs_keys = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if 'PERF_CASES' in names:
            try:
                val = ast.literal_eval(node.value)
                if isinstance(val, (list, tuple)) and all(isinstance(x, str) and x for x in val):
                    return list(val)
            except (ValueError, SyntaxError):
                pass
        if 'PERF_SPECS' in names and isinstance(node.value, ast.Dict):
            keys = []
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value:
                    keys.append(k.value)
            if keys:
                specs_keys = keys
    return specs_keys


def _split_case_name(name):
    if ':' in name:
        base, case = name.rsplit(':', 1)
        if case and '/' not in case and '\\' not in case:
            return base, case
    return name, None


def discover_showcases(repo, selected=None):
    """Discover showcase perf entries (`examples/**/perf.py`, excluding legacy/snapshot-capabilities).

    Multi-case `perf.py` modules defining `PERF_CASES` (or `PERF_SPECS`) expand into `<name>:<case>` entries so each
    case runs in its own isolated subprocess. When ``selected`` is given, each item may be a discovered showcase name
    (or parent name matching all cases), `<name>:<case>`, a `perf.py` path, an example directory (using its `perf.py`
    or falling back to `scene.json`), or a direct `scene.json` path."""
    repo = Path(repo).resolve()
    examples_root = repo / 'examples'
    skip_parts = {'legacy', 'snapshot-capabilities', '__pycache__'}
    discovered = {}
    grouped = {}
    if examples_root.is_dir():
        for perf_py in sorted(examples_root.rglob('perf.py')):
            rel_parts = set(perf_py.relative_to(examples_root).parts)
            if rel_parts & skip_parts:
                continue
            base_name = _showcase_name(perf_py, repo)
            cases = _perf_py_cases(perf_py)
            if cases:
                grouped[base_name] = []
                for case in cases:
                    full = f'{base_name}:{case}'
                    discovered[full] = perf_py
                    grouped[base_name].append(full)
            else:
                discovered[base_name] = perf_py
    if not selected:
        return [(name, discovered[name]) for name in sorted(discovered)]
    chosen = []
    for item in selected:
        if item in discovered:
            chosen.append((item, discovered[item]))
            continue
        if item in grouped:
            for full in grouped[item]:
                chosen.append((full, discovered[full]))
            continue
        raw_item, explicit_case = _split_case_name(item)
        if explicit_case and raw_item in grouped:
            full = f'{raw_item}:{explicit_case}'
            if full in discovered:
                chosen.append((full, discovered[full]))
                continue
        candidate = Path(raw_item if explicit_case else item)
        if not candidate.is_absolute():
            candidate = (repo / candidate).resolve()
            if not candidate.exists() and (examples_root / (raw_item if explicit_case else item)).exists():
                candidate = (examples_root / (raw_item if explicit_case else item)).resolve()
        if candidate.is_dir():
            if (candidate / 'perf.py').is_file():
                entry = candidate / 'perf.py'
            elif (candidate / 'scene.json').is_file():
                entry = candidate / 'scene.json'
            else:
                raise SystemExit(f'example directory has neither perf.py nor scene.json: {candidate}')
        elif candidate.is_file():
            entry = candidate
        else:
            raise SystemExit(f'unknown showcase or path: {item}')
        try:
            name = _showcase_name(entry, repo)
        except ValueError:
            name = entry.parent.name if entry.is_file() else entry.name
        if explicit_case:
            chosen.append((f'{name}:{explicit_case}', entry))
        elif entry.suffix == '.py':
            cases = _perf_py_cases(entry)
            if cases:
                for case in cases:
                    chosen.append((f'{name}:{case}', entry))
            else:
                chosen.append((name, entry))
        else:
            chosen.append((name, entry))
    return chosen


def _accepts_case_arg(fn):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return 'case' in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def load_showcase_entry(entry_path, repo, *, case=None, sim_seconds_override=None,
                        render_frames_override=None, renderer_override=None):
    """Load and validate a showcase perf entry (`perf.py` or direct `scene.json`)."""
    import importlib.util
    entry_path = Path(entry_path).resolve()
    repo = Path(repo).resolve()
    spec_data = dict(DEFAULT_SHOWCASE_SPEC)
    prepare_fn = setup_actions_fn = step_action_fn = before_render = None
    if entry_path.suffix == '.py':
        parent_str = str(entry_path.parent)
        added_path = parent_str not in sys.path
        if added_path:
            sys.path.insert(0, parent_str)
        try:
            mod_name = f'ars_showcase_perf_{re.sub(r"[^A-Za-z0-9_]+", "_", entry_path.parent.name)}'
            mod_spec = importlib.util.spec_from_file_location(mod_name, entry_path)
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        finally:
            if added_path and parent_str in sys.path:
                sys.path.remove(parent_str)
        raw_specs = getattr(module, 'PERF_SPECS', None)
        if case is not None and raw_specs is not None:
            if not isinstance(raw_specs, dict) or case not in raw_specs:
                raise ValueError(f'{entry_path}: unknown showcase case {case!r}')
            raw_spec = raw_specs[case]
        else:
            raw_spec = getattr(module, 'PERF_SPEC', None)
        if raw_spec is not None:
            if not isinstance(raw_spec, dict):
                raise ValueError(f'{entry_path}: PERF_SPEC must be a dict')
            spec_data.update(raw_spec)
        prepare_fn = getattr(module, 'prepare', None)
        if prepare_fn is None:
            sibling = entry_path.with_name('scene.json')
            if not sibling.is_file():
                raise ValueError(f'{entry_path}: must define prepare(work_dir, repo_root) or sit beside scene.json')
            prepare_fn = lambda work, _repo, _s=sibling: _s
        elif not callable(prepare_fn):
            raise ValueError(f'{entry_path}: prepare must be callable')
        elif case is not None and _accepts_case_arg(prepare_fn):
            _prep = prepare_fn
            prepare_fn = lambda work, _repo, _p=_prep, _c=case: _p(work, _repo, case=_c)
        before_render = getattr(module, 'before_render', None)
        setup_actions_fn = getattr(module, 'setup_actions', None)
        step_action_fn = getattr(module, 'step_action', None)
        if setup_actions_fn is not None:
            if not callable(setup_actions_fn):
                raise ValueError(f'{entry_path}: setup_actions must be callable')
            if case is not None and _accepts_case_arg(setup_actions_fn):
                _sa = setup_actions_fn
                setup_actions_fn = lambda ex, _f=_sa, _c=case: _f(ex, case=_c)
        if step_action_fn is not None:
            if not callable(step_action_fn):
                raise ValueError(f'{entry_path}: step_action must be callable')
            if case is not None and _accepts_case_arg(step_action_fn):
                _st = step_action_fn
                step_action_fn = lambda ex, idx, dt, _f=_st, _c=case: _f(ex, idx, dt, case=_c)
    else:
        prepare_fn = lambda work, _repo, _s=entry_path: _s
    if sim_seconds_override is not None:
        spec_data['sim_seconds'] = sim_seconds_override
    if render_frames_override is not None:
        spec_data['render_frames'] = render_frames_override
    if renderer_override is not None:
        spec_data['renderer'] = renderer_override
    sim_s = float(spec_data['sim_seconds'])
    if sim_s <= 0 or sim_s > MAX_SHOWCASE_SIM_S:
        raise ValueError(f'{entry_path}: sim_seconds={sim_s} must satisfy 0 < sim_seconds <= {MAX_SHOWCASE_SIM_S}')
    if spec_data['renderer'] not in KNOWN_RENDERERS:
        raise ValueError(f'{entry_path}: unknown renderer {spec_data["renderer"]!r} (known: {KNOWN_RENDERERS})')
    if spec_data['fallback_renderer'] is not None and spec_data['fallback_renderer'] not in KNOWN_RENDERERS:
        raise ValueError(f'{entry_path}: unknown fallback_renderer {spec_data["fallback_renderer"]!r}')
    if int(spec_data['render_frames']) < 0 or int(spec_data['render_warmup']) < 0 or int(spec_data['warmup_steps']) < 0:
        raise ValueError(f'{entry_path}: render_frames, render_warmup and warmup_steps must be >= 0')
    if spec_data['event_threshold_ms'] is not None and float(spec_data['event_threshold_ms']) <= 0:
        raise ValueError(f'{entry_path}: event_threshold_ms must be > 0')
    return dict(spec=spec_data, case=case, prepare=prepare_fn, setup_actions=setup_actions_fn, step_action=step_action_fn,
                before_render=before_render)


def _showcase_view(execution, config, spec_data, resolved_options):
    import numpy as np
    from ars.world.render.cameras import bind_camera_rig, look_at_matrix, resolve_camera_poses
    width, height = int(spec_data['width']), int(spec_data['height'])
    cam = spec_data.get('camera')
    if cam is not None:
        eye = cam['eye']
        target = cam['target']
        up = cam.get('up', (0.0, 0.0, 1.0))
        width = int(cam.get('width', width))
        height = int(cam.get('height', height))
        intr = cam.get('intrinsics') or dict(fx=.9 * height, fy=.9 * height, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0)
        return dict(width=width, height=height, intrinsics=intr,
                    world_from_optical=np.asarray(look_at_matrix(eye, target, up)).tolist(),
                    options=resolved_options)
    rig = getattr(config, 'camera_rig', None)
    if rig is not None and getattr(rig, 'cameras', None):
        bound = bind_camera_rig(execution, rig)
        wanted = spec_data.get('camera_id')
        idx = next((i for i, b in enumerate(bound) if b.camera.id == wanted), 0) if wanted else 0
        with execution.read_state() as state:
            poses = resolve_camera_poses(bound, state)
        item = bound[idx]
        c = item.camera
        sx = width / float(c.width) if c.width else 1.0
        sy = height / float(c.height) if c.height else 1.0
        if isinstance(c.intrinsics, (tuple, list)):
            fx, fy, cx, cy = (float(x) for x in c.intrinsics)
        else:
            fx, fy, cx, cy = float(c.intrinsics.fx), float(c.intrinsics.fy), float(c.intrinsics.cx), float(c.intrinsics.cy)
        intr = dict(fx=fx * sx, fy=fy * sy, cx=cx * sx, cy=cy * sy)
        _, pose = poses[idx]
        return dict(width=width, height=height, intrinsics=intr, near_m=item.near_m,
                    world_from_optical=np.asarray(pose).tolist(), options=resolved_options)
    intr = dict(fx=.9 * height, fy=.9 * height, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0)
    return dict(width=width, height=height, intrinsics=intr,
                world_from_optical=np.asarray(look_at_matrix((2.2, 0.8, 1.3), (0.0, 0.0, 0.5))).tolist(),
                options=resolved_options)


def _is_ovrtx_env_unavailable(reason):
    if reason is None:
        return True
    text = str(reason)
    return any(text == p or text.startswith(p) for p in OVRTX_UNAVAILABLE_PREFIXES)


def _ovrtx_sidecar_site(environ=None, path=None):
    """Locate the host OVRTX sidecar site-packages."""
    env = os.environ if environ is None else environ
    given = env.get('ARS_OVRTX_SIDECAR')
    if given is not None and given.strip().lower() in ('', 'none', '0'):
        return None
    candidates = []
    if given:
        root = Path(given)
        candidates = [root, root / 'Lib' / 'site-packages', *sorted(root.glob('lib/python3*/site-packages'))]
    else:
        for entry in (sys.path if path is None else path):
            parts = Path(entry).parts
            lower = [part.lower() for part in parts]
            for i in range(len(parts) - 1):
                if lower[i] == 'envs' and lower[i + 1] == 'main' and 'site-packages' in lower[i + 2:]:
                    candidates.append(Path(*parts[:i + 1], 'ovrtx-exp', *parts[i + 2:]))
        art = env.get('ARS_ARTIFACT_ROOT')
        if art:
            side = Path(art) / 'envs' / 'ovrtx-exp'
            candidates.extend([side / 'Lib' / 'site-packages', *sorted(side.glob('lib/python3*/site-packages'))])
    return next((c for c in candidates if (c / 'ovrtx').is_dir()), None)


def _ensure_ovrtx_overlay(environ=None):
    """Append the OVRTX sidecar to sys.path (after main env) when OVRTX is requested and not yet importable."""
    import importlib
    import importlib.util
    env = os.environ if environ is None else environ
    if env.get('ARS_RENDER_OVRTX') == '0' or importlib.util.find_spec('ovrtx') is not None:
        return None
    site = _ovrtx_sidecar_site(env)
    if site is None or str(site) in sys.path:
        return None
    sys.path.append(str(site))
    importlib.invalidate_caches()
    return site


def _resolve_ovrtx_cache(explicit=None, environ=None):
    """Resolve the host OVRTX slot-cache root (explicit > ARS_OVRTX_CACHE_ROOT > beside kernel/artifact root)."""
    env = os.environ if environ is None else environ
    if explicit is not None:
        return Path(explicit).resolve()
    if env.get('ARS_OVRTX_CACHE_ROOT'):
        return Path(env['ARS_OVRTX_CACHE_ROOT']).resolve()
    if env.get('ARS_KERNEL_CACHE_ROOT'):
        cand = Path(env['ARS_KERNEL_CACHE_ROOT']).resolve().parent / 'ovrtx-cache'
        if cand.is_dir():
            return cand
    if env.get('ARS_ARTIFACT_ROOT'):
        cand = Path(env['ARS_ARTIFACT_ROOT']).resolve() / 'ovrtx-cache'
        if cand.is_dir():
            return cand
    return None


def _pick_showcase_renderer(reg, execution, spec_data, device, environ=None):
    """Choose the showcase renderer.

    When a showcase requests OVRTX and OVRTX is unavailable on this host/env (missing package, disabled, no CUDA,
    insufficient VRAM), return (None, reason, reasons) instead of falling back to Nyx so the caller measures sim-only
    and marks render SKIPPED rather than causing a cross-renderer mismatch failure."""
    env = os.environ if environ is None else environ
    requested = spec_data['renderer']
    cuda = str(device).startswith('cuda')
    if requested.startswith('ovrtx'):
        if env.get('ARS_RENDER_OVRTX') == '0':
            return None, 'OVRTX_DISABLED', {requested: 'OVRTX_DISABLED'}
        if requested not in reg:
            return None, 'NOT_REGISTERED', {requested: 'NOT_REGISTERED'}
        req_reason = reg[requested].availability(execution)
        if req_reason is None:
            return requested, None, {}
        req_reason_s = str(req_reason)
        if _is_ovrtx_env_unavailable(req_reason_s):
            return None, req_reason_s, {requested: req_reason_s}
        # Scene-capability rejection (e.g. PARTICLES_UNSUPPORTED): allow declared fallback.
    chain = [requested]
    if spec_data.get('fallback_renderer'):
        chain.append(spec_data['fallback_renderer'])
    if requested.startswith('ovrtx') and cuda:
        chain.append('nyx_reference' if requested == 'ovrtx_reference' else 'nyx_fast')
        chain.append('nyx_fast')
    chain.append('newton_warp')
    seen, ordered = set(), []
    for rid in chain:
        if rid and rid not in seen:
            seen.add(rid)
            ordered.append(rid)
    reasons = {}
    for rid in ordered:
        if rid not in reg:
            reasons[rid] = 'NOT_REGISTERED'
            continue
        reason = reg[rid].availability(execution)
        if reason is None:
            return rid, reasons.get(requested), reasons
        reasons[rid] = str(reason)
    return None, reasons.get(requested, 'NO_RENDERER_AVAILABLE'), reasons


def measure_showcase_entry(entry_path, repo, work, device, *, case=None, cache_root=None, sim_seconds_override=None,
                           render_frames_override=None, renderer_override=None):
    """Measure one showcase inside the current process: load_s, step_ms (steady median/mean/p95 + one-off events),
    render_ms and peak_vram_mib."""
    import random
    import numpy as np
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.world.render.capture import capture, finish
    from ars.world.render.registry import renderers as build_renderers
    from ars.world.scene.compiler import compile_scene, cuda_graph_supported

    repo = Path(repo).resolve()
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    loaded = load_showcase_entry(entry_path, repo, case=case, sim_seconds_override=sim_seconds_override,
                                 render_frames_override=render_frames_override, renderer_override=renderer_override)
    spec_data = loaded['spec']
    cuda = str(device).startswith('cuda')
    wants_ovrtx = spec_data['renderer'].startswith('ovrtx') or (spec_data.get('fallback_renderer') or '').startswith('ovrtx')
    ovrtx_sidecar = None
    if wants_ovrtx:
        os.environ.setdefault('ARS_RENDER_OVRTX', '1')
        ovrtx_sidecar = _ensure_ovrtx_overlay(os.environ)
    random.seed(0)
    np.random.seed(0)
    head = subprocess.check_output(['git', '-c', f'safe.directory={repo.as_posix()}', '-C', str(repo), 'rev-parse', 'HEAD'],
                                   text=True).strip()
    cache_dir = Path(cache_root).resolve() if cache_root is not None else (work / 'cache')
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext.create(task_id='perf-showcase', candidate_commit=head, root=work / 'runs', cache=cache_dir)
    t_prep = time.perf_counter()
    scene = Path(loaded['prepare'](work / 'scene', repo))
    prepare_s = time.perf_counter() - t_prep

    # One cold/priming load populates Warp's kernel cache and Python imports so `load_s` measures warm scene load
    # deterministically across rounds (just as measure_startup separates cold_s from startup_warm_s).
    t_cold = time.perf_counter()
    cold_cfg, _ = load_project(scene)
    if spec_data['use_cuda_graph'] is None:
        has_dough = any(getattr(p, 'material', None) == 'dough' for p in (getattr(cold_cfg, 'particles', None) or ()))
        use_graph = cuda_graph_supported(cold_cfg, device) and not has_dough
    else:
        use_graph = bool(spec_data['use_cuda_graph']) and cuda
    cold_exec = compile_scene(cold_cfg, device=device, use_cuda_graph=use_graph, cache=ctx.cache)
    if cuda:
        wp.synchronize()
    cold_exec.close()
    cold_load_s = time.perf_counter() - t_cold

    with VramMonitor(enabled=cuda) as vram:
        t_load = time.perf_counter()
        config, _ = load_project(scene)
        execution = compile_scene(config, device=device, use_cuda_graph=use_graph, cache=ctx.cache)
        action_fn = None
        if loaded['setup_actions'] is not None:
            action_fn = loaded['setup_actions'](execution)
        if action_fn is None and loaded['step_action'] is not None:
            step_cb = loaded['step_action']
            action_fn = lambda step_idx, dt: step_cb(execution, step_idx, dt)
        if cuda:
            wp.synchronize()
        loaded_at = time.perf_counter()
        load_s = loaded_at - t_load
        vram_after_load = vram.sample_now()

        try:
            hz = float(config.control_hz)
            dt = 1.0 / hz
            sim_s = float(spec_data['sim_seconds'])
            total_steps = max(1, int(round(sim_s * hz)))
            warmup = int(spec_data['warmup_steps'])
            event_thresh = float(spec_data['event_threshold_ms']) if spec_data.get('event_threshold_ms') is not None else None
            per_step = bool(spec_data.get('per_step_timing')) or event_thresh is not None
            samples_ms = []
            step_wall_s = 0.0
            if per_step:
                eff_warmup = warmup if total_steps > warmup else 0
                step_idx = 0
                if eff_warmup > 0:
                    for _ in range(eff_warmup):
                        if action_fn is not None:
                            action_fn(step_idx, dt)
                        execution.step(1)
                        step_idx += 1
                    if cuda:
                        wp.synchronize()
                t_step_all = time.perf_counter()
                while step_idx < total_steps:
                    if action_fn is not None:
                        action_fn(step_idx, dt)
                    t0 = time.perf_counter()
                    execution.step(1)
                    if cuda:
                        wp.synchronize()
                    samples_ms.append((time.perf_counter() - t0) * 1000.0)
                    step_idx += 1
                step_wall_s = time.perf_counter() - t_step_all
            elif action_fn is None:
                if warmup > 0:
                    execution.step(warmup)
                    if cuda:
                        wp.synchronize()
                batch = max(1, min(50, total_steps // 10 or 1))
                remaining = total_steps
                t_step_all = time.perf_counter()
                while remaining > 0:
                    n = min(batch, remaining)
                    t0 = time.perf_counter()
                    execution.step(n)
                    if cuda:
                        wp.synchronize()
                    samples_ms.append((time.perf_counter() - t0) * 1000.0 / n)
                    remaining -= n
                step_wall_s = time.perf_counter() - t_step_all
            else:
                # Deterministic scripted rollout from t=0: discard warmup steps from steady-state step_ms.
                eff_warmup = warmup if total_steps > warmup else 0
                timed_steps = total_steps - eff_warmup
                batch = max(1, min(50, timed_steps // 10 or 1))
                step_idx = 0
                if eff_warmup > 0:
                    for _ in range(eff_warmup):
                        action_fn(step_idx, dt)
                        execution.step(1)
                        step_idx += 1
                    if cuda:
                        wp.synchronize()
                t_step_all = time.perf_counter()
                while step_idx < total_steps:
                    n = min(batch, total_steps - step_idx)
                    t0 = time.perf_counter()
                    for _ in range(n):
                        action_fn(step_idx, dt)
                        execution.step(1)
                        step_idx += 1
                    if cuda:
                        wp.synchronize()
                    samples_ms.append((time.perf_counter() - t0) * 1000.0 / n)
                step_wall_s = time.perf_counter() - t_step_all
            one_off_events = None
            step_ms_all_mean = None
            if event_thresh is not None:
                steady_ms = [v for v in samples_ms if v < event_thresh]
                event_ms = [v for v in samples_ms if v >= event_thresh]
                step_ms_all_mean = statistics.fmean(samples_ms)
                one_off_events = dict(
                    label=str(spec_data.get('event_label') or 'one_off_event'),
                    threshold_ms=event_thresh,
                    count=len(event_ms),
                    total_s=round(sum(event_ms) / 1000.0, 4),
                    max_ms=round(max(event_ms), 2) if event_ms else 0.0,
                    samples_ms=[round(v, 2) for v in event_ms],
                )
                stat_samples = steady_ms if steady_ms else samples_ms
            else:
                stat_samples = samples_ms
            step_ms = statistics.median(stat_samples)
            step_ms_mean = statistics.fmean(stat_samples)
            step_ms_p95 = float(np.percentile(stat_samples, 95))
            vram_after_step = vram.sample_now()

            # Honor per-showcase appearance profile (explicit PERF_SPEC['appearance'] or sibling appearance.json).
            prev_app = os.environ.get('ARS_RENDER_APPEARANCE')
            if prev_app is None:
                app_path = Path(spec_data['appearance']) if spec_data.get('appearance') else (scene.parent / 'appearance.json')
                if app_path.is_file():
                    os.environ['ARS_RENDER_APPEARANCE'] = str(app_path.resolve())

            reg = build_renderers(os.environ)
            used, fallback_reason, renderer_reasons = _pick_showcase_renderer(reg, execution, spec_data, device, os.environ)
            render_frames = int(spec_data['render_frames'])
            render_warmup = int(spec_data['render_warmup'])
            render_ms = first_frame_s = None
            render_samples = []
            render_skip_reason = None
            if render_frames == 0:
                render_status = 'SKIPPED'
                render_skip_reason = 'render_frames=0'
            elif used is None and spec_data['renderer'].startswith('ovrtx') and _is_ovrtx_env_unavailable(fallback_reason):
                render_status = 'SKIPPED'
                render_skip_reason = str(fallback_reason)
            else:
                render_status = 'NOT_AVAILABLE'
            view_size = [int(spec_data['width']), int(spec_data['height'])]
            windows = dict(load=[t_load, loaded_at], step=[t_step_all, t_step_all + step_wall_s])
            if render_frames > 0 and used is not None:
                rspec = reg[used]
                opts_in = dict(spec_data.get('options') or {}) if used == spec_data['renderer'] else {}
                resolved = rspec.resolve_options(opts_in)
                if isinstance(resolved, str):
                    raise ValueError(f'renderer {used} rejected options {opts_in}: {resolved}')
                view = _showcase_view(execution, config, spec_data, resolved)
                view_size = [view['width'], view['height']]
                backend = rspec.create(execution, work / 'render')
                if hasattr(backend, 'cache_dir'):
                    cache_dir = ctx.cache / 'render-stream'
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    backend.cache_dir = cache_dir
                try:
                    total_renders = render_warmup + render_frames
                    for i in range(total_renders):
                        if loaded['before_render'] is not None:
                            loaded['before_render'](execution, i)
                        t0 = time.perf_counter()
                        if i == render_warmup:
                            render_start = t0
                        with execution.read_state() as state:
                            job = capture(backend, state, view)
                        finish(backend, job)
                        if cuda:
                            wp.synchronize()
                        dt_s = time.perf_counter() - t0
                        if i == 0:
                            first_frame_s = dt_s
                        if i >= render_warmup:
                            render_samples.append(dt_s * 1000.0)
                    windows['render'] = [render_start, time.perf_counter()]
                    render_ms = statistics.median(render_samples)
                    render_status = 'MEASURED'
                finally:
                    backend.close()
            vram_after_render = vram.sample_now()
        finally:
            execution.close()

    out = dict(
        status='MEASURED',
        entry=str(entry_path),
        case=case,
        scene=str(scene),
        metric_windows=windows,
        load_s=load_s,
        cold_load_s=cold_load_s,
        prepare_s=prepare_s,
        step_ms=step_ms,
        step_ms_mean=step_ms_mean,
        step_ms_p95=step_ms_p95,
        samples_ms=samples_ms,
        sim_seconds=sim_s,
        total_steps=total_steps,
        control_hz=hz,
        use_cuda_graph=use_graph,
        step_wall_s=step_wall_s,
        realtime_factor=(sim_s / step_wall_s) if step_wall_s > 0 else None,
        render_status=render_status,
        render_skip_reason=render_skip_reason,
        render_ms=render_ms,
        render_samples_ms=render_samples,
        first_frame_s=first_frame_s,
        render_frames=len(render_samples),
        size=view_size,
        renderer_requested=spec_data['renderer'],
        renderer_used=used,
        fallback_reason=fallback_reason,
        renderer_reasons=renderer_reasons,
        ovrtx_sidecar=str(ovrtx_sidecar) if ovrtx_sidecar else None,
        ovrtx_cache_root=os.environ.get('ARS_OVRTX_CACHE_ROOT'),
        peak_vram_mib=vram.peak_mib,
        vram_after_load_mib=vram_after_load,
        vram_after_step_mib=vram_after_step,
        vram_after_render_mib=vram_after_render,
        vram_samples=vram.samples,
        vram_source=vram.source,
    )
    if one_off_events is not None:
        out['one_off_events'] = one_off_events
        out['step_ms_all_mean'] = step_ms_all_mean
    return out


def _showcase_worker_main(args):
    os.environ.setdefault('ARS_CACHE_ROOT', str(args.work / 'cache'))
    os.environ.setdefault('ARS_DATA_ROOT', str(args.work / 'data'))
    import ars
    repo = args.repo.resolve()
    if Path(ars.__file__).resolve().parents[2] != repo:
        raise SystemExit(f'ars is imported from {ars.__file__}, not from {repo}: use that checkout\'s dev-venv')
    try:
        result = measure_showcase_entry(
            args.entry, repo, args.work, args.device,
            case=args.case,
            cache_root=args.cache_root,
            sim_seconds_override=args.sim_seconds,
            render_frames_override=args.render_frames,
            renderer_override=args.renderer,
        )
    except Exception as exc:
        result = dict(status='FAILED', entry=str(args.entry), error=f'{type(exc).__name__}: {exc}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding='utf-8')
    return 0 if result.get('status') == 'MEASURED' else 1


def run_showcase_entries(repo, work, entries, device, *, cache_root=None, ovrtx_cache=None, sim_seconds=None,
                         render_frames=None, renderer=None, timeout=1800):
    """Run each showcase entry in its own isolated subprocess so VRAM and CUDA contexts never bleed across scenes."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    shared_cache = Path(cache_root).resolve() if cache_root is not None else (work / 'cache')
    shared_cache.mkdir(parents=True, exist_ok=True)
    resolved_ovrtx_cache = _resolve_ovrtx_cache(ovrtx_cache, os.environ)
    results = {}
    for name, entry in entries:
        _, case = _split_case_name(name)
        slug = re.sub(r'[^A-Za-z0-9_.-]+', '_', name)
        subwork = work / slug
        subout = work / f'{slug}.json'
        cmd = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '_showcase-worker',
               '--repo', str(repo), '--entry', str(entry), '--work', str(subwork),
               '--cache-root', str(shared_cache), '--output', str(subout), '--device', device]
        if case is not None:
            cmd += ['--case', case]
        if sim_seconds is not None:
            cmd += ['--sim-seconds', str(sim_seconds)]
        if render_frames is not None:
            cmd += ['--render-frames', str(render_frames)]
        if renderer is not None:
            cmd += ['--renderer', renderer]
        env = dict(os.environ)
        env['ARS_CACHE_ROOT'] = str(shared_cache)
        env['WARP_CACHE_PATH'] = str(shared_cache / 'warp')
        env['ARS_DATA_ROOT'] = str(subwork / 'data')
        if resolved_ovrtx_cache is not None:
            env['ARS_OVRTX_CACHE_ROOT'] = str(resolved_ovrtx_cache)
        try:
            done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
            if subout.is_file():
                results[name] = json.loads(subout.read_text(encoding='utf-8'))
            else:
                tail = (done.stdout + '\n' + done.stderr).strip()[-800:]
                results[name] = dict(status='FAILED', entry=str(entry), returncode=done.returncode, error=tail)
        except subprocess.TimeoutExpired:
            results[name] = dict(status='FAILED', entry=str(entry), error=f'timeout after {timeout} s')
    return results


def showcases(args):
    repo = args.repo.resolve()
    entries = discover_showcases(repo, args.example)
    if args.list:
        print(json.dumps([dict(name=n, entry=str(p)) for n, p in entries], indent=1))
        return 0
    if args.work is None or args.output is None:
        raise SystemExit('--work and --output are required unless --list is set')
    if args.sim_seconds is not None and (args.sim_seconds <= 0 or args.sim_seconds > MAX_SHOWCASE_SIM_S):
        raise SystemExit(f'--sim-seconds must satisfy 0 < sim_seconds <= {MAX_SHOWCASE_SIM_S}')
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    n = 0
    while (root / f'showcases-{n}').exists():
        n += 1
    work = root / f'showcases-{n}'
    work.mkdir()
    import ars
    if Path(ars.__file__).resolve().parents[2] != repo:
        raise SystemExit(f'ars is imported from {ars.__file__}, not from {repo}: use that checkout\'s dev-venv')
    head = subprocess.check_output(['git', '-c', f'safe.directory={repo.as_posix()}', '-C', str(repo), 'rev-parse', 'HEAD'],
                                   text=True).strip()
    report = dict(
        schema=SCHEMA,
        suite='showcases',
        head=head,
        repo=str(repo),
        work=str(work),
        device=args.device,
        host=socket.gethostname(),
        gpu_name=gpu_name() if str(args.device).startswith('cuda') else None,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        python=sys.executable,
        platform=sys.platform,
        gates=SHOWCASE_GATES,
        gpu_before=gpu_snapshot(),
    )
    import contextlib
    if args.perf_lock_held:
        if args.lock_dir is None:
            raise SystemExit('--perf-lock-held needs --lock-dir')
        hold = contextlib.nullcontext(dict(enabled=True, lock_dir=str(args.lock_dir), held_by='caller'))
    else:
        hold = _host_locks().perf_job(f'perf_guard showcases {repo.name} -> {args.output}', lock_dir=args.lock_dir,
                                      use=False if args.no_host_lock else None)
    with hold as locks:
        report['host_locks'] = locks
        probe = ContentionProbe(locks['lock_dir']) if locks.get('enabled') else None
        if probe:
            probe.__enter__()
        try:
            report['showcases'] = run_showcase_entries(
                repo, work / 'runs', entries, args.device,
                cache_root=root / 'cache',
                ovrtx_cache=args.ovrtx_cache,
                sim_seconds=args.sim_seconds, render_frames=args.render_frames,
                renderer=args.renderer, timeout=args.timeout,
            )
        finally:
            if probe:
                probe.__exit__(None, None, None)
                report['contention'] = probe.report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding='utf-8')
    summary = {k: {m: v.get(m) for m in ('status', 'load_s', 'step_ms', 'step_ms_mean', 'step_ms_p95',
                                         'one_off_events', 'render_status', 'render_skip_reason', 'render_ms',
                                         'peak_vram_mib', 'renderer_requested', 'renderer_used', 'fallback_reason', 'error')
                   if v.get(m) is not None}
               for k, v in report['showcases'].items()}
    print(json.dumps(dict(host=report['host'], gpu_name=report['gpu_name'], showcases=summary,
                          contention=report.get('contention')), indent=1))
    return 1 if any(v.get('status') == 'FAILED' for v in report['showcases'].values()) else 0


METRICS = (('step', 'step_ms'), ('startup', 'startup_warm_s'), ('reload', 'reload_warm_s'), ('nyx_fast', 'nyx_fast_render_ms'),
           ('playback', 'playback_stream_slowdown'))


def contaminated(paths):
    """Names of the round files whose measurement overlapped another gate's test phase."""
    return [Path(p).name for p in paths
            if (json.loads(Path(p).read_text(encoding='utf-8')).get('contention') or {}).get('contaminated')]


def transient(paths):
    """Names of the round files that saw only momentary slot holds (probes, not test phases): reported, not NOISY."""
    return [Path(p).name for p in paths
            if (json.loads(Path(p).read_text(encoding='utf-8')).get('contention') or {}).get('state') == 'transient']


def reduce(paths):
    """Best (minimum) value per metric over the rounds, and the rounds' spread (max / min - 1)."""
    reports = [json.loads(Path(p).read_text(encoding='utf-8')) for p in paths]
    values, spread = {}, {}
    for section, key in METRICS:
        found = [r[section][key] for r in reports if r.get(section, {}).get('status') == 'MEASURED']
        values[key] = min(found) if found else None
        spread[key] = max(found) / min(found) - 1 if found and min(found) > 0 else None
    return values, spread


def _host_mismatch(base_reports, head_reports):
    """Refuse cross-host or cross-GPU comparisons whenever host/gpu_name metadata is present on both sides."""
    bh = {r.get('host') for r in base_reports if r.get('host')}
    hh = {r.get('host') for r in head_reports if r.get('host')}
    bg = {r.get('gpu_name') for r in base_reports if r.get('gpu_name')}
    hg = {r.get('gpu_name') for r in head_reports if r.get('gpu_name')}
    if (bh and hh and bh != hh) or (bg and hg and bg != hg):
        return dict(base_hosts=sorted(bh), head_hosts=sorted(hh), base_gpus=sorted(bg), head_gpus=sorted(hg))
    return None


def _index_reports(paths, reports):
    indexed = all(re.search(r'-(\d+)\.json$', Path(p).name) for p in paths)
    return {int(re.search(r'-(\d+)\.json$', Path(p).name)[1]) if indexed else i: r
            for i, (p, r) in enumerate(zip(paths, reports))}


def _compare_showcases(base_reports, head_reports, base_paths=None, head_paths=None):
    """Compare showcase metrics across base and head rounds using the median + paired-majority noise rule.

    Noise rule (gate default: 3 alternating base/head rounds):
      - Aggregate each side by median across rounds (absorbs single-round OS/clock spikes).
      - Flag SLOWER only when:
          1. median change > gate AND (head - base) > min_abs_delta;
          2. within-side spread (max - min) / median <= gate on both sides; and
          3. when >= 2 paired rounds exist, strictly more than half of paired rounds (over > pairs / 2) exceed the gate.
        Otherwise an elevated median with high spread or non-majority pairs is reported as NOISY (exit 2), not SLOWER.
      - When OVRTX is unavailable on either side, that side records sim-only with render_status='SKIPPED': render_ms
        (and peak_vram_mib when only one side rendered) is reported as SKIPPED rather than a mismatch failure."""
    b_indexed = _index_reports(base_paths, base_reports) if base_paths else dict(enumerate(base_reports))
    h_indexed = _index_reports(head_paths, head_reports) if head_paths else dict(enumerate(head_reports))
    names = sorted({name for r in (*base_reports, *head_reports) for name in (r.get('showcases') or {})})
    rows = []
    for name in names:
        b_by_idx = {idx: r['showcases'][name] for idx, r in b_indexed.items() if name in (r.get('showcases') or {})}
        h_by_idx = {idx: r['showcases'][name] for idx, r in h_indexed.items() if name in (r.get('showcases') or {})}
        b_items = list(b_by_idx.values())
        h_items = list(h_by_idx.values())
        if any(item.get('status') == 'FAILED' for item in h_items):
            err = next((item.get('error', 'FAILED') for item in h_items if item.get('status') == 'FAILED'), 'FAILED')
            rows.append(dict(metric=f'showcase:{name}:status', base='MEASURED', head='FAILED', change=None,
                             gate=0.0, status='SLOWER', method='status', reason=err))
            continue
        b_skipped = [item.get('render_skip_reason') or 'SKIPPED' for item in b_items
                     if item.get('status') == 'MEASURED' and item.get('render_status') == 'SKIPPED']
        h_skipped = [item.get('render_skip_reason') or 'SKIPPED' for item in h_items
                     if item.get('status') == 'MEASURED' and item.get('render_status') == 'SKIPPED']
        b_renderers = {item.get('renderer_used') for item in b_items
                       if item.get('status') == 'MEASURED' and item.get('render_status') != 'SKIPPED' and item.get('renderer_used')}
        h_renderers = {item.get('renderer_used') for item in h_items
                       if item.get('status') == 'MEASURED' and item.get('render_status') != 'SKIPPED' and item.get('renderer_used')}
        renderer_mismatch = bool(b_renderers and h_renderers and b_renderers != h_renderers)
        one_side_skipped_render = (bool(b_skipped) and bool(h_renderers)) or (bool(h_skipped) and bool(b_renderers))
        for key in SHOWCASE_METRICS:
            gate = SHOWCASE_GATES[key]
            min_abs = SHOWCASE_MIN_ABS_DELTA.get(key, 0.0)
            b_vals = {idx: item[key] for idx, item in b_by_idx.items()
                      if item.get('status') == 'MEASURED' and item.get(key) is not None}
            h_vals = {idx: item[key] for idx, item in h_by_idx.items()
                      if item.get('status') == 'MEASURED' and item.get(key) is not None}
            bf = list(b_vals.values())
            hf = list(h_vals.values())
            b = statistics.median(bf) if bf else None
            h = statistics.median(hf) if hf else None
            if key == 'render_ms' and (b_skipped or h_skipped) and (b is None or h is None):
                parts = []
                if b_skipped:
                    parts.append(f'base={b_skipped[0]}')
                if h_skipped:
                    parts.append(f'head={h_skipped[0]}')
                rows.append(dict(metric=f'showcase:{name}:{key}', base=b, head=h, change=None, gate=gate,
                                 status='SKIPPED', method='median',
                                 reason='render skipped (' + ', '.join(parts) + ')'))
                continue
            if key == 'peak_vram_mib' and one_side_skipped_render:
                rows.append(dict(metric=f'showcase:{name}:{key}', base=b, head=h, change=None, gate=gate,
                                 status='SKIPPED', method='median',
                                 reason='render skipped on one side; sim-only VRAM not comparable to rendered VRAM'))
                continue
            if renderer_mismatch and key in ('render_ms', 'peak_vram_mib'):
                rows.append(dict(metric=f'showcase:{name}:{key}', base=b, head=h, change=None, gate=gate,
                                 status='NOISY', method='median',
                                 reason=f'renderer mismatch: base={sorted(b_renderers)} head={sorted(h_renderers)}'))
                continue
            if b is None or h is None or b <= 0:
                rows.append(dict(metric=f'showcase:{name}:{key}', base=b, head=h, change=None, gate=gate,
                                 status='NOT_MEASURED', method='median'))
                continue
            b_spread = (max(bf) - min(bf)) / b if len(bf) >= 2 and b > 0 else 0.0
            h_spread = (max(hf) - min(hf)) / h if len(hf) >= 2 and h > 0 else 0.0
            spread = max(b_spread, h_spread)
            change = (h - b) / b
            abs_delta = h - b
            paired = [(b_vals[idx], h_vals[idx]) for idx in sorted(set(b_vals) & set(h_vals)) if b_vals[idx] > 0]
            n_pairs = len(paired)
            over = sum(((hv - bv) / bv > gate and (hv - bv) > min_abs) for bv, hv in paired)
            if change <= gate or abs_delta <= min_abs:
                status = 'OK'
            elif spread > gate or (n_pairs >= 2 and over <= n_pairs / 2):
                status = 'NOISY'
            else:
                status = 'SLOWER'
            rows.append(dict(metric=f'showcase:{name}:{key}', base=b, head=h, change=change, gate=gate,
                             spread=spread, pairs=n_pairs, over=over, status=status, method='median'))
    return rows


def compare(args):
    base_reports = [json.loads(Path(p).read_text(encoding='utf-8')) for p in args.base]
    head_reports = [json.loads(Path(p).read_text(encoding='utf-8')) for p in args.head]
    activity = {}
    for path, report in zip([*args.base, *args.head], [*base_reports, *head_reports]):
        if 'gpu_round_state' in report:
            activity[Path(path).name] = report['gpu_attempts']
    if any(r.get('gpu_round_state', 'clean') != 'clean' for r in [*base_reports, *head_reports]):
        result = dict(schema=SCHEMA + '-compare', status='FAILED', rows=[], gpu_activity=activity)
        if args.output:
            args.output.write_text(json.dumps(result, indent=1), encoding='utf-8')
        print('perf guard: FAILED (GPU idle prerequisite or telemetry exhausted retries)')
        return 1
    has_showcases = any('showcases' in r for r in (*base_reports, *head_reports))
    standard_sections = {section for section, _ in METRICS}
    has_standard = any(standard_sections & set(r) for r in (*base_reports, *head_reports))
    rows = []
    if has_standard or not has_showcases:
        (base, base_spread), (head, head_spread) = reduce(args.base), reduce(args.head)
        indexed = all(re.search(r'-(\d+)\.json$', Path(p).name) for p in [*args.base, *args.head])
        rounds = []
        for paths, reps in ((args.base, base_reports), (args.head, head_reports)):
            rounds.append({int(re.search(r'-(\d+)\.json$', Path(p).name)[1]) if indexed else i: r
                           for i, (p, r) in enumerate(zip(paths, reps))})
        for section, key in METRICS:
            if key in PAIRED_METRICS:
                paired = [(b[section][key], rounds[1][i][section][key]) for i, b in rounds[0].items()
                          if i in rounds[1] and b.get(section, {}).get('status') == 'MEASURED'
                          and rounds[1][i].get(section, {}).get('status') == 'MEASURED']
                ratios = [h / b for b, h in paired]
                n = len(paired)
                over = sum(r - 1 > GATES[key] for r in ratios)
                status = 'NOT_MEASURED' if not n else 'SLOWER' if over > n / 2 else 'OK' if over < n / 2 else 'NOISY'
                rows.append(dict(metric=key, base=statistics.median(b for b, _ in paired) if n else None,
                                 head=statistics.median(h for _, h in paired) if n else None,
                                 change=statistics.median(ratios) - 1 if n else None, gate=GATES[key], status=status,
                                 method='paired', ratios=[round(r, 4) for r in ratios], over=over, pairs=n, spread=None))
                continue
            b, h = base[key], head[key]
            if b is None or h is None:
                rows.append(dict(metric=key, base=b, head=h, change=None, gate=GATES[key], status='NOT_MEASURED', method='best')); continue
            change = (h - b) / b
            spread = max(x for x in (base_spread[key], head_spread[key], 0.) if x is not None)
            status = 'OK' if change <= GATES[key] else 'NOISY' if spread > GATES[key] else 'SLOWER'
            rows.append(dict(metric=key, base=b, head=h, change=change, gate=GATES[key], spread=spread, status=status, method='best'))
    if has_showcases:
        rows.extend(_compare_showcases(base_reports, head_reports, args.base, args.head))
    mismatch = _host_mismatch(base_reports, head_reports)
    dirty = contaminated(list(args.base) + list(args.head))
    if dirty or mismatch:  # a slowed base can hide a regression, and cross-host numbers are never comparable
        for r in rows:
            if r['status'] in ('OK', 'SLOWER'):
                r['status'] = 'NOISY'
    states = {r['status'] for r in rows}
    overall = 'NOISY' if mismatch else 'FLAGGED' if 'SLOWER' in states else 'NOISY' if 'NOISY' in states else 'OK'
    blips = transient(list(args.base) + list(args.head))
    result = dict(schema=SCHEMA + '-compare', status=overall, rows=rows, contaminated=dirty, transient=blips,
                  host_mismatch=mismatch, base_files=[str(p) for p in args.base], head_files=[str(p) for p in args.head])
    if activity:
        result['gpu_activity'] = activity
    if args.output:
        args.output.write_text(json.dumps(result, indent=1), encoding='utf-8')
    for r in rows:
        change = '-' if r['change'] is None else f'{r["change"] * 100:+.1f}%'
        spread = '' if r.get('spread') is None else f' rounds spread {r["spread"] * 100:.0f}%'
        if r['method'] == 'paired':
            spread = f' paired {r["over"]}/{r["pairs"]} pairs over gate'
        elif r.get('pairs') and r['pairs'] >= 2:
            spread += f' ({r["over"]}/{r["pairs"]} pairs over gate)'
        reason = f' ({r["reason"]})' if r.get('reason') else ''
        print(f'{r["metric"]:32s} base {r["base"]!s:>18s} head {r["head"]!s:>18s} {change:>8s} gate +{r["gate"] * 100:.0f}%'
              f' {r["status"]}{spread}{reason}')
    if mismatch:
        print('cross-host/GPU comparison refused:', json.dumps(mismatch))
    if dirty:
        print('contaminated rounds (another gate\'s test phase overlapped):', ', '.join(dirty))
    if blips:
        print('transient rounds (a slot held in one sample only; verdict unchanged):', ', '.join(blips))
    print('perf guard:', result['status'])
    return dict(OK=0, FLAGGED=1, NOISY=2)[overall]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--repo', type=Path, required=True)
    m.add_argument('--work', type=Path, required=True, help='scratch dir outside the checkout')
    m.add_argument('--output', type=Path, required=True)
    m.add_argument('--device', default='cuda:0')
    m.add_argument('--port', type=int, required=True)
    m.add_argument('--batches', type=int, default=15)
    m.add_argument('--steps', type=int, default=100)
    m.add_argument('--startup-runs', type=int, default=2)
    m.add_argument('--startup-timeout', type=float, default=900)
    m.add_argument('--reload-runs', type=int, default=3)
    m.add_argument('--nyx-seconds', type=float, default=10)
    m.add_argument('--nyx-warmup-s', type=float, default=5)
    m.add_argument('--width', type=int, default=640)
    m.add_argument('--height', type=int, default=480)
    m.add_argument('--play-seconds', type=float, default=8, help='playback window per stream state (off, then on)')
    m.add_argument('--skip', nargs='*', choices=['step', 'nyx', 'playback', 'startup', 'reload'])
    m.add_argument('--showcases', action='store_true', help='also run discovered examples/**/perf.py showcases')
    m.add_argument('--example', nargs='*', help='optional showcase filter when --showcases is set')
    m.add_argument('--ovrtx-cache', type=Path, help='per-host OVRTX shader cache root (ARS_OVRTX_CACHE_ROOT)')
    m.add_argument('--lock-dir', type=Path, help='host lock directory (default <ArtifactRoot>/locks/windows-gate)')
    m.add_argument('--perf-lock-held', action='store_true', help='the caller (windows_gate) holds the perf lock already')
    m.add_argument('--no-host-lock', action='store_true', help='emergencies only: measure without the host perf lock')

    s = sub.add_parser('showcases')
    s.add_argument('--repo', type=Path, required=True)
    s.add_argument('--work', type=Path, help='scratch dir outside the checkout (required unless --list)')
    s.add_argument('--output', type=Path, help='output ars.perf-guard.v1 JSON (required unless --list)')
    s.add_argument('--device', default='cuda:0')
    s.add_argument('--example', nargs='*', help='showcase names, perf.py paths, example dirs or scene.json paths')
    s.add_argument('--list', action='store_true', help='list discovered examples/**/perf.py entries as JSON and exit')
    s.add_argument('--sim-seconds', type=float, help='override sim_seconds (must be <= 60)')
    s.add_argument('--render-frames', type=int, help='override measured render frame count')
    s.add_argument('--renderer', choices=KNOWN_RENDERERS, help='override renderer id')
    s.add_argument('--ovrtx-cache', type=Path, help='per-host OVRTX shader cache root (ARS_OVRTX_CACHE_ROOT)')
    s.add_argument('--timeout', type=float, default=1800, help='per-showcase subprocess timeout in seconds')
    s.add_argument('--lock-dir', type=Path, help='host lock directory (default <ArtifactRoot>/locks/windows-gate)')
    s.add_argument('--perf-lock-held', action='store_true', help='the caller holds the perf lock already')
    s.add_argument('--no-host-lock', action='store_true', help='emergencies only: measure without the host perf lock')

    w = sub.add_parser('_showcase-worker')
    w.add_argument('--repo', type=Path, required=True)
    w.add_argument('--entry', type=Path, required=True)
    w.add_argument('--case', help='optional showcase subcase name (for multi-case perf.py)')
    w.add_argument('--work', type=Path, required=True)
    w.add_argument('--cache-root', type=Path)
    w.add_argument('--output', type=Path, required=True)
    w.add_argument('--device', default='cuda:0')
    w.add_argument('--sim-seconds', type=float)
    w.add_argument('--render-frames', type=int)
    w.add_argument('--renderer', choices=KNOWN_RENDERERS)

    c = sub.add_parser('compare')
    c.add_argument('--base', type=Path, nargs='+', required=True)
    c.add_argument('--head', type=Path, nargs='+', required=True)
    c.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'measure':
        return measure(args)
    if args.command == 'showcases':
        return showcases(args)
    if args.command == '_showcase-worker':
        return _showcase_worker_main(args)
    return compare(args)


if __name__ == '__main__':
    sys.exit(main())
