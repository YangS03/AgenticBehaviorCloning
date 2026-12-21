"""Opt-in Warp kernel prewarm into the shared kernel cache (``ars dev prewarm``).

Nothing calls this unless a user runs the command or passes a launcher's -PrewarmAfterPrepare. Each
target compiles one scene the way an editor worker does (``compile_scene`` with the CUDA graph on
CUDA, the robot TCP solvers, two steps) and, on CUDA, captures one ``newton_warp`` viewport frame
through the registered renderer so the camera kernels that the stream otherwise compiles at the
first frame land in the cache too. The process always targets the shared cache: it sets
ARS_SHARED_KERNEL_CACHE=1 for itself and its target processes only.

Each target runs in its own fresh interpreter (the same executable and -I/-B flags as this process),
exactly as every editor worker is a fresh process for one scene. Kernels that dependencies generate
from process-wide state accumulated over earlier models (for example MuJoCo-Warp's primitive
narrowphase, specialised on every geometry-pair type seen so far in the process, in first-seen order)
therefore get the same source, and the same cache entry, as in the worker. ``background`` lowers this
process to below-normal priority and starts the target processes at that priority; the outcome
(``SetPriorityClass``/``nice``, checked) is the ``priority`` event, the result's ``priority`` and each
target's ``priority``.

Progress is one ``ARS_PREWARM {json}`` line per target on stderr and ``<key dir>/prewarm/state.json``
(rewritten after every target). A target finished under the same dependency fingerprint is skipped,
so an interrupted prewarm resumes where it stopped; ``force`` reruns everything. One prewarm runs per
key directory at a time (an OS file lock, released when the process dies); a second one returns BUSY
at once (``wait`` > 0: it waits up to that many seconds for the lock instead). Launches never wait for it: Warp
publishes each compiled module with an atomic rename, so a launch either finds a finished module or compiles it
itself.

``neighbours`` also prewarms each --scene target with dummy free boxes added (NEIGHBOUR_BOXES, built in the target
process from the loaded scene, never written to disk). MuJoCo-Warp's Newton solver compiles a few kernels keyed by
the exact DOF count ``nv`` and the nonzero count of the mass matrix (``_update_gradient_cholesky`` for nv <= 32 is
the 4-5 s one; ``_update_gradient_cholesky_blocked``, ``_solve_init_jaref_kernel``, ``_linesearch_jv_fused_kernel``
and the dense ``_update_gradient_JTDAJ_dense_tiled``), so the next scene edit, which usually adds a free object
(6 DOF, 21 nonzeros), finds them compiled. When the scene has nv <= 32 and no neighbour crosses 32, one more variant
crosses it, so MuJoCo-Warp's sparse kernel family (compiled once, the first time a scene goes above 32 DOF) is
compiled before the first crossing. The dense JTDAJ kernel is also keyed by the constraint capacity (njmax, sized
from the moving collision shapes), so it matches only an edit adding one collision shape; the others do not depend
on the added object's shapes. Every target records the MuJoCo-Warp sizes it ran with (``mujoco_sizes``) and the
module directories it added; a variant whose predicted sizes were already prewarmed, and whose added modules are
still on disk, is skipped (``SKIPPED_CACHED``) without starting a process.

NeighbourPrewarm is the editor's trigger (ARS_PREWARM_NEIGHBOURS=1, with the shared kernel cache): after the scene
is READY and after each reload it runs one background ``ars dev prewarm --no-defaults --scene <scene> --neighbours``
in the worker interpreter; a request while one runs is coalesced into one rerun after it.
"""
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time

from ars.base.records.artifacts import (KERNEL_CACHE_ROOT_ENV, SHARED_KERNEL_CACHE_ENV, atomic_json, checked_root,
                           dependency_version, kernel_cache_key, shared_kernel_cache_dir)

SCHEMA = 'ars.kernel-prewarm.v1'
STATE_SCHEMA = 'ars.kernel-prewarm-state.v1'
# Repository fixtures prewarmed unless --no-defaults: rigid boxes on CUDA (graph) and CPU, and the
# Franka arm (MuJoCo solver, mesh contacts, IK) on CUDA.
DEFAULT_TARGETS = (('tests/fixtures/drop.json', ('cuda:0', 'cpu')), ('tests/fixtures/franka-panda.json', ('cuda:0',)))
# Generated feature scenes (prewarm_feature.py) after the fixtures, also unless --no-defaults: the
# MuJoCo-Warp collision kernels for the shape pairs a scene edit typically adds. CUDA only.
FEATURE_DEVICES = ('cuda:0',)
PREWARM_STEPS = 2
_VIEW = dict(width=320, height=240, eye=(2.0, -2.0, 1.5), target=(0.0, 0.0, 0.3))
_BELOW_NORMAL_PRIORITY_CLASS = 0x4000
_PRIORITY_CLASSES = {0x20: 'normal', 0x40: 'idle', 0x80: 'high', 0x100: 'realtime', 0x4000: 'below_normal',
                     0x8000: 'above_normal'}
_BUILD_DIR = re.compile(r'_p\d+_t\d+$')
# A target process prints exactly one line with this prefix on stdout: its result.
_TARGET_RESULT = 'ARS_PREWARM_TARGET '
# Neighbour variants (``neighbours``): dummy free boxes added to a --scene target. A free joint adds 6 DOF and a
# 6x6 lower-triangular block (21 nonzeros) to the mass matrix; MuJoCo-Warp uses its sparse path above 32 DOF
# (jacobian "auto").
NEIGHBOUR_BOXES = (1, 2)
FREE_DOF, FREE_NONZEROS, SPARSE_ABOVE_NV = 6, 21, 32
NEIGHBOUR_BOX = dict(half_extents=(0.04, 0.04, 0.04), density=500., friction=0.5)
LOCK_POLL_S = 2.
NEIGHBOURS_ENV = 'ARS_PREWARM_NEIGHBOURS'
# How long the editor's neighbour prewarm waits for another prewarm (the launch one) to release the key directory.
NEIGHBOURS_WAIT_S = 3600.
# MuJoCo-Warp sizes and options that select the per-nv kernels; with the device they form a variant's signature.
_SIGNATURE_KEYS = ('nv', 'nC', 'solver', 'cone', 'jacobian', 'iterations', 'ls_iterations')


def _utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _event(**fields):
    print('ARS_PREWARM ' + json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)


def dependency_fingerprint():
    """Hash of the installed distributions (name==version) visible to this interpreter, ARS excluded.

    A Newton/Warp upgrade or a new dependency environment changes it, an ARS source edit does not."""
    from importlib import metadata
    seen = set()
    for distribution in metadata.distributions():
        name = (distribution.metadata['Name'] or '').strip().lower().replace('_', '-')
        if name and name != 'agenticreal2sim':
            seen.add(f'{name}=={distribution.version}')
    return hashlib.sha256('\n'.join(sorted(seen)).encode()).hexdigest()


def plan(repo, *, scenes=(), devices=(), defaults=True, render=True, features=()):
    """Ordered targets: the repository defaults, the generated ``features`` scenes (with the defaults
    only), then each --scene on each requested device."""
    entries = []
    if defaults:
        if repo is None:
            raise ValueError('prewarm defaults need --repo (or pass --no-defaults with --scene)')
        entries += [(Path(repo) / scene, tuple(on)) for scene, on in DEFAULT_TARGETS]
        entries += [(Path(scene), FEATURE_DEVICES) for scene in features]
    entries += [(Path(scene), tuple(devices)) for scene in scenes]
    targets, seen = [], set()
    for scene, on in entries:
        scene = scene.resolve()
        if not scene.is_file():
            raise ValueError(f'prewarm scene not found: {scene}')
        digest = hashlib.sha256(scene.read_bytes()).hexdigest()
        for device in on:
            draw = render and device != 'cpu'
            ident = hashlib.sha256(json.dumps([digest, device, draw]).encode()).hexdigest()[:16]
            if ident not in seen:
                seen.add(ident)
                targets.append(dict(id=ident, scene=str(scene), scene_sha256=digest, device=device, render=draw))
    if not targets:
        raise ValueError('nothing to prewarm')
    return targets


def with_boxes(config, count):
    """``config`` with ``count`` dummy free boxes added (unique names, resting on the ground away from the scene)."""
    from dataclasses import replace
    from ars.base.contracts.scene.geometry import Box
    taken = {b.name for b in config.bodies} | {o.name for o in config.objects} | {r.name for r in config.model_robots}
    taken |= {s.name for s in config.statics} | {r.name for r in config.robots}
    boxes, index = [], 0
    while len(boxes) < count:
        name = f'ars_prewarm_box_{index}'
        if name not in taken:
            z = config.ground_height + NEIGHBOUR_BOX['half_extents'][2]
            boxes.append(Box(name=name, position=(20. + 0.5 * len(boxes), 20., z), **NEIGHBOUR_BOX))
        index += 1
    return replace(config, bodies=tuple(config.bodies) + tuple(boxes))


def neighbour_counts(sizes):
    """Box counts to prewarm for a scene with MuJoCo-Warp ``sizes``: NEIGHBOUR_BOXES, plus the smallest count that
    takes nv above SPARSE_ABOVE_NV when the scene is dense under jacobian "auto" and no neighbour gets there."""
    counts = list(NEIGHBOUR_BOXES)
    if not sizes.get('is_sparse') and sizes.get('jacobian', 'auto') == 'auto' and sizes['nv'] <= SPARSE_ABOVE_NV:
        cross = (SPARSE_ABOVE_NV - sizes['nv']) // FREE_DOF + 1
        if cross > max(counts):
            counts.append(cross)
    return counts


def signature(device, sizes, boxes=0):
    """Key of the per-nv kernels a target compiles: its device and MuJoCo-Warp sizes, with ``boxes`` free boxes added."""
    values = {k: sizes.get(k) for k in _SIGNATURE_KEYS}
    values.update(nv=sizes['nv'] + FREE_DOF * boxes, nC=sizes['nC'] + FREE_NONZEROS * boxes)
    return json.dumps(dict(values, device=device), sort_keys=True)


def neighbour_targets(base, sizes):
    """Variant targets of the --scene target ``base`` (whose run reported ``sizes``), in box-count order."""
    out = []
    for count in neighbour_counts(sizes):
        ident = hashlib.sha256(json.dumps([base['scene_sha256'], base['device'], 'boxes', count]).encode()).hexdigest()[:16]
        out.append(dict(id=ident, scene=base['scene'], scene_sha256=base['scene_sha256'], device=base['device'], render=False,
                        boxes=count, base=base['id'], signature=signature(base['device'], sizes, count)))
    return out


def _mujoco_sizes(execution, config):
    """The MuJoCo-Warp sizes that select the per-nv kernels, or None (another solver, or attributes not found)."""
    try:
        solver = execution.solver
        model, data = getattr(solver, 'mjw_model', None), getattr(solver, 'mjw_data', None)
        if model is None:
            return None
        options = config.solver_options
        return dict(nv=int(model.nv), nv_pad=int(model.nv_pad), nC=int(model.M_colind.shape[0]), is_sparse=bool(model.is_sparse),
                    njmax=int(data.njmax) if data is not None else None, solver=int(model.opt.solver), cone=int(model.opt.cone),
                    iterations=int(model.opt.iterations), ls_iterations=int(model.opt.ls_iterations),
                    jacobian=(options.jacobian if options is not None and options.jacobian else 'auto'))
    except Exception:
        return None


@contextmanager
def _exclusive(path):
    """Non-blocking OS lock on ``path``; yields False when another process holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)


def _module_names(versioned):
    try:
        # Finished module directories only; Warp builds in <module>_p<pid>_t<thread> and renames.
        return {p.name for p in versioned.iterdir() if p.is_dir() and p.name.startswith('wp_')
                and not _BUILD_DIR.search(p.name)}
    except OSError:
        return set()


def _module_count(versioned):
    return len(_module_names(versioned))


def _cached(state, versioned, key):
    """True when the signature ``key`` was prewarmed and every module directory it added is still on disk."""
    warm = state.get('warmed', {}).get(key)
    return bool(warm) and all((versioned / name).is_dir() for name in warm.get('modules', ()))


@contextmanager
def _exclusive_wait(path, wait_s):
    """_exclusive, retried every LOCK_POLL_S for up to ``wait_s`` seconds; yields whether the lock is held."""
    deadline = time.monotonic() + max(0., wait_s)
    announced = False
    while True:
        with _exclusive(path) as owned:
            if owned or time.monotonic() >= deadline:
                yield owned
                return
        if not announced:
            _event(stage='waiting', lock=str(path), wait_s=wait_s)
            announced = True
        time.sleep(LOCK_POLL_S)


def _view():
    from ars.base.contracts.render.stream import VIEW_SCHEMA, validate_view
    from ars.world.render.cameras import look_at_matrix
    width, height = _VIEW['width'], _VIEW['height']
    matrix = look_at_matrix(_VIEW['eye'], _VIEW['target'])
    return validate_view(dict(schema=VIEW_SCHEMA, enabled=True, seq=1, renderer='newton_warp', width=width,
                              height=height, intrinsics=dict(fx=float(width), fy=float(width), cx=width / 2, cy=height / 2),
                              world_from_optical=[[float(v) for v in row] for row in matrix], quality=80, fps_cap=30))


def _run_target(target, cache, workdir):
    """Compile, prepare and step one scene like an editor worker; on CUDA also draw one newton_warp frame."""
    from ars.base.project.loading import load_project
    from ars.world.scene.compiler import compile_scene
    config, _ = load_project(Path(target['scene']))
    if target.get('boxes'):
        config = with_boxes(config, target['boxes'])
    device = target['device']
    timings, notes = {}, {}
    started = time.perf_counter()
    execution = compile_scene(config, device=device, use_cuda_graph=device != 'cpu', cache=cache)
    timings['compile_s'] = time.perf_counter() - started
    sizes = _mujoco_sizes(execution, config)
    if sizes is not None:
        notes['mujoco_sizes'] = sizes
    try:
        if execution.model_bindings:
            # The worker constructs these at startup (kinematics kernels); same calls here.
            from ars.world.robots.tcp import TcpSolver, descriptors
            mark = time.perf_counter()
            for descriptor in descriptors(execution):
                TcpSolver(execution, descriptor['instance'], descriptor.get('tcp', 'default'))
            timings['tcp_solvers_s'] = time.perf_counter() - mark
        mark = time.perf_counter()
        execution.step(PREWARM_STEPS)
        timings['step_s'] = time.perf_counter() - mark
        if target['render']:
            from ars.world.render.registry import RENDERERS
            spec = RENDERERS['newton_warp']
            reason = spec.availability(execution)
            if reason is None:
                mark = time.perf_counter()
                backend = spec.create(execution, workdir)
                try:
                    with execution.read_state() as state:
                        backend.capture(state, _view())
                finally:
                    backend.close()
                timings['newton_warp_frame_s'] = time.perf_counter() - mark
            else:
                notes['render_skipped'] = reason
    finally:
        execution.close()
    return {k: round(v, 3) for k, v in timings.items()}, notes


def _kernel32():
    """A private kernel32 handle with explicit prototypes (ctypes.windll's shared one is left untouched).

    Without them ctypes returns GetCurrentProcess()'s HANDLE as a 32-bit int and passes it back as one,
    so the pseudo-handle -1 arrives truncated and SetPriorityClass fails with ERROR_INVALID_HANDLE (6)."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.GetPriorityClass.argtypes = (wintypes.HANDLE,)
    kernel32.GetPriorityClass.restype = wintypes.DWORD
    return ctypes, kernel32


def _win_error(ctypes, call):
    code = ctypes.get_last_error()
    return f'{call} failed: WinError {code} ({ctypes.FormatError(code).strip()})'


def process_priority():
    """This process's scheduling priority: the Windows priority class name, or ``nice <n>`` elsewhere."""
    if os.name != 'nt':
        return dict(priority=f'nice {os.nice(0)}')
    ctypes, kernel32 = _kernel32()
    value = kernel32.GetPriorityClass(kernel32.GetCurrentProcess())
    if not value:
        return dict(priority=None, priority_error=_win_error(ctypes, 'GetPriorityClass'))
    return dict(priority=_PRIORITY_CLASSES.get(value, hex(value)))


def _lower_priority():
    """Lower this process to below-normal priority (Windows) or nice +10; checked, never raises."""
    if os.name == 'nt':
        ctypes, kernel32 = _kernel32()
        ok = kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS)
        outcome = dict(requested='below_normal', applied=bool(ok))
        if not ok:
            outcome['error'] = _win_error(ctypes, 'SetPriorityClass')
    else:
        outcome = dict(requested='nice +10', applied=True)
        try:
            os.nice(10)
        except OSError as exc:
            outcome.update(applied=False, error=f'nice failed: {exc}')
    return dict(outcome, **process_priority())


class TargetFailed(RuntimeError):
    """A target process reported an error (message as raised there) or ended without a result."""


def _target_command():
    """This interpreter with the same isolation/bytecode flags, running one target (see _target_main)."""
    flags = [flag for flag, on in (('-I', sys.flags.isolated), ('-B', sys.dont_write_bytecode)) if on]
    return [sys.executable, *flags, '-m', 'ars.app.runtime.prewarm']


def _run_target_process(target, cache, workdir, key_dir, *, background):
    """Run one target in a fresh interpreter, as each editor worker is a fresh process for its scene.

    Its Warp output goes to this process's stderr; returns the target's result dict (timings, notes,
    pid of the interpreter that compiled, and launcher_pid when a venv launcher started it)."""
    flags = 0
    if os.name == 'nt':
        flags = subprocess.CREATE_NO_WINDOW | (subprocess.BELOW_NORMAL_PRIORITY_CLASS if background else 0)
    payload = json.dumps(dict(target=target, cache=str(cache), workdir=str(workdir), key_dir=str(key_dir)))
    # The payload and the result line are ASCII JSON; anything else the target prints is passed through.
    process = subprocess.Popen(_target_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
                               cwd=str(workdir.parent), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                               creationflags=flags, text=True, encoding='utf-8', errors='replace')
    out, _ = process.communicate(payload)
    result = None
    for line in out.splitlines():
        if line.startswith(_TARGET_RESULT):
            result = json.loads(line[len(_TARGET_RESULT):])
        elif line.strip():
            print(line, file=sys.stderr, flush=True)
    if result is None:
        raise TargetFailed(f'target process {process.pid} exited with code {process.returncode} without a result')
    if result.get('pid') != process.pid:
        result['launcher_pid'] = process.pid
    if result.get('error'):
        raise TargetFailed(result['error'])
    return result


def _target_main():
    """Entry of a target process: read {target, cache, workdir, key_dir} from stdin, print one result line."""
    request = json.loads(sys.stdin.read())
    outcome = dict(pid=os.getpid(), **process_priority())
    try:
        import warp as wp
        # As in prewarm(): Warp never initializes on its default per-user cache in this process.
        wp.config.kernel_cache_dir = request['key_dir']
        with redirect_stdout(sys.stderr):
            timings, notes = _run_target(request['target'], checked_root(request['cache']), Path(request['workdir']))
        outcome.update(timings=timings, notes=notes)
        code = 0
    except Exception as exc:
        outcome['error'] = f'{type(exc).__name__}: {exc}'
        code = 1
    print(_TARGET_RESULT + json.dumps(outcome, sort_keys=True), flush=True)
    return code


def prewarm(*, repo=None, scenes=(), devices=(), defaults=True, render=True, force=False, root=None, background=False,
            neighbours=False, wait=0.):
    """Prewarm the shared kernel cache; returns the ``ars.kernel-prewarm.v1`` result."""
    if root is not None:
        os.environ[KERNEL_CACHE_ROOT_ENV] = str(checked_root(root))
    os.environ[SHARED_KERNEL_CACHE_ENV] = '1'  # this process and its target processes; the caller is unaffected
    priority = _lower_priority() if background else process_priority()
    _event(stage='start', pid=os.getpid(), parent_pid=os.getppid(), background=background, **priority)
    import newton  # noqa: F401  (versions below must describe the interpreter that compiles)
    import warp as wp
    warp_version = dependency_version('warp-lang', wp.config.version)
    newton_version = dependency_version('newton', newton.__version__)
    key_dir = shared_kernel_cache_dir(warp_version=warp_version, newton_version=newton_version)
    work = key_dir / 'prewarm'
    # Initialize Warp on the shared directory (compile_scene sets the same one) so the device probe
    # never creates Warp's default per-user cache.
    wp.config.kernel_cache_dir = str(key_dir)
    wp.init()
    cuda = wp.get_cuda_device_count() > 0
    if not devices:
        devices = ('cuda:0',) if cuda else ('cpu',)
    targets = plan(repo, scenes=scenes, devices=devices, defaults=defaults, render=render)
    # The --scene targets get neighbour variants (``neighbours``) once their run reports MuJoCo-Warp sizes.
    bases = {t['id'] for t in plan(None, scenes=scenes, devices=devices, defaults=False, render=render)} if neighbours and scenes else set()
    result = dict(schema=SCHEMA, key=kernel_cache_key(warp_version, newton_version), kernel_cache_dir=str(key_dir),
                  state=str(work / 'state.json'), started_utc=_utc_now(), pid=os.getpid(), priority=priority)
    if neighbours:
        result['neighbours'] = list(NEIGHBOUR_BOXES)
    with _exclusive_wait(work / '.lock', wait) as owned:
        if not owned:
            _event(stage='busy', key_dir=str(key_dir))
            return dict(result, status='BUSY', note='another prewarm holds this key directory')
        rows = []
        if defaults and cuda:
            # Written under the lock: one prewarm per key directory builds them.
            from ars.app.runtime import prewarm_feature
            try:
                features = prewarm_feature.build(work / 'features')
                targets = plan(repo, scenes=scenes, devices=devices, defaults=defaults, render=render, features=features)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                detail = f': {exc.stderr.strip()}' if getattr(exc, 'stderr', None) else ''
                rows.append(dict(id='features', scene=str(work / 'features'), device=FEATURE_DEVICES[0], status='FAILED',
                                 attempts=1, error=f'feature scenes: {type(exc).__name__}: {exc}{detail}'))
                _event(stage='end', scene=rows[-1]['scene'], device=rows[-1]['device'], status='FAILED',
                       error=rows[-1]['error'])
        fingerprint = dependency_fingerprint()
        state_path = work / 'state.json'
        try:
            state = json.loads(state_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            state = None
        if not isinstance(state, dict) or state.get('dependency_fingerprint') != fingerprint or force:
            state = dict(targets={})
        state.update(schema=STATE_SCHEMA, key=result['key'], warp=warp_version, newton=newton_version,
                     dependency_fingerprint=fingerprint)
        state.setdefault('warmed', {})
        versioned = key_dir / wp.config.version
        index = -1
        while index + 1 < len(targets):
            index += 1
            target = targets[index]
            done = state['targets'].get(target['id'])
            if done and done.get('status') == 'DONE':
                row = dict(done, status='SKIPPED_DONE')
                rows.append(row)
                _event(stage='skip', index=index, total=len(targets), scene=target['scene'], device=target['device'])
                if target['id'] in bases and row.get('mujoco_sizes'):
                    targets[index + 1:index + 1] = neighbour_targets(target, row['mujoco_sizes'])
                continue
            if target['device'] != 'cpu' and not cuda:
                rows.append(dict(target, status='SKIPPED_NO_CUDA'))
                continue
            if target.get('signature') and _cached(state, versioned, target['signature']):
                # A variant whose per-nv kernels an earlier target already compiled (still on disk): no process.
                rows.append(dict(target, status='SKIPPED_CACHED', cached_by=state['warmed'][target['signature']].get('target')))
                _event(stage='skip_cached', index=index, total=len(targets), scene=target['scene'], device=target['device'],
                       boxes=target['boxes'])
                continue
            _event(stage='begin', index=index, total=len(targets), scene=target['scene'], device=target['device'],
                   render=target['render'], boxes=target.get('boxes', 0))
            before = _module_names(versioned)
            row = dict(target, started_utc=_utc_now())
            mark = time.perf_counter()
            # One retry: on Windows a cache rename can fail transiently (seen once in RobotManager.prepare);
            # a target that fails twice is recorded and the remaining targets still run.
            for attempt in (1, 2):
                try:
                    ran = _run_target_process(target, checked_root(work / 'cache'), work / 'render', key_dir,
                                              background=background)
                    row.pop('error', None)
                    row.update(status='DONE', attempts=attempt, timings=ran['timings'], pid=ran['pid'],
                               priority=ran['priority'], **ran['notes'],
                               **{k: ran[k] for k in ('launcher_pid', 'priority_error') if k in ran})
                    break
                except Exception as exc:
                    error = str(exc) if isinstance(exc, TargetFailed) else f'{type(exc).__name__}: {exc}'
                    row.update(status='FAILED', attempts=attempt, error=error)
            added = sorted(_module_names(versioned) - before)
            row.update(wall_s=round(time.perf_counter() - mark, 3), finished_utc=_utc_now(), new_modules=len(added))
            rows.append(row)
            state['targets'][target['id']] = row
            sizes = row.get('mujoco_sizes') if row['status'] == 'DONE' else None
            if sizes:
                # Every finished target's per-nv kernels count as prewarmed (with what it added, checked on disk later).
                state['warmed'][signature(target['device'], sizes)] = dict(target=target['id'], boxes=target.get('boxes', 0),
                                                                            modules=added)
                if target.get('signature') and target['signature'] != signature(target['device'], sizes):
                    row['signature_mismatch'] = signature(target['device'], sizes)
                if target['id'] in bases:
                    targets[index + 1:index + 1] = neighbour_targets(target, sizes)
            state['updated_utc'] = _utc_now()
            atomic_json(state_path, state)
            _event(stage='end', index=index, total=len(targets), scene=target['scene'], device=target['device'],
                   status=row['status'], wall_s=row['wall_s'], new_modules=row['new_modules'], error=row.get('error'),
                   pid=row.get('pid'), priority=row.get('priority'))
    failed = [r for r in rows if r['status'] == 'FAILED']
    return dict(result, status='INCOMPLETE' if failed else 'PASS', finished_utc=_utc_now(),
                dependency_fingerprint=fingerprint, targets=rows)


def neighbours_enabled(environ):
    """ARS_PREWARM_NEIGHBOURS: only 1 is on, unset/empty/0 off, anything else an error; on needs the shared cache."""
    value = (environ.get(NEIGHBOURS_ENV) or '').strip()
    if value not in ('', '0', '1'):
        raise ValueError(f'{NEIGHBOURS_ENV} must be 0 or 1, got {value!r}')
    if value != '1':
        return False
    if (environ.get(SHARED_KERNEL_CACHE_ENV) or '').strip() != '1':
        raise ValueError(f'{NEIGHBOURS_ENV}=1 needs {SHARED_KERNEL_CACHE_ENV}=1 (the prewarm writes the shared kernel cache)')
    return True


class NeighbourPrewarm:
    """The editor's neighbour prewarm trigger: ``request(revision)`` after the scene is READY and after each reload.

    Runs ``<interpreter> -I -B -m ars dev prewarm --background --no-defaults --scene <scene> --device <device>
    --neighbours --wait NEIGHBOURS_WAIT_S`` (the same flags as the launch prewarm, so the scene target it shares with
    that one is skipped there). One runs at a time; requests while it runs become one rerun after it exits (the scene
    file is read again then). Output goes to ``<run>/prewarm-neighbours-<n>.log`` (stderr, ARS_PREWARM lines) and
    ``.out.log`` (the result); ``prewarm-neighbours.jsonl`` lists each start. The processes are never waited for or
    stopped by the editor: like the launch prewarm they finish on their own (stopping the editor's process tree stops
    them too)."""

    def __init__(self, interpreter, scene, device, run_dir):
        self.interpreter, self.scene, self.device, self.run_dir = str(interpreter), str(scene), device, Path(run_dir)
        self.lock = threading.Lock(); self.process = None; self.pending = None; self.started = 0

    def command(self):
        return [self.interpreter, '-I', '-B', '-m', 'ars', 'dev', 'prewarm', '--background', '--no-defaults',
                '--scene', self.scene, '--device', self.device, '--neighbours', '--wait', str(int(NEIGHBOURS_WAIT_S))]

    def request(self, revision):
        """Start one prewarm for scene revision ``revision`` (an editor index), or queue it; returns the pid or None."""
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                self.pending = revision
                return None
            return self._start(revision)

    def _start(self, revision):
        self.started += 1
        log = self.run_dir / f'prewarm-neighbours-{self.started:04d}'
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0
        with open(str(log) + '.out.log', 'wb') as out, open(str(log) + '.log', 'wb') as err:
            self.process = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                            cwd=str(self.run_dir), env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                            creationflags=flags)
        entry = dict(n=self.started, revision=revision, pid=self.process.pid, started_utc=_utc_now(),
                     log=str(log) + '.log', result=str(log) + '.out.log', command=self.command())
        with (self.run_dir / 'prewarm-neighbours.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, sort_keys=True) + '\n')
        threading.Thread(target=self._watch, args=(self.process,), name='prewarm-neighbours', daemon=True).start()
        return self.process.pid

    def _watch(self, process):
        process.wait()
        with self.lock:
            if self.process is process and self.pending is not None:
                revision, self.pending = self.pending, None
                try:
                    self._start(revision)
                except OSError:
                    pass


if __name__ == '__main__':
    sys.exit(_target_main())


# ---- OVRTX shader cache (``ars dev prewarm --ovrtx``) ------------------------------------------------------------------
# One start-state still per pass compiles the RTX shader families the render tools use, once per OVRTX and driver
# version: for each renderer the host's `auto` and `check` pick (registry.host_choice; the final video uses one of the
# two), a plain pass, the OpenPBR glass route (every shape transmissive) and a textured pass under an HDR environment.
# An old driver's `check` is ovrtx_fast, so no path-traced pass runs there. The passes render into slot-0 of the key
# (world.render.ovrtx.cache; this process waits for it and holds it), which `slots` > 1 then copies into slots 1..n-1.
OVRTX_SCENE = 'tests/fixtures/drop.json'
OVRTX_CACHE_ENV = 'ARS_OVRTX_CACHE_ROOT'      # world.render.ovrtx.CACHE_ENV
OVRTX_PROFILES = {
    'plain': None,
    'glass': dict(schema='ars.render-appearance.v2', materials=[
        dict(shapes='*', base_color=[.9, .95, .95], roughness=.05, transmission=.9)]),
    'textured_hdri': dict(schema='ars.render-appearance.v2', materials=[
        dict(shapes='*', base_color_texture=dict(path='albedo.png', projection='planar_xy', size=[.5, .5]),
             normal_texture=dict(path='normal.png', projection='planar_xy', size=[.5, .5]), roughness=.4)]),
}


def ovrtx_passes(choice):
    """[(renderer, profile name)] of one OVRTX prewarm for a registry.Choice: every OVRTX renderer of `auto` and
    `check` (in that order, once each) times every OVRTX_PROFILES entry."""
    ids = [i for i in dict.fromkeys((choice.still, choice.check)) if i.startswith('ovrtx_')]
    return [(renderer, name) for renderer in ids for name in OVRTX_PROFILES]


def _ovrtx_profile(name, work, repo):
    """The appearance file of profile ``name`` in ``work`` (None for 'plain'): its textures written beside it, the
    first HDR of the repository's content/environments as the environment of the textured pass."""
    profile = OVRTX_PROFILES[name]
    if profile is None:
        return None
    import numpy as np
    from PIL import Image
    profile = json.loads(json.dumps(profile))
    if name == 'textured_hdri':
        checker = (np.indices((64, 64)).sum(axis=0) // 8 % 2).astype(np.uint8)
        Image.fromarray(np.stack([60 + 150 * checker] * 3, axis=-1).astype(np.uint8)).save(Path(work) / 'albedo.png')
        Image.fromarray(np.full((64, 64, 3), (128, 128, 255), np.uint8)).save(Path(work) / 'normal.png')
        hdr = sorted((Path(repo) / 'content' / 'environments').glob('*.hdr'))
        if hdr:
            profile['environment'] = dict(hdr=str(hdr[0].resolve()), multiplier=1.)
    path = Path(work) / f'appearance-{name}.json'
    path.write_text(json.dumps(profile), encoding='utf-8')
    return path


def prewarm_ovrtx(repo, *, device='cuda:0', root=None, kernel_root=None, slots=1):
    """Warm slot-0 of the host's OVRTX shader cache (render.registry.ovrtx_cache_root; ``root`` overrides it, and
    ``kernel_root`` sets the shared Warp kernel cache the passes compile into, beside which the OVRTX root defaults),
    then copy it into slots 1..``slots``-1 (one per process that renders at the same time: gate shards, parallel
    agents); returns the ``ars.ovrtx-prewarm.v1`` result with each pass's wall time: FAIL when a pass fails, SKIPPED
    when OVRTX is not the host's choice here."""
    import tempfile
    from ars.app.runtime.media.recording import render_recording
    from ars.world.render.registry import host_choice, ovrtx_cache_root
    if kernel_root is not None:
        os.environ[KERNEL_CACHE_ROOT_ENV] = str(checked_root(kernel_root))
        os.environ[SHARED_KERNEL_CACHE_ENV] = '1'  # this process: the passes' Warp kernels land in the shared cache
    if root is not None:
        os.environ[OVRTX_CACHE_ENV] = str(checked_root(root))
    if repo is None:
        raise ValueError('prewarm --ovrtx needs --repo (its tests/fixtures scene)')
    ordinal = int(device.split(':')[1]) if device.startswith('cuda:') else 0
    choice = host_choice(ordinal=ordinal)
    result = dict(schema='ars.ovrtx-prewarm.v1', device=device, cache_root=str(ovrtx_cache_root() or ''),
                  host_choice=dict(still=choice.still, check=choice.check, final=choice.final, note=choice.note))
    passes = ovrtx_passes(choice)
    if not passes:
        return dict(result, status='SKIPPED', reason=choice.note)
    if ovrtx_cache_root() is None:
        return dict(result, status='FAIL', reason=f'no shared cache: set {OVRTX_CACHE_ENV} or ARS_KERNEL_CACHE_ROOT')
    try:
        from ars.world.render.registry import ovrtx_cache_slot
        held = ovrtx_cache_slot(ordinal, number=0)  # waits while another process holds slot-0
    except Exception as error:  # noqa: BLE001 - reported as the result
        return dict(result, status='FAIL', reason=f'{type(error).__name__}: {error}'[:500])
    result.update(slot=str(held.path))
    rows = []
    with tempfile.TemporaryDirectory(prefix='ars-ovrtx-prewarm-', ignore_cleanup_errors=True) as work:
        for number, (renderer, name) in enumerate(passes):
            started = time.perf_counter()
            row = dict(renderer=renderer, profile=name)
            try:
                with redirect_stdout(sys.stderr):
                    render_recording(None, Path(work) / f'pass-{number}.mp4', scene=Path(repo) / OVRTX_SCENE,
                                     renderer=renderer, device=device, appearance=_ovrtx_profile(name, work, repo),
                                     size=(320, 240))
                row['status'] = 'PASS'
            except Exception as error:  # noqa: BLE001 - one failed pass is reported; the others still warm the cache
                row.update(status='FAIL', error=f'{type(error).__name__}: {error}'[:500])
            row['wall_s'] = round(time.perf_counter() - started, 1)
            rows.append(row)
            _event(stage='ovrtx', **row)
    passed = all(r['status'] == 'PASS' for r in rows)
    if passed and slots > 1:
        started = time.perf_counter()
        result.update(filled=held.fill(slots), fill_s=round(time.perf_counter() - started, 1))
    return dict(result, status='PASS' if passed else 'FAIL', passes=rows)
