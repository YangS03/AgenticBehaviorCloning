"""One viewport render stream per worker.

Transport threads set the view and read frames through one locked slot; the owner thread
captures inside ``Execution.read_state`` between physics steps; an encoder thread finishes the
job and encodes JPEG. Only the newest job and the newest frame are kept. Nothing here records
commands, enters control history or checkpoints, changes dt or skips a physics step.
"""
import importlib.util
import io
import os
import threading
import time

from ars.base.contracts.render.stream import FRAME_SCHEMA, STREAM_LIMITS, validate_view
from ars.world.render.capture import capture, finish


WARMUP_ENV = 'ARS_RENDER_WARMUP'          # background warm-up of available renderers (Nyx: torch/gs_nyx imports)
MESH_CACHE_ENV = 'ARS_RENDER_MESH_CACHE'  # persistent content-addressed cache of exported meshes (Nyx OBJ)


def switch_enabled(name, environ=None):
    """Render switches default on; '0', 'false', 'off' or 'no' (any case) turn one off (see SETUP.md)."""
    value = (os.environ if environ is None else environ).get(name)
    return value is None or value.strip().lower() not in {'0', 'false', 'off', 'no'}


def _registry():
    from ars.world.render.registry import RENDERERS
    return RENDERERS


def renderer_reasons(execution, renderers=None):
    """``{id: reason code or None}``; call on the owner thread (availability rules may read the model)."""
    if renderers is None:renderers = _registry()
    encoder = importlib.util.find_spec('PIL') is not None
    reasons = {}
    for spec in renderers.values():
        reason = spec.availability(execution)
        reasons[spec.id] = 'JPEG_ENCODER_UNAVAILABLE' if reason is None and not encoder else reason
    return reasons


def stream_capability(execution, renderers=None):
    """Per-renderer support for ``visual.describe``; reasons are stable codes, not UI text."""
    if renderers is None:renderers = _registry()
    rows = [dict(id=k, supported=v is None, reason=v, anti_aliasing=renderers[k].anti_aliasing, options=[o.to_dict() for o in renderers[k].options])
            for k, v in renderer_reasons(execution, renderers).items()]
    return dict(renderers=rows, max_streams=STREAM_LIMITS['max_streams'], max_side=STREAM_LIMITS['max_side'],
                max_pixels=STREAM_LIMITS['max_pixels'], quality=list(STREAM_LIMITS['quality']),
                fps_cap=list(STREAM_LIMITS['fps_cap']), view_rate=STREAM_LIMITS['view_rate'])


def encode_jpeg(rgb, quality):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb, 'RGB').save(buffer, 'JPEG', quality=quality)
    return buffer.getvalue()


class RenderStream:
    def __init__(self, execution, session_id, *, workdir=None, cache=None, renderers=None, clock=time.perf_counter,
                 encode=encode_jpeg, warm=True):
        # Construct on the owner thread: scene availability is evaluated once, never from transport threads.
        self.execution = execution
        self.session_id = session_id
        self.workdir = workdir
        self.cache = cache          # persistent directory backends may use for content-addressed files
        if renderers is None:renderers = _registry()
        self.renderers = renderers
        self.reasons = renderer_reasons(execution, renderers)
        self.clock = clock
        self.encode = encode
        self._condition = threading.Condition()
        self._owner = None        # connection id holding the stream
        self._view = None         # validated view of that owner
        self._seq = -1            # newest view seq of that owner
        self._epoch = 0           # bumped on every owner change; stale jobs are dropped
        self._dirty = True
        self._job = None          # newest captured job awaiting the encoder
        self._frame = None        # newest encoded frame
        self._frame_seq = 0
        self._failure = None
        self._closed = False
        self._encoder = None
        self._model = None
        self._backend = None      # owner thread only
        self._next_due = 0.
        self._warm = None         # (backend, image size, intrinsics) of the last capture
        self._preparing = None    # {renderer, stage, completed, total, started} while a backend builds or warms up
        self._warm_view = None    # renderer, size, intrinsics and options of the last successful capture
        self.stats = dict(captures=0, frames=0, dropped_jobs=0, budget_limited=0, warmups=0, warm={},
                          switches=dict(warmup=bool(warm), mesh_cache=cache is not None))
        self._warmer = None
        if warm:
            # Available renderers' one-off imports run once in the background so the first switch does not pay them.
            hooks = {}
            for renderer_id, spec in renderers.items():
                if self.reasons.get(renderer_id) is None and getattr(spec, 'warm', None) is not None:
                    hooks.setdefault(spec.warm, []).append(renderer_id)
            if hooks:
                self._warmer = threading.Thread(target=self._run_warm_hooks, args=(hooks,), name='ars-render-warm', daemon=True)
                self._warmer.start()

    # ------------------------------------------------------------ transport threads

    def set_view(self, connection_id, value):
        view = validate_view(value)
        with self._condition:
            if self._closed:
                return {'status': 'CLOSED', 'error': 'render stream closed'}
            if self._owner not in (None, connection_id):
                return {'status': 'BUSY', 'error': 'another connection holds the render stream'}
            if self._owner == connection_id and view['seq'] <= self._seq:
                return {'status': 'REJECTED', 'error': 'stale view seq'}
            if not view['enabled']:
                self._release()
                return {'status': 'RELEASED'}
            spec = self.renderers.get(view['renderer'])
            if spec is None:
                return {'status': 'REJECTED', 'code': 'RENDERER_UNKNOWN', 'error': 'unknown renderer'}
            reason = self.reasons[spec.id] or spec.view_issue(view)
            if reason is not None:
                return {'status': 'REJECTED', 'code': reason, 'error': 'renderer unavailable for this scene or view'}
            options = spec.resolve_options(view['options'])
            if isinstance(options, str):
                return {'status': 'REJECTED', 'code': options, 'error': 'renderer options rejected'}
            view = dict(view, options=options)
            if self._owner is None:
                self._epoch += 1
                self._frame = None
                self._failure = None
            self._owner, self._view, self._seq, self._dirty = connection_id, view, view['seq'], True
            if self._encoder is None:
                self._encoder = threading.Thread(target=self._encode_loop, name='ars-render-encoder', daemon=True)
                self._encoder.start()
            return {'status': 'ACCEPTED', 'renderer': view['renderer'], 'seq': view['seq'], 'options': options}

    def release(self, connection_id):
        with self._condition:
            if self._owner == connection_id:
                self._release()

    def _release(self):
        self._owner = self._view = self._job = self._frame = self._failure = None
        self._seq = -1
        self._epoch += 1
        self._condition.notify_all()

    def frame(self, after, wait_s=STREAM_LIMITS['frame_wait_s']):
        """Newest frame newer than ``after``, waiting up to ``wait_s``; a worker result dict."""
        deadline = self.clock() + wait_s
        reported = False
        with self._condition:
            while True:
                if self._failure is not None:
                    return {'status': 'FAILED', **self._failure}
                if self._frame is not None and self._frame['header']['frame_seq'] > after:
                    return {'status': 'READY', 'header': dict(self._frame['header']), 'jpeg': self._frame['jpeg']}
                if self._preparing is not None:
                    # The owner thread is building a renderer or warming up a view: report progress at a modest rate.
                    if not reported:
                        reported = True
                        self._condition.wait(min(max(deadline - self.clock(), 0.), .25))
                        continue
                    p = self._preparing
                    return {'status': 'PREPARING', 'renderer': p['renderer'], 'stage': p['stage'], 'completed': p['completed'],
                            'total': p['total'], 'elapsed_s': round(time.perf_counter() - p['started'], 3)}
                if self._closed or self._view is None:
                    return {'status': 'NO_STREAM'}
                remaining = deadline - self.clock()
                if remaining <= 0:
                    return {'status': 'NO_FRAME'}
                self._condition.wait(remaining)

    # ------------------------------------------------------------ owner thread

    def mark_dirty(self):
        with self._condition:
            self._dirty = True

    def refresh(self):
        """The scene's render-only fields changed (worker render_refresh): the next capture builds a new backend with
        the new appearance, and renderer availability is evaluated again. The view and its owner stay."""
        with self._condition:
            self._job = None  # a capture of the old backend is not encoded after it closes
        self._close_backend()
        self._warm = self._warm_view = None
        reasons = renderer_reasons(self.execution, self.renderers)
        with self._condition:
            self.reasons = reasons
            self._dirty = True

    def _run_warm_hooks(self, hooks):
        for hook, ids in hooks.items():
            started = time.perf_counter()
            try:
                hook()
                error = None
            except Exception as exc:  # a failed warm-up only means the first switch pays the cost (or reports it)
                error = f'{type(exc).__name__}: {exc}'
            with self._condition:
                for renderer_id in ids:
                    self.stats['warm'][renderer_id] = dict(seconds=round(time.perf_counter() - started, 3), error=error)

    def _progress(self, renderer):
        def report(stage, completed=None, total=None):
            with self._condition:
                if self._preparing is not None and self._preparing['renderer'] == renderer:
                    self._preparing.update(stage=stage, completed=completed, total=total)
                    self._condition.notify_all()
        return report

    def service(self):
        """Capture at most one frame when the view or state changed and the budget allows."""
        with self._condition:
            view, dirty, epoch = self._view, self._dirty, self._epoch
        if view is None or self._failure is not None:
            if self._backend is not None and view is None:
                self._close_backend()
            return False
        started = self.clock()
        if not dirty or started < self._next_due:
            return False
        model = getattr(self.execution, 'model', None)
        creating = self._backend is None or self._backend.id != view['renderer'] or self._model is not model
        view_key = (view['renderer'], view['width'], view['height'], tuple(view['intrinsics'].values()),
                    tuple(sorted(view.get('options', {}).items())))
        preparing = creating or view_key != self._warm_view
        if preparing:
            with self._condition:
                self._preparing = dict(renderer=view['renderer'], stage='renderer' if creating else 'scene',
                                       completed=None, total=None, started=time.perf_counter())
                self._condition.notify_all()
        try:
            if creating:
                self._close_backend()
                spec = self.renderers[view['renderer']]
                if spec.loads_alone and self._warmer is not None and self._warmer.is_alive():
                    self._progress(view['renderer'])('import')
                    self._warmer.join()
                self._backend = spec.create(self.execution, self.workdir)
                self._model = model
            if preparing:
                self._progress(view['renderer'])('scene')
                if hasattr(self._backend, 'progress'):
                    self._backend.progress = self._progress(view['renderer'])
                if hasattr(self._backend, 'cache_dir'):
                    self._backend.cache_dir = self.cache
            e = self.execution
            with e.read_state() as state:
                job = capture(self._backend, state, view)
            self._warm_view = view_key
            meta = dict(epoch=epoch, view_seq=view['seq'], generation=e.generation, step=e.step_count, time_s=e.sim_time,
                        config_sha256=e.config.sha256, renderer=view['renderer'], width=view['width'],
                        height=view['height'], quality=view['quality'])
        except Exception as exc:
            with self._condition:
                self._failure = dict(code='RENDER_FAILED', error=f'{type(exc).__name__}: {exc}')
                self._condition.notify_all()
            self._close_backend()
            return False
        finally:
            if preparing:
                with self._condition:
                    self._preparing = None
                    self._condition.notify_all()
        elapsed = self.clock() - started
        # Keep rendering within its share of owner time; never by delaying or skipping physics.
        # The first capture of a new backend, size or intrinsics carries one-off setup (kernel
        # compilation, renderer start-up) and is not a measure of the steady cost.
        warm = (self._backend, view['width'], view['height'], tuple(view['intrinsics'].values()),
                tuple(sorted(view.get('options', {}).items())))
        warmup, self._warm = warm != self._warm, warm
        budget = 0. if warmup else elapsed / STREAM_LIMITS['owner_share_max']
        limited = budget > 1. / view['fps_cap']
        self._next_due = started + max(1. / view['fps_cap'], budget)
        with self._condition:
            self.stats['captures'] += 1
            self.stats['warmups'] += int(warmup)
            self.stats['budget_limited'] += int(limited)
            if self._view is view:
                self._dirty = False
            if self._view is not None and self._epoch == epoch:
                if self._job is not None:
                    self.stats['dropped_jobs'] += 1
                self._job = (self._backend, job, dict(meta, render_ms=1e3 * elapsed, budget_limited=limited))
                self._condition.notify_all()
        return True

    def _close_backend(self):
        backend, self._backend = self._backend, None
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass

    def _encode_loop(self):
        while True:
            with self._condition:
                while self._job is None and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                backend, job, meta = self._job
                self._job = None
            try:
                started = self.clock()
                jpeg = self.encode(finish(backend, job), meta['quality'])
                encode_ms = 1e3 * (self.clock() - started)
            except Exception as exc:
                with self._condition:
                    self._failure = dict(code='ENCODE_FAILED', error=f'{type(exc).__name__}: {exc}')
                    self._condition.notify_all()
                continue
            with self._condition:
                # A frame for an owner that was released or replaced is dropped, not published.
                if self._view is None or meta['epoch'] != self._epoch:
                    continue
                self._frame_seq += 1
                self.stats['frames'] += 1
                header = dict(schema=FRAME_SCHEMA, session_id=self.session_id, frame_seq=self._frame_seq,
                              encode_ms=encode_ms, **{k: meta[k] for k in (
                                  'renderer', 'view_seq', 'generation', 'step', 'time_s', 'config_sha256',
                                  'width', 'height', 'render_ms', 'budget_limited')})
                self._frame = dict(header=header, jpeg=jpeg)
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._release()
        if self._encoder is not None:
            self._encoder.join(5)
        self._close_backend()
