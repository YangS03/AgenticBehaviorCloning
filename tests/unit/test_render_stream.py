"""Render stream contract and scheduler without Newton: fake renderers, fake clock, real threads."""
import copy
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace

from ars.base.contracts.render.stream import (FRAME_FIELDS, decode_frame, encode_frame, validate_frame_request,
                                         validate_view)
from ars.base.contracts.protocol.visual import validate_request
from ars.world.render.registry import RendererSpec
from ars.world.render.stream import RenderStream, stream_capability

IDENTITY = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 2.], [0., 0., 0., 1.]]


def view(seq=1, **changes):
    value = dict(schema='ars.render-view.v1', enabled=True, seq=seq, renderer='fake', width=8, height=6,
                 intrinsics=dict(fx=10., fy=10., cx=4., cy=3.), world_from_optical=copy.deepcopy(IDENTITY),
                 quality=80, fps_cap=30)
    value.update(changes)
    return value


class Contract(unittest.TestCase):
    def test_view_normalizes_and_releases(self):
        normal = validate_view(view(intrinsics=dict(fx=10, fy=10, cx=4, cy=3)))
        self.assertEqual(normal['intrinsics'], dict(fx=10., fy=10., cx=4., cy=3.))
        self.assertEqual(validate_view(dict(schema='ars.render-view.v1', enabled=False, seq=3)),
                         dict(schema='ars.render-view.v1', enabled=False, seq=3))

    def test_view_rejections(self):
        flipped = copy.deepcopy(IDENTITY); flipped[0][0] = -1.
        skewed = copy.deepcopy(IDENTITY); skewed[0][1] = .1
        bad_row = copy.deepcopy(IDENTITY); bad_row[3][0] = 1.
        cases = [dict(schema='ars.render-view.v0'), dict(enabled=1), dict(seq=-1), dict(seq=1.0),
                 dict(renderer='Fake'), dict(renderer=''), dict(width=0), dict(height=2049),
                 dict(intrinsics=dict(fx=0, fy=1, cx=0, cy=0)),
                 dict(intrinsics=dict(fx=1, fy=1, cx=0)), dict(intrinsics=dict(fx=1, fy=1, cx=0, cy=float('nan'))),
                 dict(world_from_optical=flipped), dict(world_from_optical=skewed), dict(world_from_optical=bad_row),
                 dict(world_from_optical=IDENTITY[:3]), dict(quality=49), dict(quality=96), dict(fps_cap=4),
                 dict(fps_cap=61), dict(extra=1)]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_view(view(**change))
        missing = view(); del missing['quality']
        with self.assertRaises(ValueError):
            validate_view(missing)
        with self.assertRaises(ValueError):
            validate_view(dict(schema='ars.render-view.v1', enabled=False, seq=1, width=8))

    def test_frame_roundtrip_and_rejections(self):
        header = {k: 0 for k in FRAME_FIELDS}
        header.update(schema='ars.render-frame.v1', session_id='s', renderer='fake', config_sha256='c',
                      budget_limited=False, time_s=.5, render_ms=1.5, encode_ms=.25)
        raw = encode_frame(header, b'\xff\xd8jpeg')
        self.assertEqual(decode_frame(raw), (header, b'\xff\xd8jpeg'))
        with self.assertRaises(ValueError):
            encode_frame(header, b'png')
        with self.assertRaises(ValueError):
            encode_frame({**header, 'extra': 1}, b'\xff\xd8')
        for broken in (raw[:6], b'XXXX' + raw[4:], raw[:4] + b'\xff\xff\x00\x00' + raw[8:]):
            with self.assertRaises(ValueError):
                decode_frame(broken)
        self.assertEqual(validate_frame_request({'after': 4}), {'after': 4})
        for bad in ({}, {'after': -1}, {'after': 1, 'wait': 1}):
            with self.assertRaises(ValueError):
                validate_frame_request(bad)

    def test_editor_request_view_kind(self):
        envelope = dict(schema='ars.editor-request.v1', id='v1', session_id='s', kind='view', view=view())
        self.assertEqual(validate_request(envelope, 's'), 'view')
        for change in (dict(command={}), dict(view=view(width=0)), dict(kind='command', command=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_request({**envelope, **change}, 's')

    def test_contract_import_stays_light(self):
        import os
        from pathlib import Path
        import ars
        code = ('import sys,ars.base.contracts.render.stream,ars.base.contracts.protocol.visual;'
                'print(sorted(m for m in ("newton","warp","numpy") if m in sys.modules))')
        # Import the same ars tree this test runs against.
        env = dict(os.environ, PYTHONPATH=str(Path(ars.__file__).resolve().parents[1]))
        out = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, check=True, env=env)
        self.assertEqual(out.stdout.strip(), '[]')


class FakeState:
    def __init__(self):
        self.lock = threading.Lock()

    def __enter__(self):
        return 'state'

    def __exit__(self, *args):
        return False


class FakeExecution:
    def __init__(self):
        self.generation, self.step_count, self.sim_time = 2, 7, .14
        self.config = SimpleNamespace(sha256='cfg')
        self.reads = 0

    def read_state(self):
        self.reads += 1
        return FakeState()


class FakeBackend:
    id = 'fake'

    def __init__(self, log, fail=False):
        self.log, self.fail = log, fail

    def capture(self, state, value):
        if self.fail:
            raise RuntimeError('device lost')
        self.log.append(('capture', state, value['seq']))
        return ('job', value['seq'])

    def render(self, state, views, outputs):
        return self.capture(state, views[0])

    def finish(self, job):
        self.log.append(('finish', job))
        return [dict(color=job)]

    def close(self):
        self.log.append(('close',))


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


def make(reason=None, fail=False, other=False, view_issue=None):
    log = []
    def create(execution, workdir):
        log.append(('create', workdir))
        return FakeBackend(log, fail)
    specs = {'fake': RendererSpec('fake', lambda e: reason, create)}
    if view_issue:
        specs['fake'] = SimpleNamespace(**vars(specs['fake']), view_issue=view_issue,
                                        resolve_options=specs['fake'].resolve_options)
    if other:
        specs['second'] = RendererSpec('second', lambda e: None, lambda e, w: SimpleNamespace(
            id='second', render=lambda s, v, o: 'other', finish=lambda j: [dict(color=j)], close=lambda: log.append(('close2',))))
    clock = Clock()
    stream = RenderStream(FakeExecution(), 'sid', workdir='scratch', renderers=specs, clock=clock,
                          encode=lambda rgb, q: b'\xff\xd8' + repr((rgb, q)).encode())
    return stream, log, clock


class Scheduler(unittest.TestCase):
    def wait_frame(self, stream, after=0):
        for _ in range(200):
            result = stream.frame(after, wait_s=.05)
            if result['status'] != 'NO_FRAME':
                return result
        self.fail('no frame')

    def test_single_owner_seq_and_release(self):
        stream, log, clock = make()
        self.addCleanup(stream.close)
        self.assertEqual(stream.set_view('a', view(1))['status'], 'ACCEPTED')
        self.assertEqual(stream.set_view('b', view(1))['status'], 'BUSY')
        self.assertEqual(stream.set_view('a', view(1))['status'], 'REJECTED')
        self.assertEqual(stream.set_view('a', view(2))['status'], 'ACCEPTED')
        stream.release('b')
        self.assertEqual(stream.set_view('b', view(3))['status'], 'BUSY')
        stream.release('a')
        self.assertEqual(stream.set_view('b', view(0))['status'], 'ACCEPTED')
        self.assertEqual(stream.set_view('b', dict(schema='ars.render-view.v1', enabled=False, seq=1))['status'],
                         'RELEASED')
        self.assertEqual(stream.frame(0, wait_s=0)['status'], 'NO_STREAM')

    def test_frame_header_and_read_only_scheduling(self):
        stream, log, clock = make()
        self.addCleanup(stream.close)
        self.assertFalse(stream.service())
        stream.set_view('a', view(5))
        self.assertTrue(stream.service())
        result = self.wait_frame(stream)
        header = result['header']
        self.assertEqual(set(header), FRAME_FIELDS)
        self.assertEqual((header['session_id'], header['renderer'], header['view_seq'], header['generation'],
                          header['step'], header['time_s'], header['config_sha256'], header['frame_seq']),
                         ('sid', 'fake', 5, 2, 7, .14, 'cfg', 1))
        self.assertEqual(result['jpeg'], b'\xff\xd8' + repr((('job', 5), 80)).encode())
        # Nothing changed: no further capture even when due.
        clock.now += 1
        self.assertFalse(stream.service())
        stream.mark_dirty()
        self.assertTrue(stream.service())
        self.assertEqual(self.wait_frame(stream, 1)['header']['frame_seq'], 2)
        self.assertEqual(stream.execution.reads, 2)
        self.assertEqual(log[0], ('create', 'scratch'))

    def test_budget_and_fps_cap(self):
        stream, log, clock = make()
        self.addCleanup(stream.close)
        stream.set_view('a', view(1, fps_cap=10))
        backend_capture = FakeBackend.capture

        def slow(self_, state, value):
            clock.now += .06  # 60 ms capture -> 200 ms owner-share interval at 30 %
            return backend_capture(self_, state, value)
        FakeBackend.capture = slow
        self.addCleanup(setattr, FakeBackend, 'capture', backend_capture)
        # The first capture of a backend/size is warm-up: slow, but paced only by fps_cap.
        warm = clock.now
        self.assertTrue(stream.service())
        header = self.wait_frame(stream)['header']
        self.assertFalse(header['budget_limited'])
        self.assertAlmostEqual(header['render_ms'], 60., places=6)
        stream.mark_dirty()
        clock.now = warm + .1
        start = clock.now
        self.assertTrue(stream.service())
        header = self.wait_frame(stream, header['frame_seq'])['header']
        self.assertTrue(header['budget_limited'])
        self.assertEqual((stream.stats['warmups'], stream.stats['budget_limited']), (1, 1))
        stream.mark_dirty()
        clock.now = start + .19
        self.assertFalse(stream.service())
        clock.now = start + .2
        self.assertTrue(stream.service())

        fast, _, fclock = make()
        self.addCleanup(fast.close)
        fast.set_view('a', view(1, fps_cap=10))
        t0 = fclock.now
        self.assertTrue(fast.service())
        fast.mark_dirty()
        fclock.now = t0 + .099
        self.assertFalse(fast.service())
        fclock.now = t0 + .1
        self.assertTrue(fast.service())

    def test_failure_unknown_and_unavailable(self):
        stream, log, clock = make(fail=True)
        self.addCleanup(stream.close)
        self.assertEqual(stream.set_view('a', view(1, renderer='nope'))['code'], 'RENDERER_UNKNOWN')
        stream.set_view('a', view(1))
        self.assertFalse(stream.service())
        failed = stream.frame(0, wait_s=0)
        self.assertEqual((failed['status'], failed['code']), ('FAILED', 'RENDER_FAILED'))
        self.assertIn('device lost', failed['error'])
        self.assertFalse(stream.service())
        stream.release('a')
        self.assertEqual(stream.frame(0, wait_s=0)['status'], 'NO_STREAM')
        blocked, _, _ = make(reason='PARTICLES_UNSUPPORTED')
        self.addCleanup(blocked.close)
        self.assertEqual(blocked.set_view('a', view(1))['code'], 'PARTICLES_UNSUPPORTED')

    def test_released_owner_job_is_dropped(self):
        stream, log, clock = make()
        self.addCleanup(stream.close)
        gate = threading.Event()
        original = stream.encode
        stream.encode = lambda rgb, q: (gate.wait(5), original(rgb, q))[1]
        stream.set_view('a', view(1))
        self.assertTrue(stream.service())
        stream.release('a')
        stream.set_view('b', view(0))
        gate.set()
        clock.now += 1
        self.assertTrue(stream.service())
        frame = self.wait_frame(stream)
        self.assertEqual(frame['header']['view_seq'], 0)
        self.assertEqual(frame['header']['frame_seq'], 1)

    def test_renderers_coexist_and_switch(self):
        stream, log, clock = make(other=True)
        self.addCleanup(stream.close)
        stream.set_view('a', view(1))
        stream.service()
        stream.set_view('a', view(2, renderer='second'))
        clock.now += 1
        stream.service()
        self.assertIn(('close',), log)
        frame = self.wait_frame(stream, 0)
        while frame['header']['renderer'] != 'second':
            frame = self.wait_frame(stream, frame['header']['frame_seq'])
        self.assertEqual(frame['jpeg'], b'\xff\xd8' + repr(('other', 80)).encode())
        stream.release('a')
        stream.service()
        self.assertIn(('close2',), log)

    def test_view_issue_and_cached_availability(self):
        calls = []
        stream, log, clock = make(view_issue=lambda v: calls.append(v['seq']) or ('VIEW_UNSUPPORTED' if v['width'] == 8 else None))
        self.addCleanup(stream.close)
        rejected = stream.set_view('a', view(1))
        self.assertEqual((rejected['status'], rejected['code']), ('REJECTED', 'VIEW_UNSUPPORTED'))
        self.assertEqual(stream.set_view('a', view(2, width=10))['status'], 'ACCEPTED')
        self.assertEqual(calls, [1, 2])
        # Availability ran once, on construction, not per view request.
        counted = []
        specs = {'fake': RendererSpec('fake', lambda e: counted.append(1), lambda e, w: None)}
        cached = RenderStream(FakeExecution(), 'sid', renderers=specs, encode=lambda r, q: b'')
        self.addCleanup(cached.close)
        for seq in range(3):
            cached.set_view('a', view(seq))
        self.assertEqual(len(counted), 1)

    def test_preparation_progress_while_the_owner_builds(self):
        # A slow first capture (renderer start-up) is reported as PREPARING with the backend's own stages; once the
        # frame exists it is READY, and an unchanged view is not "preparing" again.
        gate, log = threading.Event(), []

        class Slow(FakeBackend):
            progress = None

            def capture(self, state, value):
                if self.progress:
                    self.progress('shapes', 3, 8)
                gate.wait(5)
                return super().capture(state, value)
        specs = {'fake': RendererSpec('fake', lambda e: None, lambda e, w: Slow(log))}
        stream = RenderStream(FakeExecution(), 'sid', workdir='scratch', renderers=specs, clock=Clock(),
                              encode=lambda rgb, q: b'\xff\xd8')
        self.addCleanup(stream.close)
        stream.set_view('a', view(1))
        owner = threading.Thread(target=stream.service); owner.start()
        for _ in range(100):
            result = stream.frame(0, wait_s=.05)
            if result['status'] == 'PREPARING' and result['stage'] == 'shapes':
                break
        self.assertEqual((result['status'], result['renderer'], result['stage'], result['completed'], result['total']),
                         ('PREPARING', 'fake', 'shapes', 3, 8))
        self.assertGreaterEqual(result['elapsed_s'], 0.)
        gate.set(); owner.join(5)
        statuses = [stream.frame(0, wait_s=.05)['status'] for _ in range(3)]
        self.assertEqual(statuses[-1], 'READY')
        stream.mark_dirty(); stream._next_due = 0.
        self.assertTrue(stream.service())
        self.assertIsNone(stream._preparing)

    def test_available_renderers_warm_once_in_the_background(self):
        calls, other = [], []
        def hook():
            calls.append(threading.current_thread().name)
        specs = {'a': RendererSpec('a', lambda e: None, None, warm=hook), 'b': RendererSpec('b', lambda e: None, None, warm=hook),
                 'c': RendererSpec('c', lambda e: 'NYX_UNAVAILABLE', None, warm=lambda: other.append(1))}
        from unittest import mock
        # Availability only (the test environment may lack the JPEG encoder, which marks every renderer unavailable).
        with mock.patch('ars.world.render.stream.renderer_reasons', lambda e, r: {k: v.availability(e) for k, v in r.items()}):
            stream = RenderStream(FakeExecution(), 'sid', renderers=specs, clock=Clock())
        self.addCleanup(stream.close)
        stream._warmer.join(5)
        self.assertEqual(calls, ['ars-render-warm']); self.assertEqual(other, [])
        self.assertEqual(sorted(stream.stats['warm']), ['a', 'b'])
        self.assertIsNone(stream.stats['warm']['a']['error'])
        quiet = RenderStream(FakeExecution(), 'sid', renderers=specs, clock=Clock(), warm=False)
        self.addCleanup(quiet.close)
        self.assertIsNone(quiet._warmer)

    def test_a_renderer_that_loads_alone_waits_for_the_background_imports(self):
        # pxr's library initialisers take the GIL under the loader lock: with an import on another thread at the same
        # time the worker froze before its first picture, without an error.
        from unittest import mock
        gate, started, order = threading.Event(), threading.Event(), []

        def hook():
            started.set(); gate.wait(5); order.append('warm')

        def create(name):
            return lambda e, w: order.append(name) or FakeBackend([])
        specs = {'nyx': RendererSpec('nyx', lambda e: None, None, warm=hook),
                 'fake': RendererSpec('fake', lambda e: None, create('alone'), loads_alone=True)}
        with mock.patch('ars.world.render.stream.renderer_reasons', lambda e, r: {k: None for k in r}):
            stream = RenderStream(FakeExecution(), 'sid', renderers=specs, clock=Clock(), encode=lambda rgb, q: b'\xff\xd8')
        self.addCleanup(stream.close)
        self.assertTrue(started.wait(5))
        stream.set_view('a', view(1))
        owner = threading.Thread(target=stream.service); owner.start()
        for _ in range(100):
            result = stream.frame(0, wait_s=.05)
            if result.get('stage') == 'import':
                break
        self.assertEqual((result['status'], result['stage'], order), ('PREPARING', 'import', []))
        gate.set(); owner.join(5)
        self.assertEqual(order, ['warm', 'alone'])

    def test_no_renderer_loads_pxr_in_the_background(self):
        from ars.world.render import registry
        for spec in registry.OVRTX:
            self.assertTrue(spec.loads_alone, spec.id)
            self.assertIsNone(spec.warm, spec.id)

    def test_render_switches_default_on_and_turn_off_explicitly(self):
        from ars.world.render.stream import MESH_CACHE_ENV, WARMUP_ENV, switch_enabled
        self.assertEqual((WARMUP_ENV, MESH_CACHE_ENV), ('ARS_RENDER_WARMUP', 'ARS_RENDER_MESH_CACHE'))
        self.assertTrue(switch_enabled(WARMUP_ENV, {}))
        for value in ('0', 'false', 'OFF', ' no '):
            self.assertFalse(switch_enabled(WARMUP_ENV, {WARMUP_ENV: value}))
        for value in ('1', 'true', 'on', ''):
            self.assertTrue(switch_enabled(WARMUP_ENV, {WARMUP_ENV: value}))
        stream = RenderStream(FakeExecution(), 'sid', renderers={}, clock=Clock(), warm=False, cache=None)
        self.addCleanup(stream.close)
        self.assertEqual(stream.stats['switches'], dict(warmup=False, mesh_cache=False))

    def test_obj_text(self):
        import tempfile
        from pathlib import Path
        from ars.world.render.nyx.renderer import _write_obj
        points, face = [[0., -.5, 1e-10], [1 / 3, 2., 12345678.9], [1., 0., 0.]], [[0, 1, 2]]
        vertices = 'v 0 -0.5 1e-10\nv 0.333333333 2 12345678.9\nv 1 0 0\n'
        normals, uvs = 'vn 0 0 1\n' * 3, 'vt 0.25 1\n' * 3
        with tempfile.TemporaryDirectory(prefix='nyx-obj-') as root:
            path = Path(root) / 'mesh.obj'
            for n, t, text in ((None, None, vertices + 'f 1 2 3\n'), ([[0, 0, 1]] * 3, None, vertices + normals + 'f 1//1 2//2 3//3\n'),
                               (None, [[.25, 1]] * 3, vertices + uvs + 'f 1/1 2/2 3/3\n'),
                               ([[0, 0, 1]] * 3, [[.25, 1]] * 3, vertices + uvs + normals + 'f 1/1/1 2/2/2 3/3/3\n')):
                _write_obj(path, points, face, n, t)
                self.assertEqual(path.read_text(), text)

    def test_obj_cache_is_content_addressed(self):
        import tempfile
        from pathlib import Path
        from ars.world.render.nyx.renderer import _cached_obj
        with tempfile.TemporaryDirectory() as root:
            tri = ([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], [[0, 1, 2]])
            first = _cached_obj(root, *tri)
            stamp = first.stat().st_mtime_ns
            self.assertEqual(_cached_obj(root, *tri), first)
            self.assertEqual(first.stat().st_mtime_ns, stamp)
            self.assertTrue(first.read_text().startswith('v 0 0 0'))
            moved = _cached_obj(root, [[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]], [[0, 1, 2]])
            self.assertNotEqual(moved, first)
            self.assertEqual(sorted(p.suffix for p in (Path(root) / 'nyx-obj').iterdir()), ['.obj', '.obj'])

    def test_capability_lists_every_renderer(self):
        specs = {'a': RendererSpec('a', lambda e: None, None), 'b': RendererSpec('b', lambda e: 'MULTI_WORLD_UNSUPPORTED', None)}
        rows = stream_capability(object(), specs)['renderers']
        self.assertEqual([(r['id'], r['reason']) for r in rows][1], ('b', 'MULTI_WORLD_UNSUPPORTED'))
        self.assertIn(rows[0]['reason'], (None, 'JPEG_ENCODER_UNAVAILABLE'))


if __name__ == '__main__':
    unittest.main()


class SceneHelpers(unittest.TestCase):
    def test_tessellation_is_closed_and_sized(self):
        import numpy as np
        from ars.world.render.scene import tessellate
        for kind, extent in (('CYLINDER', .3), ('CAPSULE', .3 + .1)):
            vertices, faces = tessellate(kind, (.1, .3, 0.), segments=16)
            self.assertEqual((vertices.dtype, faces.dtype), (np.float32, np.uint32))
            self.assertAlmostEqual(float(vertices[:, 2].max()), extent, places=6)
            self.assertAlmostEqual(float(vertices[:, 2].min()), -extent, places=6)
            self.assertLessEqual(float(np.hypot(vertices[:, 0], vertices[:, 1]).max()), .1 + 1e-6)
            edges = {}
            for a, b, c in faces.tolist():
                for e in ((a, b), (b, c), (c, a)):
                    edges[e] = edges.get(e, 0) + 1
            # Closed, consistently wound: every directed edge has exactly one reverse.
            self.assertTrue(all(edges.get((b, a)) == 1 and n == 1 for (a, b), n in edges.items()), kind)
            centre = vertices[faces].mean(axis=1)
            normal = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
            self.assertTrue((np.einsum('ij,ij->i', normal, centre) > 0).all(), kind + ' faces point outward')
        vertices, faces = tessellate('BOX', (.2, .1, .05))
        self.assertEqual(vertices.max(axis=0).tolist(), [np.float32(.2), np.float32(.1), np.float32(.05)])
        centre = vertices[faces].mean(axis=1)
        normal = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
        self.assertTrue((np.einsum('ij,ij->i', normal, centre) > 0).all(), 'box faces point outward')
        with self.assertRaises(ValueError):
            tessellate('GAUSSIAN', (1, 1, 1))

    def test_centered_pinhole_issue(self):
        from ars.world.render.scene import centered_pinhole_issue
        good = validate_view(view(width=64, height=48, intrinsics=dict(fx=50.2, fy=50., cx=31.5, cy=23.5)))
        self.assertIsNone(centered_pinhole_issue(good))
        for change in (dict(fx=60., fy=50., cx=31.5, cy=23.5), dict(fx=50., fy=50., cx=33., cy=23.5)):
            self.assertEqual(centered_pinhole_issue(validate_view(view(width=64, height=48, intrinsics=change))),
                             'VIEW_UNSUPPORTED')

    def test_registry_and_nyx_reason_without_sdk(self):
        import importlib.util
        from ars.world.render.registry import RENDERERS
        self.assertEqual(list(RENDERERS)[:3], ['newton_warp', 'nyx_fast', 'nyx_reference'])  # + OVRTX where installed
        if importlib.util.find_spec('gs_nyx') is not None:
            self.skipTest('Nyx SDK installed in this interpreter')
        scene = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0))
        self.assertEqual(RENDERERS['nyx_fast'].availability(scene), 'NYX_UNAVAILABLE')
        self.assertIsNone(RENDERERS['newton_warp'].availability(scene))


class Appearance(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / 'sky.hdr').write_bytes(b'#?RADIANCE\n')
        (self.dir / 'wood.png').write_bytes(b'\x89PNG')

    def profile(self, **changes):
        value = {'schema': 'ars.render-appearance.v2',
                 'environment': {'hdr': 'sky.hdr', 'multiplier': 1.1, 'rotation_deg': 135},
                 'view': {'tone_mapper': 'ACES_1_3'},
                 'key_light': False,
                 'lights': [{'type': 'spot', 'position': [0, 0, 1.5], 'direction': [0, 0, -2], 'inner_deg': 30, 'outer_deg': 60,
                             'range': 4, 'color': [1, .7, .3], 'intensity_cd': 90}],
                 'materials': [{'shapes': 'desk/*/chrome*', 'base_color': [.9, .9, .9], 'roughness': .05, 'metallic': 1},
                               {'shapes': 'desk/*', 'base_color_texture': {'path': 'wood.png', 'projection': 'planar_xy',
                                                                           'size': [2.4, 1.2]}}]}
        value.update(changes)
        return value

    def test_valid_profile_resolves_paths_and_first_match_wins(self):
        from ars.base.contracts.render.appearance import material_for, validate_appearance
        p = validate_appearance(self.profile(), self.dir)
        self.assertEqual(p['schema'], 'ars.render-appearance.v2')
        self.assertEqual(p['environment']['hdr'], str((self.dir / 'sky.hdr').resolve()))
        self.assertNotIn('tone_mapper', p['environment'])
        self.assertEqual(p['view'], {'tone_mapper': 'ACES_1_3', 'exposure_ev': 0.})
        self.assertEqual(p['lights'][0]['direction'], (0., 0., -1.))
        self.assertFalse(p['key_light'])
        self.assertEqual(p['materials'][1]['base_color_texture']['offset'], (.5, .5))
        self.assertEqual(p['materials'][0]['base_color'], (.9, .9, .9))
        self.assertEqual(material_for(p, 'desk/m/worldbody/chrome_ball/x')['metallic'], 1.)
        self.assertIn('base_color_texture', material_for(p, 'desk/m/worldbody/table/top'))
        self.assertIsNone(material_for(p, 'arm/panda/worldbody/link0/g'))
        self.assertIsNone(material_for(None, 'ground'))
        minimal = validate_appearance({'schema': 'ars.render-appearance.v2'})
        self.assertEqual((minimal['environment'], minimal['key_light'], minimal['lights'], minimal['materials']), (None, True, [], []))
        self.assertEqual(minimal['view'], {'tone_mapper': 'Neutral', 'exposure_ev': 0.})

    def test_rejections(self):
        from ars.base.contracts.render.appearance import validate_appearance
        bad_light = dict(self.profile()['lights'][0], inner_deg=70)
        cases = [dict(schema='x'), dict(schema='ars.render-appearance.v1'), dict(extra=1),
                 dict(environment={'hdr': 'missing.hdr'}), dict(view={'tone_mapper': 'Filmic'}), dict(key_light=1),
                 dict(lights=[bad_light]),
                 dict(lights=[{'type': 'point'}]), dict(materials=[{'shapes': ''}]),
                 dict(materials=[{'shapes': '*', 'roughness': 2}]), dict(materials=[{'shapes': '*', 'base_color': [1, 1]}]),
                 dict(materials=[{'shapes': '*', 'base_color_texture': {'path': 'wood.png', 'projection': 'sphere',
                                                                        'size': [1, 1]}}]),
                 dict(materials=[{'shapes': '*', 'base_color_texture': {'path': 'wood.png', 'projection': 'planar_xy',
                                                                        'size': [0, 1]}}]),
                 dict(materials=[{'shapes': '*', 'unknown': 1}])]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_appearance(self.profile(**change), self.dir)

    def test_nyx_reports_invalid_profile(self):
        import importlib.util
        import os
        from unittest import mock
        from ars.world.render.registry import RENDERERS
        if importlib.util.find_spec('gs_nyx') is None or importlib.util.find_spec('torch') is None:
            self.skipTest('Nyx SDK not installed in this interpreter')
        scene = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0))
        with mock.patch.dict(os.environ, ARS_RENDER_APPEARANCE=str(self.dir / 'missing.json')):
            self.assertEqual(RENDERERS['nyx_fast'].availability(scene), 'APPEARANCE_INVALID')


class RendererOptions(unittest.TestCase):
    def test_contract_options_shape(self):
        self.assertEqual(validate_view(view())['options'], {})
        self.assertEqual(validate_view(view(options={'spp': 32, 'denoise': False}))['options'], {'spp': 32, 'denoise': False})
        for bad in ({'Spp': 1}, {'spp': 'many'}, {'spp': float('inf')}, {'spp': None}, {f'k{i}': 1 for i in range(17)}, []):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                validate_view(view(options=bad))

    def test_stream_resolves_declared_options(self):
        from ars.world.render.registry import RendererOption
        log = []
        spec = RendererSpec('fake', lambda e: None, lambda e, w: FakeBackend(log), options=(
            RendererOption('spp', 'int', 16, 1, 256), RendererOption('denoise', 'bool', True)))
        clock = Clock()
        stream = RenderStream(FakeExecution(), 'sid', renderers={'fake': spec}, clock=clock, encode=lambda r, q: b'\xff\xd8')
        self.addCleanup(stream.close)
        accepted = stream.set_view('a', view(1))
        self.assertEqual(accepted['options'], {'spp': 16, 'denoise': True})
        self.assertEqual(stream.set_view('a', view(2, options={'spp': 64}))['options'], {'spp': 64, 'denoise': True})
        for seq, (options, code) in enumerate((({'samples': 4}, 'OPTION_UNKNOWN'), ({'spp': 0}, 'OPTION_INVALID'),
                                               ({'spp': 2.5}, 'OPTION_INVALID'), ({'denoise': 1}, 'OPTION_INVALID')), start=3):
            self.assertEqual(stream.set_view('a', view(seq, options=options))['code'], code)
        # A changed option is a new warm-up (one-off rebuild cost does not count against the budget).
        self.assertTrue(stream.service())
        clock.now += 1
        stream.set_view('a', view(10, options={'spp': 8}))
        self.assertTrue(stream.service())
        self.assertEqual(stream.stats['warmups'], 2)
        row = stream_capability(FakeExecution(), {'fake': spec})['renderers'][0]
        self.assertEqual(row['options'], [dict(name='spp', kind='int', default=16, minimum=1, maximum=256),
                                          dict(name='denoise', kind='bool', default=True)])

    def test_nyx_declares_sampling_options(self):
        from ars.world.render.registry import RENDERERS
        fast = {o.name: o.default for o in RENDERERS['nyx_fast'].options}
        reference = {o.name: o.default for o in RENDERERS['nyx_reference'].options}
        self.assertEqual((fast, reference), ({'spp': 16, 'denoise': True, 'transmission': True}, {'spp': 64, 'denoise': True, 'transmission': True}))
        self.assertEqual(RENDERERS['newton_warp'].resolve_options({}), {'supersample_2x': False})
