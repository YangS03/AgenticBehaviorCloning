"""Real Newton render stream: pixel identity with observe_cameras, read-only physics, worker and editor paths."""
import asyncio
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from ars.base.contracts.physics.effects import WIPING
from ars.base.records.artifacts import RunContext
from ars.base.contracts.render.camera import CameraRig
from ars.base.contracts.render.stream import decode_frame
from ars.base.project.loading import load_project
from ars.world.render.cameras import bind_camera_rig, resolve_camera_poses
from ars.world.render.stream import RenderStream
from ars.world.render.newton_warp.stream import NewtonStreamRenderer
from ars.world.render.newton_warp.tiled import render_many
from ars.world.render.registry import renderers as registered_renderers
from ars.world.scene.compiler import compile_scene

HEAD = '0' * 40
REPO = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cpu')
GRAPH = os.environ.get('ARS_RENDER_STREAM_GRAPH', '0') == '1'


def rig():
    def camera(name, width, height, cx, cy, position):
        return dict(id=name, model='pinhole', width=width, height=height,
                    intrinsics=dict(fx=90., fy=92., cx=cx, cy=cy),
                    mount=dict(kind='world', position=position, quaternion=[1, 0, 0, 0]))
    return CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=[
        camera('centred', 64, 48, 32., 24., [0, 0, 3]), camera('offset', 40, 30, 14.5, 18.25, [.4, -.1, 2.6])]))


def stream_view(camera, matrix, seq=1, renderer='newton_warp'):
    fx, fy, cx, cy = camera.calibration()
    return dict(schema='ars.render-view.v1', enabled=True, seq=seq, renderer=renderer, width=camera.width,
                height=camera.height, intrinsics=dict(fx=fx, fy=fy, cx=cx, cy=cy),
                world_from_optical=np.asarray(matrix).tolist(), quality=90, fps_cap=60)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float('inf') if mse == 0 else 10 * np.log10(255. ** 2 / mse)


class Execution(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id='render-stream-test', candidate_commit=HEAD)
        self.execution = self.compile()

    def compile(self):
        execution = compile_scene(load_project(REPO / 'tests/fixtures/drop.json')[0], device=DEVICE,
                                  use_cuda_graph=GRAPH, cache=self.ctx.cache)
        self.addCleanup(execution.close)
        return execution

    def test_stream_pixels_match_observation(self):
        # RS-T3: the stream backend reads back exactly what observe_cameras renders for the same pose and K.
        execution = self.execution
        execution.step(5)
        bound = bind_camera_rig(execution, rig())
        backend = NewtonStreamRenderer(execution.model)
        self.addCleanup(backend.close)
        with execution.read_state() as state:
            resolved = resolve_camera_poses(bound, state)
            reference = render_many(execution.model, state, resolved)
            for camera, matrix in resolved:
                first = backend.finish(backend.capture(state, stream_view(camera, matrix)))[0]['color']
                again = backend.finish(backend.capture(state, stream_view(camera, matrix)))[0]['color']
                with self.subTest(camera=camera.id):
                    self.assertEqual(first.dtype, np.uint8)
                    np.testing.assert_array_equal(first, reference[camera.id]['rgb'])
                    np.testing.assert_array_equal(again, first)
                    self.assertGreater(len(np.unique(first.reshape(-1, 3), axis=0)), 1)
            # An observation taken while the stream backend is alive is unaffected by it.
            np.testing.assert_array_equal(render_many(execution.model, state, resolved)['offset']['rgb'],
                                          reference['offset']['rgb'])

    def test_jpeg_quality_against_raw(self):
        from PIL import Image
        execution = self.execution
        (camera, matrix), = _resolve(execution)
        stream = RenderStream(execution, 'sid')
        self.addCleanup(stream.close)
        value = stream_view(camera, matrix)
        value['quality'] = 85
        self.assertEqual(stream.set_view('c', value)['status'], 'ACCEPTED')
        self.assertTrue(stream.service())
        frame = _wait(stream)
        decoded = np.asarray(Image.open(io.BytesIO(frame['jpeg'])).convert('RGB'))
        with execution.read_state() as state:
            raw = render_many(execution.model, state, [(camera, matrix)])[camera.id]['rgb']
        self.assertEqual(decoded.shape, raw.shape)
        self.assertGreaterEqual(psnr(decoded, raw), 35.)
        header = frame['header']
        self.assertEqual((header['generation'], header['step'], header['width'], header['height']),
                         (execution.generation, execution.step_count, camera.width, camera.height))

    def test_streaming_is_read_only(self):
        # RS-T5: identical physics with and without a capture after every step.
        if DEVICE != 'cpu':
            self.skipTest('byte-identical physics is a CPU property')
        plain = self.execution
        streamed = self.compile()
        (camera, matrix), = _resolve(streamed)
        stream = RenderStream(streamed, 'sid')
        self.addCleanup(stream.close)
        stream.set_view('c', stream_view(camera, matrix))
        for _ in range(30):
            plain.step(1)
            streamed.step(1)
            stream.mark_dirty()
            _capture_once(stream)
        self.assertEqual(stream.stats['captures'], 30)
        for name in ('body_q', 'body_qd'):
            with plain.read_state() as a, streamed.read_state() as b:
                self.assertEqual(getattr(a, name).numpy().tobytes(), getattr(b, name).numpy().tobytes(), name)
        self.assertEqual(plain.snapshot(), streamed.snapshot())


def _capture_once(stream, timeout=30.):
    # One capture per physics step: wait out the fps cap / owner budget on the real clock.
    deadline = time.monotonic() + timeout
    while not stream.service():
        failed = stream.frame(0, wait_s=0)
        if failed['status'] == 'FAILED' or time.monotonic() > deadline:
            raise AssertionError(f'no capture: {failed}')
        time.sleep(.001)


def _resolve(execution):
    bound = bind_camera_rig(execution, CameraRig(rig().cameras[:1]))
    with execution.read_state() as state:
        return resolve_camera_poses(bound, state)


def _wait(stream, after=0):
    for _ in range(400):
        result = stream.frame(after, wait_s=.05)
        if result['status'] == 'READY':
            return result
        if result['status'] not in ('NO_FRAME', 'PREPARING'):  # PREPARING: first capture of a new view
            raise AssertionError(result)
    raise AssertionError('no frame')


def _centred_view(width, height, renderer, seq=1, eye=(2.2, -2.6, 1.8), target=(.35, 0., .9)):
    from ars.world.render.cameras import look_at_matrix
    f = .9 * height
    return dict(schema='ars.render-view.v1', enabled=True, seq=seq, renderer=renderer, width=width, height=height,
                intrinsics=dict(fx=f, fy=f, cx=(width - 1) / 2, cy=(height - 1) / 2),
                world_from_optical=look_at_matrix(eye, target).tolist(), quality=90, fps_cap=60)


def _edge_shift(a, b, reach=5):
    """Integer (dy, dx) maximising the correlation of two images' gradient-magnitude maps."""
    def edges(rgb):
        g = rgb.astype(np.float64).mean(axis=2)
        m = np.hypot(np.diff(g, axis=0)[:, :-1], np.diff(g, axis=1)[:-1, :])
        return (m - m.mean()) / (m.std() + 1e-9)
    ea, eb = edges(a), edges(b)
    h, w = ea.shape
    best = max(((float((ea[reach + dy:h - reach + dy, reach + dx:w - reach + dx] * eb[reach:h - reach, reach:w - reach]).mean()), dy, dx)
                for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)))
    return best[1], best[2]


def _bright_emitter_frame(name, folder, strength):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import newton
    import warp as wp
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import renderers

    builder = newton.ModelBuilder()
    for label, kind, position, scale, gray in (
            ('floor', newton.GeoType.BOX, (0, 0, -.02), (1, 1, .02), .45),
            ('bulb', newton.GeoType.SPHERE, (0, 0, .18), (.06, .06, .06), 1.),
            ('block', newton.GeoType.BOX, (.3, 0, .1), (.1, .1, .1), .3)):
        builder.add_shape(body=-1, type=kind, label=label, color=(gray,) * 3, scale=scale,
                          xform=wp.transform(position, wp.quat_identity()))
    model = builder.finalize(device=DEVICE)
    state = model.state()
    execution = SimpleNamespace(model=model, model_bindings=(), render_materials={}, render_srgb=(), generation=0, read_state=lambda: nullcontext(state))
    view = dict(width=320, height=240, fx=260., fy=260., cx=159.5, cy=119.5,
                world_from_optical=look_at_matrix((.7, -1., 1.02), (0., 0., .18)).tolist())
    spec = renderers()[name]
    renderer = spec.create(execution, folder)
    renderer.appearance = dict(materials=[dict(shapes='bulb', emission_color=(1., .8, .5), emission_strength=strength)])
    try:
        options = spec.resolve_options({'spp': 256})
        frame = renderer.render(state, [dict(view, options=options)], frozenset({'color'}))
        np.save(folder / (name + '.npy'), frame[0]['color'])
    finally:
        renderer.close()


def _material_frame(folder, metallic):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import newton
    from ars.world.robots.adapters.newton import add_model, bind
    from ars.world.robots.importers.mjcf import parse
    from ars.world.robots.model import PreparedRobot
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import renderers

    xml = folder / 'sphere.xml'
    xml.write_text('<mujoco model="sample"><asset><material name="surface" rgba=".6 .6 .6 1" '
                   f'metallic="{metallic}" roughness=".25"/></asset><worldbody><body name="sample">'
                   '<joint name="hinge"/><geom name="sphere" material="surface" size=".4"/>'
                   '</body></worldbody></mujoco>')
    ir = parse(xml, dict(entry=xml.name), dict(home='default'))
    instance = SimpleNamespace(name='sample', position=(0., 0., 0.), quaternion=(0., 0., 0., 1.))
    builder = newton.ModelBuilder()
    pending = add_model(builder, instance, PreparedRobot(ir, folder, xml), 'mujoco')
    model = builder.finalize(device=DEVICE)
    state = model.state()
    execution = SimpleNamespace(model=model, model_bindings=bind(model, [pending]), render_materials={}, render_srgb=(), generation=0,
                                read_state=lambda: nullcontext(state))
    spec = renderers()['nyx_reference']
    renderer = spec.create(execution, folder)
    try:
        renderer.appearance = dict(materials=[], key_light=False, lights=[
            dict(type='directional', direction=(0., 1., -1.), color=(1., 1., 1.), intensity_lux=4.)])
        view = dict(width=64, height=64, fx=96., fy=96., cx=31.5, cy=31.5,
                    world_from_optical=look_at_matrix((0., -2., 0.), (0., 0., 0.)).tolist(),
                    options=spec.resolve_options({'spp': 64, 'denoise': False}))
        rgb = renderer.render(state, [view], frozenset({'color'}))[0]['color']
        np.save(folder / f'{metallic}.npy', rgb)
    finally:
        renderer.close()


def _stain_frames(name, folder, clean=False):
    """A table top whose stain lives on its hidden collider (as asset packs pair a group-3 collision geom with a visual
    mesh), drawn with the stain mask of two frames: as declared, then wiped clean (a recorded mask restore). ``clean``:
    one frame of a renderer created after the wipe."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import newton
    import warp as wp
    from ars.world.physics.effects.common.wiping.contamination import SurfaceField
    from ars.world.assets.geometry.tessellate import tessellate
    from ars.world.render.cameras import look_at_matrix
    from ars.world.render.registry import renderers

    half, shape = (.3, .2, .02), newton.ModelBuilder.ShapeConfig
    builder = newton.ModelBuilder()
    pose = wp.transform((0., 0., .4), wp.quat_identity())
    builder.add_shape(body=-1, type=newton.GeoType.BOX, label='top', color=(.7, .6, .45), scale=half, xform=pose,
                      cfg=shape(has_shape_collision=False, has_particle_collision=False))
    builder.add_shape(body=-1, type=newton.GeoType.BOX, label='top_collider', scale=half, xform=pose,
                      cfg=shape(is_visible=False))
    model = builder.finalize(device=DEVICE)
    state = model.state()
    vertices, faces = tessellate('BOX', half)
    field = SurfaceField(dict(name='top', color=[.1, .05, .02], region=[[-.3, -.2, .019], [.3, .2, .021]]),
                         vertices, faces, device=DEVICE)
    execution = SimpleNamespace(model=model, model_bindings=(), render_materials={}, render_srgb=(), generation=0, read_state=lambda: nullcontext(state),
                                effects=(SimpleNamespace(info=WIPING, render=lambda: {1: field}, cloud_splats=lambda: None),))
    view = dict(width=160, height=120, fx=150., fy=150., cx=79.5, cy=59.5,
                world_from_optical=look_at_matrix((0., -.6, 1.2), (0., 0., .42)).tolist())
    if clean:
        field.restore(np.zeros_like(field.initial))
    spec = renderers()[name]
    renderer = spec.create(execution, folder)
    try:
        options = spec.resolve_options({'spp': 64} if name == 'nyx_reference' else {})
        frames = []
        for mask in (field.initial, np.zeros_like(field.initial))[clean:]:
            field.restore(mask)
            frames.append(renderer.render(state, [dict(view, options=options)], frozenset({'color'}))[0]['color'])
        np.save(folder / f'stain-{name}.npy', np.stack(frames))
    finally:
        renderer.close()


class Stains(unittest.TestCase):
    """Every renderer draws the stain the camera sees (world.render.stains); Nyx is in ``Nyx``."""

    def frames(self, name, folder=None, clean=False):
        folder = folder or Path(tempfile.mkdtemp(prefix='stain-', dir=os.environ.get('ARS_TEST_TMP')))
        _stain_frames(name, folder, clean)
        return np.load(folder / f'stain-{name}.npy')[..., :3].astype(float).mean(-1)

    def test_newton_warp_stain_follows_its_mask(self):
        stained, clean = self.frames('newton_warp')
        middle = np.s_[45:75, 50:110]  # the table top at the image centre
        self.assertLess(stained[middle].mean() + 40., clean[middle].mean())
        np.testing.assert_array_equal(stained[:, :20], clean[:, :20])  # beside the table nothing changes

    @unittest.skipUnless('ovrtx_fast' in registered_renderers() and DEVICE.startswith('cuda'),
                         'OVRTX (installed, not switched off) and a CUDA device required')
    def test_ovrtx_draws_the_stain_of_its_creation(self):
        folder = Path(tempfile.mkdtemp(prefix='stain-', dir=os.environ.get('ARS_TEST_TMP')))  # one OVRTX cache root
        stained, wiped = self.frames('ovrtx_fast', folder)
        clean, = self.frames('ovrtx_fast', folder, clean=True)
        middle = np.s_[45:75, 50:110]
        self.assertLess(stained[middle].mean() + 40., clean[middle].mean())
        self.assertLess(wiped[middle].mean() + 40., clean[middle].mean())  # OVRTX 0.6 cannot update a texture


@unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda'),
                     'Nyx SDK and a CUDA device required')
class MaterialStill(unittest.TestCase):
    def test_mjcf_metallic_spheres(self):
        from tempfile import TemporaryDirectory
        import warp as wp
        if not wp.is_cuda_available():
            self.skipTest('CUDA device unavailable')
        with TemporaryDirectory() as tmp:
            means = []
            for metallic in (0, 1):
                result = subprocess.run([sys.executable, '-B', __file__, 'material-frame', str(metallic), tmp],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                rgb = np.load(Path(tmp) / f'{metallic}.npy')
                means.append(float(rgb[22:42, 22:42, :3].mean()))
            self.assertGreater(abs(means[0] - means[1]), 5., means)


@unittest.skipUnless(importlib.util.find_spec('gs_nyx') is not None and DEVICE.startswith('cuda'),
                     'Nyx SDK and a CUDA device required')
class Nyx(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id='render-stream-nyx', candidate_commit=HEAD)

    def compile(self):
        execution = compile_scene(load_project(REPO / 'tests/fixtures/drop.json')[0], device=DEVICE,
                                  use_cuda_graph=GRAPH, cache=self.ctx.cache)
        self.addCleanup(execution.close)
        return execution

    def frame(self, stream, after=0):
        _capture_once(stream)
        return _wait(stream, after)

    def test_fast_emitter_lighting_below_and_above_clamp(self):
        def frames(strength):
            images = []
            for name in ('nyx_fast', 'nyx_reference'):
                result = subprocess.run([sys.executable, '-B', __file__, 'bright-emitter', name,
                                         str(self.ctx.temporary), str(strength)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                images.append(np.load(self.ctx.temporary / (name + '.npy')).astype(float))
            return images

        # At EV 0 the red channel of the dim bulb emits 34 nit; the bright bulb emits 2732 nit.
        fast_dim, ref_dim = frames(.05)
        self.assertLess(np.abs(fast_dim - ref_dim).mean(), 3.)
        fast_bright, ref_bright = frames(4.)
        floor = np.s_[145:185, 100:220]  # diffuse receiver below the bulb, excluding the bulb itself
        fast_gain = (fast_bright[floor] - fast_dim[floor]).mean()
        ref_gain = (ref_bright[floor] - ref_dim[floor]).mean()
        self.assertGreater(fast_gain, 3.)
        self.assertGreater(ref_gain - fast_gain, 3.)  # fast clips bright indirect contributions

    def test_hidden_collider_stain_follows_its_mask(self):
        for name in ('nyx_fast', 'nyx_reference'):
            result = subprocess.run([sys.executable, '-B', __file__, 'stain-frames', name, str(self.ctx.temporary)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            stained, clean = np.load(self.ctx.temporary / f'stain-{name}.npy').astype(float).mean(-1)
            middle = np.s_[45:75, 50:110]  # the table top at the image centre
            self.assertLess(stained[middle].mean() + 40., clean[middle].mean(), name)

    def test_transmission_off_matches_opaque_and_batches_views(self):
        execution = self.compile()
        spec = registered_renderers()['nyx_fast']
        renderer = spec.create(execution, self.ctx.temporary)
        self.addCleanup(renderer.close)
        from ars.world.render.contract import pinhole_view
        view = pinhole_view(_centred_view(128, 96, spec.id, eye=(0., -1., 1.), target=(0., 0., 1.)))

        def draw(weight, enabled):
            renderer.close()
            renderer.appearance = dict(materials=[dict(shapes='*block*', transmission=weight, roughness=.1)])
            view['options'] = spec.resolve_options(dict(spp=4, denoise=False, transmission=enabled))
            with execution.read_state() as state:
                return renderer.render(state, [view, view], {'color'})

        opaque = draw(0., True)
        self.assertIsNone(renderer.session.composite)
        off = draw(1., False)
        self.assertIsNone(renderer.session.composite)
        on = draw(1., True)
        composite = renderer.session.composite
        background = composite.background
        with execution.read_state() as state:
            renderer.render(state, [view, view], {'color'})
            self.assertIs(composite.background, background)
            away = pinhole_view(_centred_view(128, 96, spec.id, eye=(0., -1., 1.), target=(0., -2., 1.)))
            away['options'] = view['options']
            renderer.render(state, [away, away], {'color'})
            self.assertIs(composite.background, background)
        for a, b, c in zip(opaque, off, on):
            np.testing.assert_array_equal(a['color'], b['color'])
            self.assertFalse(np.array_equal(b['color'], c['color']))

    def test_moving_camera_over_modelled_floor(self):
        from ars.world.render.registry import renderers
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text())
        scene['solver'] = 'mujoco'
        scene['ground_height'] = -.002
        scene['statics'] = [dict(name='floor', kind='box', position=[0, 0, -.01], half_extents=[6, 6, .01])]
        path = self.ctx.temporary / 'floor.json'
        path.write_text(json.dumps(scene))
        execution = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(execution.close)
        spec = renderers()['nyx_fast']
        renderer = spec.create(execution, self.ctx.temporary)
        self.addCleanup(renderer.close)
        band = []
        with execution.read_state() as state:
            for i in range(30):
                a = .1 + i * .0001
                pose = [[1, 0, 0, 0], [0, -np.sin(a), np.cos(a), -1],
                        [0, -np.cos(a), -np.sin(a), .6 + i * .0001], [0, 0, 0, 1]]
                view = dict(width=160, height=96, fx=110., fy=110., cx=79.5, cy=47.5,
                            world_from_optical=pose, options=spec.resolve_options({}))
                rgb = renderer.render(state, [view], frozenset({'color'}))[0]['color']
                band.append((rgb[-30:].mean(axis=2) < 25).mean())
        self.assertLess(np.mean(band), .15, band)
        self.assertLess(np.abs(np.diff(band)).max(), .15, band)

    def test_nyx_aligns_with_newton_rebuilds_and_switches(self):
        from PIL import Image
        execution = self.compile()
        execution.step(10)
        stream = RenderStream(execution, 'sid', workdir=self.ctx.temporary / 'render-stream')
        self.addCleanup(stream.close)
        self.assertEqual({k: v for k, v in stream.reasons.items() if not k.startswith('ovrtx_')},  # + OVRTX where installed
                         dict(newton_warp=None, nyx_fast=None, nyx_reference=None))
        images, seq, after = {}, 0, 0
        for renderer, size in (('nyx_fast', (160, 120)), ('newton_warp', (160, 120)), ('nyx_fast', (128, 96)),
                               ('nyx_reference', (160, 120))):
            seq += 1
            view = _centred_view(*size, renderer, seq)
            if size == (160, 120):
                view['intrinsics'] = dict(fx=150., fy=108., cx=69.5, cy=64.5)
            self.assertEqual(stream.set_view('c', view)['status'], 'ACCEPTED')
            frame = self.frame(stream, after)
            after = frame['header']['frame_seq']
            rgb = np.asarray(Image.open(io.BytesIO(frame['jpeg'])).convert('RGB'))
            self.assertEqual((frame['header']['renderer'], rgb.shape), (renderer, (size[1], size[0], 3)))
            self.assertGreater(float(rgb.std()), 1.)
            images[(renderer, size)] = rgb
        # Sampling options from the view rebuild Nyx with the requested SPP and denoise setting.
        seq += 1
        accepted = stream.set_view('c', dict(_centred_view(160, 120, 'nyx_fast', seq), options={'spp': 4, 'denoise': False}))
        self.assertEqual(accepted['options'], {'spp': 4, 'denoise': False, 'transmission': True})
        frame = self.frame(stream, after)
        after = frame['header']['frame_seq']
        self.assertEqual(stream._backend.session.key[1:], (4, False, True))
        # The same camera through both pipelines: silhouettes coincide to within a pixel.
        dy, dx = _edge_shift(images[('nyx_fast', (160, 120))], images[('newton_warp', (160, 120))])
        self.assertLessEqual(max(abs(dy), abs(dx)), 1, (dy, dx))
        dy, dx = _edge_shift(images[('nyx_reference', (160, 120))], images[('newton_warp', (160, 120))])
        self.assertLessEqual(max(abs(dy), abs(dx)), 1, (dy, dx))

    def test_nyx_streaming_is_read_only(self):
        plain, streamed = self.compile(), self.compile()
        stream = RenderStream(streamed, 'sid', workdir=self.ctx.temporary / 'render-stream')
        self.addCleanup(stream.close)
        stream.set_view('c', _centred_view(96, 72, 'nyx_fast'))
        for _ in range(15):
            plain.step(1)
            streamed.step(1)
            stream.mark_dirty()
            _capture_once(stream)
        self.assertEqual(stream.stats['captures'], 15)
        for name in ('body_q', 'body_qd'):
            with plain.read_state() as a, streamed.read_state() as b:
                self.assertEqual(getattr(a, name).numpy().tobytes(), getattr(b, name).numpy().tobytes(), name)


class Worker(unittest.IsolatedAsyncioTestCase):
    async def test_worker_and_editor_roundtrip(self):
        # RS-T9 and the wire path: worker view/frame ops, BUSY, release, then the editor's binary frames.
        import aiohttp
        from aiohttp import web
        from PIL import Image
        from ars.front.editor.server import AttachedStartup, create_app
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess, current_interpreter
        from ars.app.runtime.session.worker_client import WorkerClient
        ctx = RunContext.create(task_id='render-stream-worker', candidate_commit=HEAD)
        scene = ctx.temporary / 'scene.json'
        shutil.copyfile(REPO / 'tests/fixtures/drop.json', scene)
        revision = prepare_revision(scene, ctx, 0)
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), revision, ctx,
                                         device=DEVICE, index=0, use_cuda_graph=GRAPH, visual_publication=True)
        try:
            client = worker.client
            access = worker.ready['access_file']
            described = await asyncio.to_thread(client.exchange, 'scene')
            rows = described['data']['capabilities']['render_stream']['renderers']
            self.assertEqual([r['id'] for r in rows][:3], ['newton_warp', 'nyx_fast', 'nyx_reference'])  # + OVRTX where installed
            self.assertEqual(rows[0], dict(id='newton_warp', supported=True, reason=None,
                anti_aliasing=dict(method='supersample', effective_samples=4, default_on=False),
                options=[dict(name='supersample_2x', kind='bool', default=False)]))
            nyx = None if importlib.util.find_spec('gs_nyx') and DEVICE.startswith('cuda') else (
                'NYX_UNAVAILABLE' if not importlib.util.find_spec('gs_nyx') else 'CUDA_REQUIRED')
            self.assertEqual({r['reason'] for r in rows[1:]}, {nyx})
            matrix = [[1., 0, 0, 0], [0, -1., 0, 0], [0, 0, -1., 3.], [0, 0, 0, 1.]]
            view = dict(schema='ars.render-view.v1', enabled=True, seq=1, renderer='newton_warp', width=64,
                        height=48, intrinsics=dict(fx=60., fy=60., cx=32., cy=24.), world_from_optical=matrix,
                        quality=85, fps_cap=60)
            other = await asyncio.to_thread(WorkerClient, access)
            try:
                accepted = await asyncio.to_thread(client.exchange, 'view', None, view)
                self.assertEqual(accepted['status'], 'ACCEPTED', accepted)
                self.assertEqual((await asyncio.to_thread(other.exchange, 'view', None, view))['status'], 'BUSY')
                frame = await _worker_frame(other, 0)
                data = frame['data']
                image = Image.open(io.BytesIO(base64.b64decode(data['jpeg'])))
                self.assertEqual((image.size, data['step'], data['view_seq'], data['session_id']),
                                 ((64, 48), 0, 1, client.session_id))
                for kind in ('acquire', 'command'):
                    command = None if kind == 'acquire' else dict(schema='ars.command.v1', request_id='rs-step',
                                                                  generation=0, name='step', payload=dict(count=2))
                    await asyncio.to_thread(client.exchange, kind, command)
                stepped = await _worker_frame(other, data['frame_seq'])
                self.assertEqual(stepped['data']['step'], 2)
                rejected = await asyncio.to_thread(client.exchange, 'view', None, dict(view, seq=1))
                self.assertEqual(rejected['status'], 'REJECTED')
                released = await asyncio.to_thread(client.exchange, 'view', None,
                                                   dict(schema='ars.render-view.v1', enabled=False, seq=2))
                self.assertEqual(released['status'], 'RELEASED')
                self.assertEqual((await asyncio.to_thread(other.exchange, 'frame', None, {'after': 0}))['status'],
                                 'NO_STREAM')
            finally:
                await asyncio.to_thread(other.close)

            runner = web.AppRunner(create_app(Path('.'), AttachedStartup.of(worker, ctx)))
            await runner.setup()
            site = web.TCPSite(runner, '127.0.0.1', 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as http:
                    async with http.ws_connect(f'http://127.0.0.1:{port}/ws') as ws:
                        await ws.send_json({'schema': 'ars.editor-hello.v2'})
                        while (hello := await ws.receive_json())['type'] == 'startup':
                            pass
                        self.assertEqual(hello['type'], 'hello')
                        envelope = dict(schema='ars.editor-request.v1', id='view-1', session_id=hello['session_id'],
                                        kind='view', view=dict(view, seq=1))
                        await ws.send_json(envelope)
                        header = result = None
                        async with asyncio.timeout(60):
                            while header is None or result is None:
                                msg = await ws.receive()
                                if msg.type == aiohttp.WSMsgType.BINARY:
                                    header, jpeg = decode_frame(msg.data)
                                elif msg.type == aiohttp.WSMsgType.TEXT:
                                    value = msg.json()
                                    if value['type'] == 'result' and value['id'] == 'view-1':
                                        result = value['result']
                                else:
                                    self.fail(str(msg))
                        self.assertEqual(result['status'], 'ACCEPTED')
                        self.assertEqual((header['session_id'], header['renderer'], header['width']),
                                         (hello['session_id'], 'newton_warp', 64))
                        self.assertEqual(Image.open(io.BytesIO(jpeg)).size, (64, 48))
            finally:
                await runner.cleanup()
            # Closing the browser released its stream on the worker.
            follow = await asyncio.to_thread(WorkerClient, access)
            try:
                for _ in range(100):
                    probe = await asyncio.to_thread(follow.exchange, 'view', None, dict(view, seq=9))
                    if probe['status'] == 'ACCEPTED':
                        break
                    await asyncio.sleep(.05)
                self.assertEqual(probe['status'], 'ACCEPTED')
            finally:
                await asyncio.to_thread(follow.close)
        finally:
            self.assertEqual((await asyncio.to_thread(worker.close))['status'], 'CLOSED')


async def _worker_frame(client, after):
    for _ in range(200):
        result = await asyncio.to_thread(client.exchange, 'frame', None, {'after': after})
        if result['status'] == 'READY':
            return result
        if result['status'] not in ('NO_FRAME', 'PREPARING'):
            raise AssertionError(result)
    raise AssertionError('no frame')


if __name__ == '__main__':
    if sys.argv[1:2] == ['bright-emitter']:
        _bright_emitter_frame(sys.argv[2], Path(sys.argv[3]), float(sys.argv[4]))
    elif sys.argv[1:2] == ['material-frame']:
        _material_frame(Path(sys.argv[3]), int(sys.argv[2]))
    elif sys.argv[1:2] == ['stain-frames']:
        _stain_frames(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
