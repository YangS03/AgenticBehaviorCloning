"""Experimental OVRTX renderer without OVRTX: opt-in registry, film back, display transform, USD stage, pose kernel.

Stage tests need usd-core (``pxr``) and skip without it; nothing here imports ``ovrtx``."""
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ars.world.render import ovrtx as ovrtx_pkg, poses
from ars.world.render.ovrtx import film, looks
from ars.world.render.ovrtx.stage import gltf_uv_transform, route
from ars.world.render.scene import vertical_fov

HAS_PXR = importlib.util.find_spec('pxr') is not None
SCENE = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0, device=SimpleNamespace(is_cuda=True)))


def look_at(eye, target):
    """Optical (right, down, forward) camera-to-world with world +Z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(forward, right), forward, eye
    return m


def pinhole(points, intrinsics, world_from_optical):
    local = (np.linalg.inv(world_from_optical) @ np.c_[points, np.ones(len(points))].T).T[:, :3]
    return np.stack([intrinsics['fx'] * local[:, 0] / local[:, 2] + intrinsics['cx'],
                     intrinsics['fy'] * local[:, 1] / local[:, 2] + intrinsics['cy']], axis=1)


class Registry(unittest.TestCase):
    def test_registered_where_installed_unless_switched_off(self):
        from ars.world.render.registry import renderers
        base = ['newton_warp', 'nyx_fast', 'nyx_reference']
        self.assertEqual(list(renderers({ovrtx_pkg.SWITCH_ENV: '0'})), base)
        with mock.patch.object(ovrtx_pkg, 'missing_modules', return_value=['ovrtx']):
            self.assertEqual(list(renderers({})), base)
            self.assertIn('ovrtx_fast', renderers({ovrtx_pkg.SWITCH_ENV: '1'}))
        with mock.patch.object(ovrtx_pkg, 'missing_modules', return_value=[]):
            self.assertEqual(list(renderers({})), base + ['ovrtx_fast', 'ovrtx_reference'])

    def test_sidecar_beside_main_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp, 'envs', 'main', 'lib', 'python3.12', 'site-packages')
            side = Path(tmp, 'envs', 'ovrtx-exp', 'lib', 'python3.12', 'site-packages')
            main.mkdir(parents=True)
            self.assertIsNone(ovrtx_pkg.sidecar_site({}, path=[str(main)]))
            (side / 'ovrtx').mkdir(parents=True)
            self.assertEqual(ovrtx_pkg.sidecar_site({}, path=['/x', str(main)]), side)
            self.assertIsNone(ovrtx_pkg.sidecar_site({ovrtx_pkg.SIDECAR_ENV: 'none'}, path=[str(main)]))
            self.assertEqual(ovrtx_pkg.sidecar_site({ovrtx_pkg.SIDECAR_ENV: str(Path(tmp, 'envs', 'ovrtx-exp'))}, path=[]),
                             side)
            upper = Path(tmp, 'Envs', 'Main', 'Lib', 'Site-Packages')
            (Path(tmp, 'Envs', 'ovrtx-exp', 'Lib', 'Site-Packages', 'ovrtx')).mkdir(parents=True)
            self.assertEqual(ovrtx_pkg.sidecar_site({}, path=[str(upper)]),
                             Path(tmp, 'Envs', 'ovrtx-exp', 'Lib', 'Site-Packages'))

    def test_shared_cache_keyed_by_version_and_driver(self):
        self.assertEqual(ovrtx_pkg.cache_key('0.6.0.17', '595.112.07'), 'ovrtx-0.6.0.17-driver-595.112.07')
        self.assertEqual(ovrtx_pkg.cache_key('0.6', None), 'ovrtx-0.6-driver-unknown')
        self.assertEqual(ovrtx_pkg.shared_cache_root({ovrtx_pkg.CACHE_ENV: '/c'}), Path('/c'))
        self.assertEqual(ovrtx_pkg.shared_cache_root({'ARS_KERNEL_CACHE_ROOT': '/k/warp'}), Path('/k', 'ovrtx-cache'))
        self.assertEqual(ovrtx_pkg.shared_cache_root({'ARS_ARTIFACT_ROOT': '/a'}), Path('/a', 'ovrtx-cache'))
        self.assertIsNone(ovrtx_pkg.shared_cache_root({}))
        self.assertEqual(ovrtx_pkg.driver_tuple('566.36'), (566, 36))

    def test_gpu_selector_and_nvidia_smi(self):
        """CUDA_VISIBLE_DEVICES may name GPUs by index or UUID (nvidia-smi -i takes both); on Windows nvidia-smi is
        often not on PATH but in System32 or NVSMI."""
        self.assertEqual(ovrtx_pkg.visible_gpu(0, {}), '0')
        self.assertEqual(ovrtx_pkg.visible_gpu(1, {'CUDA_VISIBLE_DEVICES': '3, 2'}), '2')
        uuid = 'GPU-6b1a2c3d-0000-1111-2222-333344445555'
        self.assertEqual(ovrtx_pkg.visible_gpu(0, {'CUDA_VISIBLE_DEVICES': uuid}), uuid)
        # OVRTX itself takes the CUDA ordinal, never the host index, whatever CUDA_VISIBLE_DEVICES remaps (an index
        # list or UUIDs): under CUDA_VISIBLE_DEVICES=2 OVRTX 0.6 offers only index 0 and refuses 2.
        for visible in ('3, 2', f'{uuid},GPU-00000000-1111-2222-3333-444455556666', ''):
            with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible):
                self.assertEqual((ovrtx_pkg.active_cuda_gpus(0), ovrtx_pkg.active_cuda_gpus(1)), ('0', '1'))
        with mock.patch('shutil.which', return_value=None), mock.patch.object(ovrtx_pkg.os, 'name', 'nt'), \
                mock.patch.object(Path, 'is_file', lambda self: str(self) == ovrtx_pkg.NVSMI_PATHS[1]):
            self.assertEqual(ovrtx_pkg.nvidia_smi(), ovrtx_pkg.NVSMI_PATHS[1])
        with mock.patch('shutil.which', return_value=None), mock.patch.object(ovrtx_pkg.os, 'name', 'posix'):
            self.assertIsNone(ovrtx_pkg.nvidia_smi())
        ovrtx_pkg.gpu_facts.cache_clear()
        done = SimpleNamespace(stdout='24564, 595.112.07\n')
        with mock.patch.object(ovrtx_pkg, 'nvidia_smi', return_value='smi'), \
                mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES=uuid), \
                mock.patch('subprocess.run', return_value=done) as run:
            self.assertEqual(ovrtx_pkg.gpu_facts(0), (24564 * 2**20, '595.112.07'))
            self.assertEqual(run.call_args.args[0][-2:], ['-i', uuid])
        ovrtx_pkg.gpu_facts.cache_clear()


HOLD = """
import sys, time
from ars.world.render.ovrtx import cache
slot = cache.acquire(sys.argv[1], 'k', {cache.SEED_ENV: sys.argv[3]} if sys.argv[3] else {},
                     number=None if sys.argv[2] == '-' else int(sys.argv[2]))
print(slot.path, slot.seeded_from, flush=True)
time.sleep(600)
"""


class ShaderCache(unittest.TestCase):
    """world.render.ovrtx.cache: one persistent slot per process, locked for the process's life, never moved."""

    def setUp(self):
        from ars.world.render.ovrtx import cache
        self.cache = cache
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        cache._reset_for_tests()
        self.addCleanup(cache._reset_for_tests)

    def fill(self, slot):
        (slot / 'DerivedDataCache' / 'app_instance_lock0').mkdir(parents=True)
        (slot / 'DerivedDataCache' / 'cachelru.dat').write_text('lru')
        (slot / 'ovrtx.log').write_text('old log')
        (slot / 'shadercache').mkdir()
        (slot / 'shadercache' / 'a.bin').write_text('shader')
        (slot.parent / f'{slot.name}.lock').touch()

    def hold(self, root, number='-', seed=''):
        """Another process holding a slot (the OS lock); returns (process, its slot path, seeded_from)."""
        import subprocess
        import sys
        child = subprocess.Popen([sys.executable, '-c', HOLD, str(root), str(number), str(seed)],
                                 stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (child.kill(), child.wait()))
        path, source = child.stdout.readline().split()
        return child, Path(path), source

    def test_two_renderers_in_one_process_share_its_slot(self):
        root = self.tmp / 'root'
        one = self.cache.acquire(root, 'k', {})
        two = self.cache.acquire(root, 'k', {})
        self.assertIs(one, two)  # OVRTX takes one cache_root_path per process
        self.assertEqual(one.path, root / 'k' / 'slot-0')
        self.assertFalse(one.log.is_relative_to(root))  # the log stays in the process's temp directory
        with self.assertLogs(self.cache.log, 'WARNING'):
            self.assertIs(self.cache.acquire(self.tmp / 'other', 'k2', {}), one)

    def test_the_slot_outlives_each_renderer(self):
        """A renderer's per-run directory going away never takes the process's cache with it (rootless too)."""
        run = self.tmp / 'run'
        run.mkdir()
        slot = self.cache.acquire(None, 'k', {})
        self.assertFalse(slot.path.is_relative_to(run))
        (slot.path / 'a.bin').write_text('1')
        import shutil
        shutil.rmtree(run)
        self.assertEqual(self.cache.acquire(None, 'k', {}).path, slot.path)
        self.assertTrue((slot.path / 'a.bin').is_file())

    def test_processes_take_their_own_slots_and_a_new_slot_is_seeded_once(self):
        root = self.tmp / 'root'
        self.fill(root / 'k' / 'slot-0')
        _, path, source = self.hold(root, number=1)  # slot-0 is free: slot-1 is seeded from it
        self.assertEqual((path, source), (root / 'k' / 'slot-1', str(root / 'k' / 'slot-0')))
        self.assertEqual((path / 'shadercache' / 'a.bin').read_text(), 'shader')
        names = sorted(p.name for p in path.rglob('*'))
        self.assertEqual(names, sorted(['DerivedDataCache', 'cachelru.dat', 'shadercache', 'a.bin']))  # no lock, no log
        mine = self.cache.acquire(root, 'k', {})
        self.assertEqual((mine.path, mine.seeded_from), (root / 'k' / 'slot-0', None))  # the first free slot
        _, third, source = self.hold(root)
        self.assertEqual((third, source), (root / 'k' / 'slot-2', 'None'))  # every populated slot busy: starts empty

    def test_a_killed_process_frees_its_slot(self):
        root = self.tmp / 'root'
        child, path, _ = self.hold(root)
        self.assertEqual(path, root / 'k' / 'slot-0')
        child.kill()
        child.wait()
        self.assertEqual(self.cache.acquire(root, 'k', {}).path, path)  # the OS dropped the lock: no sweep needed

    def test_prewarm_waits_for_slot_zero_and_fills_the_others(self):
        import subprocess
        import sys
        root = self.tmp / 'root'
        holder, _, _ = self.hold(root)
        prewarm = subprocess.Popen([sys.executable, '-c', HOLD, str(root), '0', ''], stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (prewarm.kill(), prewarm.wait()))
        with self.assertRaises(subprocess.TimeoutExpired):
            prewarm.wait(timeout=2)  # slot-0 is in use: prewarm waits, it never writes a slot another process uses
        holder.kill()
        holder.wait()
        self.assertEqual(Path(prewarm.stdout.readline().split()[0]), root / 'k' / 'slot-0')
        prewarm.kill()
        prewarm.wait()
        held = self.cache.acquire(root, 'k', {}, number=0)
        self.fill(held.path)
        self.assertEqual(self.cache.fill(root, 'k', 3), [str(root / 'k' / 'slot-1'), str(root / 'k' / 'slot-2')])
        for n in (1, 2):
            self.assertEqual((root / 'k' / f'slot-{n}' / 'shadercache' / 'a.bin').read_text(), 'shader')
            self.assertFalse((root / 'k' / f'slot-{n}' / 'ovrtx.log').exists())

    def test_read_only_seed_root(self):
        """The agent sandbox locks slots of its own root; a new one copies a free slot of the host's (SEED_ENV)."""
        host = self.tmp / 'host'
        self.fill(host / 'k' / 'slot-0')
        own = self.cache.acquire(self.tmp / 'own', 'k', {self.cache.SEED_ENV: str(host)})
        self.assertEqual((own.path, own.seeded_from), (self.tmp / 'own' / 'k' / 'slot-0', host / 'k' / 'slot-0'))
        self.assertEqual((own.path / 'shadercache' / 'a.bin').read_text(), 'shader')

    @unittest.skipUnless(hasattr(os, 'sched_getaffinity'), 'Linux gate affinity')
    def test_renderer_workers_inherit_lane_budget(self):
        from ars.world.render.ovrtx import renderer
        before = os.sched_getaffinity(0)
        backend = SimpleNamespace(Renderer=lambda config: os.sched_getaffinity(0))
        with mock.patch.dict(os.environ, ARS_OVRTX_THREADS='1'):
            workers = renderer.start_renderer(backend, None)
        self.assertEqual(os.sched_getaffinity(0), before)
        self.assertEqual(len(workers), 1)
        self.assertTrue(workers <= before)

    def test_few_compile_threads_only_when_memory_is_short(self):
        from ars.world.render.ovrtx import memory
        for free, offered, wanted in ((64, True, []), (14, True, ['--/plugins/carb.tasking.plugin/threadCount=4']), (14, False, None)):
            seen = []
            with self.subTest(free=free, offered=offered),                     mock.patch.object(memory, 'free_memory', lambda: free * 2**30),                     mock.patch.object(memory, '_apply', lambda ovrtx, text: seen.append(text) or offered):
                with self.assertLogs(memory.log) if free < 24 else self.assertNoLogs(memory.log):
                    self.assertEqual(memory.limit_compile_threads(None, self.tmp), bool(offered and wanted))
                if wanted is not None:
                    self.assertEqual(seen, wanted)
        (self.tmp / 'shadercache').mkdir()  # a later start: same threads, no line
        with mock.patch.object(memory, 'free_memory', lambda: 14 * 2**30),                 mock.patch.object(memory, '_apply', lambda ovrtx, text: True), self.assertNoLogs(memory.log):
            self.assertTrue(memory.limit_compile_threads(None, self.tmp))

    def test_an_ovrtx_without_the_setting_starts_as_before(self):
        from ars.world.render.ovrtx import memory
        (self.tmp / 'bin').mkdir()
        here = str(self.tmp / '__init__.py')
        self.assertFalse(memory._apply(SimpleNamespace(__version__='0.7.0', __file__=here), '--/a=1'))
        self.assertFalse(memory._apply(SimpleNamespace(__version__='0.6.0', __file__=here), '--/a=1'))  # no library
        (self.tmp / 'bin' / 'libovrtx-dynamic.so').write_bytes(b'')
        self.assertFalse(memory._apply(SimpleNamespace(__version__='0.6.0', __file__=here), '--/a=1'))  # not loadable

    def test_freed_memory_goes_back_after_the_first_step_and_during_it_when_short(self):
        from ars.world.render.ovrtx import memory
        calls, during = [], threading.Event()
        library = SimpleNamespace(malloc_trim=lambda pad: (calls.append(pad), during.set()))
        with mock.patch.object(memory.sys, 'platform', 'linux'), mock.patch.object(memory, 'TRIM_S', .001),                 mock.patch.object(memory.ctypes, 'CDLL', lambda name: library):
            with mock.patch.object(memory, 'free_memory', lambda: 64 * 2**30), memory.trimmed_compile():
                self.assertFalse(during.wait(.05))
            self.assertEqual(len(calls), 1)
            during.clear()
            with mock.patch.object(memory, 'free_memory', lambda: 14 * 2**30), memory.trimmed_compile():
                self.assertTrue(during.wait(30.))
            self.assertGreaterEqual(len(calls), 3)

    def test_a_failed_session_writes_nothing(self):
        """A renderer that fails to start, or closes, leaves the slot as it is and writes nowhere else."""
        from ars.world.render.contract import RendererStartError
        from ars.world.render.ovrtx import renderer
        root = self.tmp / 'root'
        slot = self.cache.acquire(root, 'k', {})
        (slot.path / 'a.bin').write_text('1')
        before = sorted(p.relative_to(root) for p in root.rglob('*'))
        failing = SimpleNamespace(Renderer=mock.Mock(side_effect=RuntimeError('Failed to create renderer: GPU lost')))
        config = SimpleNamespace(cache_root_path=str(slot.path))
        with self.assertRaisesRegex(RendererStartError, 'OVRTX_START_FAILED'):
            renderer.start_renderer(failing, config)
        session = object.__new__(renderer._Session)
        session.closed, session.binding, session.rtx, session.cache = False, None, None, slot
        session.close()
        self.assertEqual(sorted(p.relative_to(root) for p in root.rglob('*')), before)
        self.assertIs(self.cache.acquire(root, 'k', {}), slot)

    def test_a_cache_path_error_is_never_a_fallback(self):
        from ars.world.render.contract import RendererStartError
        from ars.world.render.ovrtx import renderer
        failing = SimpleNamespace(Renderer=mock.Mock(side_effect=RuntimeError(
            'Failed to create renderer: OVRTX_CONFIG_CACHE_ROOT_PATH must match the first renderer')))
        with self.assertRaisesRegex(RuntimeError, 'OVRTX_CACHE_CONFIG') as caught:
            renderer.start_renderer(failing, SimpleNamespace(cache_root_path='/c/k/slot-0'))
        self.assertNotIsInstance(caught.exception, RendererStartError)
        # OVRTX appends its config (with cache_root_path) to every start error: a bad GPU index still falls back.
        failing = SimpleNamespace(Renderer=mock.Mock(side_effect=RuntimeError(
            "Failed to create renderer: Failed to initialize renderer.\nconfig: RendererConfig(active_cuda_gpus='2', "
            "cache_root_path='/c/k/slot-0')")))
        with self.assertRaisesRegex(RendererStartError, 'OVRTX_START_FAILED'):
            renderer.start_renderer(failing, SimpleNamespace(cache_root_path='/c/k/slot-0'))

    def test_renderer_takes_the_slot_through_shader_cache(self):
        with mock.patch.object(ovrtx_pkg, 'gpu_facts', return_value=(None, '581.42')):
            slot = ovrtx_pkg.shader_cache('0.6', environ={ovrtx_pkg.CACHE_ENV: str(self.tmp / 'c')})
        self.assertEqual(slot.path, self.tmp / 'c' / 'ovrtx-0.6-driver-581.42' / 'slot-0')


class Choice(unittest.TestCase):
    """The one default-renderer rule (registry.host_choice / choose) and the prompt line it fills."""
    GB = 10**9

    def host(self, environ=None, **kw):
        from ars.world.render.registry import host_choice
        kw.setdefault('installed', True)
        kw.setdefault('vram', 48 * self.GB)
        kw.setdefault('driver', '595.112.07')
        return host_choice(environ or {}, **kw)

    def test_host_rule(self):
        full = self.host()
        self.assertEqual((full.still, full.check, full.final, full.note), ('ovrtx_fast', 'ovrtx_reference', 'ovrtx', ''))
        self.assertEqual(full.line(), '`auto` = `ovrtx_fast` (stills and videos), `check` = `ovrtx_reference` (lighting '
                                      'and look checks); the render summary `renderer_choice` names the one used.')
        small = self.host(vram=8 * self.GB)
        self.assertEqual((small.still, small.check, small.final), ('ovrtx_fast', 'ovrtx_reference', 'ovrtx_small'))
        self.assertIn('small final video', small.note)
        old = self.host(vram=6.4 * self.GB, driver='566.36')
        self.assertEqual((old.still, old.check, old.final), ('ovrtx_fast', 'ovrtx_fast', 'ovrtx_small'))
        self.assertIn('OptiX', old.note)
        for environ, kw, why in (({}, dict(installed=False), 'not installed'), ({}, dict(vram=4 * self.GB), 'needs 6'),
                                 ({ovrtx_pkg.SWITCH_ENV: '0'}, {}, 'OVRTX off'),
                                 ({'ARS_RENDERER_PREFERENCE': 'nyx'}, {}, 'PREFERENCE=nyx')):
            nyx = self.host(environ, **kw)
            self.assertEqual((nyx.still, nyx.check, nyx.final), ('nyx_fast', 'nyx_reference', 'nyx'), why)
            self.assertIn(why, nyx.note)
            self.assertIn(nyx.note, nyx.line())
        self.assertEqual(self.host({'ARS_RENDERER_PREFERENCE': 'ovrtx'}).still, 'ovrtx_fast')
        # ARS_RENDERER_PREFERENCE=ovrtx: OVRTX also below the VRAM minimum (host rule and the spec's availability).
        prefer = {'ARS_RENDERER_PREFERENCE': 'ovrtx'}
        self.assertEqual(self.host(prefer, vram=4 * self.GB).still, 'ovrtx_fast')
        self.assertEqual(ovrtx_pkg.min_vram_gb(prefer), 0)
        self.assertIsNone(ovrtx_pkg.vram_issue(SimpleNamespace(total_memory=4 * self.GB), prefer))
        self.assertEqual(self.host(prefer, installed=False).still, 'nyx_fast')
        with self.assertRaises(ValueError):
            self.host({'ARS_RENDERER_PREFERENCE': 'rtx'})

    def test_scene_rule_falls_back_to_nyx(self):
        from ars.world.render import registry as reg

        def spec(reason):
            return SimpleNamespace(availability=lambda execution: reason)

        def execution():
            device = SimpleNamespace(is_cuda=True, ordinal=0, total_memory=48 * self.GB)
            return SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0, device=device))
        ok = dict(ovrtx_fast=spec(None), ovrtx_reference=spec(None), nyx_fast=spec(None), nyx_reference=spec(None))
        with mock.patch.object(reg, 'host_choice', return_value=self.host()) as host:
            self.assertEqual(reg.choose(execution(), registry=ok), ('ovrtx_fast', ''))
            self.assertEqual(reg.choose(execution(), 'check', registry=ok, device='cuda:1'), ('ovrtx_reference', ''))
            self.assertEqual(host.call_args.kwargs, dict(ordinal=1))
            for reason in ('STAINS_UNSUPPORTED: x', 'SINGLE_WORLD: x'):
                renderer, note = reg.choose(execution(), registry=dict(ok, ovrtx_fast=spec(reason)))
                self.assertEqual(renderer, 'nyx_fast')
                self.assertIn(reason, note)
            with self.assertRaises(ValueError):
                reg.choose(execution(), registry=dict(ok, ovrtx_fast=spec('X'), nyx_fast=spec('NYX_UNAVAILABLE')))

    def test_cpu_device_draws_with_newton_warp(self):
        """`auto` on a CPU device: the one renderer that draws there; `check` stays ray traced and says why it cannot."""
        from ars.world.render import registry as reg
        execution = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0, device=SimpleNamespace(is_cuda=False)))
        specs = {name: SimpleNamespace(availability=lambda execution: 'CUDA_REQUIRED')
                 for name in ('ovrtx_fast', 'ovrtx_reference', 'nyx_fast', 'nyx_reference')}
        with mock.patch.object(reg, 'host_choice', return_value=self.host()):
            renderer, note = reg.choose(execution, registry=specs, device='cpu')
            self.assertEqual(renderer, 'newton_warp')
            self.assertIn('CUDA_REQUIRED', note)
            with self.assertRaisesRegex(ValueError, 'CUDA_REQUIRED'):
                reg.choose(execution, 'check', registry=specs, device='cpu')

    def test_purposes(self):
        from ars.world.render import registry as reg
        self.assertEqual(reg.PURPOSES, {'auto': 'still', 'check': 'check'})
        self.assertEqual({p: reg.NYX[reg.PURPOSES[p]] for p in reg.PURPOSES}, {'auto': 'nyx_fast', 'check': 'nyx_reference'})

    def test_runtime_start_failure_falls_back_to_nyx(self):
        """`auto`/`check`: an OVRTX that cannot start (import, native library, construction) is redone with Nyx and
        recorded; a named renderer reports the failure."""
        from ars.app.runtime.media import recording
        from ars.world.render.contract import RendererStartError
        calls = []

        def render(source, out, renderer='auto', fallback=None, **settings):
            calls.append((renderer, fallback))
            if renderer in ('auto', 'check', 'ovrtx_fast'):
                raise RendererStartError('OVRTX_START_FAILED: OSError: libovrtx-dynamic.so: cannot open shared object')
            return dict(renderer=renderer, renderer_choice=fallback)
        with mock.patch.object(recording, '_render_recording', render):
            for purpose, nyx in (('auto', 'nyx_fast'), ('check', 'nyx_reference')):
                calls.clear()
                result = recording.render_recording(None, 'o.mp4', renderer=purpose, scene='s.json')
                self.assertEqual(result['renderer'], nyx)
                self.assertEqual(result['renderer_choice']['requested'], purpose)
                self.assertIn('OVRTX_START_FAILED', result['renderer_choice']['note'])
                self.assertEqual([c[0] for c in calls], [purpose, nyx])
            with self.assertRaises(RendererStartError):
                recording.render_recording(None, 'o.mp4', renderer='ovrtx_fast', scene='s.json')

    def test_spec_create_reports_a_broken_install(self):
        from ars.world.render.contract import RendererStartError
        from ars.world.render.registry import renderers
        spec = renderers({ovrtx_pkg.SWITCH_ENV: '1'})['ovrtx_fast']
        with mock.patch.dict('sys.modules', {'ars.world.render.ovrtx.renderer': None}):
            with self.assertRaisesRegex(RendererStartError, 'OVRTX_START_FAILED'):
                spec.create(SCENE, None)

    def test_prewarm_covers_the_tools_renderers(self):
        from ars.app.runtime.prewarm import OVRTX_PROFILES, ovrtx_passes
        profiles = list(OVRTX_PROFILES)
        self.assertEqual(profiles, ['plain', 'glass', 'textured_hdri'])
        self.assertEqual(ovrtx_passes(self.host()), [(r, n) for r in ('ovrtx_fast', 'ovrtx_reference') for n in profiles])
        old = self.host(vram=6.4 * self.GB, driver='566.36')  # no OptiX denoiser: check is ovrtx_fast, no path tracer
        self.assertEqual(ovrtx_passes(old), [('ovrtx_fast', n) for n in profiles])
        self.assertEqual(ovrtx_passes(self.host(installed=False)), [])

    def test_prewarm_honours_the_kernel_cache_root(self):
        from ars.front.cli import dev
        args = SimpleNamespace(action='prewarm', ovrtx=True, repo=Path('r'), device=['cuda:1'], kernel_cache_root=Path('k'),
                               ovrtx_slots=3)
        with mock.patch('ars.app.runtime.prewarm.prewarm_ovrtx', return_value='done') as run:
            self.assertEqual(dev.dispatch(args), 'done')
        run.assert_called_once_with(Path('r'), device='cuda:1', kernel_root=Path('k'), slots=3)

    def test_failed_prewarm_exits_non_zero(self):
        from ars.front.cli import main
        for status, code in (('FAIL', 1), ('PASS', 0), ('SKIPPED', 0)):
            with self.subTest(status), mock.patch('ars.front.cli.dev.dispatch', return_value=dict(status=status)), \
                    mock.patch('builtins.print'):
                self.assertEqual(main.main(['dev', 'prewarm', '--ovrtx', '--repo', 'r']), code)

    def test_check_is_ray_traced_evidence(self):
        from ars.base.contracts.render.optical import ray_traced
        self.assertTrue(ray_traced('check') and ray_traced('auto'))

    def test_scene_issues(self):
        from ars.world.render.registry import _ovrtx_scene_issue
        wiping = SimpleNamespace(effects=[SimpleNamespace(info=SimpleNamespace(render_channel='stains'), render=dict)])
        self.assertIn('STAINS', _ovrtx_scene_issue(wiping))
        looks = SimpleNamespace(effects=[], config=SimpleNamespace(behavior=SimpleNamespace(look={'open': 'a'})))
        self.assertIsNone(_ovrtx_scene_issue(looks))  # drawn by ovrtx.renderer._Session.set_look
        self.assertIsNone(_ovrtx_scene_issue(SimpleNamespace(effects=[])))


class RegistryOptions(unittest.TestCase):
    def test_opt_in_spec_and_reasons(self):
        from ars.world.render.registry import renderers
        registry = renderers({ovrtx_pkg.SWITCH_ENV: '1'})
        self.assertEqual(list(registry)[-2:], ['ovrtx_fast', 'ovrtx_reference'])
        for name, spp in (('ovrtx_fast', 1), ('ovrtx_reference', 64)):
            options = {o.name: o for o in registry[name].options}
            self.assertEqual(list(options), ['spp', 'denoise', 'passes', 'sky_dome'])
            self.assertEqual(options['spp'].default, spp)
        spec = registry['ovrtx_fast']
        # Off-centre principal points are drawn exactly; fx != fy is drawn with fy = fx (noted), not rejected.
        self.assertIsNone(spec.view_issue(dict(width=64, height=48, intrinsics=dict(fx=60., fy=50., cx=10., cy=40.))))
        with mock.patch.object(ovrtx_pkg, 'missing_modules', return_value=['ovrtx']):
            self.assertEqual(spec.availability(SCENE), 'OVRTX_UNAVAILABLE')
        multi = SimpleNamespace(model=SimpleNamespace(world_count=2, particle_count=0))
        with mock.patch.object(ovrtx_pkg, 'missing_modules', return_value=[]):
            self.assertEqual(spec.availability(multi), 'MULTI_WORLD_UNSUPPORTED')
            cpu = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0, device=SimpleNamespace(is_cuda=False)))
            self.assertEqual(spec.availability(cpu), 'CUDA_REQUIRED')
            small = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=0,
                                                          device=SimpleNamespace(is_cuda=True, total_memory=6 * 10**9)))
            self.assertIsNone(ovrtx_pkg.vram_issue(small.model.device))
            with mock.patch.dict(os.environ, ARS_OVRTX_MIN_VRAM_GB='8'):
                self.assertIn('OVRTX_VRAM_INSUFFICIENT', spec.availability(small))
            self.assertIsNone(ovrtx_pkg.vram_issue(SimpleNamespace(total_memory=16 * 10**9)))

    def test_missing_modules_reports_names(self):
        environ = {ovrtx_pkg.SIDECAR_ENV: 'none'}  # this host's sidecar would be looked into
        with mock.patch('importlib.util.find_spec', return_value=None), mock.patch.dict(os.environ, environ):
            self.assertEqual(ovrtx_pkg.missing_modules(), list(ovrtx_pkg.REQUIRED_MODULES))


class Film(unittest.TestCase):
    def test_centred_intrinsics_have_no_offset(self):
        back = film.film_back(640, 480, dict(fx=500., fy=500., cx=319.5, cy=239.5))
        self.assertAlmostEqual(back['horizontalApertureOffset'], 0.)
        self.assertAlmostEqual(back['verticalApertureOffset'], 0.)
        fov = 2. * math.atan(back['verticalAperture'] / (2. * back['focalLength']))
        self.assertAlmostEqual(fov, vertical_fov(480, 500.))
        self.assertAlmostEqual(back['horizontalAperture'] / back['verticalAperture'], 640 / 480)

    def test_camera_matrix_rows(self):
        world = look_at((1., 2., 3.), (0., 0., 0.))
        m = poses.usd_camera_matrix(world)
        np.testing.assert_allclose(m[2, :3], -world[:3, 2])   # USD looks along local -Z
        np.testing.assert_allclose(m[1, :3], -world[:3, 1])   # +Y up
        np.testing.assert_allclose(m[3, :3], (1., 2., 3.))

    @unittest.skipUnless(HAS_PXR, 'usd-core (pxr) not installed')
    def test_usd_camera_projects_like_k(self):
        from pxr import Gf, UsdGeom
        from ars.world.render.ovrtx.stage import CameraPrim, author, camera_path
        world = look_at((1.5, -2., 1.2), (0.1, 0.2, 0.3))
        points = np.array([[0.1, 0.2, 0.3], [0.5, -0.2, 0.0], [-0.3, 0.4, 0.8], [0.0, 0.0, 0.0]])
        square = dict(fx=610., fy=610., cx=270.25, cy=301.75)  # principal point off centre
        anisotropic = dict(fx=610., fy=540., cx=270.25, cy=301.75)
        self.assertTrue(film.square_pixels(square))
        self.assertFalse(film.square_pixels(anisotropic))
        # RTX renders square pixels: an fx != fy camera is drawn with fy = fx (cx, cy kept).
        for k, expected in ((square, square), (anisotropic, dict(anisotropic, fy=anisotropic['fx']))):
            stage, _ = author([], [], [], None, [CameraPrim(640, 480, k, world)])
            cam = UsdGeom.Camera(stage.GetPrimAtPath(camera_path(0))).GetCamera()
            frustum = cam.frustum
            view, proj = frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix()
            got = []
            for p in points:
                ndc = proj.Transform(view.Transform(Gf.Vec3d(*p)))
                # NDC [-1, 1] -> pixel coordinates with pixel centres at integers.
                got.append(((ndc[0] + 1.) * .5 * 640 - .5, (1. - ndc[1]) * .5 * 480 - .5))
            np.testing.assert_allclose(np.array(got), pinhole(points, expected, world), atol=1e-6)


class Display(unittest.TestCase):
    def test_exposure_matches_nyx_default(self):
        self.assertAlmostEqual(looks.exposure(0.), 1. / 1.44)
        self.assertAlmostEqual(looks.exposure(1.), 2. / 1.44)

    def test_off_is_srgb_of_exposed_radiance(self):
        hdr = np.array([[[0., 0., 0., 1.], [1.44, 1.44, 1.44, 1.], [1.44 * .214041, 0., 10., 1.]]], dtype=np.float32)
        rgb = looks.display(hdr, 'Off', hdr_per_nit=1.)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb[0, 0].tolist(), [0, 0, 0])
        self.assertEqual(rgb[0, 1].tolist(), [255, 255, 255])
        self.assertLessEqual(abs(int(rgb[0, 2, 0]) - 128), 1)  # linear 0.214 -> sRGB 0.5
        self.assertEqual(rgb[0, 2, 1:].tolist(), [0, 255])     # clipped above 1

    def test_tone_mappers_are_monotonic_and_bounded(self):
        ramp = np.linspace(0., 50., 256, dtype=np.float32)[None, :, None].repeat(3, axis=2)
        for name in looks.TONE:
            grey = looks.display(ramp, name, hdr_per_nit=1.)[0, :, 0].astype(int)
            self.assertTrue(np.all(np.diff(grey) >= 0), name)
            self.assertLessEqual(grey.max(), 255)
        x = np.array([[.3, .2, .1]])
        np.testing.assert_allclose(looks.TONE['Neutral'](x), x - .04)  # below the knee only the toe offset applies

    def test_device_display_matches_host_display(self):
        try:
            import warp as wp
            wp.init()
            cuda = wp.is_cuda_available()
        except Exception:  # noqa: BLE001
            cuda = False
        if not cuda:
            self.skipTest('needs Warp with a CUDA device')
        rng = np.random.default_rng(3)
        hdr = np.concatenate([rng.exponential(1.5, (24, 32, 3)), np.ones((24, 32, 1))], axis=2).astype(np.float16)
        hdr[0, 0, 0], hdr[0, 1, 1] = np.nan, np.inf
        for name in looks.TONE:
            for ev in (0., 1.5):
                host = looks.display(hdr, name, ev).astype(int)
                device = looks.display_device(wp.array(hdr, dtype=wp.float16, device='cuda:0'), name, ev).numpy().astype(int)
                self.assertEqual(device.shape, host.shape)
                self.assertLessEqual(int(np.abs(device - host).max()), 1, (name, ev))

    def test_view_settings(self):
        from ars.base.contracts.render.appearance import APPEARANCE_SCHEMA, validate_appearance
        self.assertEqual(looks.view_settings(None), ('Neutral', 0.))
        with tempfile.TemporaryDirectory() as folder:
            hdr = Path(folder) / 'sky.hdr'
            hdr.write_bytes(b'')
            for raw, expected in ((dict(schema=APPEARANCE_SCHEMA, environment=dict(hdr=str(hdr)), view=dict(tone_mapper='Neutral')),
                                   ('Neutral', 0.)),
                                  (dict(schema=APPEARANCE_SCHEMA, environment=dict(hdr=str(hdr))), ('Neutral', 0.)),
                                  (dict(schema=APPEARANCE_SCHEMA), ('Neutral', 0.)),
                                  (dict(schema=APPEARANCE_SCHEMA, view=dict(tone_mapper='Off', exposure_ev=1.5)), ('Off', 1.5))):
                self.assertEqual(looks.view_settings(validate_appearance(raw)), expected)


class SkyDomeOption(unittest.TestCase):
    def test_renderer_option_default_on(self):
        from ars.world.render.registry import renderers
        for name in ('ovrtx_fast', 'ovrtx_reference'):
            spec = renderers({ovrtx_pkg.SWITCH_ENV: '1'})[name]
            option = {o.name: o for o in spec.options}['sky_dome']
            self.assertEqual((option.kind, option.default), ('bool', True))
            self.assertIs(spec.resolve_options({})['sky_dome'], True)
            self.assertIs(spec.resolve_options(dict(sky_dome=False))['sky_dome'], False)
            for bad in (1, 'false', None):
                self.assertEqual(spec.resolve_options(dict(sky_dome=bad)), 'OPTION_INVALID')

    def test_option_reaches_the_stage_and_rebuilds(self):
        from ars.world.render.ovrtx import renderer
        built = []

        class Session:
            def __init__(self, *args, **kwargs):
                built.append(kwargs['sky_dome'])
                self.notes = {}

            def write(self, *args):
                pass

            def step(self, *args, **kwargs):
                return [dict(rgb=None)]

            def close(self):
                pass

        execution = SimpleNamespace(model=SimpleNamespace(device=None))
        with mock.patch.object(renderer, 'render_scene', return_value=SimpleNamespace(visual_shapes=list, ribbons=())), mock.patch.object(renderer, '_Session', Session):
            backend = renderer.OvrtxStreamRenderer(execution, None)
            view = dict(width=8, height=8, intrinsics=dict(fx=8., fy=8., cx=3.5, cy=3.5), world_from_optical=np.eye(4).tolist())
            for sky_dome in (None, True, False, False):
                options = dict(spp=1, denoise=True) if sky_dome is None else dict(spp=1, denoise=True, sky_dome=sky_dome)
                backend.capture(None, dict(view, options=options))
        self.assertEqual(built, [True, False])  # the default is on; a change rebuilds, a repeat does not

    def test_appearance_contract_has_no_renderer_options(self):
        from ars.base.contracts.render.appearance import APPEARANCE_SCHEMA, validate_appearance
        self.assertNotIn('ovrtx', validate_appearance(dict(schema=APPEARANCE_SCHEMA)))
        with self.assertRaises(ValueError):
            validate_appearance(dict(schema=APPEARANCE_SCHEMA, ovrtx=dict(sky_dome=False)))


class Materials(unittest.TestCase):
    def test_rules(self):
        from ars.base.contracts.render.appearance import APPEARANCE_SCHEMA, validate_appearance
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 't.png').write_bytes(b'')
            profile = validate_appearance(dict(schema=APPEARANCE_SCHEMA, materials=[dict(
                shapes='*/cabinet*', base_color=[.1, .2, .3], roughness=.3, emission_color=[1., 0., 0.],
                emission_strength=2. / looks.LM_PER_W,
                base_color_texture=dict(path='t.png', projection='planar_xy', size=[1., 1.]))]), folder)
        m = looks.effective(profile, 'a/cabinet/body', (1., 1., 1.))
        self.assertEqual(tuple(m['base_color']), (.1, .2, .3))
        self.assertEqual(m['roughness'], .3)
        self.assertAlmostEqual(m['emission_color'][0] * m['emission_strength'] * looks.LM_PER_W, 2.)
        self.assertEqual(m['base_color_texture']['projection'], 'planar_xy')
        self.assertNotIn('shapes', m)
        self.assertEqual(looks.effective(profile, 'a/table/top', (.5, .5, .5))['base_color'], (.5, .5, .5))

    def test_defaults_and_mesh_texture(self):
        m = looks.effective(None, 'x', (.5, .5, .5), dict(base_color_texture=dict(path='/m.png', projection='mesh')))
        self.assertEqual((m['roughness'], m['metallic']), (.6, 0.))
        self.assertEqual(m['base_color'], (1., 1., 1.))
        self.assertEqual(m['base_color_texture']['path'], '/m.png')

    def test_mesh_material_uses_the_mesh_texture_only(self):
        from ars.world.render.ovrtx.renderer import mesh_material
        with tempfile.TemporaryDirectory() as folder:
            png = Path(folder) / 'albedo.png'
            png.write_bytes(b'not decoded here')
            source = SimpleNamespace(vertices=np.zeros((3, 3)), uvs=np.zeros((3, 2)), texture=str(png), roughness=0.,
                                     metallic=1.)
            meshes = [source]
            mesh = mesh_material(meshes, SimpleNamespace(index=0, type='MESH', material=None))
            # Newton's OBJ/MTL roughness and metallic are heuristics, not authored PBR values (as Nyx).
            self.assertEqual(mesh, {'base_color_texture': dict(path=str(png.resolve()), projection='mesh', texcoord=0)})
            source.uvs = None
            self.assertEqual(mesh_material(meshes, SimpleNamespace(index=0, type='MESH', material=None)), {})
            self.assertEqual(mesh_material(meshes, SimpleNamespace(index=0, type='BOX', material=None)), {})

    def test_glass_routes(self):
        glass = dict(base_color=(1., 1., 1.), transmission=1., ior=1.45, roughness=0., metallic=0.)
        self.assertEqual(route(glass, 'preview'), 'preview')
        self.assertEqual(route(glass, 'omniglass'), 'omniglass')
        self.assertEqual(route(dict(glass, transmission=0.), 'omniglass'), 'preview')
        self.assertEqual(route(dict(glass, transmission=0., clearcoat=1.), 'openpbr'), 'openpbr')
        with self.assertRaises(ValueError):
            route(glass, 'nope')

    def test_uv_transform_matches_gltf(self):
        t = dict(offset=(.2, -.1), scale=(2., .5), rotation_deg=30.)
        (sx, sy), degrees, (tx, ty) = gltf_uv_transform(t)
        r = math.radians(degrees)
        uv = np.array([[0., 0.], [1., 0.], [.3, .7], [1., 1.]])
        usd = (uv * [sx, sy]) @ np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]]) + [tx, ty]
        # Reference: flip v to glTF, apply offset + R(scale * uv) with glTF's rotation, flip back.
        c, s = math.cos(math.radians(30.)), math.sin(math.radians(30.))
        g = np.c_[uv[:, 0], 1. - uv[:, 1]] * [2., .5]
        g = np.c_[c * g[:, 0] + s * g[:, 1], -s * g[:, 0] + c * g[:, 1]] + [.2, -.1]
        np.testing.assert_allclose(usd, np.c_[g[:, 0], 1. - g[:, 1]], atol=1e-12)
        from ars.base.contracts.render.appearance import uv_transform
        (a, b, e), (d, f, h) = uv_transform(t)
        np.testing.assert_allclose(usd, uv @ np.array([[a, d], [b, f]]) + [e, h], atol=1e-12)


@unittest.skipUnless(HAS_PXR, 'usd-core (pxr) not installed')
class Stage(unittest.TestCase):
    def build(self, materials, glass='preview', lights=(), environment=None, mode='realtime', sky_dome=True):
        from ars.world.render.ovrtx.stage import CameraPrim, MeshPrim, author
        quad = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        meshes = [MeshPrim(f'shape_{i}', quad, np.array([[0, 1, 2], [0, 2, 3]]), i, uvs=quad[:, :2])
                  for i in range(len(materials))]
        cameras = [CameraPrim(64, 48, dict(fx=50., fy=50., cx=31.5, cy=23.5), look_at((0., -2., 1.), (0., 0., 0.))),
                   CameraPrim(32, 32, dict(fx=40., fy=40., cx=15.5, cy=15.5), look_at((2., 0., 1.), (0., 0., 0.)), ldr=True)]
        return author(meshes, materials, list(lights), environment, cameras, spp=4, denoise=True, mode=mode, glass=glass,
                      sky_dome=sky_dome)

    def shader(self, stage, path):
        from pxr import UsdShade
        return UsdShade.Shader(stage.GetPrimAtPath(path))

    def test_layout_products_and_settings(self):
        from pxr import UsdGeom
        from ars.world.render.ovrtx.stage import SETTINGS, product_path
        stage, _ = self.build([dict(looks.DEFAULTS, base_color=(.8, .1, .1))])
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        mesh = stage.GetPrimAtPath('/World/Shapes/shape_0')
        self.assertTrue(mesh.IsA(UsdGeom.Mesh))
        self.assertEqual(list(mesh.GetAttribute('faceVertexIndices').Get()), [0, 1, 2, 0, 2, 3])
        p0, p1 = stage.GetPrimAtPath(product_path(0)), stage.GetPrimAtPath(product_path(1))
        self.assertEqual([str(t) for t in p0.GetRelationship('orderedVars').GetTargets()],
                         ['/Render/Vars/HdrColor', '/Render/Vars/DistanceToImagePlaneSD'])
        self.assertEqual(len(p1.GetRelationship('orderedVars').GetTargets()), 3)
        self.assertEqual(tuple(p1.GetAttribute('resolution').Get()), (32, 32))
        self.assertEqual(p0.GetAttribute('omni:rtx:rendermode').Get(), 'RealTimePathTracing')
        self.assertEqual(p0.GetAttribute('omni:rtx:rtpt:spp').Get(), 4)
        self.assertEqual(p0.GetAttribute('omni:rtx:post:aa:op').Get(), 'dlss')  # denoise: DLSS Ray Reconstruction
        self.assertFalse(p0.GetAttribute('omni:rtx:pt:samplesPerPixel'))
        traced_stage, _ = self.build([dict(looks.DEFAULTS, base_color=(.8, .1, .1))], mode='pathtracing')
        traced = traced_stage.GetPrimAtPath(product_path(0))
        self.assertEqual(traced.GetAttribute('omni:rtx:rendermode').Get(), 'PathTracing')
        self.assertEqual(traced.GetAttribute('omni:rtx:pt:samplesPerPixel').Get(), 4)
        self.assertEqual(traced.GetAttribute('omni:rtx:pt:samplesPerIteration').Get(), 4)  # all samples in one step
        self.assertTrue(traced.GetAttribute('omni:rtx:pt:denoising:enabled').Get())
        self.assertFalse(traced.GetAttribute('omni:rtx:rtpt:spp'))
        from ars.world.render.ovrtx.stage import rtx_settings
        rows = {name: value for name, _, value in rtx_settings(spp=2, denoise=False)}
        self.assertEqual(rows['omni:rtx:post:aa:op'], 'none')
        with self.assertRaises(ValueError):
            rtx_settings(spp=1, denoise=False, mode='raster')
        self.assertEqual(tuple(p0.GetAttribute('omni:rtx:rt:ambientLight:color').Get()), (0., 0., 0.))
        self.assertFalse(p0.GetAttribute('omni:rtx:rt:fractionalOpacity'))
        self.assertEqual(len(stage.GetPrimAtPath(SETTINGS).GetRelationship('products').GetTargets()), 2)
        self.assertIn('OmniRtxSettingsPtAdvancedAPI_1', p0.GetMetadata('apiSchemas').GetAddedOrExplicitItems())

    def test_textured_pbr_material(self):
        m = dict(looks.DEFAULTS, base_color=(.5, .5, 1.), roughness=.7, metallic=.25, normal_scale=.5,
                 emission_color=(1., .5, 0.), emission_strength=.01,
                 base_color_texture=dict(path='/tex/base.png', projection='mesh', transform=dict(scale=(2., 2.))),
                 orm_texture=dict(path='/tex/orm.png', projection='mesh'),
                 normal_texture=dict(path='/tex/normal.png', projection='mesh'))
        stage, notes = self.build([m])
        base = self.shader(stage, '/World/Looks/m_0/base_color')
        self.assertEqual(base.GetInput('sourceColorSpace').Get(), 'sRGB')
        np.testing.assert_allclose(tuple(base.GetInput('scale').Get()), (.5, .5, 1., 1.))
        orm = self.shader(stage, '/World/Looks/m_0/orm')
        self.assertEqual(orm.GetInput('sourceColorSpace').Get(), 'raw')
        np.testing.assert_allclose(tuple(orm.GetInput('scale').Get()), (1., .7, .25, 1.), rtol=1e-6)
        surface = self.shader(stage, '/World/Looks/m_0/surface')
        source = surface.GetInput('roughness').GetConnectedSources()[0][0]
        self.assertEqual((str(source.source.GetPath()), source.sourceName), ('/World/Looks/m_0/orm', 'g'))
        self.assertEqual(surface.GetInput('metallic').GetConnectedSources()[0][0].sourceName, 'b')
        normal = self.shader(stage, '/World/Looks/m_0/normal')
        np.testing.assert_allclose(tuple(normal.GetInput('scale').Get()), (1., 1., 2., 1.))
        np.testing.assert_allclose(tuple(normal.GetInput('bias').Get()), (-.5, -.5, -1., 0.))
        self.assertEqual(self.shader(stage, '/World/Looks/m_0/st_transform').GetIdAttr().Get(), 'UsdTransform2d')
        np.testing.assert_allclose(surface.GetInput('emissiveColor').Get(), (6.83, 3.415, 0.), rtol=1e-6)
        self.assertEqual(notes, {})

    def test_transmission_routes(self):
        glass = dict(looks.DEFAULTS, base_color=(.9, 1., .9), transmission=1., ior=1.33, roughness=0.)
        stage, notes = self.build([glass])
        surface = self.shader(stage, '/World/Looks/m_0/surface')
        self.assertEqual(surface.GetInput('opacity').Get(), 0.)
        self.assertAlmostEqual(surface.GetInput('ior').Get(), 1.33, places=6)
        self.assertIn('transmission', notes)
        self.assertTrue(stage.GetPrimAtPath('/Render/OmniverseKit/HydraTextures/product_0')
                        .GetAttribute('omni:rtx:rt:fractionalOpacity').Get())
        stage, _ = self.build([glass], glass='omniglass')
        mdl = self.shader(stage, '/World/Looks/m_0/OmniGlass')
        self.assertEqual(mdl.GetSourceAssetSubIdentifier('mdl'), 'OmniGlass')
        self.assertAlmostEqual(mdl.GetInput('glass_ior').Get(), 1.33, places=6)
        self.assertTrue(mdl.GetInput('thin_walled').Get())
        stage, _ = self.build([glass], glass='openpbr')
        pbr = self.shader(stage, '/World/Looks/m_0/open_pbr')
        self.assertEqual(pbr.GetIdAttr().Get(), 'ND_open_pbr_surface_surfaceshader')
        self.assertEqual(pbr.GetInput('transmission_weight').Get(), 1.)

    def test_glass_bounce_budget_in_both_modes(self):
        from ars.world.render.ovrtx.stage import GLASS_BOUNCES, product_path
        self.assertGreaterEqual(GLASS_BOUNCES, 4)  # hollow glass: four interfaces before the first diffuse hit
        for mode in ('realtime', 'pathtracing'):
            stage, _ = self.build([dict(looks.DEFAULTS, base_color=(.8, .8, .8))], mode=mode)
            product = stage.GetPrimAtPath(product_path(0))
            for name in ('omni:rtx:rtpt:extraSpecularAndTransmissiveBounces',
                         'omni:rtx:pt:limits:extraSpecularAndTransmissiveBounces'):
                self.assertEqual(product.GetAttribute(name).Get(), GLASS_BOUNCES, (mode, name))

    def test_glass_normals_smoothed_across_hard_edges_are_noted(self):
        from ars.world.render.ovrtx.stage import CameraPrim, MeshPrim, author, normal_lean
        # Open-top cup: wall + bottom disc; a shared rim vertex per segment around the base corner.
        k = 24
        a = np.linspace(0., 2. * np.pi, k, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)]
        points = np.r_[np.c_[ring, np.zeros(k)], np.c_[ring, np.ones(k)], [[0., 0., 0.]]]
        wall = [(i, (i + 1) % k, k + i) for i in range(k)] + [((i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
        bottom = [(2 * k, (i + 1) % k, i) for i in range(k)]
        faces = np.array(wall + bottom)
        fn = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        smooth = np.zeros_like(points)
        np.add.at(smooth, faces.reshape(-1), np.repeat(fn, 3, axis=0))  # area-weighted average over every shared vertex
        smooth /= np.linalg.norm(smooth, axis=1, keepdims=True)
        split = points[faces.reshape(-1)]  # crease-split: every corner its own vertex
        split_normals = np.repeat(fn / np.linalg.norm(fn, axis=1, keepdims=True), 3, axis=0)
        self.assertGreater(normal_lean(points, faces, smooth), 30.)
        self.assertLess(normal_lean(split, np.arange(len(split)).reshape(-1, 3), split_normals), 1.)
        self.assertEqual(normal_lean(points, faces, None), 0.)
        glass = dict(looks.DEFAULTS, base_color=(.9, .9, .9), transmission=1., ior=1.5)
        camera = [CameraPrim(16, 16, dict(fx=20., fy=20., cx=7.5, cy=7.5), look_at((0., -4., 1.), (0., 0., .5)))]
        for material, normals, noted in ((glass, smooth, True), (dict(looks.DEFAULTS, base_color=(.8, .8, .8)), smooth, False), (glass, None, False)):
            _, notes = author([MeshPrim('shape_7', points, faces, 0, normals)], [material], [], None, camera)
            self.assertEqual('normals' in notes, noted, (material.get('transmission'), normals is None))
        _, notes = author([MeshPrim('shape_7', points, faces, 0, smooth)], [glass], [], None, camera)
        self.assertIn('shape_7', notes['normals'])

    def test_lights_and_environment(self):
        from pxr import Gf, UsdGeom, UsdLux
        lights = [dict(looks.KEY_LIGHT),
                  dict(type='spot', position=(0., 0., 2.), direction=(0., 0., -1.), inner_deg=20., outer_deg=40., range=5.,
                       color=(1., 1., 1.), intensity_cd=100.),
                  dict(type='point', position=(1., 0., 1.), range=5., color=(1., .9, .8), intensity_cd=10.)]
        stage, _ = self.build([dict(looks.DEFAULTS, base_color=(1., 1., 1.))], lights=lights,
                              environment=dict(hdr='/env/sky.hdr', multiplier=2., rotation_deg=90.))
        key = stage.GetPrimAtPath('/World/Lights/directional_0')
        self.assertAlmostEqual(UsdLux.DistantLight(key).GetIntensityAttr().Get(), 3. * looks.CALIBRATION['distant_per_lux'], places=3)
        world = UsdGeom.Xformable(key).ComputeLocalToWorldTransform(0)
        emitted = world.TransformDir(Gf.Vec3d(0., 0., -1.))
        np.testing.assert_allclose(np.array(emitted) / np.linalg.norm(emitted), np.array([-1., 1., -1.]) / math.sqrt(3.), atol=1e-9)
        spot = UsdLux.SphereLight(stage.GetPrimAtPath('/World/Lights/spot_1'))
        self.assertAlmostEqual(spot.GetIntensityAttr().Get() * math.pi * .01 ** 2 / looks.CALIBRATION['sphere_per_cd'], 100., places=2)
        self.assertAlmostEqual(UsdLux.ShapingAPI(spot.GetPrim()).GetShapingConeAngleAttr().Get(), 40.)
        dome = UsdLux.DomeLight(stage.GetPrimAtPath('/World/Lights/environment'))
        self.assertEqual(dome.GetTextureFileAttr().Get().path, '/env/sky.hdr')
        self.assertAlmostEqual(dome.GetIntensityAttr().Get(), 2. * looks.CALIBRATION['dome_per_unit'], places=3)
        self.assertFalse(stage.GetPrimAtPath('/World/Lights/sky').IsValid())
        # Without an environment map the scene gets Nyx's implicit uniform sky.
        stage, _ = self.build([dict(looks.DEFAULTS, base_color=(1., 1., 1.))], lights=lights)
        sky = UsdLux.DomeLight(stage.GetPrimAtPath('/World/Lights/sky'))
        self.assertAlmostEqual(sky.GetIntensityAttr().Get(), looks.CALIBRATION['sky_nits'] * looks.CALIBRATION['dome_per_unit'], places=3)
        self.assertFalse(sky.GetTextureFileAttr().Get())

    def test_directional_angle_and_area_camera_visible(self):
        from pxr import UsdLux
        lights = [
            dict(type='directional', direction=(0., 0., -1.), color=(1., 1., 1.), intensity_lux=4.),
            dict(type='directional', direction=(0., -1., -1.), color=(1., .95, .9), intensity_lux=5., angular_diameter_deg=1.5),
            dict(type='area', position=(0., 2., 1.5), shape='rectangle', size=3., size_y=2.,
                 quaternion=(0., 0., 0., 1.), color=(1., 1., 1.), intensity_lm=300.),
            dict(type='area', position=(0., 2.5, 1.5), shape='rectangle', size=4., size_y=2.,
                 quaternion=(0., 0., 0., 1.), color=(.9, .95, 1.), intensity_lm=350., camera_visible=False),
            dict(type='area', position=(1., 2., 1.5), shape='ellipse', size=1., size_y=1.,
                 quaternion=(0., 0., 0., 1.), color=(1., 1., 1.), intensity_lm=100., camera_visible=False),
        ]
        stage, _ = self.build([dict(looks.DEFAULTS, base_color=(1., 1., 1.))], lights=lights)
        self.assertAlmostEqual(UsdLux.DistantLight(stage.GetPrimAtPath('/World/Lights/directional_0')).GetAngleAttr().Get(), 0.)
        self.assertAlmostEqual(UsdLux.DistantLight(stage.GetPrimAtPath('/World/Lights/directional_1')).GetAngleAttr().Get(), 1.5)
        self.assertIs(stage.GetPrimAtPath('/World/Lights/area_2').GetAttribute('visibleInPrimaryRay').Get(), True)
        self.assertIs(stage.GetPrimAtPath('/World/Lights/area_3').GetAttribute('visibleInPrimaryRay').Get(), False)
        self.assertIs(stage.GetPrimAtPath('/World/Lights/area_4').GetAttribute('visibleInPrimaryRay').Get(), False)

    def test_default_author_uses_openpbr_for_glass_and_preserves_textured_preview(self):
        from ars.world.render.ovrtx.stage import CameraPrim, MeshPrim, author
        quad = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        glass = dict(looks.DEFAULTS, base_color=(.9, .98, 1.), transmission=1., ior=1.5, roughness=.02)
        tex_coat = dict(looks.DEFAULTS, base_color=(.8, .6, .4), clearcoat=.5,
                        base_color_texture=dict(path='/tex/wood.png', projection='mesh'))
        cam = [CameraPrim(32, 32, dict(fx=30., fy=30., cx=15.5, cy=15.5), look_at((0., -2., 1.), (0., 0., 0.)))]
        stage, notes = author([MeshPrim('g', quad, np.array([[0, 1, 2], [0, 2, 3]]), 0, uvs=quad[:, :2]),
                               MeshPrim('w', quad, np.array([[0, 1, 2], [0, 2, 3]]), 1, uvs=quad[:, :2])],
                              [glass, tex_coat], [], None, cam)
        self.assertEqual(self.shader(stage, '/World/Looks/m_0/open_pbr').GetIdAttr().Get(), 'ND_open_pbr_surface_surfaceshader')
        self.assertEqual(self.shader(stage, '/World/Looks/m_1/surface').GetIdAttr().Get(), 'UsdPreviewSurface')
        self.assertEqual(notes, {})

    def test_sky_dome_option(self):
        from pxr import UsdLux
        white = [dict(looks.DEFAULTS, base_color=(1., 1., 1.))]
        for sky_dome in (True, False):
            stage, _ = self.build(white, lights=[dict(looks.KEY_LIGHT)], sky_dome=sky_dome)
            self.assertEqual(stage.GetPrimAtPath('/World/Lights/sky').IsValid(), sky_dome)
            self.assertTrue(stage.GetPrimAtPath('/World/Lights/directional_0').IsValid())
            self.assertEqual(sum(p.IsA(UsdLux.DomeLight) for p in stage.Traverse()), int(sky_dome))
            # An environment map replaces the sky either way.
            stage, _ = self.build(white, environment=dict(hdr='/env/sky.hdr'), sky_dome=sky_dome)
            self.assertFalse(stage.GetPrimAtPath('/World/Lights/sky').IsValid())
            self.assertTrue(stage.GetPrimAtPath('/World/Lights/environment').IsValid())


class PoseKernel(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('warp') is not None, 'warp not installed')
    def test_world_matrices_in_usd_row_form(self):
        import warp as wp
        from ars.world.render.poses import shape_world_poses
        wp.init()
        q_body = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), math.pi / 2)
        q_local = wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), math.pi / 2)
        bodies = wp.array([wp.transform(wp.vec3(1., 2., 3.), q_body)], dtype=wp.transform, device='cpu')
        local = wp.array([wp.transform(wp.vec3(.5, 0., 0.), q_local), wp.transform(wp.vec3(0., 0., 1.), wp.quat_identity())],
                         dtype=wp.transform, device='cpu')
        body_ids = wp.array([0, -1], dtype=wp.int32, device='cpu')
        out = wp.zeros(2, dtype=wp.mat44d, device='cpu')
        shape_world_poses(wp.array([0, 1], dtype=wp.int32, device='cpu'), body_ids, local, bodies, out, 'usd_mat44d')
        m = out.numpy()
        point = np.array([.1, .2, .3, 1.])
        # body * local applied to the point, in column form.
        rz = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rx = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        expected = rz @ (rx @ point[:3] + [.5, 0., 0.]) + [1., 2., 3.]
        np.testing.assert_allclose((point @ m[0])[:3], expected, atol=1e-6)
        np.testing.assert_allclose((point @ m[1])[:3], point[:3] + [0., 0., 1.], atol=1e-6)


class Geometry(unittest.TestCase):
    def test_sphere_plane_and_planar_uvs(self):
        from ars.world.render.ovrtx.renderer import shape_geometry
        meshes = [None]
        sphere = SimpleNamespace(index=0, type='SPHERE', scale=(.25, 0., 0.))
        points, indices, normals, uvs = shape_geometry(meshes, sphere, dict(looks.DEFAULTS))
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), .25)
        self.assertIsNone(uvs)
        self.assertLess(indices.max(), len(points))
        plane = SimpleNamespace(index=0, type='PLANE', scale=(0., 0., 0.))
        texture = dict(path='/t.png', projection='planar_xy', size=(2., 2.), offset=(.5, .5))
        points, indices, normals, uvs = shape_geometry(meshes, plane, dict(looks.DEFAULTS, base_color_texture=texture))
        self.assertEqual(points[:, 0].max(), 500.)  # unbounded plane: 1000 m across
        np.testing.assert_allclose(uvs[2], (250.5, 250.5))



class GlassRoute(unittest.TestCase):
    def test_glass_route_defaults_to_openpbr_and_validates_env(self):
        from ars.world.render.ovrtx.renderer import GLASS_ENV, glass_route
        from ars.world.render.ovrtx.stage import DEFAULT_GLASS
        self.assertEqual(DEFAULT_GLASS, 'openpbr')
        self.assertEqual(glass_route({}), 'openpbr')
        for valid in ('preview', 'omniglass', 'openpbr'):
            self.assertEqual(glass_route({GLASS_ENV: valid}), valid)
        with self.assertRaises(ValueError):
            glass_route({GLASS_ENV: 'invalid'})

    def test_route_keeps_textured_clearcoat_on_preview(self):
        tex = dict(path='/tex/a.png', projection='mesh')
        self.assertEqual(route(dict(looks.DEFAULTS, transmission=1.), 'openpbr'), 'openpbr')
        self.assertEqual(route(dict(looks.DEFAULTS, clearcoat=.4), 'openpbr'), 'openpbr')
        self.assertEqual(route(dict(looks.DEFAULTS, clearcoat=.4, base_color_texture=tex), 'openpbr'), 'preview')
        self.assertEqual(route(dict(looks.DEFAULTS, sheen_color=(.2, .2, .2), orm_texture=tex), 'openpbr'), 'preview')


def particle_scene(**fields):
    """A RenderScene stand-in with only dynamic surfaces (render.deformables reads these fields)."""
    rows = dict(particle_splats=(), particle_surfaces=(), particle_tubes=(), particle_shells=(), particle_covers=(), effect_surfaces=(),
                effect_shells=(), skins=(), ribbons=(), contact_shells=())
    return SimpleNamespace(**{**rows, **fields})


HAS_WARP = importlib.util.find_spec('warp') is not None
FACE = np.array([[0, 1, 2]], dtype=np.int32)


class FakeOvrtx:
    """The parts of the ``ovrtx`` module a session uses, recording what it is asked to load, write and step."""

    def __init__(self):
        calls = self.calls = []

        class Renderer:
            def __init__(self, config):
                pass

            def open_usd_from_string(self, text):
                calls.append(('open', text))

            def write_array_attribute(self, paths, name, tensors, **kwargs):
                calls.append(('write', list(paths), name, [np.array(t.numpy()) for t in tensors]))

            def reset(self, time=0.):
                calls.append(('reset',))

            def destroy(self):
                pass

        self.module = SimpleNamespace(Renderer=Renderer, RendererConfig=lambda: SimpleNamespace(),
                                      DataAccess=SimpleNamespace(ASYNC='async'))

    def writes(self):
        return [c[1:] for c in self.calls if c[0] == 'write']


class Particles(unittest.TestCase):
    """Particles and deformables: the layout shared with Nyx (render.deformables), OVRTX's particle points and dynamic
    meshes, and the one availability rule both ray-traced renderers apply."""

    def session(self, description):
        import sys
        from ars.world.render.ovrtx import renderer
        from ars.world.render.ovrtx.stage import CameraPrim
        fake = FakeOvrtx()
        camera = CameraPrim(8, 8, dict(fx=8., fy=8., cx=3.5, cy=3.5), np.eye(4))
        with mock.patch.dict(sys.modules, ovrtx=fake.module):
            session = renderer._Session(SimpleNamespace(**vars(description), device='cpu', meshes={}), [], [camera],
                                        spp=1, denoise=False)
        self.addCleanup(session.close)
        return session, fake

    def test_particle_scenes_are_available_like_nyx(self):
        from ars.world.render import registry, scene
        spec = registry.renderers({ovrtx_pkg.SWITCH_ENV: '1'})['ovrtx_fast']
        execution = SimpleNamespace(model=SimpleNamespace(world_count=1, particle_count=12,
                                                          device=SimpleNamespace(is_cuda=True, total_memory=24 * 10**9)))
        water = particle_scene(particle_splats=(('water', 0, 12, .002, (.2, .4, .9)),), visual_shapes=list)
        empty = particle_scene(particle_surfaces=(('soft', 0, 12, np.zeros((0, 3), dtype=np.int32), None),), visual_shapes=list)
        with mock.patch.object(ovrtx_pkg, 'missing_modules', return_value=[]), \
                mock.patch.object(registry, 'appearance', return_value={}), \
                mock.patch.object(registry, 'render_scene', return_value=water), \
                mock.patch.object(scene, 'render_scene', return_value=water):
            self.assertIsNone(spec.availability(execution))
            with mock.patch.object(scene, 'render_scene', return_value=empty):
                self.assertEqual(spec.availability(execution), 'particle set soft has no renderable surface')

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_cable_tube_faces_outward(self):
        import warp as wp
        from ars.world.render import deformables
        line, vertices = [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], wp.zeros(26, dtype=wp.vec3, device='cpu')
        deformables.write_tubes(wp.array(line, dtype=wp.vec3, device='cpu'), [('cable', 0, 3, .1, None)], vertices)
        a, b, c = vertices.numpy()[deformables.tube_triangles(3)].transpose(1, 0, 2)
        self.assertAlmostEqual((a * np.cross(b, c)).sum() / 6, 2 * 2**1.5 * .1**2, places=5)  # the octagonal prism's volume

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_splats_are_octahedra_and_inactive_particles_collapse(self):
        import warp as wp
        from newton import ParticleFlags
        from ars.world.render.deformables import Surfaces
        wp.init()
        surfaces = Surfaces(particle_scene(particle_splats=(('water', 1, 4, .01, (.1, .2, .9)),)), 'cpu')
        (name, count, triangles, uv, color), = surfaces.rows
        self.assertEqual((name, count, triangles.shape, uv.shape, color), ('water', 18, (24, 3), (18, 2), (.1, .2, .9)))
        self.assertEqual(int(triangles.max()), 17)
        q = np.arange(15, dtype=np.float32).reshape(5, 3)
        active = int(ParticleFlags.ACTIVE)
        model = SimpleNamespace(particle_flags=wp.array([active, active, 0, active, active], dtype=int, device='cpu'))
        state = SimpleNamespace(particle_q=wp.array(q, dtype=wp.vec3, device='cpu'))
        out = wp.zeros(surfaces.vertex_count, dtype=wp.vec3, device='cpu')
        surfaces.write(model, state, out)
        v = out.numpy().reshape(3, 6, 3)
        offsets = np.array([[.01, 0, 0], [-.01, 0, 0], [0, .01, 0], [0, -.01, 0], [0, 0, .01], [0, 0, -.01]])
        np.testing.assert_allclose(v[0], q[1] + offsets, atol=1e-6)
        np.testing.assert_allclose(v[1], np.repeat(q[2:3], 6, axis=0))  # inactive: a point, not drawn
        np.testing.assert_allclose(v[2], q[3] + offsets, atol=1e-6)

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_grain_splat_uses_physical_axes(self):
        import warp as wp
        from newton import ParticleFlags
        from ars.world.render.deformables import Surfaces
        axes = (.003, .0012, .0009)
        splat = ('rice', 0, 2, .004, None, 'points', False, axes)
        surface = Surfaces(particle_scene(particle_splats=(splat,)), 'cpu')
        state = SimpleNamespace(particle_q=wp.zeros(2, dtype=wp.vec3, device='cpu'))
        model = SimpleNamespace(particle_flags=wp.array([int(ParticleFlags.ACTIVE), 0], dtype=int, device='cpu'))
        out = wp.empty(surface.vertex_count, dtype=wp.vec3, device='cpu')
        surface.write(model, state, out)
        live, parked = out.numpy().reshape(2, -1, 3)
        lengths = np.linalg.norm(live, axis=1)
        self.assertAlmostEqual(lengths.min(), min(axes), places=7)
        self.assertGreater(lengths.max(), .95 * max(axes))
        np.testing.assert_array_equal(parked, np.zeros_like(parked))

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_surfaces_gather_shared_spans_and_copy_effect_vertices(self):
        import warp as wp
        from ars.world.render.deformables import Surfaces
        wp.init()
        q = np.arange(12, dtype=np.float32).reshape(4, 3)
        state = SimpleNamespace(particle_q=wp.array(q, dtype=wp.vec3, device='cpu'))
        shared = Surfaces(particle_scene(particle_surfaces=(('a', 0, 3, FACE, None), ('b', 1, 4, FACE, (1., 0., 0.)))), 'cpu')
        self.assertEqual(shared.offsets().tolist(), [0, 3, 6])
        out = wp.zeros(shared.vertex_count, dtype=wp.vec3, device='cpu')
        shared.write(None, state, out)
        np.testing.assert_array_equal(out.numpy(), q[[0, 1, 2, 1, 2, 3]])
        effect = Surfaces(particle_scene(effect_surfaces=(('towel', 0, 3, FACE, None),)), 'cpu')
        vertices = wp.array(-q[:3], dtype=wp.vec3, device='cpu')
        out = wp.zeros(3, dtype=wp.vec3, device='cpu')
        effect.write(None, None, out, vertices)
        np.testing.assert_array_equal(out.numpy(), -q[:3])

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_mixed_scenes_keep_every_kind_and_skip_empty_sets(self):
        """Splats, particle surfaces and effect surfaces of one scene each get their blocks, in that order; a set or
        surface without particles gets none (OVRTX cannot take an empty points array)."""
        import warp as wp
        from newton import ParticleFlags
        from ars.world.render.deformables import Surfaces
        wp.init()
        scene = particle_scene(particle_splats=(('water', 0, 1, .01, None), ('none', 1, 1, .01, None)),
                               particle_surfaces=(('soft', 1, 4, FACE, None), ('gone', 4, 4, FACE[:0], None)),
                               effect_surfaces=(('towel', 3, 6, FACE, None),))
        surfaces = Surfaces(scene, 'cpu')
        self.assertEqual([(row[0], row[1]) for row in surfaces.rows], [('water', 6), ('soft', 3), ('towel', 3)])
        q = np.arange(12, dtype=np.float32).reshape(4, 3)
        model = SimpleNamespace(particle_flags=wp.array([int(ParticleFlags.ACTIVE)] * 4, dtype=int, device='cpu'))
        state = SimpleNamespace(particle_q=wp.array(q, dtype=wp.vec3, device='cpu'))
        effect = np.arange(18, dtype=np.float32).reshape(6, 3) + 100.
        out = wp.zeros(surfaces.vertex_count, dtype=wp.vec3, device='cpu')
        surfaces.write(model, state, out, wp.array(effect, dtype=wp.vec3, device='cpu'))
        v = out.numpy()
        np.testing.assert_allclose(v[:6].mean(axis=0), q[0], atol=1e-6)
        np.testing.assert_array_equal(v[6:9], q[1:4])
        np.testing.assert_array_equal(v[9:12], effect[3:6])
        self.assertEqual([row[0] for row in Surfaces(scene, 'cpu', splats=False).rows], ['soft', 'towel'])

    def test_cloth_uv_transform_left_to_the_material(self):
        from ars.world.render.deformables import cloth_uv
        rest = np.array([[0., 0.], [.2, .1]])
        mesh = dict(projection='mesh', transform=dict(scale=(2., 2.)))
        np.testing.assert_allclose(cloth_uv(rest, mesh, transform=False), rest)
        self.assertFalse(np.allclose(cloth_uv(rest, mesh), rest))
        planar = dict(projection='planar_xy', size=(.1, .1), offset=(.5, 0.))
        np.testing.assert_allclose(cloth_uv(rest, planar, transform=False), cloth_uv(rest, planar))

    def test_peel_texture_keeps_surface_uvs(self):
        from ars.world.render.ovrtx.renderer import surface_meshes

        def material(name, base, folder):
            return dict(base, base_color_texture=dict(path=str(folder / (name + '.png'))), roughness=.31)

        uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
        surfaces = SimpleNamespace(rows=[('skin', 3, FACE, uv, None)], materials={}, contact_shells=set(), thin_sheets={},
                                   ribbon_writers=[SimpleNamespace(material=material)])
        materials = []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'textures'
            mesh, = surface_meshes(surfaces, {}, lambda m: materials.append(m) or 0, folder)
            self.assertEqual(materials[0]['base_color_texture']['path'], str(folder / 'skin.png'))
            self.assertEqual(materials[0]['roughness'], .31)
            np.testing.assert_array_equal(mesh.uvs, uv)

    def test_thin_sheets_keep_their_surface_with_vertex_normals(self):
        from ars.world.render.ovrtx.renderer import surface_meshes
        uv = np.zeros((3, 2))
        surfaces = SimpleNamespace(rows=[('film', 3, FACE, uv, None), ('cloth', 3, FACE, uv, None)], materials={},
                                   contact_shells=set(), thin_sheets={'film': dict(transmission=.9, thickness=0.)})
        film, cloth = surface_meshes(surfaces, {}, lambda m: 0)
        self.assertEqual(film.normals.shape, (3, 3))  # rewritten every frame: no subdivision, smooth shading
        self.assertFalse(film.smooth)
        self.assertIsNone(cloth.normals)
        self.assertTrue(cloth.smooth)

    @unittest.skipUnless(HAS_WARP, 'warp not installed')
    def test_particle_points_and_surface_meshes_are_coloured_like_nyx(self):
        from ars.world.render.deformables import DEFAULT_COLOR, Surfaces
        from ars.world.render.ovrtx.renderer import particle_points, surface_meshes
        materials = []
        add = lambda m: materials.append(m) or len(materials) - 1  # noqa: E731
        splats = (('water', 0, 2, .01, (.1, .2, .9)), ('empty', 2, 2, .01, None), ('rice', 2, 3, .01, None))
        self.assertEqual([(p.name, p.count, p.width, p.material) for p in particle_points(splats, {}, add)],
                         [('particles_0', 2, .02, 0), ('particles_2', 1, .02, 1)])
        self.assertEqual([m['base_color'] for m in materials], [(.1, .2, .9), DEFAULT_COLOR])
        surfaces = Surfaces(particle_scene(particle_surfaces=(('soft', 0, 3, FACE, None),)), 'cpu')
        meshes = surface_meshes(surfaces, {}, add)
        self.assertEqual([(m.name, len(m.points), len(m.indices), m.material, m.dynamic, m.uvs) for m in meshes],
                         [('surface_0', 3, 1, 2, True, None)])
        self.assertEqual((materials[2]['base_color'], materials[2]['double_sided']), (DEFAULT_COLOR, True))

    @unittest.skipUnless(HAS_PXR and HAS_WARP, 'usd-core (pxr) and warp required')
    def test_particles_are_points_written_every_frame_without_rebuild(self):
        """Particle sets are UsdGeom.Points (RTX spheres of the authored diameter) and soft surfaces dynamic meshes;
        each frame hands OVRTX the live centres (inactive particles at the NaN centre PARKED) and deformable vertices as
        ``points`` in one write, never ``widths``, with no stage reload and nothing bound to omni:xform without rigid
        shapes. Empty sets are not authored."""
        import warp as wp
        from newton import ParticleFlags
        from ars.world.render.deformables import PARKED
        from ars.world.render.ovrtx.stage import SHAPES
        wp.init()
        scene = particle_scene(particle_splats=(('water', 0, 2, .01, (.1, .2, .9)), ('none', 2, 2, .01, None)),
                               particle_surfaces=(('soft', 2, 5, FACE, None), ('gone', 5, 5, FACE[:0], None)))
        session, fake = self.session(scene)
        self.assertIsNone(session.binding)
        (_, text), = [c for c in fake.calls if c[0] == 'open']
        self.assertIn('def Points "particles_0"', text)
        self.assertIn('def Mesh "surface_0"', text)
        self.assertIn('bool doubleSided = 1', text)
        self.assertNotIn('particles_1', text)
        self.assertNotIn('surface_1', text)
        self.assertIn('float[] widths = [0.02, 0.02]', text)
        active = int(ParticleFlags.ACTIVE)
        model = SimpleNamespace(particle_flags=wp.array([active, 0, active, active, active], dtype=int, device='cpu'))
        for z in (0., .5):
            q = np.array([[0., 0., z], [1., 0., z], [2., 0., z], [3., 0., z], [4., 0., z]], dtype=np.float32)
            session._write_surfaces(model, SimpleNamespace(particle_q=wp.array(q, dtype=wp.vec3, device='cpu')))
            (paths, name, (soft, centres)), = fake.writes()[-1:]
            self.assertEqual((paths, name), ([f'{SHAPES}/surface_0', f'{SHAPES}/particles_0'], 'points'))
            np.testing.assert_array_equal(centres, [q[0], PARKED])  # the inactive particle is not drawn
            self.assertTrue(np.isnan(centres[1]).all())  # NaN centre: RTX builds no sphere, not even far away
            np.testing.assert_array_equal(soft, q[2:5])
        self.assertEqual(len(fake.writes()), 2)
        self.assertEqual(sum(1 for c in fake.calls if c[0] == 'open'), 1)

    @unittest.skipUnless(HAS_PXR and HAS_WARP, 'usd-core (pxr) and warp required')
    def test_water_and_dough_render_as_reconstructed_surfaces_while_grains_stay_points(self):
        """6-tuple water and dough particle sets author dynamic reconstructed surface meshes (water with OpenPBR
        volumetric refraction, dough smooth matte), writing points/normals/faceVertexIndices per frame; granular sets
        and ARS_PARTICLE_SPLATS=1 stay UsdGeom.Points."""
        import os
        import warp as wp
        from newton import ParticleFlags
        from ars.base.contracts.render.scene import particle_render_style, surface_material
        from ars.world.physics.core.particles.surface import SPLATS_ENV, is_surface_splat
        from ars.world.render.ovrtx.stage import SHAPES
        wp.init()
        self.assertTrue(is_surface_splat(('shampoo', 0, 8, .002, (.9, .7, .2), particle_render_style('liquid'))))
        self.assertTrue(is_surface_splat(('dough', 0, 8, .002, (.8, .7, .5), particle_render_style('plastic'))))
        self.assertTrue(is_surface_splat(('paste', 0, 8, .002, (.8, .2, .2), particle_render_style('paste'))))
        self.assertFalse(is_surface_splat(('rice', 0, 8, .002, (.9, .9, .8), particle_render_style('granular'))))
        self.assertFalse(is_surface_splat(('legacy', 0, 8, .002, (.1, .4, .9))))
        wmat = surface_material('refractive_surface', (.1, .4, .9), refractive=True)
        self.assertEqual((wmat['transmission'], wmat['ior'], wmat['double_sided']), (1.0, 1.333, False))
        omat = surface_material('opaque_surface', (.8, .2, .2), refractive=True)
        self.assertEqual((omat['base_color'], omat['double_sided']), ((.8, .2, .2), True))
        self.assertNotIn('transmission', omat)
        with mock.patch.dict(os.environ, {SPLATS_ENV: '1'}):
            self.assertFalse(is_surface_splat(('water', 0, 8, .002, (.1, .4, .9), 'refractive_surface')))

        s = 0.0025
        grid = np.stack(np.meshgrid(*[np.arange(0, 2 * s, s)] * 3, indexing='ij'), axis=-1).reshape(-1, 3).astype(np.float32)
        n = len(grid)
        from ars.base.contracts.render.scene import particle_render_style
        # Phase-driven render style: any liquid (water, shampoo, milk, oil, ketchup) -> refractive_surface;
        # any plastic/paste -> opaque_surface; granular -> points.
        self.assertEqual(particle_render_style('liquid'), 'refractive_surface')
        self.assertEqual(particle_render_style('plastic'), 'opaque_surface')
        self.assertEqual(particle_render_style('paste'), 'opaque_surface')
        self.assertEqual(particle_render_style('granular'), 'points')
        scene = particle_scene(particle_splats=(
            ('shampoo', 0, n, .8 * s, (.88, .72, .20), particle_render_style('liquid')),
            ('dough', n, 2 * n, .8 * s, (.80, .70, .52), particle_render_style('plastic')),
            ('rice', 2 * n, 2 * n + 2, .8 * s, (.92, .90, .82), particle_render_style('granular')),
        ))
        session, fake = self.session(scene)
        (_, text), = [c for c in fake.calls if c[0] == 'open']
        self.assertIn('def Mesh "psurf_0"', text)
        self.assertIn('def Mesh "psurf_1"', text)
        self.assertIn('def Points "particles_0"', text)
        self.assertIn('ND_open_pbr_surface_surfaceshader', text)
        self.assertIn('float inputs:transmission_weight = 1', text)
        self.assertIn('float inputs:specular_ior = 1.333', text)
        q = np.vstack([grid, grid + np.array([.05, 0., 0.], dtype=np.float32),
                       np.array([[.1, 0., 0.], [.11, 0., 0.]], dtype=np.float32)])
        active = int(ParticleFlags.ACTIVE)
        model = SimpleNamespace(particle_flags=wp.array(np.full(len(q), active, dtype=np.int32), dtype=int, device='cpu'))
        session._write_surfaces(model, SimpleNamespace(particle_q=wp.array(q, dtype=wp.vec3, device='cpu')))
        attr_names = [w[1] for w in fake.writes()]
        self.assertEqual(attr_names, ['points', 'normals', 'faceVertexIndices'])
        self.assertEqual(fake.writes()[0][0], [f'{SHAPES}/psurf_0', f'{SHAPES}/psurf_1', f'{SHAPES}/particles_0'])
        self.assertEqual(fake.writes()[1][0], [f'{SHAPES}/psurf_0', f'{SHAPES}/psurf_1'])
        self.assertEqual(fake.writes()[2][0], [f'{SHAPES}/psurf_0', f'{SHAPES}/psurf_1'])
        # Widely scattered splash droplets (>3 m extent) must still extract via tight sparse grid.
        q_far = q.copy()
        q_far[0] = np.array([3.5, -2.5, 1.8], dtype=np.float32)
        session._write_surfaces(model, SimpleNamespace(particle_q=wp.array(q_far, dtype=wp.vec3, device='cpu')))
        self.assertEqual(len(fake.writes()), 6)

    @unittest.skipUnless(HAS_PXR and HAS_WARP, 'usd-core (pxr) and warp required')
    def test_a_scene_whose_sets_are_all_empty_writes_nothing(self):
        import warp as wp
        wp.init()
        session, fake = self.session(particle_scene(particle_splats=(('none', 0, 0, .01, None),)))
        session._write_surfaces(SimpleNamespace(particle_flags=None), SimpleNamespace(particle_q=None))
        self.assertEqual(fake.writes(), [])


    @unittest.skipUnless(HAS_PXR and HAS_WARP, 'usd-core (pxr) and warp required')
    def test_liquid_contact_keeps_fold_vertices(self):
        from ars.world.render.deformables import Surfaces
        faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
        scene = particle_scene(effect_surfaces=(("bag", 0, 4, faces, None),),
                               particle_shells=(("bag", np.zeros((4, 2)), .00002),),
                               particle_splats=(("water", 0, 1, .004, (.2, .4, .9)),),
                               contact_shells=("bag",))
        surfaces = Surfaces(scene, "cpu", splats=False)
        self.assertEqual(surfaces.rows[0][1], 8)
        session, fake = self.session(scene)
        (_, text), = [c for c in fake.calls if c[0] == "open"]
        self.assertNotIn('uniform token subdivisionScheme = "catmullClark"', text)

    @unittest.skipUnless(HAS_PXR and HAS_WARP, 'usd-core (pxr) and warp required')
    def test_dynamic_surfaces_use_smooth_subdivision_scheme_and_cloth_shells_subdivide(self):
        import warp as wp
        from ars.world.render.deformables import Surfaces
        wp.init()
        # 1x1 quad (2 triangles, 4 vertices) -> 1-level Loop gives 9 mid-surface vertices, 18 shell vertices.
        quad_faces = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
        uv = np.array([[0., 0.], [.1, 0.], [0., .1], [.1, .1]])
        for kind in ('particle_surfaces', 'effect_surfaces'):
            scene = particle_scene(**{kind: (('towel', 0, 4, quad_faces, None),)},
                                   particle_shells=(('towel', uv, .002),))
            surfaces = Surfaces(scene, 'cpu')
            (name, count, tris, out_uv, _), = surfaces.rows
            self.assertEqual((name, count, out_uv.shape), ('towel', 18, (18, 2)))
            self.assertEqual(len(tris), 2 * 8 + 2 * 8)  # 8 top + 8 bottom + 16 rim triangles
            q = wp.array(np.column_stack([uv, np.zeros(4)]).astype(np.float32), dtype=wp.vec3, device='cpu')
            out = wp.zeros(count, dtype=wp.vec3, device='cpu')
            if kind == 'particle_surfaces':
                surfaces.write(None, SimpleNamespace(particle_q=q), out)
            else:
                surfaces.write(None, None, out, q)
            drawn = out.numpy()
            np.testing.assert_allclose(np.abs(drawn[:9, 2] - drawn[9:, 2]), .004, atol=1e-6)
        session, fake = self.session(particle_scene(particle_surfaces=(('towel', 0, 4, quad_faces, None),),
                                                    particle_shells=(('towel', uv, .002),)))
        (_, text), = [c for c in fake.calls if c[0] == 'open']
        self.assertIn('uniform token subdivisionScheme = "catmullClark"', text)

    def test_passes_write_the_frame_once(self):
        """Extra passes only accumulate samples of the frame already written (no BLAS refit per pass)."""
        from ars.world.render.ovrtx.renderer import OvrtxStreamRenderer
        calls = []
        session = SimpleNamespace(write=lambda model, state, views: calls.append('write'),
                                  step=lambda views, **kwargs: calls.append('step') or ['image'],
                                  reset_history=lambda: calls.append('reset'))
        renderer = OvrtxStreamRenderer.__new__(OvrtxStreamRenderer)
        renderer.execution, renderer.notes, renderer.session = SimpleNamespace(model=None), {}, None
        renderer.reset_history()  # before the first frame: nothing to forget
        renderer._session = lambda views: session
        view = dict(width=8, height=8, intrinsics=dict(fx=8., fy=8., cx=3.5, cy=3.5), options=dict(passes=3))
        self.assertEqual(renderer.render_many(None, [view]), ['image'])
        self.assertEqual(calls, ['write', 'step', 'step', 'step'])
        renderer.session = session
        renderer.reset_history()
        self.assertEqual(calls[-1], 'reset')

    def test_cuts_are_the_samples_after_a_reset(self):
        from ars.base.records.samples import resets, timeline
        samples = [dict(time_s=0., generation=0), dict(time_s=.1, generation=0), dict(time_s=0., generation=0),
                   dict(time_s=.1, generation=0), dict(time_s=.2, generation=1)]
        self.assertEqual(resets(samples), [2, 4])
        np.testing.assert_allclose(timeline(samples, .25), [0., .1, .35, .45, .7])


if __name__ == '__main__':
    unittest.main()
