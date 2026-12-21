"""Unit tests for the showcase performance suite in tools/dev/perf_guard.py."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('perf_guard', ROOT / 'tools/dev/perf_guard.py')
perf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(perf)


class IdleGPU(unittest.TestCase):
    foreign = dict(processes=[dict(type='C+G', owned=False)])
    idle = dict(processes=[dict(type='G', owned=False), dict(type='C', owned=True)])

    def test_busy_device_waits_then_samples_through_measurement(self):
        measured = []
        with patch.object(perf, 'gpu_process_sample', side_effect=[self.foreign, self.idle, self.foreign]), \
             patch.object(perf.time, 'sleep'):
            record = perf.idle_gpu_round('3', lambda: measured.append(True))
        self.assertEqual(measured, [True])
        self.assertEqual(record['preflight'], [self.foreign, self.idle])
        self.assertEqual(record['state'], 'contaminated')

    def test_busy_device_times_out_without_measuring(self):
        with patch.object(perf, 'gpu_process_sample', return_value=self.foreign):
            record = perf.idle_gpu_round('2', lambda: self.fail('timed on busy GPU'), wait_s=0)
        self.assertEqual(record['state'], 'busy')

    def test_retry_pair_then_fail_closed_or_accept_clean_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'perf-head-0.json'
            for action in ('retry', 'retry', 'failed'):
                result, history = perf.finish_gpu_attempt(output, dict(state='contaminated'))
                self.assertEqual(result, action)
            self.assertFalse(output.exists())
            copy = dict(gpu_round_state='contaminated', gpu_attempts=history)
            output.write_text(json.dumps(copy))
            result = Path(tmp) / 'perf.json'
            args = argparse.Namespace(base=[output], head=[output], output=result)
            self.assertEqual(perf.compare(args), 1)
            self.assertEqual(json.loads(result.read_text())['rows'], [])
            action, history = perf.finish_gpu_attempt(output, dict(state='clean'))
            self.assertEqual(action, 'accept')
            self.assertEqual(len(history), 4)


class ShowcaseDiscoveryAndContract(unittest.TestCase):
    def test_discovers_perf_py_and_skips_legacy_and_snapshot_capabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for rel in ('examples/soft-goods/bedroom/perf.py',
                        'examples/fluids-granular/kitchen-pour/perf.py',
                        'examples/playground/legacy/old/perf.py',
                        'examples/playground/snapshot-capabilities/cap/perf.py'):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('PERF_SPEC = {"sim_seconds": 2.0}\n', encoding='utf-8')
            found = perf.discover_showcases(repo)
            self.assertEqual([name for name, _ in found], ['fluids-granular/kitchen-pour', 'soft-goods/bedroom'])

    def test_selected_example_accepts_name_perf_dir_and_scene_json_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / 'examples/soft-goods/bedroom').mkdir(parents=True)
            (repo / 'examples/soft-goods/bedroom/perf.py').write_text('PERF_SPEC = {"sim_seconds": 1.0}\n', encoding='utf-8')
            (repo / 'examples/playground/plain').mkdir(parents=True)
            (repo / 'examples/playground/plain/scene.json').write_text('{}', encoding='utf-8')
            picked = perf.discover_showcases(repo, ['soft-goods/bedroom', 'examples/playground/plain'])
            self.assertEqual([n for n, _ in picked], ['soft-goods/bedroom', 'playground/plain'])
            self.assertEqual(picked[0][1].name, 'perf.py')
            self.assertEqual(picked[1][1].name, 'scene.json')

    def test_load_showcase_entry_enforces_sim_seconds_cap_and_renderer(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ex = repo / 'examples/demo/one'
            ex.mkdir(parents=True)
            (ex / 'scene.json').write_text('{}', encoding='utf-8')
            entry = ex / 'perf.py'

            entry.write_text('PERF_SPEC = {"renderer": "ovrtx_reference", "sim_seconds": 60.0}\n', encoding='utf-8')
            loaded = perf.load_showcase_entry(entry, repo)
            self.assertEqual(loaded['spec']['renderer'], 'ovrtx_reference')
            self.assertEqual(loaded['spec']['sim_seconds'], 60.0)
            self.assertEqual(loaded['prepare'](Path(tmp), repo), ex / 'scene.json')

            entry.write_text('PERF_SPEC = {"sim_seconds": 60.1}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                perf.load_showcase_entry(entry, repo)

            entry.write_text('PERF_SPEC = {"sim_seconds": 0}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                perf.load_showcase_entry(entry, repo)

            entry.write_text('PERF_SPEC = {"renderer": "mystery_rt", "sim_seconds": 2.0}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                perf.load_showcase_entry(entry, repo)

    def test_load_showcase_entry_requires_prepare_when_no_sibling_scene_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            entry = repo / 'examples/demo/proc/perf.py'
            entry.parent.mkdir(parents=True)
            entry.write_text('PERF_SPEC = {"sim_seconds": 2.0}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                perf.load_showcase_entry(entry, repo)



    def test_showcase_view_handles_camera_rig_tuple_intrinsics_and_pose_pairs(self):
        import contextlib
        import numpy as np
        cam = type("Cam", (), dict(id="pour", width=1280, height=720, intrinsics=(920.0, 920.0, 639.5, 359.5)))()
        bound = (type("Bound", (), dict(camera=cam, near_m=0.02))(),)
        cfg = type("Cfg", (), dict(camera_rig=type("Rig", (), dict(cameras=(cam,)))()))()
        exec_stub = type("Exec", (), dict(read_state=lambda self: contextlib.nullcontext(object())))()
        pose = np.eye(4)
        with patch("ars.world.render.cameras.bind_camera_rig", return_value=bound), \
                patch("ars.world.render.cameras.resolve_camera_poses", return_value=((cam, pose),)):
            view = perf._showcase_view(exec_stub, cfg, dict(perf.DEFAULT_SHOWCASE_SPEC, width=640, height=480), {})
        self.assertEqual((view["width"], view["height"]), (640, 480))
        self.assertAlmostEqual(view["intrinsics"]["fx"], 460.0)
        self.assertAlmostEqual(view["intrinsics"]["fy"], 613.3333333333334)
        self.assertEqual(view["near_m"], 0.02)
        self.assertEqual(view["world_from_optical"], pose.tolist())


class ShowcaseRendererFallback(unittest.TestCase):
    def test_falls_back_from_ovrtx_to_nyx_with_reason(self):
        class FakeSpec:
            def __init__(self, reason):
                self._reason = reason
            def availability(self, _exec):
                return self._reason

        reg = {
            'ovrtx_reference': FakeSpec('PARTICLES_UNSUPPORTED'),
            'nyx_reference': FakeSpec(None),
            'nyx_fast': FakeSpec(None),
            'newton_warp': FakeSpec(None),
        }
        spec = dict(perf.DEFAULT_SHOWCASE_SPEC, renderer='ovrtx_reference', fallback_renderer=None)
        used, reason, reasons = perf._pick_showcase_renderer(reg, object(), spec, 'cuda:0')
        self.assertEqual(used, 'nyx_reference')
        self.assertEqual(reason, 'PARTICLES_UNSUPPORTED')
        self.assertEqual(reasons['ovrtx_reference'], 'PARTICLES_UNSUPPORTED')


class VramMonitorParsing(unittest.TestCase):
    def test_counts_only_current_process_tree_and_handles_cpu(self):
        cpu_mon = perf.VramMonitor(enabled=False)
        self.assertIsNone(cpu_mon.sample_now())
        self.assertEqual(cpu_mon.source, 'cpu')

        my_pid = os.getpid()
        fake_out = f'999999, 4096\n{my_pid}, 1536\n'
        mon = perf.VramMonitor(enabled=True)
        with patch.object(perf.VramMonitor, '_process_tree_pids', return_value={my_pid}), \
                patch.object(perf.subprocess, 'run', return_value=type('R', (), {'stdout': fake_out})()):
            val = mon.sample_now()
        self.assertEqual(val, 1536.0)
        self.assertEqual(mon.peak_mib, 1536.0)
        self.assertEqual(mon.source, 'nvidia-smi-pid')


class ShowcaseCompare(unittest.TestCase):
    def _write(self, tmp, name, showcases, *, host='host-a', gpu='NVIDIA GeForce RTX 5090 D', dirty=False):
        path = Path(tmp) / name
        doc = dict(schema=perf.SCHEMA, suite='showcases', host=host, gpu_name=gpu, showcases=showcases,
                   contention=dict(contaminated=dirty, state='contaminated' if dirty else 'clean'))
        path.write_text(json.dumps(doc), encoding='utf-8')
        return path

    def _entry(self, load_s=2.0, step_ms=1.0, render_ms=20.0, peak_vram_mib=2000.0, renderer='ovrtx_reference', status='MEASURED'):
        return dict(status=status, load_s=load_s, step_ms=step_ms, render_ms=render_ms,
                    peak_vram_mib=peak_vram_mib, renderer_used=renderer)

    def test_gates_for_load_step_render_and_vram(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = [self._write(tmp, 'b.json', {'soft-goods/bedroom': self._entry()})]
            # Within all gates: load +8% (<=10), step +4% (<=5), render +9% (<=10), vram +8% (<=10)
            ok_head = [self._write(tmp, 'h_ok.json', {'soft-goods/bedroom': self._entry(2.16, 1.04, 21.8, 2160.0)})]
            out = Path(tmp) / 'cmp.json'
            args = type('A', (), dict(base=base, head=ok_head, output=out))
            self.assertEqual(perf.compare(args), 0)
            data = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(len(data['rows']), 4)  # showcase-only report omits unrelated standard metrics

            # Step +6% > 5% flags SLOWER (exit 1)
            slow_step = [self._write(tmp, 'h_step.json', {'soft-goods/bedroom': self._entry(step_ms=1.06)})]
            self.assertEqual(perf.compare(type('A', (), dict(base=base, head=slow_step, output=None))), 1)

            # Load +12% > 10% flags SLOWER (exit 1)
            slow_load = [self._write(tmp, 'h_load.json', {'soft-goods/bedroom': self._entry(load_s=2.24)})]
            self.assertEqual(perf.compare(type('A', (), dict(base=base, head=slow_load, output=None))), 1)

            # Render +12% > 10% flags SLOWER (exit 1)
            slow_render = [self._write(tmp, 'h_render.json', {'soft-goods/bedroom': self._entry(render_ms=22.4)})]
            self.assertEqual(perf.compare(type('A', (), dict(base=base, head=slow_render, output=None))), 1)

            # Peak VRAM +12% > 10% flags SLOWER (exit 1)
            high_vram = [self._write(tmp, 'h_vram.json', {'soft-goods/bedroom': self._entry(peak_vram_mib=2240.0)})]
            self.assertEqual(perf.compare(type('A', (), dict(base=base, head=high_vram, output=None))), 1)

    def test_cross_host_and_cross_gpu_comparisons_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = [self._write(tmp, 'b.json', {'demo/a': self._entry()}, host='host-a', gpu='NVIDIA GeForce RTX 5090 D')]
            h = [self._write(tmp, 'h.json', {'demo/a': self._entry()}, host='host-b', gpu='NVIDIA RTX PRO 5000 Blackwell')]
            out = Path(tmp) / 'cmp.json'
            rc = perf.compare(type('A', (), dict(base=b, head=h, output=out)))
            self.assertEqual(rc, 2)
            data = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(data['status'], 'NOISY')
            self.assertIsNotNone(data['host_mismatch'])

    def test_renderer_mismatch_marks_render_and_vram_noisy(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = [self._write(tmp, 'b.json', {'demo/a': self._entry(renderer='ovrtx_reference')})]
            h = [self._write(tmp, 'h.json', {'demo/a': self._entry(renderer='nyx_fast')})]
            out = Path(tmp) / 'cmp.json'
            rc = perf.compare(type('A', (), dict(base=b, head=h, output=out)))
            self.assertEqual(rc, 2)
            rows = {r['metric']: r['status'] for r in json.loads(out.read_text(encoding='utf-8'))['rows']}
            self.assertEqual(rows['showcase:demo/a:load_s'], 'OK')
            self.assertEqual(rows['showcase:demo/a:step_ms'], 'OK')
            self.assertEqual(rows['showcase:demo/a:render_ms'], 'NOISY')
            self.assertEqual(rows['showcase:demo/a:peak_vram_mib'], 'NOISY')

    def test_new_showcase_is_not_flagged_and_failed_head_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = [self._write(tmp, 'b.json', {})]
            h_new = [self._write(tmp, 'h_new.json', {'demo/new': self._entry()})]
            self.assertEqual(perf.compare(type('A', (), dict(base=b, head=h_new, output=None))), 0)

            b2 = [self._write(tmp, 'b2.json', {'demo/a': self._entry()})]
            h_fail = [self._write(tmp, 'h_fail.json', {'demo/a': dict(status='FAILED', error='boom')})]
            self.assertEqual(perf.compare(type('A', (), dict(base=b2, head=h_fail, output=None))), 1)

    def test_cli_list_and_sim_seconds_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            p = repo / 'examples/demo/one/perf.py'
            p.parent.mkdir(parents=True)
            p.write_text('PERF_SPEC = {"sim_seconds": 1.0}\n', encoding='utf-8')
            self.assertEqual(perf.main(['showcases', '--repo', str(repo), '--list']), 0)
            with self.assertRaises(SystemExit):
                perf.main(['showcases', '--repo', str(repo), '--work', str(repo / 'w'),
                           '--output', str(repo / 'o.json'), '--sim-seconds', '61'])



class ShowcaseRound2Contract(unittest.TestCase):
    def _write(self, tmp, name, showcases, *, host='host-a', gpu='NVIDIA GeForce RTX 5090 D', dirty=False):
        path = Path(tmp) / name
        doc = dict(schema=perf.SCHEMA, suite='showcases', host=host, gpu_name=gpu, showcases=showcases,
                   contention=dict(contaminated=dirty, state='contaminated' if dirty else 'clean'))
        path.write_text(json.dumps(doc), encoding='utf-8')
        return path

    def _entry(self, load_s=2.0, step_ms=10.0, render_ms=20.0, peak_vram_mib=2000.0,
               renderer='ovrtx_reference', render_status='MEASURED', skip_reason=None):
        return dict(status='MEASURED', load_s=load_s, step_ms=step_ms, render_ms=render_ms,
                    peak_vram_mib=peak_vram_mib, renderer_used=renderer,
                    render_status=render_status, render_skip_reason=skip_reason)

    def test_discovers_showcases_including_kitchen_pour_and_bedroom_cases(self):
        found = perf.discover_showcases(ROOT)
        # kitchenette is not part of the public release
        names = [n for n, _ in found if n != 'articulated/kitchenette']
        self.assertEqual(names, [
            'cleaning/cafe-bar',
            'fluids-granular/kitchen-pour:mpm',
            'fluids-granular/kitchen-pour:water',
            'mechanics/dexhand-factory',
            'mechanics/workshop-bench',
            'mobile-robots/living-room',
            'sensing-render/art-studio',
            'soft-goods/bedroom:duvet',
            'soft-goods/bedroom:pillows',
            'soft-goods/bedroom:towel',
        ])
        for name, entry in found:
            _, case = perf._split_case_name(name)
            loaded = perf.load_showcase_entry(entry, ROOT, case=case)
            self.assertGreater(loaded['spec']['sim_seconds'], 0.0)
            self.assertLessEqual(loaded['spec']['sim_seconds'], perf.MAX_SHOWCASE_SIM_S)
        kp_both = perf.discover_showcases(ROOT, ['fluids-granular/kitchen-pour'])
        self.assertEqual([n for n, _ in kp_both], ['fluids-granular/kitchen-pour:water', 'fluids-granular/kitchen-pour:mpm'])

    def test_ovrtx_unavailable_skips_render_instead_of_falling_back_or_mismatching(self):
        class FakeSpec:
            def __init__(self, reason):
                self._reason = reason
            def availability(self, _exec):
                return self._reason

        reg = {
            'ovrtx_reference': FakeSpec('OVRTX_UNAVAILABLE'),
            'nyx_reference': FakeSpec(None),
            'nyx_fast': FakeSpec(None),
            'newton_warp': FakeSpec(None),
        }
        spec = dict(perf.DEFAULT_SHOWCASE_SPEC, renderer='ovrtx_reference', fallback_renderer='nyx_reference')
        used, reason, _ = perf._pick_showcase_renderer(reg, object(), spec, 'cuda:0', environ={})
        self.assertIsNone(used)
        self.assertEqual(reason, 'OVRTX_UNAVAILABLE')

        with tempfile.TemporaryDirectory() as tmp:
            # Base rendered with OVRTX, head had no OVRTX -> render & peak VRAM are SKIPPED, sim still passes (rc 0)
            b = [self._write(tmp, 'perf-base-0.json', {'cleaning/cafe-bar': self._entry()})]
            h = [self._write(tmp, 'perf-head-0.json', {
                'cleaning/cafe-bar': self._entry(render_ms=None, renderer=None, render_status='SKIPPED',
                                                 skip_reason='OVRTX_UNAVAILABLE', peak_vram_mib=900.0)
            })]
            out = Path(tmp) / 'cmp.json'
            rc = perf.compare(type('A', (), dict(base=b, head=h, output=out)))
            self.assertEqual(rc, 0)
            rows = {r['metric']: r['status'] for r in json.loads(out.read_text(encoding='utf-8'))['rows']}
            self.assertEqual(rows['showcase:cleaning/cafe-bar:load_s'], 'OK')
            self.assertEqual(rows['showcase:cleaning/cafe-bar:step_ms'], 'OK')
            self.assertEqual(rows['showcase:cleaning/cafe-bar:render_ms'], 'SKIPPED')
            self.assertEqual(rows['showcase:cleaning/cafe-bar:peak_vram_mib'], 'SKIPPED')

            # Both sides skipped OVRTX -> sim-only peak_vram_mib IS still guarded (flags +15% VRAM growth)
            b2 = [self._write(tmp, 'perf-base-1.json', {
                'cleaning/cafe-bar': self._entry(render_ms=None, renderer=None, render_status='SKIPPED',
                                                 skip_reason='OVRTX_UNAVAILABLE', peak_vram_mib=1000.0)
            })]
            h2 = [self._write(tmp, 'perf-head-1.json', {
                'cleaning/cafe-bar': self._entry(render_ms=None, renderer=None, render_status='SKIPPED',
                                                 skip_reason='OVRTX_UNAVAILABLE', peak_vram_mib=1150.0)
            })]
            self.assertEqual(perf.compare(type('A', (), dict(base=b2, head=h2, output=None))), 1)

    def test_three_round_median_and_paired_majority_noise_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Single-round spike on head is absorbed by 3-round median -> OK (rc 0)
            b = [self._write(tmp, f'perf-base-{i}.json', {'demo/a': self._entry(step_ms=v)})
                 for i, v in enumerate((10.0, 10.1, 10.0))]
            h_spike = [self._write(tmp, f'perf-head-{i}.json', {'demo/a': self._entry(step_ms=v)})
                       for i, v in enumerate((10.0, 13.0, 10.1))]
            self.assertEqual(perf.compare(type('A', (), dict(base=b, head=h_spike, output=None))), 0)

            # 2. Consistent real drop (+8% across 3/3 rounds, tight spread) -> FLAGGED (rc 1)
            h_drop = [self._write(tmp, f'perf-head-drop-{i}.json', {'demo/a': self._entry(step_ms=v)})
                      for i, v in enumerate((10.8, 10.9, 10.8))]
            out = Path(tmp) / 'drop.json'
            self.assertEqual(perf.compare(type('A', (), dict(base=b, head=h_drop, output=out))), 1)
            row = next(r for r in json.loads(out.read_text(encoding='utf-8'))['rows'] if r['metric'] == 'showcase:demo/a:step_ms')
            self.assertEqual((row['status'], row['method'], row['over'], row['pairs']), ('SLOWER', 'median', 3, 3))

            # 3. High within-side spread > gate -> NOISY (rc 2), not FLAGGED
            h_noisy = [self._write(tmp, f'perf-head-noisy-{i}.json', {'demo/a': self._entry(step_ms=v)})
                       for i, v in enumerate((10.0, 11.2, 11.5))]
            self.assertEqual(perf.compare(type('A', (), dict(base=b, head=h_noisy, output=None))), 2)

            # 4. VRAM small absolute delta (< 32 MiB floor) does not false-flag on tiny scenes
            b_tiny = [self._write(tmp, 'b_tiny.json', {'demo/a': self._entry(peak_vram_mib=200.0)})]
            h_tiny = [self._write(tmp, 'h_tiny.json', {'demo/a': self._entry(peak_vram_mib=225.0)})]
            self.assertEqual(perf.compare(type('A', (), dict(base=b_tiny, head=h_tiny, output=None))), 0)

    def test_ovrtx_sidecar_and_cache_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main_site = root / 'envs' / 'main' / 'lib' / 'python3.12' / 'site-packages'
            side_site = root / 'envs' / 'ovrtx-exp' / 'lib' / 'python3.12' / 'site-packages'
            main_site.mkdir(parents=True)
            (side_site / 'ovrtx').mkdir(parents=True)
            found = perf._ovrtx_sidecar_site(environ={}, path=[str(main_site)])
            self.assertEqual(found, side_site)
            self.assertIsNone(perf._ovrtx_sidecar_site(environ={'ARS_OVRTX_SIDECAR': 'none'}, path=[str(main_site)]))

            cache = root / 'ovrtx-cache'
            cache.mkdir()
            self.assertEqual(perf._resolve_ovrtx_cache(environ={'ARS_ARTIFACT_ROOT': str(root)}), cache.resolve())

    def test_windows_gate_passes_showcases_and_three_rounds_default(self):
        from unittest.mock import Mock
        wg_path = ROOT / 'tools/dev/windows_gate.py'
        if not wg_path.is_file():
            self.skipTest('tools/dev/windows_gate.py is not shipped in this release')
        wg_spec = importlib.util.spec_from_file_location('windows_gate_r2', wg_path)
        wg = importlib.util.module_from_spec(wg_spec)
        wg_spec.loader.exec_module(wg)
        captured = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            art = root / 'artifact'
            (art / 'ovrtx-cache').mkdir(parents=True)
            work = root / 'work'
            def fake_run(cmd, **kwargs):
                captured.append(cmd)
                if 'measure' in cmd:
                    out_p = Path(cmd[cmd.index('--output') + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(dict(step=dict(status='MEASURED', step_ms=1.0), showcases={})), encoding='utf-8')
                elif 'compare' in cmd:
                    out_p = Path(cmd[cmd.index('--output') + 1])
                    out_p.write_text(json.dumps(dict(status='OK', rows=[])), encoding='utf-8')
                return type('R', (), dict(returncode=0, stdout='', stderr=''))()
            fake_lock = Mock(lock_wait_s=0.0, drain_s=0.0, drained=True, run_s=0.1, tests_blocked_s=0.0,
                             timings=lambda: dict(perf_wait_s=0.0, perf_drain_s=0.0, perf_drained=True,
                                                  perf_run_s=0.1, tests_blocked_s=0.0))
            clean_env = {k: v for k, v in wg.os.environ.items() if k != 'ARS_OVRTX_CACHE_ROOT'}
            with patch.dict(wg.os.environ, clean_env, clear=True), \
                    patch.dict(wg.sys.modules, artifact_root=Mock(resolve=Mock(return_value=dict(path=art)))), \
                    patch.object(wg, 'git', return_value='a' * 40), \
                    patch.object(wg, 'worktree', return_value=ROOT), \
                    patch.object(wg, 'dev_venv', return_value=Path('/fake/python')), \
                    patch.object(wg.host_locks, 'acquire', return_value=(Mock(), 0)), \
                    patch.object(wg.host_locks, 'acquire_perf', return_value=fake_lock), \
                    patch.object(wg, 'select_modules', return_value={}), \
                    patch.object(wg.subprocess, 'run', side_effect=fake_run):
                rc = wg.main(['--base', 'base', '--head', 'head', '--worktrees', str(root / 'wt'),
                              '--work', str(work), '--port', '18996', '--paths', 'src/ars/world/render/x.py',
                              '--env', str(art / 'envs/main'), '--perf-only'])
            self.assertEqual(rc, 0)
            measure_cmds = [c for c in captured if 'measure' in c]
            self.assertEqual(len(measure_cmds), 6)  # default 3 alternating rounds * 2 sides
            for cmd in measure_cmds:
                self.assertIn('--showcases', cmd)
                self.assertIn('--ovrtx-cache', cmd)
                self.assertIn(str((art / 'ovrtx-cache').resolve()), cmd)


if __name__ == '__main__':
    unittest.main()

