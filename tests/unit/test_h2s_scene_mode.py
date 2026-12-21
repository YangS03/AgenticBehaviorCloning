"""Unit tests for human2sim `--mode scene` stop-after-build + wrap-up seal (Correction 2+3).

Covers:
1. Mode selection keeps the normal `video-human-*` profile (no parallel profiles or rubric lists) and narrows stages to
   `('recon', 'seal')`.
2. Dynamic `n/a` derivation when the trial stage did not run (`publish_trial(..., skipped=...)` -> `TSK-01..03` and
   `PHY-09` report `n/a` without a warning card (`Session.warning_cards`)).
3. `until_sealable` wrap-up repair loop in `mode='scene'` repairs a blocking scene error without calling `retrial`.
4. `scene_tools.final_stills`: mixed-height per-view render mapping, blank-still and child-timeout OVRTX->Nyx fallback,
   `--settled-out`, `VIS-09` (`check_stills_render`), and `GEN-06` inventory allowance.
5. Scene-only seal hand-over directory (`seal/scene/`, `seal/renders/`, `seal/scene-seal.json` with Goal, task text,
   `plan_id`, and dynamically computed `missing_for_task`).
"""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

from ars.agent_workflows_verified.checks import final as final_check
from ars.agent_workflows_verified.checks import seal as seal_check
from ars.agent_workflows_verified.checks import task as task_check
from ars.agent_workflows_verified.driver import input_edit
from ars.agent_workflows_verified.driver import run as driver_run
from ars.agent_workflows_verified.driver import seal as driver_seal
from ars.agent_workflows_verified.driver import session
from ars.agent_workflows_verified.rubric.loader import ForChecks, Rubric
from ars.agent_workflows_verified.scene_tools import final_stills
from ars.base.project import bundle as project_bundle
from ars.base.project.scene_repo import SceneRepo


def _temp_dir(test_case, prefix='h2s-scene-'):
    path = Path(tempfile.mkdtemp(prefix=prefix))
    test_case.addCleanup(shutil.rmtree, path, True)
    return path


def _write_rgb(path, color=(120, 140, 160), size=(64, 48)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', size, color).save(path)
    return path


class ModeSelectionTests(unittest.TestCase):
    def test_no_parallel_scene_profiles_and_mode_validation(self):
        # No separate video-human-scene-* profiles exist; normal profiles are reused as-is.
        for pid in session.profile_ids():
            self.assertNotIn('scene', pid)
        agent = session.Session('video-human-multi')
        self.assertEqual(session.resolve_mode(agent, None), 'full')
        self.assertEqual(session.resolve_mode(agent, 'full'), 'full')
        self.assertEqual(session.resolve_mode(agent, 'scene'), 'scene')
        with self.assertRaises(ValueError):
            session.resolve_mode(agent, 'bogus')
        with self.assertRaises(ValueError):
            session.resolve_mode(session.Session('video-task'), 'scene')

    def test_pipeline_scene_mode_keeps_profile_and_narrows_stages(self):
        root = _temp_dir(self, 'pipe-scene-')
        inp = root / 'input'
        out = root / 'run'
        inp.mkdir()
        (inp / 'ego.mp4').write_bytes(b'\x00' * 32)
        (inp / 'task.md').write_text('profile: video-human-multi\nReconstruct the scene.\n', encoding='utf-8')
        input_edit.write_manifest(inp)
        pipe = driver_run.Pipeline(inp, out, ports=SimpleNamespace(), mode='scene')
        self.assertEqual(pipe.mode, 'scene')
        self.assertEqual(pipe.agent.id, 'video-human-multi')
        self.assertEqual(pipe.profile['id'], 'video-human')
        self.assertEqual(pipe.stages, ('recon', 'seal'))
        pipe.save()
        saved = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['mode'], 'scene')
        self.assertEqual(saved['agent'], 'video-human-multi')
        self.assertEqual(saved['profile'], 'video-human')
        # A sealed scene is the whole of a scene run; a full run also ends there unless --stages asks for more.
        self.assertEqual(pipe.planned(), ('recon', 'seal'))
        for name in pipe.stages:
            pipe.summary['stages'][name] = dict(state='succeeded', result={})
        pipe.close()
        self.assertEqual((pipe.summary['state'], pipe.summary['pipeline_complete'], pipe.summary['state_reason']),
                         ('succeeded', True, None))
        for profile in ('video-human-multi', 'video-human-single'):
            (inp / 'task.md').write_text(f'profile: {profile}\nReconstruct the scene.\n', encoding='utf-8')
            input_edit.write_manifest(inp)
            for stages, planned in ((None, ('recon', 'seal')), (driver_run.STAGES, ('recon', 'seal', 'episodes', 'assemble'))):
                full = driver_run.Pipeline(inp, root / f'{profile}-{len(planned)}', ports=SimpleNamespace(), stages=stages)
                self.assertEqual(full.planned(), planned)  # human2sim has no review


class SettledStartTests(unittest.TestCase):
    def test_hum18_uses_settled_slide_position(self):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.base.tasks.definition import Goal

        path = _temp_dir(self) / 'settled.npz'
        execution = mock.Mock()
        execution.snapshot.return_value = dict(time_s=1., body_q=[], joint_q=[0., .15])
        joint = dict(label='cabinet/slide', type='PRISMATIC', q_start=1)
        final_stills.settle_scene(
            'scene.json', path, load_project=lambda _: (SimpleNamespace(control_hz=10), None),
            compile_scene=lambda *a, **kw: execution,
            describe_articulations=lambda _: dict(entities=[dict(joints=[joint])]))
        run = SimpleNamespace(ports=SimpleNamespace(Goal=Goal, OnlineEvaluator=OnlineEvaluator))
        holds = driver_seal.settled_start_holds(run, path)
        goal = dict(kind='object_joint', subject='cabinet/slide')
        self.assertTrue(holds(dict(goal, lower=.14)))
        self.assertFalse(holds(dict(goal, upper=.01)))


class DynamicSkippedStageCheckTests(unittest.TestCase):
    def test_publish_trial_skipped_marks_trial_items_na_and_unblocks_seal(self):
        root = _temp_dir(self, 'skip-trial-')
        check_dir = root / 'check'
        store = root / 'plan-store'
        store.mkdir()
        seal_check.publish_trial(check_dir, store, {'plan_id': 'abc123'}, None, skipped='trial stage did not run')
        data = json.loads((check_dir / 'inputs/task.json').read_text(encoding='utf-8'))
        self.assertEqual(data['stage_skipped']['trial'], 'trial stage did not run')
        self.assertEqual(data['plan']['plan_id'], 'abc123')
        self.assertNotIn('driver_trial', data)

        # Normal human2sim Session: n/a and pass verdicts give no warning card (rubric v2: nothing blocks)
        agent = session.Session('video-human-multi')
        verdicts = [
            dict(id='TSK-01', target='scene', verdict='n/a', reason='trial stage did not run'),
            dict(id='TSK-03', target='scene', verdict='n/a', reason='trial stage did not run'),
            dict(id='PHY-09', target='scene', verdict='n/a', reason='trial stage did not run'),
            dict(id='GEN-06', target='revision', verdict='pass'),
            dict(id='GEN-07', target='revision', verdict='pass'),
            dict(id='COL-01', target='scene', verdict='pass'),
            dict(id='ROB-01', target='scene/arm', verdict='pass'),
            dict(id='ROB-03', target='scene/arm', verdict='pass'),
            dict(id='HUM-20', target='scene', verdict='pass'),
            dict(id='RUL-01', target='scene', verdict='pass'),
            dict(id='VIS-09', target='scene', verdict='pass'),
            dict(id='HUM-18', target='scene', verdict='pass'),
        ]
        cards = agent.warning_cards(verdicts, ran=agent.seal_modules(), modules=agent.seal_modules())
        self.assertEqual([c['id'] for c in cards if c['actor'] == 'agent'], [])
        self.assertEqual([c['id'] for c in cards if c['id'] in ('TSK-01', 'PHY-09')], [])

    def test_until_sealable_repairs_scene_without_calling_retrial(self):
        root = _temp_dir(self, 'repair-loop-')
        scene = root / 'scene'
        scene.mkdir()
        (scene / 'scene.json').write_text(json.dumps({'schema': 'ars.scene.v2', 'objects': []}), encoding='utf-8')
        subprocess.run(['git', 'init', '-q'], cwd=scene, check=True)
        repo = SceneRepo.open(scene / 'scene.json')
        repo.commit('init', {})
        workspace = root / 'workspace'
        workspace.mkdir()
        (workspace / 'task.json').write_text(json.dumps({'text': 'v1', 'goal': {'kind': 'all', 'of': []}}), encoding='utf-8')

        gate_calls = []
        turns = []
        retrial_called = []

        async def fake_seal_gate(run, stage, ws, sc, st, trial, accepted, built):
            gate_calls.append(len(gate_calls))
            if len(gate_calls) == 1:
                return dict(commit=repo.head(), card=root / 'sc1.json', reasons=['COL-01 fail'],
                            rows=[dict(id='COL-01', verdict='fail', reason='overlap')], cards=[], warnings=[], reported=[], framework=[])
            return dict(commit=repo.head(), card=root / 'sc2.json', reasons=[], rows=[], cards=[], warnings=[], reported=[], framework=[])

        async def fake_retrial(selected):
            retrial_called.append(selected)
            return {}, None, selected

        progress = [0]

        async def fake_turn(sess, msg):
            turns.append(msg)
            progress[0] += 1
            (workspace / 'task.json').write_text(json.dumps({'text': 'v2', 'goal': {'kind': 'all', 'of': []}}), encoding='utf-8')

        editor = SimpleNamespace(progress=lambda: progress[0], turn=fake_turn)
        run = SimpleNamespace(
            mode='scene',
            profile={'trial': 'agent'},
            ports=SimpleNamespace(SceneRepo=SceneRepo),
            agent=SimpleNamespace(event=lambda name, **kw: f'{name}:{kw.get("rows")}'),
        )
        stage = SimpleNamespace(seal_blocked='blocked')

        async def run_test():
            with mock.patch.object(driver_seal, 'seal_gate', side_effect=fake_seal_gate), \
                 mock.patch.object(driver_seal.pending_commits, 'settled', side_effect=lambda *a, **kw: asyncio.sleep(0)):
                return await driver_seal.until_sealable(
                    run, stage, editor, 'sess', workspace, scene, root / 'store', {'plan_id': 'p1'},
                    {'text': 'v1'}, None, {'plan_id': 'p1'}, retrial=fake_retrial,
                )

        gate, raw, trial, accepted = asyncio.run(run_test())
        self.assertEqual(len(gate_calls), 2)
        self.assertEqual(len(turns), 1)
        self.assertEqual(retrial_called, [])
        self.assertEqual(raw['text'], 'v2')
        self.assertIsNone(trial)
        self.assertEqual(accepted['plan_id'], 'p1')


class StaticRendersAndHandoverTests(unittest.TestCase):
    def _make_scene_repo(self, root):
        scene_dir = root / 'scene'
        scene_dir.mkdir(parents=True)
        scene_data = {
            'schema': 'ars.scene.v2',
            'name': 'demo_scene',
            'ground_height': 0.0,
            'objects': [],
            'robots': [],
            'camera_rig': {
                'schema': 'ars.camera-rig.v1',
                'cameras': [
                    {
                        'id': 'cam_main', 'model': 'pinhole', 'width': 352, 'height': 256,
                        'intrinsics': {'fx': 300.0, 'fy': 300.0, 'cx': 176.0, 'cy': 128.0},
                        'mount': {'kind': 'world', 'position': [0.0, -1.5, 1.0], 'quaternion': [0.0, 0.0, 0.0, 1.0]},
                    },
                    {
                        'id': 'cam_top', 'model': 'pinhole', 'width': 320, 'height': 240,
                        'intrinsics': {'fx': 300.0, 'fy': 300.0, 'cx': 160.0, 'cy': 120.0},
                        'mount': {'kind': 'world', 'position': [0.0, 0.0, 2.5], 'quaternion': [0.0, 0.0, 0.0, 1.0]},
                    },
                ],
            },
        }
        (scene_dir / 'scene.json').write_text(json.dumps(scene_data, indent=1) + '\n', encoding='utf-8')
        (scene_dir / 'log.md').write_text(
            '## Understanding\nObserved tabletop scene with mug and tray.\n\n## Build 1\nBuilt layout and lighting.\n',
            encoding='utf-8',
        )
        (scene_dir / 'evidence').mkdir()
        cam_est = {
            'frames': [
                {'frame_id': 0, 'width': 352, 'height': 256,
                 'intrinsic_matrix': [[300.0, 0.0, 176.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]],
                 'camera_to_world_opencv': [[1, 0, 0, 0], [0, 0, 1, -1.5], [0, -1, 0, 1.0], [0, 0, 0, 1]]},
                {'frame_id': 5, 'width': 352, 'height': 256,
                 'intrinsic_matrix': [[300.0, 0.0, 176.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]],
                 'camera_to_world_opencv': [[1, 0, 0, 0.5], [0, 0, 1, -1.2], [0, -1, 0, 1.1], [0, 0, 0, 1]]},
            ],
        }
        (scene_dir / 'evidence/cameras_est.json').write_text(json.dumps(cam_est, indent=1) + '\n', encoding='utf-8')
        (scene_dir / 'evidence/video.json').write_text(json.dumps({
            'cameras': {'path': 'evidence/cameras_est.json'},
            'frames': [{'frame': 0, 't_s': 0.0}, {'frame': 5, 't_s': 0.5}],
            'embodiment': {
                'human': {'excluded': True, 'cue': 'no person'},
                'cameras': [
                    {'id': 'cam_main', 'from_frame': 0},
                    {'id': 'cam_top', 'placed': True, 'cue': 'top-down overview'},
                ],
            },
        }, indent=1) + '\n', encoding='utf-8')
        vdir = scene_dir / '.recon/video/sample'
        _write_rgb(vdir / 'frame_0.jpg', (80, 90, 100))
        _write_rgb(vdir / 'frame_5.jpg', (100, 85, 75))
        (vdir / 'index.json').write_text(json.dumps({
            'schema': 'scene-recon.video.v1',
            'frames': [
                {'frame': 0, 't_s': 0.0, 'file': 'frame_0.jpg'},
                {'frame': 5, 't_s': 0.5, 'file': 'frame_5.jpg'},
            ],
        }), encoding='utf-8')
        subprocess.run(['git', 'init', '-q'], cwd=scene_dir, check=True)
        repo = SceneRepo.open(scene_dir / 'scene.json')
        repo.commit('Initial scene', {})
        return scene_dir, repo

    def test_final_stills_mixed_heights_blank_fallback_and_vis09(self):
        root = _temp_dir(self, 'final-stills-')
        scene_dir, repo = self._make_scene_repo(root)
        head = repo.head()
        out = root / 'stills-out'
        calls = []

        def fake_render_recording(samples, out_path, *, scene, scene_commit, renderer, options, stills, video,
                                  cameras, extra_cameras, size, device, cache, overlay, heights):
            self.assertIsInstance(out_path, dict)
            self.assertEqual(set(out_path), set(cameras))
            self.assertGreater(len(set(heights.values())), 1)
            calls.append((renderer, list(cameras)))
            if renderer == 'ovrtx_reference':
                out_dir = Path(next(iter(out_path.values()))).parent
                out_dir.mkdir(parents=True, exist_ok=True)
                return {
                    cam: dict(schema='ars.recording-video.v1', renderer=renderer, ray_traced=True,
                              provenance=dict(used='scene', source=str(scene), commit=scene_commit), cameras=[cam],
                              stills=[dict(view=cam, time_s=0.0, path=str(_write_rgb(out_dir / f'blk_{cam}.png', (0, 0, 0))),
                                           content=dict(p99=0.0, foreground=0.0, mean=0.0, std=0.0))],
                              status='PASS', problems=[], warnings=[])
                    for cam in cameras
                }
            per_view = {}
            for idx, cam in enumerate(cameras):
                out_dir = Path(out_path[cam]).parent
                out_dir.mkdir(parents=True, exist_ok=True)
                png = _write_rgb(out_dir / f'raw_{cam}.png', (70 + idx * 20, 95, 110))
                per_view[cam] = dict(
                    schema='ars.recording-video.v1', renderer=renderer, ray_traced=True,
                    provenance=dict(used='scene', source=str(scene), commit=scene_commit), cameras=[cam],
                    stills=[dict(view=cam, time_s=0.0, path=str(png),
                                 content=dict(p99=0.72, foreground=0.35, mean=0.42, std=0.14))],
                    status='PASS', problems=[], warnings=[],
                )
            return per_view

        choice = SimpleNamespace(final='ovrtx', note='RTX PRO 5000')
        record = final_stills.render(
            scene_dir / 'scene.json', out, render_recording=fake_render_recording, commit=head,
            profile='auto', host_choice=lambda ordinal=0: choice, settle_s=0.0, source_root=scene_dir,
        )
        self.assertEqual([c[0] for c in calls], ['ovrtx_reference', 'nyx_reference'])
        self.assertEqual(record['renderer'], 'nyx_reference')
        self.assertEqual(record['profile'], 'nyx')
        self.assertEqual([r['view'] for r in record['stills']], ['cam_main', 'cam_top', 'video_frame_5'])
        self.assertEqual([r['view'] for r in record['side_by_side']], ['cam_main', 'video_frame_5'])
        self.assertTrue((out / record['contact_sheet']['file']).is_file())

        target = scene_dir / final_stills.DIR
        shutil.copytree(out, target)
        final_stills.scene_relative(scene_dir)
        repo.commit('Final stills (seal render)', {})
        ws = SimpleNamespace(root=scene_dir, profile='video-human')
        rubric = Rubric()
        ctx = SimpleNamespace(
            ws=ws, commit=repo.head(), scene=json.loads((scene_dir / 'scene.json').read_text(encoding='utf-8')),
            rubric=ForChecks(rubric, session.load_profile('video-human-multi')['features']),
            thresholds=rubric.thresholds, th=lambda item, key: rubric.thresholds[item][key],
        )
        verdicts = final_check.check_stills_render(ctx, None, final_check.content_limits(ctx))
        self.assertEqual(verdicts[0]['verdict'], 'pass', verdicts[0])
        self.assertEqual(verdicts[0]['measure']['stills'], 3)
        self.assertEqual(verdicts[0]['measure']['side_by_side'], 2)

    # Only the simulated hang should have a startup deadline.
    @mock.patch.dict(final_stills.final_video.PROFILES['nyx'], renderers=('nyx_reference',))
    def test_final_stills_child_timeout_falls_back_to_nyx(self):
        root = _temp_dir(self, 'stills-timeout-')
        scene_dir, repo = self._make_scene_repo(root)
        out = root / 'stills-out'
        helper = root / 'fake_part.py'
        helper.write_text(
            'import json, sys, time\n'
            'from pathlib import Path\n'
            'from PIL import Image\n'
            'spec_p = Path(sys.argv[1])\n'
            'spec = json.loads(spec_p.read_text(encoding="utf-8"))\n'
            'if spec["renderer"] == "ovrtx_reference":\n'
            '    time.sleep(5)\n'
            'per_view = {}\n'
            'for cam, target in spec["out_map"].items():\n'
            '    p = Path(target).with_suffix(".png")\n'
            '    p.parent.mkdir(parents=True, exist_ok=True)\n'
            '    Image.new("RGB", (64, 48), (110, 120, 130)).save(p)\n'
            '    per_view[cam] = dict(schema="ars.recording-video.v1", renderer=spec["renderer"], ray_traced=True,\n'
            '                         provenance=dict(used="scene", commit=spec["scene_commit"]), cameras=[cam],\n'
            '                         stills=[dict(view=cam, time_s=0.0, path=str(p),\n'
            '                                      content=dict(p99=0.6, foreground=0.4, mean=0.45, std=0.1))],\n'
            '                         status="PASS", problems=[], warnings=[])\n'
            'Path(str(spec_p) + ".result").write_text(json.dumps(dict(kind="ok", summary=per_view)), encoding="utf-8")\n',
            encoding='utf-8',
        )
        choice = SimpleNamespace(final='ovrtx', note='simulated hang')
        record = final_stills.render(
            scene_dir / 'scene.json', out, render_recording=None, commit=repo.head(),
            profile='auto', host_choice=lambda ordinal=0: choice, settle_s=0.0, source_root=scene_dir,
            part_command=(sys.executable, str(helper)), attempt_timeout_s=0.4,
        )
        self.assertEqual(record['renderer'], 'nyx_reference')
        self.assertEqual(len(record['fallback']), 1)
        self.assertIn('timed out', record['fallback'][0]['error'])

    def test_scene_only_seal_handover_preserves_goal_plan_and_marks_missing(self):
        root = _temp_dir(self, 'scene-handover-')
        scene_dir, repo = self._make_scene_repo(root)
        stills_dir = scene_dir / final_stills.DIR
        stills_dir.mkdir(parents=True)
        _write_rgb(stills_dir / 'cam_main.png', (90, 100, 110))
        _write_rgb(stills_dir / 'side_by_side_cam_main_frame0.jpg', (90, 100, 110))
        _write_rgb(stills_dir / 'contact_sheet.png', (90, 100, 110))
        (stills_dir / 'render_summary.json').write_text(json.dumps({'ray_traced': True}), encoding='utf-8')
        (stills_dir / 'final_stills.json').write_text(json.dumps({
            'schema': final_stills.SCHEMA, 'scene_commit': repo.head(), 'settle_s': 1.0, 'settle_finite': True,
            'profile': 'nyx', 'renderer': 'nyx_reference', 'ray_traced': True,
            'renderer_choice': {'requested': 'auto', 'profile': 'nyx', 'note': 'test'},
            'summary': 'render_summary.json',
            'stills': [{'view': 'cam_main', 'kind': 'designated', 'frame': 0, 'still': 'cam_main.png'}],
            'side_by_side': [{'view': 'cam_main', 'frame': 0, 'side_by_side': 'side_by_side_cam_main_frame0.jpg'}],
            'contact_sheet': {'file': 'contact_sheet.png', 'views': ['cam_main']},
        }), encoding='utf-8')
        repo.commit('Final stills (seal render)', {})
        recon_bundle = root / 'scene.arsrecon'
        project_bundle.pack_recon(scene_dir, recon_bundle)
        seal_root = root / 'seal'
        seal_root.mkdir()
        scene_bundle = seal_root / 'scene.arsscene'
        project_bundle.seal(recon_bundle, repo.head(), robot_manager=None, out=scene_bundle, plan=None, validate=lambda s, w: None)

        inputs_dir = root / 'inputs'
        inputs_dir.mkdir()
        (inputs_dir / 'manifest.json').write_text(json.dumps({'schema': 'ars.inputs.v1'}), encoding='utf-8')
        records_dir = scene_dir / '.agent/records/evidence'
        records_dir.mkdir(parents=True)
        (records_dir / 'task-card.json').write_text(json.dumps({'statement': 'place mug'}), encoding='utf-8')
        (records_dir / 'params.json').write_text(json.dumps({'params': []}), encoding='utf-8')
        fake_run = SimpleNamespace(
            agent=SimpleNamespace(id='video-human-multi'),
            inputs=inputs_dir,
            ports=SimpleNamespace(open_scene=project_bundle.open_scene),
            summary={},
        )
        fake_stage = SimpleNamespace(root=seal_root)
        goal = {'kind': 'in_region', 'subject': 'mug', 'region': [0, 0, 0, 1, 1, 1]}
        recon = {
            'scene': str(scene_dir / 'scene.json'), 'recon': str(recon_bundle),
            'commit': repo.head(), 'plan_id': 'plan-sha-1',
            'task': {'text': 'Put the mug on the tray.', 'goal': goal},
        }
        res = driver_seal._write_scene_only_handover(fake_run, fake_stage, recon, scene_bundle, 'deadbeef')
        self.assertEqual(res['seal_kind'], 'scene-only')
        self.assertTrue((seal_root / 'scene/scene.json').is_file())
        self.assertTrue((seal_root / 'renders/contact_sheet.png').is_file())
        rec = json.loads((seal_root / 'scene-seal.json').read_text(encoding='utf-8'))
        self.assertEqual(rec['seal_kind'], 'scene-only')
        self.assertEqual(rec['plan_id'], 'plan-sha-1')
        self.assertEqual(rec['task_text'], 'Put the mug on the tray.')
        self.assertEqual(rec['goal'], goal)
        self.assertIn('trial', rec['missing_for_task'])
        self.assertNotIn('goal', rec['missing_for_task'])
        self.assertNotIn('plan', rec['missing_for_task'])
        self.assertNotIn('task_card', rec['missing_for_task'])
        self.assertEqual(fake_run.summary['seal_kind'], 'scene-only')


if __name__ == '__main__':
    unittest.main()
