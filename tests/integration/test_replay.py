"""Real worker replay: Panda/2F-85 determinism and recording clocks, no model calls."""
import copy
import json
import math
import sys
import os
from pathlib import Path
import tempfile
import subprocess
from test_multicamera_observation import HEAD
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from ars.base.contracts.scene.repo import stored_reference
from ars.front.cli.main import pipeline_ports
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage, read, write, digest
from ars.agent_workflows_verified.driver.replay import ReplayRunner, comparisons, replay_samples
from ars.base.project.scene_repo import SceneRepo
from ars.world.scene.engine import preferred_device
from ars.agent_workflows_verified.driver import stage as driver_stage
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver.editor import open_editor
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow

ROOT = Path(__file__).resolve().parents[2]


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    pack = ROOT/'content/robots/assemblies/franka-panda-robotiq-2f85'
    manifest = pack/'manifest.json'
    initial = [0, 0, 0, -1.57079, 0, 1.57079, -.7853]
    # Resolve the calibrated four-bar gripper within the unchanged CUDA replay tolerance.
    write(root/'scene.json', dict(schema_version=1, solver='mujoco', control_hz=100, substeps=20,
        solver_iterations=100, ground_height=-1, bodies=[dict(name='item', position=[.8,0,.3], half_extents=[.02]*3)],
        robots=[dict(name='arm', pack=stored_reference(root, manifest),
                     source_root=stored_reference(root, pack),
                     position=[0,0,0], initial_joints=dict(zip(['joint'+str(i) for i in range(1,8)], initial)))]))
    subprocess.run(['git', 'init', '--initial-branch=main', str(root)], check=True, capture_output=True)
    SceneRepo.open(root/'scene.json').commit('Replay fixture', {})
    actions = [initial.copy() for _ in range(5)]
    for i, row in enumerate(actions):row[0] += i * .01
    recording = dict(control=dict(t_s=[0,.034,.068,.102,.136]), initial=dict(joint_positions=initial, gripper_position=0),
        actions=dict(joint_position=actions, gripper_position=[0,.1,.2,.1,0]), principal_camera='exterior')
    mapping = dict(instance='arm', joints=['actuator'+str(i) for i in range(1,8)],
                   gripper=dict(actuator='gripper__fingers_actuator', map=[[0,0],[1,255]]))
    return recording, mapping


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    device = os.environ.get('ARS_TEST_DEVICE') or preferred_device()

    def test_reference_replay_cli(self):
        root = Path(tempfile.mkdtemp(prefix='replay-cli-', dir=os.environ['ARS_TEST_TMP']))
        scene = root/'scene'
        recording, _ = fixture(scene)
        write(root/'recording.json', recording)
        write(root/'task.json', dict(schema='ars.task.v2', name='replay-test', max_steps=100,
            goal=dict(kind='body_axis', subject='item', index=0, lower=2, upper=2.01)))
        def replay(path):
            proc = subprocess.run([sys.executable, '-m', 'ars', 'replay', str(scene), str(path),
                                   '--device', self.device.split(':')[0], '--out', str(root/'out')],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)
        first = replay(root/'recording.json')
        self.assertIsNone(first['deviation'])
        report = read(first['replay_path'])
        self.assertEqual(report['schema'], 'ars.replay.v2')
        samples_path = Path(first['replay_path']).parent / report['samples']['file']
        self.assertEqual(samples_path.suffix, '.npz')
        self.assertTrue(samples_path.is_file())
        self.assertEqual(len(replay_samples(first['replay_path'])), 6)
        second = replay(first['replay_path'])
        self.assertFalse(second['goal_results']['success'])
        metrics = second['deviation']
        self.assertEqual(metrics['matched_steps'], 6)
        for key in ('joint_coordinate', 'tcp_m', 'object_m'):
            self.assertLessEqual(metrics['final'][key], metrics['max'][key])
            self.assertLessEqual(metrics['max'][key], 0 if self.device == 'cpu' else 1e-5)

    async def test_determinism_alignment_and_clock_fallback(self):
        root = Path(tempfile.mkdtemp(prefix='replay-', dir=os.environ['ARS_TEST_TMP']))
        inputs = root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Replay fixture.\nRobots: fixture.')
        recording, mapping = fixture(root/'scene')
        Image.new('RGB', (32,24), 'gray').save(inputs/'frame.png')
        write(inputs/'cameras.json', dict(frames=[dict(frame_id=i, file='frame.png', width=32, height=24,
            intrinsic_matrix=[[30,0,16],[0,30,12],[0,0,1]],
            camera_to_world_opencv=[[1,0,0,0],[0,-1,0,0],[0,0,-1,2],[0,0,0,1]],
            camera='exterior', t_s=t) for i,t in enumerate(recording['control']['t_s'])]))
        import av
        video = inputs/'source.mp4'
        with av.open(str(video), 'w') as container:
            stream = container.add_stream('mpeg4', rate=25)
            stream.width, stream.height, stream.pix_fmt = 32, 24, 'yuv420p'
            for _ in range(5):
                frame = av.VideoFrame.from_ndarray(np.zeros((24,32,3), dtype=np.uint8), format='rgb24')
                for packet in stream.encode(frame):container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon')
        pipeline.device = self.device
        pipeline.candidate = HEAD
        results = []
        for i in range(4):
            directory = root/f'case-{i}'
            directory.mkdir()
            stage = Stage(directory, 'recon', pipeline.ports)
            async with open_editor(pipeline, stage, root/'scene/scene.json', directory) as editor:
                recorded = copy.deepcopy(recording)
                if i >= 2:
                    recorded['control'] = {}
                    if i == 2:recorded['metadata'] = dict(control_hz=25)
                task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='replay-test', max_steps=100,
                    goal=dict(kind='body_axis', subject='item', index=0, lower=2, upper=2.01)), root/'scene/scene.json')
                runner = ReplayRunner(editor.startup.episode, editor.service.tools.bridge, recorded, mapping, video=video)
                commanded, send = [], runner.write
                async def record(name, payload, sample):
                    if name == 'actuators':commanded.append(payload['values'][mapping['gripper']['actuator']])
                    return await send(name, payload, sample)
                runner.write = record
                result = await runner.run(task)
                report = read(result['replay_path'])
                self.assertEqual(result['outcome']['state'], 'failed', result)
                self.assertEqual(report['recording'], recorded)
                # The gripper map sends the recorded openings as joint_target waypoints; the control stack ramps the
                # actuator input toward them at the gripper's speed limit, so the sampled inputs lag the commands.
                self.assertEqual(commanded, [0,25.5,51,25.5,0])
                sampled = [s['state']['model_robots'][0]['inputs'][mapping['gripper']['actuator']]
                          for s in replay_samples(result['replay_path'])[1:]]
                self.assertTrue(all(0 <= v <= 51 for v in sampled), sampled)
                self.assertEqual(sampled[:3], sorted(sampled[:3]), sampled)
                self.assertGreater(sampled[2], 0, sampled)
                self.assertLess(report['initial_joint_error_rad'], 1e-5)
                self.assertLessEqual(report['alignment_error_max_s'], .005 + 1e-9)
                self.assertEqual([r['steps'] for r in report['receipts']], [3,4,3,4,3] if i < 2 else [4]*5)
                self.assertEqual(report['clock_assumption'] is None, i < 2)
                if i == 0:
                    Image.new('L', (32,24), 255).save(root/'scene/mask.png')
                    write(root/'scene/evidence/video.json', dict(comparisons=[dict(frame=4, object='item',
                        mask=dict(path='mask.png', sha256=digest(root/'scene/mask.png'), level='inferred', cue='fixture silhouette'))]))
                    path = comparisons(editor.service.tools.bridge, recorded, inputs/'cameras.json', root/'scene', result['replay_path'], ports=pipeline.ports)
                    rows = read(path)
                    self.assertEqual(len(rows), 5)
                    self.assertIn('offset_px', rows[-1]['objects'][0])
                    self.assertTrue(all(Path(r['beside']).is_file() for r in rows))
                results.append(replay_samples(result['replay_path']))
        for left,right in ((0,1),(2,3)):
            actual = [s['state']['body_q'] for s in results[left]]
            expected = [s['state']['body_q'] for s in results[right]]
            if self.device == 'cpu':
                np.testing.assert_array_equal(actual, expected)
            else:
                # CUDA contact accumulation order is not bitwise reproducible.
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


    async def test_multichannel_recording_cpu(self):
        from ars.world.robots.parts.provision import provision
        from ars.base.contracts.recording.replay_mapping import affine
        root = Path(tempfile.mkdtemp(prefix='multichannel-replay-', dir=os.environ['ARS_TEST_TMP']))
        inputs = root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Replay fixture.\nRobots: 1 ALOHA with parallel grippers.')
        recording = read(ROOT/'tests/fixtures/replay/aloha-coffee-2s.json')
        write(inputs/'recording.json', recording)
        row = dict(entry='aloha', names=['ALOHA'], pack='content/robots/assemblies/aloha', end_effectors=['parallel grippers'])
        resolved = dict(status='resolved', reason='fixture index', entry=row, instances=['robot_1'])
        # The fixture index names the robot for routing too (else video-replay-compose) and for provisioning.
        ports = pipeline_ports()
        ports.resolve_robots = lambda text, library: resolved
        pipeline = Pipeline(inputs, root/'run', ports=ports, stages='recon')
        self.assertEqual(pipeline.profile['id'], 'video-replay')
        pipeline.device, pipeline.candidate = 'cpu', HEAD
        workspace = root/'workspace'
        workspace.mkdir()
        with patch('ars.world.robots.parts.provision.resolve', return_value=resolved):
            robots, _ = driver_stage.prepare_inputs(pipeline, workspace, r2s_flow.recorded_robots)
        robot = robots['robots'][0]
        self.assertEqual({c['kind'] for c in robot['channels'].values()}, {'arm', 'gripper'})
        self.assertNotIn('gripper', robot)
        self.assertEqual(len(robot['scene']['initial_joints']), 14)
        scene = root/'scene'
        scene.mkdir()
        write(scene/'scene.json', dict(schema_version=1, solver='mujoco', control_hz=50, substeps=10,
            ground_height=-1, bodies=[dict(name='item', position=[2,0,.3], half_extents=[.02]*3)],
            robots=[robot['scene']]))
        subprocess.run(['git', 'init', '--initial-branch=main', str(scene)], check=True, capture_output=True)
        SceneRepo.open(scene/'scene.json').commit('Multi-channel replay fixture', {})
        stage = Stage(root/'stage', 'recon', pipeline.ports)
        mapping = robots['replay_default']
        async with open_editor(pipeline, stage, scene/'scene.json', workspace) as editor:
            task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='multichannel', max_steps=200,
                goal=dict(kind='body_axis', subject='item', index=0, lower=3, upper=3.01)), scene/'scene.json')
            runner = ReplayRunner(editor.startup.episode, editor.service.tools.bridge, recording, mapping, robots=robots['robots'])
            result = await runner.run(task)
        report = read(result['replay_path'])
        self.assertEqual(len(report['receipts']), 100)
        self.assertEqual(len(report['bindings']), 4)
        self.assertLess(report['initial_joint_error_rad'], 1e-5)
        self.assertTrue(all(b['initial_joint_errors'] for b in report['bindings']))
        for index, sample in enumerate(replay_samples(result['replay_path'])[1:]):
            actual = sample['state']['model_robots'][0]['inputs']
            for binding in mapping['bindings']:
                expected = affine(recording['streams'][binding['stream']]['values'][index], binding['map'])
                np.testing.assert_allclose([actual[a] for a in binding['actuators']], expected, rtol=0, atol=1e-6)


    async def test_virtual_base_hold_and_track_cpu(self):
        """G1 floating6: a 5 s hold at q = 0, then a 2 s recorded G1 WBT base walk (025, 0.42 m; no ground contact)."""
        from ars.base.contracts.recording.replay_mapping import targets
        from ars.agent_workflows_verified.driver.replay import base_error
        root = Path(tempfile.mkdtemp(prefix='virtual-base-', dir=os.environ['ARS_TEST_TMP']))
        inputs = root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Replay fixture.\nRobots: 1 G1 floating base.')
        recording = read(ROOT/'tests/fixtures/replay/g1wbt-base-2s.json')
        stream, times = recording['streams']['base_pose'], recording['control']['t_s']
        hold = 150
        recording['control']['t_s'] = [k/30 for k in range(hold)] + [5 + t for t in times]
        stream['values'] = [stream['values'][0]]*hold + stream['values']
        write(inputs/'recording.json', recording)
        pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon')
        pipeline.device, pipeline.candidate = 'cpu', HEAD
        workspace = root/'workspace'
        workspace.mkdir()
        row = dict(entry='g1-floating6', names=['G1'], pack='tests/fixtures/robots/g1-floating6')
        with patch('ars.world.robots.parts.provision.resolve', return_value=dict(status='resolved', reason='fixture index',
                   entry=row, instances=['robot_1'])):
            robots, _ = driver_stage.prepare_inputs(pipeline, workspace, r2s_flow.recorded_robots)
        robot = robots['robots'][0]
        self.assertEqual(robot['base']['kind'], 'floating6')
        names = robot['channels']['base']['actuators']
        mapping = dict(schema='ars.replay-mapping.v2', ignored={},
                       bindings=[dict(instance='robot_1', stream='base_pose', actuators=names, transform='relative_pose')])
        scene = root/'scene'
        scene.mkdir()
        write(scene/'scene.json', dict(schema_version=1, solver='mujoco', control_hz=60, substeps=8,
            ground_height=-10, bodies=[dict(name='item', position=[3,0,.3], half_extents=[.02]*3)], robots=[robot['scene']]))
        subprocess.run(['git', 'init', '--initial-branch=main', str(scene)], check=True, capture_output=True)
        SceneRepo.open(scene/'scene.json').commit('Virtual base fixture', {})
        stage = Stage(root/'stage', 'recon', pipeline.ports)
        async with open_editor(pipeline, stage, scene/'scene.json', workspace) as editor:
            task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='virtual-base', max_steps=600,
                goal=dict(kind='body_axis', subject='item', index=0, lower=4, upper=4.01)), scene/'scene.json')
            runner = ReplayRunner(editor.startup.episode, editor.service.tools.bridge, recording, mapping,
                                  robots=robots['robots'], worker_command=pipeline.ports.worker_command)
            result = await runner.run(task)
        report = read(result['replay_path'])
        samples = replay_samples(result['replay_path'])
        track, = report['base_tracks']
        rows = read(track['path'])['samples']
        self.assertEqual([r['t_s'] for r in rows], [s['state']['time_s'] for s in samples])
        self.assertTrue(all(record is not None for record in runner.contact_records[1:]))
        self.assertEqual(len(runner.contact_records), len(samples))
        driver_trial.diagnose(pipeline, result, robots['robots'], samples, contacts=runner.contact_records,
                           contacts_reason=report['contacts']['reason'], recording=recording, mapping=mapping)
        diagnostics = read(result['diagnostics']['path'])
        self.assertEqual(diagnostics['samples'], len(rows))
        self.assertTrue(diagnostics['contacts']['complete'])
        base = report['base'][0]
        self.assertEqual((base['instance'], base['kind'], base['mode'], base['balance']),
                         ('robot_1', 'floating6', 'track_pose', 'not validated'))
        expected = targets(stream, mapping['bindings'][0], recording['control']['t_s'])
        joints = robot['channels']['base']['servo_joints']
        errors = []
        for k, sample in enumerate(samples):
            state = sample['state']
            coordinates = state['model_robots'][0]['coordinates']
            errors.append(base_error([state['joint_q'][coordinates[j]] for j in joints], expected[min(k, len(expected)-1)]))
        drift = max(e[0] for e in errors[:hold+1])
        track = errors[hold+1:]
        print(f'virtual base hold drift {drift*1e3:.3f} mm; 2 s track max {max(e[0] for e in track)*1e3:.2f} mm, '
              f'{max(e[1] for e in track):.3f} deg, rms {math.sqrt(np.mean([e[0]**2 for e in track]))*1e3:.2f} mm')
        self.assertLessEqual(drift, 1e-3)
        self.assertAlmostEqual(base['position_error_max_m'], max(e[0] for e in errors), places=12)
