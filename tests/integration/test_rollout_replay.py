import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage
from ars.front.cli.main import pipeline_ports
from ars.base.records.samples import read_samples
from ars.app.evaluation.episode_replay import replay
from ars.base.project.scene_repo import SceneRepo
from test_pipeline import ScriptedAgent, fixture
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver.editor import open_editor


class MovingAgent(ScriptedAgent):
    async def script(self, text):
        await self.call('ars_actuators', instance='arm', values={'drive': .1})
        await self.call('ars_step', count=30)


class RolloutReplay(unittest.IsolatedAsyncioTestCase):
    async def episode(self, device, *, record_samples=True):
        root = Path(tempfile.mkdtemp(prefix='rollout-replay-', dir=os.environ['ARS_TEST_TMP']))
        inputs, scene = root/'inputs', root/'scene'
        inputs.mkdir()
        (inputs/'task.md').write_text('Move the fixture arm.')
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        fixture(scene)
        path = scene/'scene.json'
        raw = json.loads(path.read_text())
        raw['bodies'] = [dict(name='box', position=[1, 0, .3], half_extents=[.02]*3)]
        path.write_text(json.dumps(raw))
        SceneRepo.open(path).commit('Add replay free body', {})
        pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon')
        pipeline.device = device
        pipeline.candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[2], text=True).strip()
        stage = Stage(root/'stage', 'recon', pipeline.ports)
        with patch('ars.front.agent_terminal.session.service.BACKENDS', [MovingAgent]):
            await self.record(pipeline, stage, path, root, device, record_samples)

    async def record(self, pipeline, stage, path, root, device, record_samples):
        async with open_editor(pipeline, stage, path, root) as editor:
            episode = editor.startup.episode
            task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='move', max_steps=20,
                goal=dict(kind='body_axis', subject='box', index=2, lower=0, upper=.22)), path)
            await episode.start(task, record_samples=record_samples)
            agent = await editor.start(1)
            await editor.send(agent, 'Move the arm.')
            await asyncio.wait_for(episode.runner, 30)
            self.assertEqual(episode.outcome['state'], 'succeeded')
        sample_path = editor.directory/f'episode-{episode.id}-samples.npz'
        if not record_samples:
            self.assertFalse(sample_path.exists())
            journal = editor.directory/f'episode-{episode.id}-commands.json'
            data = json.loads(journal.read_bytes())
            data['candidate_commit'] = '0'*40
            journal.write_text(json.dumps(data))
            report = await asyncio.to_thread(replay, editor.directory, 1, device)
            self.assertFalse(report['code_match']['same'])
            self.assertIsNone(report['deviations'])
            self.assertEqual(report['reason'], 'no recorded samples')
            self.assertTrue(report['replay_success'])
            self.assertGreater(len(read_samples(report['samples_path'])), 1)
            restored = await asyncio.to_thread(replay, editor.directory, 1, device, from_worker=episode.worker_dir)
            self.assertTrue(restored['replay_success'])
            self.assertEqual(json.loads(journal.read_bytes())['commands'], data['commands'])
            return
        source = read_samples(sample_path)
        other = 'cpu' if device != 'cpu' else 'cuda' if wp.is_cuda_available() else None
        for target in filter(None, (device, device, other)):
            report = await asyncio.to_thread(replay, editor.directory, 1, target)
            print(json.dumps(dict(source=str(editor.directory), source_device=device, **report)), flush=True)
            self.assertEqual(report['samples'], len(source))
            self.assertIn('bodies/box/position_m', report['deviations'])
            self.assertTrue(any(key.startswith('tcp/') for key in report['deviations']))
            self.assertTrue(any(key.startswith('joints/') for key in report['deviations']))
            if device == target:
                self.assertTrue(report['goal_same'])
                actual = read_samples(report['samples_path'])
                for key in ('body_q', 'joint_q'):
                    observed, expected = [s[key] for s in actual], [s[key] for s in source]
                    if device == 'cpu':
                        np.testing.assert_array_equal(observed, expected)
                    else:
                        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-5)

    async def test_cpu(self):
        await self.episode('cpu')

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    async def test_cuda(self):
        await self.episode('cuda')

    async def test_without_samples(self):
        await self.episode('cpu', record_samples=False)
