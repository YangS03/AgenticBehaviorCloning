import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage
from ars.app.evaluation.episode_replay import replay
from ars.base.project.scene_repo import SceneRepo
from ars.base.records.samples import read_samples
from ars.front.cli.main import pipeline_ports
from test_pipeline import ScriptedAgent, fixture
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver.editor import open_editor

# A powered slide: the drive pushes the target out once the script switches it on; `moved` is the trial's Goal.
SCRIPT = '''"""Motor for the fixture target slide."""
API_VERSION = 1


def step(ctx):
    if ctx.time >= ctx.params["start_s"]:
        ctx.set_target("target/slide", ctx.params["out_m"])
    if ctx.q("target/slide") > 0.03:
        ctx.state["moved"] = 1.0
'''
SIDECAR = dict(schema='ars.object-behavior.v1', state=[dict(name='moved', initial=0, lower=0, upper=1)],
               drives=[dict(joint='target/slide', ke=400, kd=40)],
               script=dict(path='drive.py', params=dict(start_s=0.02, out_m=0.06)))


class InstallingAgent(ScriptedAgent):
    receipts = []

    async def script(self, text):
        try:
            if text.startswith('Install'):  # version A never moves the target; version B is the one the trial runs
                for out_m in (0.0, 0.06):
                    sidecar = dict(SIDECAR, script=dict(SIDECAR['script'], params=dict(start_s=0.02, out_m=out_m)))
                    await self.call('ars_asset_stage', path='behaviors/motor/drive.py', text=SCRIPT.replace('0.03', str(0.03 + out_m / 100)))
                    await self.call('ars_asset_stage', path='behaviors/motor/motor.json', text=json.dumps(sidecar, indent=2))
                    self.receipts.append(await self.call('ars_scene_set_rules', constraints=[], rules=[],
                                                         behavior='.agent/behaviors/motor/motor.json', reload=True))
            else:
                for _ in range(40):
                    await self.call('ars_step', count=5)
                    await asyncio.sleep(.01)
        except Exception as exc:
            self.receipts.append(exc)
            raise


class BehaviorSidecarInstall(unittest.IsolatedAsyncioTestCase):
    async def test_build_tier_installs_a_behaviour_and_the_trial_replays(self):
        InstallingAgent.receipts = []
        root = Path(tempfile.mkdtemp(prefix='behavior-install-', dir=os.environ['ARS_TEST_TMP']))
        inputs, scene = root / 'inputs', root / 'scene'
        inputs.mkdir()
        (inputs / 'task.md').write_text('Run the motor.')
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        fixture(scene)
        path = scene / 'scene.json'
        pipeline = Pipeline(inputs, root / 'run', ports=pipeline_ports(), stages='recon')
        pipeline.device = 'cpu'
        pipeline.candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[2],
                                                     text=True).strip()
        self.assertIs(pipeline.profile['behaviour_scripts'], True)
        stage = Stage(root / 'stage', 'recon', pipeline.ports)
        with patch('ars.front.agent_terminal.session.service.BACKENDS', [InstallingAgent]):
            async with open_editor(pipeline, stage, path, root) as editor:
                agent = await editor.start(1)
                await editor.send(agent, 'Install the motor.')
                async with asyncio.timeout(600):
                    while len(InstallingAgent.receipts) < 2:
                        self.assertFalse(any(isinstance(r, Exception) for r in InstallingAgent.receipts), InstallingAgent.receipts)
                        await asyncio.sleep(.2)
                receipts = InstallingAgent.receipts
                self.assertFalse(any(isinstance(r, Exception) for r in receipts), receipts)
                self.assertEqual([r['status'] for r in receipts], ['RELOADED', 'RELOADED'])
                installed = (scene / 'behaviors/drive.py').read_bytes()
                digest = hashlib.sha256(installed).hexdigest()
                self.assertEqual(receipts[1]['behavior'], dict(sidecar='behaviors/motor.json', script='behaviors/drive.py',
                                                               script_sha256=digest))
                self.assertNotEqual(receipts[0]['behavior']['script_sha256'], digest)
                self.assertEqual(installed, (scene / '.agent/behaviors/motor/drive.py').read_bytes())
                self.assertEqual(json.loads(path.read_text())['behavior'], 'behaviors/motor.json')
                repo = SceneRepo.open(path)
                self.assertEqual(repo.git('ls-files', 'behaviors').split(), ['behaviors/drive.py', 'behaviors/motor.json'])
                self.assertFalse(repo.dirty())
                # The running worker pinned the re-installed script (hot reload of a script-only change).
                record = json.loads((Path(editor.startup.owner.worker.ready['access_file']).parent
                                     / 'behavior-script.json').read_text())
                self.assertEqual((record['sha256'], Path(record['path'])), (digest, (scene / 'behaviors/drive.py').resolve()))

                episode = editor.startup.episode
                task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='motor', max_steps=200,
                                          goal=dict(kind='object_state', subject='moved', lower=1, upper=1)), path)
                await episode.start(task, record_samples=True)
                await editor.send(agent, 'Run the motor.')
                await asyncio.wait_for(episode.runner, 120)
                self.assertEqual(episode.outcome['state'], 'succeeded', episode.outcome)
        source = read_samples(editor.directory / f'episode-{episode.id}-samples.npz')
        report = await asyncio.to_thread(replay, editor.directory, 1, 'cpu')
        self.assertTrue(report['replay_success'], report)
        self.assertTrue(report['goal_same'], report)
        self.assertEqual(report['samples'], len(source))
        actual = read_samples(report['samples_path'])
        for key in ('body_q', 'joint_q'):
            np.testing.assert_array_equal([s[key] for s in actual], [s[key] for s in source])
        self.assertEqual([s.get('object_states') for s in actual], [s.get('object_states') for s in source])
        self.assertEqual(source[-1]['object_states'], {'moved': 1.0})


if __name__ == '__main__':
    unittest.main()
