"""A trial whose first judged sample reads the execution starts on a real editor/worker after the scene is built, as the
h2s driver starts it (open_editor, driver trial task, Episode.start). The worker serves the trial request on a transport
thread while only its owner thread may touch the execution; contact_force leaves read the solved contacts (worker
judged), so the start has to be judged on the owner (G21: a 2-hour h2s recon ended at trial start with
'execution must be accessed from its owning thread')."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage
from ars.front.cli.main import pipeline_ports
from ars.base.project.scene_repo import SceneRepo
from test_pipeline import fixture
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver.editor import open_editor

REPO = Path(__file__).resolve().parents[2]


class TrialStartOnTheOwner(unittest.IsolatedAsyncioTestCase):
    async def test_contact_force_goal_starts_and_is_judged(self):
        root = Path(tempfile.mkdtemp(prefix='trial-start-', dir=os.environ['ARS_TEST_TMP']))
        inputs, scene = root/'inputs', root/'scene'
        inputs.mkdir()
        (inputs/'task.md').write_text('Keep the box resting.')
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        fixture(scene)
        path = scene/'scene.json'
        raw = json.loads(path.read_text())
        raw['bodies'] = [dict(name='box', position=[1, 0, .3], half_extents=[.02]*3)]
        path.write_text(json.dumps(raw))
        SceneRepo.open(path).commit('Add a free body', {})
        pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon')
        pipeline.device = 'cpu'
        pipeline.candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        stage = Stage(root/'stage', 'recon', pipeline.ports)
        # Satisfied from the first sample: the box touches nothing, so its summed contact force stays 0 N.
        goal = dict(kind='all', of=[dict(kind='contact_force', subject='box', lower=0, upper=1000),
                                    dict(kind='body_axis', subject='box', index=0, lower=.9, upper=1.1)])
        async with open_editor(pipeline, stage, path, root) as editor:
            episode = editor.startup.episode
            task = driver_trial.task(pipeline, dict(schema='ars.task.v2', name='rest', max_steps=50, goal=goal), path)
            started = await episode.start(task)
            self.assertEqual(started['state'], 'running')
            await asyncio.wait_for(episode.runner, 60)
        self.assertEqual(episode.outcome['state'], 'succeeded', episode.outcome)


if __name__ == '__main__':
    unittest.main()
