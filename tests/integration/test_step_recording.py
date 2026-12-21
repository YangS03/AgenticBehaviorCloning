"""Headless record sampling observes a single unpaced batch at simulation cadence."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ars.base.records.artifacts import RunContext
from ars.base.records.frames import read_frame
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.media.record import StepRecorder
from ars.app.runtime.session.worker import step_pacing
from ars.world.scene.compiler import compile_scene


class StepRecordingTests(unittest.TestCase):
    def test_headless_batch_records_each_sample_step_with_pacing_off(self):
        temp=tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        def context():return RunContext.create(task_id='step-recording',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
        commands=context();recording=context()
        config=load_project(Path(__file__).resolve().parents[2]/'tests/fixtures/drop.json')[0]
        execution=compile_scene(config,device='cpu',use_cuda_graph=False,cache=commands.cache)
        self.addCleanup(execution.close)
        recorder=StepRecorder(execution,recording,every=3,steps=10)
        service=CommandService(execution,commands,step_sample=recorder.sample)
        self.addCleanup(service.close)
        with patch.dict(os.environ,ARS_STEP_PACING='off'):
            self.assertFalse(step_pacing())
            receipt=service.execute(dict(schema='ars.command.v1',request_id='batch',generation=0,name='step',payload={'count':10}))
        self.assertEqual(receipt['status'],'APPLIED',receipt)
        states=[read_frame(recording.path/ref['file'],ref)['state'] for ref in recorder.frames]
        self.assertEqual([state['step'] for state in states],[0,3,6,9,10])
        self.assertEqual([state['time_s'] for state in states],[step/50 for step in (0,3,6,9,10)])
        heights=[state['body_q'][1][2] for state in states]
        self.assertTrue(all(a>b for a,b in zip(heights,heights[1:])))
        self.assertEqual(states[-1],execution.snapshot())


if __name__=='__main__':unittest.main()
