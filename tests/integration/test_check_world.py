"""The editor worker's check world (app/runtime/session/check_world.py): its rollout equals `ars run`'s, and a job that raises or
goes non-finite leaves the agent's Execution in the same process bit-identical (state, step count, generation)."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.check_world import CheckWorld
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[2]
SCENE = REPO / 'tests/fixtures/drop.json'
CUDA = os.environ.get('ARS_CHECK_WORLD_CUDA') == '1'

def job(**fields):
    return {'steps': 60, 'snapshots': [20, 60], 'cameras': None, 'labels': True, 'commit': 'c', 'tree': 't', **fields}

class CheckWorldTest(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id='check-world', candidate_commit='0' * 40)
        self.config = load_project(SCENE)[0]

    def finish(self, world, payload, name):
        world.start(payload, self.ctx.path / name)
        while world.advance():
            pass
        return world.result

    def test_rollout_matches_ars_run(self):
        from ars.app.runtime.media.run import run
        lane = RunContext.create(task_id='check-world-lane', candidate_commit='0' * 40)
        run(SCENE, lane, device='cpu', steps=60, use_cuda_graph=False)
        world = CheckWorld(self.config, 'cpu', self.ctx)
        self.addCleanup(world.close)
        result = self.finish(world, job(), 'a')
        self.assertEqual(result['status'], 'COMPLETE', result)
        out = Path(result['out'])
        for name in ('initial.json', 'state.json', 'reset.json'):
            ours, theirs = (json.loads((p / name).read_text()) for p in (out, lane.path))
            self.assertEqual(ours['body_q'], theirs['body_q'], name)
        self.assertEqual(json.loads((out / 'state-60.json').read_text())['body_q'], json.loads((out / 'state.json').read_text())['body_q'])
        self.assertIn('bodies', json.loads((out / 'labels.json').read_text()))
        again = self.finish(world, job(), 'b')  # the warm world's second job starts from the reset state
        self.assertEqual(json.loads((Path(again['out']) / 'state.json').read_text())['body_q'],
                         json.loads((out / 'state.json').read_text())['body_q'])

    def isolation(self, device):
        agent = compile_scene(self.config, device=device, cache=self.ctx.cache, use_cuda_graph=False)
        self.addCleanup(agent.close)
        reference = None
        if device == 'cpu':  # CPU is deterministic: the agent's continuation must equal an untouched world's
            reference = compile_scene(self.config, device=device, cache=self.ctx.cache, use_cuda_graph=False)
            self.addCleanup(reference.close)
            reference.step(30)
        agent.step(30)

        def mark():
            return json.dumps(agent.snapshot(), sort_keys=True), agent.step_count, agent.generation
        before = mark()
        world = CheckWorld(self.config, device, self.ctx)
        self.addCleanup(world.close)
        world.start(job(), self.ctx.path / f'{device}-raise')
        world.advance()  # builds the check world
        with patch.object(world.execution, 'step', side_effect=FloatingPointError('injected')):
            while world.advance():
                pass
        self.assertEqual((world.result['status'], world.result['error']), ('INCOMPLETE', 'FloatingPointError: injected'))
        self.assertEqual(mark(), before)

        world.start(job(), self.ctx.path / f'{device}-nan')
        world.advance()
        world.execution.state_0.body_q.fill_(float('nan'))
        while world.advance():
            pass
        self.assertEqual((world.result['status'], world.result['error']), ('INCOMPLETE', 'ValueError: body_q: expected a finite number'))
        self.assertEqual(mark(), before)
        self.assertEqual(self.finish(world, job(), f'{device}-after')['status'], 'COMPLETE')  # the reset world runs again
        self.assertEqual(mark(), before)
        if reference is not None:
            agent.step(50)
            reference.step(50)
            self.assertEqual(json.dumps(agent.snapshot(), sort_keys=True), json.dumps(reference.snapshot(), sort_keys=True))

    def test_a_failing_job_leaves_the_agent_world_on_cpu(self):
        self.isolation('cpu')

    @unittest.skipUnless(CUDA, 'ARS_CHECK_WORLD_CUDA=1 runs the CUDA isolation')
    def test_a_failing_job_leaves_the_agent_world_on_cuda(self):
        self.isolation('cuda')

if __name__ == '__main__':
    unittest.main()
