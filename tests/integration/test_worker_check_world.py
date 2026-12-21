"""The worker's `check_world` kind: a job runs in owner-loop slices (the owner keeps answering while it runs), a second
start is BUSY, the result long-polls to READY, the agent's world is untouched and a render refresh drops the world."""
import asyncio
import json
from pathlib import Path
import unittest

from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from test_render_stream import DEVICE, GRAPH, HEAD, REPO


class WorkerCheckWorld(unittest.IsolatedAsyncioTestCase):
    async def test_a_job_runs_beside_the_agent_world(self):
        ctx = RunContext.create(task_id='worker-check-world', candidate_commit=HEAD)
        scene = json.loads((REPO / 'tests/fixtures/drop.json').read_text(encoding='utf-8'))
        path = ctx.temporary / 'scene.json'
        path.write_text(json.dumps(scene), encoding='utf-8')
        first = prepare_revision(path, ctx, 0)
        worker = await asyncio.to_thread(WorkerProcess, current_interpreter(), first, ctx, device=DEVICE, index=0,
                                         use_cuda_graph=GRAPH, visual_publication=True)
        try:
            async def exchange(kind, payload=None):
                return await asyncio.to_thread(worker.client.exchange, kind, None, payload)

            def start(id):
                return exchange('check_world', {'action': 'start', 'id': id, 'steps': 200, 'snapshots': [100, 200],
                                                'cameras': None, 'labels': False, 'commit': 'c', 'tree': 't'})
            agent = await exchange('scene'), await exchange('display')
            self.assertEqual((await start('job-1'))['status'], 'ACCEPTED')
            self.assertEqual((await start('job-2'))['status'], 'BUSY')
            answered = await exchange('scene')  # an owner-thread request answered while the job runs
            self.assertEqual(answered['status'], 'READY')
            result = await exchange('check_world', {'action': 'result', 'timeout_s': 0})
            self.assertEqual(result['status'], 'PENDING')
            while result['status'] == 'PENDING':
                result = await exchange('check_world', {'action': 'result', 'timeout_s': 10})
            self.assertEqual(result['data']['status'], 'COMPLETE', result)
            out = Path(result['data']['out'])
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ['initial.json', 'manifest.json', 'reset.json', 'state-100.json', 'state-200.json', 'state.json'])
            self.assertEqual((await exchange('scene'))['data']['generation'], agent[0]['data']['generation'])
            self.assertEqual(await exchange('display'), agent[1])  # nothing published, the agent's state unchanged

            lit = dict(scene, lighting=dict(key_light=False, lights=[dict(type='directional', direction=[0, 0, -1], color=[1, 1, 1], intensity_lux=5.)]))
            path.write_text(json.dumps(lit), encoding='utf-8')
            bright = prepare_revision(path, ctx, 1)
            done = await exchange('render_refresh', {'definition': bright['definition'], 'config_sha256': bright['config_sha256']})
            self.assertEqual(done['status'], 'READY', done)
            dropped = await exchange('check_world', {'action': 'result', 'timeout_s': 0})
            self.assertNotEqual(dropped['status'], 'READY')
            self.assertIn('no check world job', json.dumps(dropped))
        finally:
            await asyncio.to_thread(worker.close)


if __name__ == '__main__':
    unittest.main()
