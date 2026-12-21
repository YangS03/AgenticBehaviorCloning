"""A Hokuyo UST-10LX bound on the Panda base, scanned through the real worker (observe_lidar, the command behind
ars_lidar_scan): two boxes in range are hit, the sensor's own housing is not, and an unknown name is refused."""
import hashlib
import json
import os
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from ars.base.contracts.robots.sensor import BINDING_SCHEMA
from ars.base.project.revisions import prepare_revision
from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.world.robots.parts.sensors.binding import check_request

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests/fixtures/franka-panda.json'
HOKUYO = ROOT / 'content/robots/sensors/hokuyo-ust-10lx'


def scanner_scene(ctx):
    """The Panda fixture with a Hokuyo 0.25 m ahead on link0 (checked as ars_robot_bind_sensor does) and two boxes."""
    scene = json.loads(FIXTURE.read_text())
    robot = scene['robots'][0]
    for key in ('pack', 'source_root'):
        robot[key] = str((FIXTURE.parent / robot[key]).resolve())
    sensor = dict(pack=str(HOKUYO / 'manifest.json'), pack_sha256=digest(HOKUYO / 'manifest.json'), source_root=str(HOKUYO))
    checked = check_request(dict(robot={k: robot[k] for k in ('pack', 'source_root')}, sensor=sensor, id='scanner',
                                 mode='any', body='link0', pose=dict(position=[.25, 0., 0.], quaternion=[0., 0., 0., 1.])), ctx.cache)
    assert checked['passed'], checked['rows']
    robot['sensors'] = [dict(schema=BINDING_SCHEMA, id='scanner', **sensor, sensor_sha256=digest(HOKUYO / 'sensor.json'), mode='any',
                             body=checked['body'], position=checked['position'], quaternion=checked['quaternion'],
                             provenance=dict(source='test', level='designed'))]
    scene['ground_height'] = 0
    scene['bodies'] = [dict(name='box_a', position=[1.2, 0., .1], half_extents=[.1, .1, .1], density=500., friction=.5),
                       dict(name='box_b', position=[.6, .7, .1], half_extents=[.1, .2, .1], density=500., friction=.5)]
    path = ctx.temporary / 'scene.json'
    path.write_text(json.dumps(scene))
    return path


class LidarAgentScan(unittest.TestCase):
    def test_worker_scans_a_bound_lidar(self):
        ctx = RunContext.create(task_id='lidar-agent-scan-test', candidate_commit='0' * 40, repository=ROOT)
        revision = prepare_revision(scanner_scene(ctx), ctx, 0)
        device = os.environ.get('ARS_LIDAR_TEST_DEVICE', 'cuda:0' if wp.is_cuda_available() else 'cpu')
        worker = WorkerProcess(current_interpreter(), revision, ctx, device=device, index=0, use_cuda_graph=False)
        try:
            folder = Path(worker.ready['access_file']).parent
            receipt = worker.command('observe_lidar', payload=dict(lidars=[]))
            self.assertEqual(receipt['status'], 'APPLIED', receipt)
            self.assertEqual(receipt['before'], receipt['after'])
            row, = receipt['data']['lidars']
            self.assertEqual((row['lidar'], row['pack'], row['beams']), ('arm_scanner_lidar', 'hokuyo-ust-10lx', 1081))
            path = folder / row['file']['file']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['file']['sha256'])
            scan = np.load(path)
            hit = scan['range'] > 0
            self.assertGreater(hit.sum(), 50)
            # Box faces 0.85 m (box_a) and ~0.6 m (box_b) away; nothing closer, so the sensor's own housing is not hit.
            self.assertGreater(scan['range'][hit].min(), .4)
            self.assertLess(scan['range'][hit].max(), 1.)
            objects = {str(scan['entities'][e]) for e in np.unique(scan['entity'][scan['entity'] >= 0])}
            self.assertEqual(objects, {'box_a', 'box_b'})
            np.testing.assert_allclose(scan['world_from_lidar'][:3, 3], [.25, 0., .055], atol=1e-3)
            with self.assertRaisesRegex(RuntimeError, r"unknown LiDAR \['nope'\]; bound: \['arm_scanner_lidar'\]"):
                worker.command('observe_lidar', payload=dict(lidars=['nope']))
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
