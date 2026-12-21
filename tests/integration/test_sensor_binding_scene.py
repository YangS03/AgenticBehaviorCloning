"""A scene robot with a bound wrist camera compiles, keeps its TCP and gripper, carries the camera with the hand, and
binds the designated camera_rig row to the camera's optical site."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.robots.sensor import BINDING_SCHEMA, rig_rows
from ars.base.project.loading import load_project
from ars.world.robots.parts.sensors.binding import check_request
from ars.world.robots.parts.sensors.pack import read_sensor_spec
from ars.world.robots.tcp import descriptors
from ars.app.runtime.reload.scene_reload import validate_candidate
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'tests/fixtures/franka-panda.json'
ZED_MINI = ROOT / 'content/robots/sensors/stereolabs-zed-mini'
HEAD = '0' * 40


def scenes(folder, cache):
    """(without, with) scene files: the Panda fixture, then with a DROID-pose ZED Mini and its HD720 rig row."""
    scene = json.loads(FIXTURE.read_text(encoding='utf-8'))
    robot = scene['robots'][0]
    for key in ('pack', 'source_root'):
        robot[key] = str((FIXTURE.parent / robot[key]).resolve())
    plain = Path(folder) / 'plain.json'
    plain.write_text(json.dumps(scene), encoding='utf-8')
    pose = dict(position=[-0.08236, 0.03287, 0.01595], frame='optical',
                quaternion=[float(x) for x in Rotation.from_euler('xyz', [-0.3414, 0.02645, -1.49522]).as_quat()])
    sensor = dict(pack=str(ZED_MINI / 'manifest.json'), pack_sha256=digest(ZED_MINI / 'manifest.json'), source_root=str(ZED_MINI))
    checked = check_request(dict(robot=dict(pack=robot['pack'], source_root=robot['source_root']),
                                 sensor=sensor, id='wrist_cam', mode='end_effector', pose=pose), cache)
    assert checked['passed'], checked['rows']
    robot['sensors'] = [dict(schema=BINDING_SCHEMA, id='wrist_cam', **sensor, sensor_sha256=digest(ZED_MINI / 'sensor.json'),
                             mode='end_effector', body=checked['body'], position=checked['position'], quaternion=checked['quaternion'],
                             provenance=dict(source='DROID wrist ZED Mini calibration (dataset real2sim-droid-panda10)', level='measured'))]
    rows = rig_rows(read_sensor_spec(ZED_MINI), robot=robot['name'], binding='wrist_cam', streams=['color_left'], mode=[1280, 720])
    scene['camera_rig'] = dict(schema='ars.camera-rig.v1', cameras=rows)
    bound = Path(folder) / 'bound.json'
    bound.write_text(json.dumps(scene), encoding='utf-8')
    return plain, bound


class SensorBindingScene(unittest.TestCase):
    def test_bound_camera_compiles_follows_the_hand_and_keeps_the_tcp(self):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='sensor-binding-scene', candidate_commit=HEAD, repository=ROOT)
        with tempfile.TemporaryDirectory() as folder:
            plain, bound = scenes(folder, ctx.cache)
            validate_candidate(bound, ctx.cache)  # the scene check the build tools run: compile + bind the camera rig
            executions = {}
            for label, path in (('plain', plain), ('bound', bound)):
                e = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
                self.addCleanup(e.close)
                executions[label] = e
        plain_tcp, bound_tcp = (descriptors(executions[k])[0] for k in ('plain', 'bound'))
        for key in ('instance', 'gripper'):
            self.assertEqual(json.dumps(bound_tcp[key], sort_keys=True, default=str), json.dumps(plain_tcp[key], sort_keys=True, default=str))
        e = executions['bound']
        names = list(e.model.body_label)
        hand = next(i for i, n in enumerate(names) if n.endswith('/hand') or n == 'hand')
        camera = next(i for i, n in enumerate(names) if 'wrist_cam__' in n)

        def relative():
            with e.read_state() as state:
                q = state.body_q.numpy()
            h, c = q[hand], q[camera]
            rh = Rotation.from_quat(h[3:7])
            return np.r_[rh.inv().apply(c[:3] - h[:3]), (rh.inv() * Rotation.from_quat(c[3:7])).as_rotvec()]
        before = relative()
        e.step(100)
        np.testing.assert_allclose(relative(), before, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
