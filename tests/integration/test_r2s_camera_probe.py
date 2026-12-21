"""The ROB-06/CAM-03 ARS probe (checks/cameras.py) on a real CPU compile and newton_warp render."""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from ars.base.records.artifacts import RunContext
from ars.agent_workflows_verified.checks import cameras

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multicamera_observation import HEAD, assets  # noqa: E402  (camera robot fixture; TCP = site camera_mount)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rig(*cams):
    return dict(schema='ars.camera-rig.v1', cameras=[dict(id=name, model='pinhole', width=64, height=48,
        intrinsics=dict(fx=50., fy=50., cx=32., cy=24.), mount=mount) for name, mount in cams])


FIXED = ('fixed', dict(kind='world', position=[-1, 0, 2], quaternion=[1, 0, 0, 0]))
# Optical frame x right, y down, z forward: 10 cm behind the TCP along its z axis, so the TCP is at the image centre.
WRIST = ('wrist', dict(kind='robot_site', instance='robot', site='camera_mount', position=[0, 0, -.1], quaternion=[0, 0, 0, 1]))


class CameraProbe(unittest.TestCase):
    def setUp(self):
        self.ctx = RunContext.create(task_id='r2s-camera-probe', candidate_commit=HEAD)
        self.scene = assets(self.ctx)
        # The tilt joint as the arm (a one-to-one position servo), so the TCP site is an arm TCP frame.
        semantics, manifest = self.ctx.temporary / 'semantics.json', self.ctx.temporary / 'manifest.json'
        semantics.write_text(json.dumps(dict(json.loads(semantics.read_text()), joint_groups={'arm': ['tilt']},
                                             channels={'arm': {'actuators': ['drive'], 'meaning': 'head tilt target (rad)'}})))
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), semantics_sha256=sha256(semantics))))
        data = json.loads(self.scene.read_text())
        self.scene.write_text(json.dumps(data))

    def probe(self, cameras_rig, name):
        data = json.loads(self.scene.read_text())
        if cameras_rig is not None:
            data['camera_rig'] = cameras_rig
        self.scene.write_text(json.dumps(data))
        out = self.ctx.temporary / name
        ctx = SimpleNamespace(ws=SimpleNamespace(scene_json=self.scene, ars_roots=lambda run_dir: (None, self.ctx.cache),
                                                  ars_command=lambda: ([sys.executable], dict(os.environ))),
                              run_dir=out)
        return cameras.probe(ctx, 0.02), out

    def test_wrist_and_world_rigs(self):
        found, out = self.probe(rig(FIXED, WRIST), 'both')
        self.assertIsNone(found['unsupported'])
        self.assertEqual([c['id'] for c in found['cameras']], ['fixed', 'wrist'])
        self.assertTrue(all((out / 'cameras' / f'{c["id"]}.png').is_file() for c in found['cameras']))
        [arm] = found['arms']
        [mounted] = arm['cameras']
        self.assertEqual((arm['instance'], arm['site'], mounted['camera'], mounted['tcp_in_view']), ('robot', 'camera_mount', 'wrist', True))
        self.assertAlmostEqual(mounted['tcp_depth_m'], 0.1, places=6)
        self.assertEqual([round(v, 3) for v in mounted['tcp_pixel']], [32.0, 24.0])
        self.assertEqual(cameras.wrist_verdicts(json.loads(self.scene.read_text()), found, 0.5)[0]['verdict'], 'pass')

        world, _ = self.probe(rig(FIXED), 'world')
        self.assertEqual(world['arms'][0]['cameras'], [])
        self.assertEqual(cameras.wrist_verdicts(json.loads(self.scene.read_text()), world, 0.5)[0]['verdict'], 'fail')

    def test_no_rig(self):
        found, _ = self.probe(None, 'none')
        self.assertEqual((found['unsupported'], found['cameras']), (cameras.NO_RIG, []))


if __name__ == '__main__':
    unittest.main()
