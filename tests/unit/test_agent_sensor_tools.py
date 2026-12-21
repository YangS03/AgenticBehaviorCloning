"""ars_robot_bind_sensor / ars_robot_unbind_sensor on a fake editor: check -> commit -> stub reload, refusals with rows;
LiDAR packs bind the same way, and ars_lidar_scan shapes a stubbed worker scan per tier."""
import hashlib
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np

from scipy.spatial.transform import Rotation

from ars.base.contracts.checkpoint import CheckpointMode
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools, WorkerBridge
from ars.app.evaluation.assets import contract
from test_agent_scene_tools import Lease, StubReloader, git, temp_root

ROOT = Path(__file__).resolve().parents[2]
PANDA = ROOT / 'content/robots/arms/franka-panda/manifest.json'
DROID = dict(position=[-0.08236, 0.03287, 0.01595],
             quaternion=[float(x) for x in Rotation.from_euler('xyz', [-0.3414, 0.02645, -1.49522]).as_quat()],
             frame='optical', source='DROID wrist ZED Mini calibration (dataset real2sim-droid-panda10)', level='measured')
SCANNER = dict(position=[0.25, 0., 0.], quaternion=[0., 0., 0., 1.], frame='mount', source='test', level='designed')
BETWEEN_FINGERS = dict(position=[0., 0., 0.075], quaternion=[0., 0., 0., 1.], frame='optical', source='test', level='designed')


class SensorToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = temp_root()
        self.root = self.temp / 'scene'
        self.root.mkdir()
        git(self.root, 'init', '-q')
        git(self.root, 'config', 'core.autocrlf', 'false')
        robot = dict(name='arm', pack=str(PANDA), source_root=str(ROOT / 'third_party/mujoco_menagerie'),
                     attachments=[], position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])
        scene = {'schema_version': 1, 'bodies': [], 'solver': 'mujoco', 'robots': [robot]}
        (self.root / 'scene.json').write_bytes((json.dumps(scene, indent=2) + '\n').encode())
        (self.root / '.gitignore').write_bytes(b'.recon/\n')
        git(self.root, 'add', '-A')
        git(self.root, 'commit', '-q', '-m', 'init')
        self.reloader = StubReloader(self.root)
        startup = types.SimpleNamespace(config=self.root / 'scene.json', status='READY', interpreter=sys.executable,
                                        context=types.SimpleNamespace(temporary=None, cache=self.temp / 'cache'), reloader=self.reloader,
                                        checkpoint_mode=CheckpointMode.parse(False), catalogue=ROOT, device='cpu',
                                        owner=types.SimpleNamespace(revision={'config_sha256': 'c0'}))

        async def ask(tool, title, detail, arguments):
            return True
        self.tools = ArsTools(WorkerBridge(startup, Lease()), ask)

    async def asyncTearDown(self):
        await self.tools.bridge.close()  # ends the stability check a commit started before its repo goes

    def tearDown(self):
        contract.remove_tree(self.temp)

    async def call(self, name, arguments):
        text, failed = await self.tools.call(name, arguments)
        return (text if failed else json.loads(text)), failed

    def scene(self):
        return json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))

    async def test_bind_designate_refuse_and_unbind(self):
        arguments = dict(robot='arm', sensor='content/robots/sensors/stereolabs-zed-mini', id='wrist_cam', mode='end_effector',
                         pose=DROID, designate=dict(streams=['color_left'], mode=[1280, 720]))
        bound, failed = await self.call('ars_robot_bind_sensor', arguments)
        self.assertFalse(failed, bound)
        self.assertEqual(bound['status'], 'RELOADED')
        self.assertEqual(tags.untagged(bound, TOOLS['ars_robot_bind_sensor'].fields), [])
        for tier in (2, 3):
            self.assertIsNotNone(self.tools.refusal('ars_robot_bind_sensor', arguments, tags.access(tier)))
        (record,) = self.scene()['robots'][0]['sensors']
        self.assertEqual((record['body'], record['pack'], record['provenance']['level']), ('hand', 'sensors/stereolabs-zed-mini/manifest.json', 'measured'))
        self.assertEqual(record, bound['binding'])
        (camera,) = self.scene()['camera_rig']['cameras']
        self.assertEqual(camera['mount'], dict(kind='sensor', instance='arm', sensor='wrist_cam', stream='color_left'))
        self.assertEqual(camera['mode'], [1280, 720])
        self.assertIn('sensors/stereolabs-zed-mini/sensor.json', git(self.root, 'ls-files').splitlines())
        self.assertTrue(all(row['passed'] for row in bound['checks']))
        from ars.base.project.loading import load_project
        from ars.world.scene.compiler import compile_scene
        from ars.world.robots.description import robot_model
        execution = compile_scene(load_project(self.root / 'scene.json')[0], device='cpu', use_cuda_graph=False,
                                  cache=self.temp / 'cache')
        model = robot_model(execution, 'arm')
        sensor, = model['summary']['sensors']
        self.assertEqual((sensor['name'], sensor['body']), ('wrist_cam', 'hand'))
        self.assertEqual((sensor['position'], sensor['quaternion']), (record['position'], record['quaternion']))
        self.assertIn('wrist_cam', model['mjcf'])
        head = git(self.root, 'rev-parse', 'HEAD')

        refused, failed = await self.call('ars_robot_bind_sensor', dict(arguments, id='finger_cam', pose=BETWEEN_FINGERS, designate=None))
        self.assertTrue(failed)
        self.assertIn('REFUSED', refused)
        self.assertIn('"check": "sensor.end_effector_sweep"', refused)
        duplicate, failed = await self.call('ars_robot_bind_sensor', arguments)
        self.assertTrue(failed)
        self.assertIn('already has a binding', duplicate)
        unknown, failed = await self.call('ars_robot_bind_sensor', dict(arguments, id='other', mode='any', body='no_such_link'))
        self.assertTrue(failed)
        self.assertIn('unknown body', unknown)
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

        removed, failed = await self.call('ars_robot_unbind_sensor', dict(robot='arm', id='wrist_cam'))
        self.assertFalse(failed, removed)
        self.assertEqual(removed['removed'], {'binding': 'wrist_cam', 'cameras': ['arm_wrist_cam_color_left'], 'pack': 'sensors/stereolabs-zed-mini'})
        self.assertEqual(tags.untagged(removed, TOOLS['ars_robot_unbind_sensor'].fields), [])
        scene = self.scene()
        self.assertNotIn('sensors', scene['robots'][0])
        self.assertIsNone(scene['camera_rig'])
        self.assertFalse((self.root / 'sensors/stereolabs-zed-mini').exists())
        tools = [line for line in git(self.root, 'log', '--format=%(trailers:key=ARS-Tool,valueonly)').splitlines() if line]
        self.assertEqual(tools, ['ars_robot_unbind_sensor', 'ars_robot_bind_sensor'])

    async def test_wrong_stream_or_mode_is_refused_before_the_robot_checks(self):
        ran = []

        async def checks(*arguments):
            ran.append(arguments)
            raise AssertionError('the robot checks ran')
        self.tools._robots = checks
        head = git(self.root, 'rev-parse', 'HEAD')
        arguments = dict(robot='arm', sensor='content/robots/sensors/stereolabs-zed-mini', id='wrist_cam', mode='end_effector', pose=DROID)
        for wrong, message in ((dict(designate=dict(streams=['color_left'], mode=[640, 480])),
                                'no 640x480 mode; listed: 2208x1242, 1920x1080, 1280x720, 672x376; nothing was checked or written'),
                               (dict(stream='rgb'), "unknown stream 'rgb'; streams: ['color_left', 'color_right', 'depth']")):
            with self.subTest(wrong):
                refused, failed = await self.call('ars_robot_bind_sensor', dict(arguments, **wrong))
                self.assertTrue(failed)
                self.assertIn(message, refused)
        self.assertEqual(ran, [])
        self.assertEqual(git(self.root, 'rev-parse', 'HEAD'), head)

    async def test_bind_lidar_without_camera_fields(self):
        arguments = dict(robot='arm', sensor='content/robots/sensors/hokuyo-ust-10lx', id='scanner', mode='any', body='link0', pose=SCANNER)
        refused, failed = await self.call('ars_robot_bind_sensor', dict(arguments, designate=dict(streams=['lidar'], mode=[1081, 1])))
        self.assertTrue(failed)
        self.assertIn('stream lidar is a LiDAR, not a camera row: bind it without designate; ars_lidar_scan reads it', refused)
        inside, failed = await self.call('ars_robot_bind_sensor', dict(arguments, body='link1', pose=dict(SCANNER, position=[0., 0., 0.])))
        self.assertTrue(failed)
        self.assertIn('REFUSED', inside)
        bound, failed = await self.call('ars_robot_bind_sensor', arguments)
        self.assertFalse(failed, bound)
        self.assertEqual(tags.untagged(bound, TOOLS['ars_robot_bind_sensor'].fields), [])
        self.assertIsNone(bound['view'])
        scene = self.scene()
        (record,) = scene['robots'][0]['sensors']
        self.assertEqual((record['body'], record['pack']), ('link0', 'sensors/hokuyo-ust-10lx/manifest.json'))
        self.assertIsNone(scene.get('camera_rig'))
        from ars.base.project.loading import load_project
        from ars.world.render.observation import bound_lidars
        config = load_project(self.root / 'scene.json')[0]
        self.assertEqual({k: v[:3] for k, v in bound_lidars(config).items()}, {'arm_scanner_lidar': ('arm', 'scanner', 'lidar')})

    async def test_lidar_scan_shows_the_ideal_channel_only_with_world_state(self):
        beams = 8
        direction = np.stack([np.cos(np.linspace(0, 2 * np.pi, beams, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, beams, endpoint=False)),
                              np.zeros(beams)], 1).astype(np.float32)
        buffer = io.BytesIO()
        np.savez(buffer, range=np.array([1., 2., 0, 0, 1.5, 0, 0, 3.], np.float32), reflectivity=np.full(beams, .5, np.float32),
                 direction=direction, ring=np.zeros(beams, np.int32), time=np.zeros(beams, np.float32),
                 range_ideal=np.array([1., 2., 4., 0, 1.5, 0, 0, 3.], np.float32), entity=np.array([1, 1, 0, -1, 1, -1, -1, 0], np.int32),
                 entities=np.array(['ground', 'box']), world_from_lidar=np.eye(4))
        raw = buffer.getvalue()
        row = dict(lidar='arm_scanner_lidar', pack='hokuyo-ust-10lx', stream='lidar', pattern='p', beams=beams, step=3, time_s=.06,
                   file=dict(file='x.npz', sha256=hashlib.sha256(raw).hexdigest()), raw=raw)
        asked = []

        async def scans(bridge, names):
            asked.append(names)
            return [row]
        patch = mock.patch('ars.front.agent_terminal.tools.lidar.worker_scans', scans)
        patch.start()
        self.addCleanup(patch.stop)
        from ars.front.agent_terminal.backend.policy import check
        policy = dict(schema='ars.agent-policy.v1', robot='arm')
        student = tags.access(3, 'student')._replace(policy=check(dict(policy, lidars=['arm_scanner_lidar'])))
        for access in (tags.access(1), student):
            tier = access.tier
            with self.subTest(tier=tier):
                blocks, failed = await self.tools.call('ars_lidar_scan', {'max_side': 128}, access)
                self.assertFalse(failed, blocks)
                self.assertEqual([b['type'] for b in blocks], ['image', 'text'])
                out = json.loads(blocks[1]['text'])
                self.assertEqual((out['beams'], out['returns'], out['range_m']), (8, 4, dict(min=1., median=1.75, max=3.)))
                self.assertEqual(out['nearest_m'], {'0': 1., '45': 2., '180': 1.5, '-45': 3.})
                self.assertEqual(tags.untagged(out, TOOLS['ars_lidar_scan'].fields), [])
                if tier == 1:
                    self.assertEqual(out['ideal'], dict(hits=5, dropped=1, objects={'box': 3, 'ground': 2}, range_m=dict(min=1., median=2., max=4.)))
                    self.assertEqual(out['pose'], [0., 0., 0., 0., 0., 0., 1.])
                else:
                    self.assertNotIn('ideal', out)
                    self.assertNotIn('pose', out)
        self.assertEqual(asked, [[], ['arm_scanner_lidar']])
        # A policy session scans only the LiDARs its policy declares (as cameras); others are refused before the worker.
        for access, arguments, message in (
                (tags.access(3, 'student'), {}, "policy declares no LiDAR (policy lidars)"),
                (tags.access(3, 'student')._replace(policy=check(policy)), {}, "policy declares no LiDAR (policy lidars)"),
                (student, {'lidars': ['arm_other_lidar']}, "LiDAR ['arm_other_lidar'] is not in this session's policy lidars ['arm_scanner_lidar']")):
            text, failed = await self.tools.call('ars_lidar_scan', arguments, access)
            self.assertTrue(failed)
            self.assertIn(message, text)
        self.assertEqual(len(asked), 2)
        saved, failed = await self.tools.call('ars_lidar_scan', {'lidars': ['arm_scanner_lidar'], 'save_to': '.agent/scan.npz'})
        self.assertFalse(failed, saved)
        self.assertEqual(json.loads(saved[1]['text'])['file'], dict(path='.agent/scan.npz', sha256=row['file']['sha256']))
        self.assertIsNotNone(self.tools.refusal('ars_lidar_scan', {'save_to': '.agent/scan.npz'}, tags.access(3)))


if __name__ == '__main__':
    unittest.main()
