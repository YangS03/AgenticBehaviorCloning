import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.backend.policy import check
from ars.front.agent_terminal.tools.core import ArsTools, WorkerBridge
from ars.base.records.artifacts import RunContext
from ars.base.project.revisions import prepare_revision
from ars.app.runtime.session.process import WorkerProcess, current_interpreter
from test_multicamera_observation import HEAD, assets, camera_rig


class StudentRobots(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ctx = RunContext.create(task_id='student-robots', candidate_commit=HEAD)
        scene = assets(self.ctx)
        semantics = self.ctx.temporary / 'semantics.json'
        semantics.write_text(json.dumps(dict(home='home', joint_groups={'arm': ['tilt']},
            channels={'arm': {'actuators': ['drive'], 'meaning': 'joint_position'}}, tcp={'site': 'camera_mount'})))
        manifest = self.ctx.temporary / 'manifest.json'
        pack = json.loads(manifest.read_text())
        pack['semantics_sha256'] = hashlib.sha256(semantics.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(pack))
        value = json.loads(scene.read_text())
        robot = value['robots'][0]
        other = copy.deepcopy(robot)
        robot.update(name='first', position=[1., 0., 0.])
        other.update(name='second', position=[-1., 0., 0.], quaternion=[0., 0., 1., 0.])
        value['robots'] = [robot, other]
        rig = camera_rig()
        rig['cameras'][0]['mount']['position'] = [1.9, 0., 2.]
        wrist = rig['cameras'].pop()
        for instance in value['robots']:
            camera = copy.deepcopy(wrist)
            camera['id'] = instance['name'] + '_wrist'
            camera['mount']['instance'] = instance['name']
            rig['cameras'].append(camera)
        value.update(camera_rig=rig, camera_renderer='newton_warp')
        scene.write_text(json.dumps(value))
        self.scene = scene
        self.start_worker(scene, 0)

    def start_worker(self, scene, index):
        self.worker = WorkerProcess(current_interpreter(), prepare_revision(scene, self.ctx, index), self.ctx,
            device=os.environ.get('ARS_CAMERA_TEST_DEVICE', 'cuda:0'), index=index, use_cuda_graph=False, visual_publication=True)
        self.addCleanup(self.worker.close)
        async def control(cmd):
            if cmd is None:return {}
            return await asyncio.to_thread(self.worker.command, cmd['name'], payload=cmd['payload'], generation=cmd['generation'])
        owner = SimpleNamespace(worker=self.worker, access=self.worker.ready['access_file'])
        self.bridge = WorkerBridge(SimpleNamespace(status='READY', owner=owner, manifest=self.worker.client.exchange('manifest')['data']), control)
        self.tools = ArsTools(self.bridge, None)
        self.access = tags.access(3, 'student')._replace(policy=check({'schema': 'ars.agent-policy.v1', 'robot': 'first',
            'eef': {'mode': 'absolute', 'max_translation_m': .05, 'max_rotation_rad': .3}}))

    async def asyncTearDown(self):
        if self.bridge.client is not None:
            self.bridge.client.close()
        self.assertEqual(self.worker.close()['status'], 'CLOSED')

    async def call(self, name, arguments=None):
        out, failed = await self.tools.call(name, arguments or {}, self.access)
        self.assertFalse(failed, out)
        return json.loads(out)

    async def test_base_frames_actions_and_selection(self):
        states = [await self.call('ars_robot_state', {'robot': robot}) for robot in ('first', 'second')]
        poses = [state['proprio']['tcp'][0]['achieved'] for state in states]
        np.testing.assert_allclose(poses[0], poses[1], atol=1e-5)
        self.assertEqual([state['robot'] for state in states], ['first', 'second'])
        # The one hinge rotates the site's local lever about Y, giving a reachable nearby goal.
        angle = .004
        c, s = np.cos(angle), np.sin(angle)
        target = [.6 + .3*c + .3*s, 0., 1. - .3*s + .3*c]
        rotation = [np.cos(angle/2), 0., -np.sin(angle/2), 0.]
        before = await self.bridge.state()
        result = await self.call('ars_act', {'robot': 'second', 'position': target, 'quaternion': rotation})
        self.assertEqual(result['robot'], 'second')
        np.testing.assert_allclose(result['target']['position'], target, atol=1e-5)
        self.worker.command('step', payload={'count': 20})
        after = await self.bridge.state()
        first = self.tools.robot_reading(after, 'first')['q']['tilt']
        second = self.tools.robot_reading(after, 'second')['q']['tilt']
        self.assertAlmostEqual(first, self.tools.robot_reading(before, 'first')['q']['tilt'], places=5)
        self.assertGreater(abs(second), .001)
        for robot in ('missing', None):
            out, failed = await self.tools.call('ars_act', {'robot': robot, 'position': target}, self.access)
            self.assertTrue(failed, out)
            self.assertIn('robot instance', out)
        await self.bridge.close()
        self.assertEqual(self.worker.close()['status'], 'CLOSED')
        single = json.loads(self.scene.read_text())
        single['robots'] = single['robots'][:1]
        single['camera_rig']['cameras'] = single['camera_rig']['cameras'][:2]
        scene = self.ctx.temporary / 'single-scene.json'
        scene.write_text(json.dumps(single))
        self.start_worker(scene, 1)
        self.assertEqual((await self.call('ars_robot_state'))['robot'], 'first')
        result = await self.call('ars_act', {'position': target, 'quaternion': rotation})
        self.assertEqual(result['robot'], 'first')

    async def test_fk_ik_roundtrip_is_read_only(self):
        before = await self.bridge.state()
        for robot in ('first', 'second'):
            fk = await self.call('ars_fk', {'robot': robot, 'q': [.004]})
            ik = await self.call('ars_ik', {'robot': robot, 'target_pose_in_base': fk['pose'], 'seed': [.001]})
            self.assertTrue(ik['within_tolerance'], ik)
            again = await self.call('ars_fk', {'robot': robot, 'q': ik['q']})
            np.testing.assert_allclose(again['pose'], fk['pose'], atol=.001)
            self.assertLess(ik['residual']['position_error_m'], .001)
            self.assertFalse({'objects', 'world', 'frame_state', 'body_q'} & set(ik))
            for name, result in (('ars_fk', fk), ('ars_ik', ik)):
                from ars.front.agent_terminal.tools.core import TOOLS
                self.assertEqual(tags.untagged(result, TOOLS[name].fields), [])
                self.assertEqual(TOOLS[name].cls, 'robot-read')
                for tier in (1, 2, 3):self.assertIn(name, [tool['name'] for tool in self.tools.catalogue(tags.access(tier))])
        after = await self.bridge.state()
        self.assertEqual({k: v for k, v in before.items() if k != 'publish_seq'},
                         {k: v for k, v in after.items() if k != 'publish_seq'})

    async def test_student_designated_fixed_and_each_wrist(self):
        import base64
        import io
        from PIL import Image
        from ars.front.agent_terminal.tools.core import TOOLS
        seen = []
        self.tools.observe = lambda access, name, content: seen.append(content)
        blocks, failed = await self.tools.call('ars_camera_capture', {}, self.access)
        self.assertFalse(failed, blocks)
        self.assertEqual(len(blocks), 6)
        names = [json.loads(blocks[i]['text'])['camera']['id'] for i in range(1, len(blocks), 2)]
        self.assertEqual(names, ['fixed', 'first_wrist', 'second_wrist'])
        self.assertEqual(len(seen), len(names))
        for i, name in enumerate(names):
            self.assertEqual(json.loads(seen[i][1]['text']), {'camera': {'id': name}})
            self.assertEqual(tags.untagged(tags.content_tree(seen[i]), TOOLS['ars_camera_capture'].fields), [])
            self.assertEqual(json.loads(blocks[2*i+1]['text']), {'camera': {'id': name}})
            with Image.open(io.BytesIO(base64.b64decode(blocks[2*i]['data']))) as image:
                self.assertGreater(np.ptp(np.asarray(image)), 0)
        selected = self.access._replace(policy={**self.access.policy, 'cameras': ['second_wrist']})
        chosen, failed = await self.tools.call('ars_camera_capture', {}, selected)
        self.assertFalse(failed, chosen)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(json.loads(chosen[1]['text']), {'camera': {'id': 'second_wrist'}})
        missing = self.access._replace(policy={**self.access.policy, 'cameras': ['missing']})
        refused, failed = await self.tools.call('ars_camera_capture', {}, missing)
        self.assertTrue(failed, refused)
        self.assertIn('unknown designated camera', refused)
