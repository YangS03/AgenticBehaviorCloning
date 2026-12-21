"""Privileged sealed-plan reads and their tier boundary."""
import base64
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import ArsTools, TOOLS
from ars.front.cli.main import _validate_sealed_scene
from ars.base.project.bundle import seal
from ars.world.robots.manager import RobotManager
from ars.base.project.plan import save_plan
import test_scene_bundle


class PlanToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        fixture = test_scene_bundle.SceneBundleTests()
        fixture.setUp()
        store, self.plan, _, _ = fixture.plan_fixture()
        stream = io.BytesIO()
        Image.new('RGB', (16, 16), 'red').save(stream, format='PNG')
        self.png = stream.getvalue()
        self.image_id = store.put_bytes(self.png)
        self.plan['steps'][0]['keyframes'][0]['sha256'] = self.image_id
        self.identity = save_plan(store, self.plan)
        self.store = store.path
        sealed = seal(store.path, fixture.commit, plan=self.identity, validate=_validate_sealed_scene, robot_manager=RobotManager)
        self.tools = ArsTools(SimpleNamespace(startup=SimpleNamespace(config=sealed['scene'])), None)
        self.env = patch.dict('os.environ', {'ARS_AGENT_PLAN_STORE': '', 'ARS_AGENT_PLAN_ID': self.identity})
        self.env.start()
        self.addCleanup(self.env.stop)

    async def test_tier_two_reads_sealed_step_and_image_by_id(self):
        with patch.dict('os.environ'):
            import os
            del os.environ['ARS_AGENT_PLAN_ID']
            text, failed = await self.tools.call('ars_plan_read', {'step': 's1'}, tags.access(2))
            self.assertFalse(failed, text)
            result = json.loads(text)
            self.assertEqual(result['plan_id'], self.identity)
            self.assertEqual(result['steps'], self.plan['steps'])
            self.assertEqual(result['returned'], [])
            self.assertEqual(result['image_count'], 2)
            self.assertIn(self.image_id, [item['id'] for item in result['images']])
            blocks, failed = await self.tools.call('ars_plan_read', {'step': 's1', 'image_ids': [self.image_id]}, tags.access(2))
            self.assertFalse(failed, blocks)
            self.assertEqual(base64.b64decode(blocks[0]['data']), self.png)
            self.assertEqual(blocks[0]['mimeType'], 'image/png')
            self.assertEqual(json.loads(blocks[-1]['text'])['returned'], [self.image_id])
        with patch.dict('os.environ', {'ARS_AGENT_PLAN_STORE': str(self.store)}):
            text, failed = await self.tools.call('ars_plan_read', {'step': 's1'}, tags.access(2))
            self.assertFalse(failed, text)
            self.assertEqual(json.loads(text)['plan_id'], self.identity)

    async def test_continuous_trial_reads_bound_draft_and_rejects_missing_id(self):
        self.tools.bridge.startup.episode=SimpleNamespace(active=True,preserve_sessions=(1,))
        with patch.dict('os.environ', {'ARS_AGENT_PLAN_STORE':str(self.store),'ARS_AGENT_PLAN_ID':self.identity}):
            text,failed=await self.tools.call('ars_plan_read',{'text_only':True},tags.access(1))
            self.assertFalse(failed,text)
            self.assertEqual(json.loads(text)['plan_id'],self.identity)
            import os
            del os.environ['ARS_AGENT_PLAN_ID']
            text,failed=await self.tools.call('ars_plan_read',{},tags.access(1))
            self.assertTrue(failed)
            self.assertIn('ARS_AGENT_PLAN_ID',text)

    async def test_tier_three_cannot_list_or_call_plan(self):
        for role in ('student', 'teacher'):
            access = tags.access(3, role)
            self.assertNotIn('plan', access.classes)
            self.assertNotIn('plan', access.tags)
            self.assertNotIn('ars_plan_read', {item['name'] for item in self.tools.catalogue(access)})
            _, failed = await self.tools.call('ars_plan_read', {}, access)
            self.assertTrue(failed)

    async def test_every_plan_field_is_tagged(self):
        result = await self.tools.ars_plan_read(image_ids=[self.image_id])
        tree = tags.content_tree(result)
        fields = TOOLS['ars_plan_read'].fields
        self.assertEqual(tags.untagged(tree, fields), [])
        self.assertEqual({tags.tag_of(path, fields) for path in tags.leaves(tree)}, {'plan'})
        self.assertEqual(tags.filtered(tree, fields, tags.access(3).tags), {})
        self.assertEqual(self.tools.untagged, {})
