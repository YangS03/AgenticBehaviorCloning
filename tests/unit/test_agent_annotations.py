import base64
import io
import json
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from test_agent_tools import make_tools, peer_service


class AnnotationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tools, _, _ = make_tools()
        self.service = peer_service(self.tools)
        self.teacher = self.service.sessions[1]
        self.student = self.service.sessions[2]
        self.student.articulation = await self.tools.bridge.articulation()
        image = io.BytesIO()
        Image.new('RGB', (80, 80), 'white').save(image, format='PNG')
        self.data = base64.b64encode(image.getvalue()).decode('ascii')
        self.service.observe(self.student.access, 'ars_camera_capture', [
            {'type': 'text', 'text': json.dumps({'camera': {'id': 'fixed'}, 'width': 80, 'height': 80})},
            {'type': 'image', 'mimeType': 'image/png', 'data': self.data}])
        self.image_id = next(reversed(self.student.images))
        self.student.backend.send = AsyncMock()

    async def call(self, annotations):
        text, failed = await self.tools.call('ars_student_send', {'text': 'try here', 'annotations': annotations}, self.teacher.access)
        self.assertFalse(failed, text)
        self.assertFalse(self.tools.untagged)
        return json.loads(text)

    async def test_student_annotation_renders_and_is_sent(self):
        shapes = [{'kind': 'arrow', 'coords': [5, 5, 25, 25]},
                  {'kind': 'box', 'coords': [30, 5, 50, 25]},
                  {'kind': 'circle', 'coords': [5, 30, 25, 50]},
                  {'kind': 'label', 'coords': [30, 35], 'text': 'here'}]
        result = await self.call({'image_id': self.image_id, 'shapes': shapes})
        self.assertEqual(result['status'], 'STARTED')
        text, url = self.student.backend.send.await_args.args
        self.assertEqual(text, 'try here')
        self.assertTrue(url.startswith('data:image/png;base64,'))
        rendered = Image.open(io.BytesIO(base64.b64decode(url.split(',')[1])))
        self.assertEqual(rendered.size, (80, 80))
        for point in ((10, 10), (30, 10), (15, 30)):
            self.assertEqual(rendered.getpixel(point), (255, 48, 48))
        self.assertTrue(any(p != (255, 255, 255) for p in rendered.crop((30, 35, 60, 55)).getdata()))
        self.assertEqual(self.student.images[self.image_id]['data'], self.data)
        self.assertEqual(self.student.budget.used['characters'], len('try herehere'))

    async def test_nonstudent_image_is_rejected(self):
        cases = [(self.teacher, 'ars_camera_capture', {'id': 'fixed'}, None),
                 (self.student, 'ars_view_render', {'id': 'fixed'}, None),
                 (self.student, 'ars_plan_read', {'id': 'fixed'}, None),
                 (self.student, 'panel', {'id': 'fixed'}, None),
                 (self.student, 'ars_camera_capture', {'id': 'user-view', 'follows_user': True}, 'user')]
        for owner, source, camera, view in cases:
            with self.subTest(source=source, owner=owner.number):
                self.service._keep_image(owner, source, 'image/png', self.data, camera=camera, view=view)
                result = await self.call({'image_id': next(reversed(owner.images)), 'shapes': []})
                self.assertEqual(result['status'], 'BLOCKED')
                self.assertEqual(result['hits'][0]['rule'], 'image_source')
        self.student.backend.send.assert_not_awaited()

    async def test_label_leak_is_blocked(self):
        result = await self.call({'image_id': self.image_id, 'shapes': [
            {'kind': 'label', 'coords': [5, 5], 'text': 'cab/hinge'}]})
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual((result['hits'][0]['rule'], result['hits'][0]['shape']), ('structure_name', 0))
        self.student.backend.send.assert_not_awaited()
        self.assertEqual(self.student.budget.used['characters'], len('try herecab/hinge'))
