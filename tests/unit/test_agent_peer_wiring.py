import asyncio
import hashlib
import json
import tempfile
import unittest
from unittest.mock import ANY, AsyncMock, Mock

from ars.front.agent_terminal.session.session_log import SessionLog
from test_agent_tools import make_tools, peer_service


class WiringTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tools, _, _ = make_tools()
        self.service = peer_service(self.tools)
        self.teacher = self.service.sessions[1]
        self.student = self.service.sessions[2]
        self.student.articulation = await self.tools.bridge.articulation()
        self.tools.bridge.state = AsyncMock(wraps=self.tools.bridge.state)

    async def test_allowed_message_passes(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                if queued:
                    self.student.state = 'busy'
                    self.student.backend.steer = AsyncMock(return_value={'state': 'queued'})
                result = await self.service.peer_send(self.teacher.access, 'move the gripper down 2 cm')
                self.assertEqual(result['status'], 'QUEUED' if queued else 'STARTED')
                if queued:
                    self.student.state = 'idle'
                    await self.service._drain_queue(self.student)
                self.assertIn('move the gripper down 2 cm', self.student.backend.sent[-1])
        self.assertEqual(self.student.budget.used['messages'], 2)
        self.assertEqual(self.student.budget.used['characters'], 52)
        self.assertEqual(self.student.budget.used['steers'], 1)
        self.assertEqual(self.tools.bridge.state.await_count, 3)
        self.assertEqual(self.tools.bridge.reads, [])

    async def test_teacher_hint_and_task_resend_share_one_turn(self):
        from test_agent_tools import POLICY
        await self.service.peer_policy_write(self.teacher.access, POLICY)
        checking, resume = asyncio.Event(), asyncio.Event()
        read_state = self.tools.bridge.state

        async def check_hint():
            checking.set()
            await resume.wait()
            return await read_state()

        self.tools.bridge.state = check_hint
        backend = self.student.backend
        backend.send = AsyncMock(side_effect=lambda *_: setattr(backend, 'turn', 'running'))
        backend.steer = AsyncMock(return_value={'state': 'accepted'})
        hint, task = 'move the gripper down', 'complete the task'
        teacher = asyncio.create_task(self.service.peer_send(self.teacher.access, hint))
        await checking.wait()

        async def resend():
            resume.set()
            return await self.service.send(task, session=self.student.number)

        await asyncio.gather(resend(), teacher)
        self.assertEqual(backend.send.await_count, 1)
        self.assertEqual(self.student.policy_version, 1)
        self.assertIn(hint, backend.send.await_args.args[0])
        backend.steer.assert_awaited_once_with(task, None, client_id=ANY)

    async def test_two_controlled_robots_are_self(self):
        from ars.front.agent_terminal.backend.policy import check
        from test_agent_tools import POLICY
        self.student.access = self.student.access._replace(policy=check(POLICY))
        sections = self.tools.bridge.manifest()
        sections['robots'].append(dict(sections['robots'][0], instance='other_arm', tcp='other_tcp'))
        self.tools.bridge.manifest = Mock(return_value=sections)
        state = await self.tools.bridge.state()
        state['model_robots'].append({'instance': 'other_arm', 'coordinates': {'other_joint': .1},
                                     'inputs': {'other_gripper': 0.}})
        state['body_names'].append('other_arm/hand')
        state['body_q'].append([.02, 0, 0, 0, 0, 0, 1])
        state['static_poses']['object_internal'] = [.02, 0, 0, 0, 0, 0, 1]
        self.tools.bridge.state.return_value = state
        self.student.articulation['entities'].append({'entity_id': 'other_arm',
            'actuators': [{'label': 'other_drive'}], 'joints': [{'label': 'other_wrist'}]})
        for text in ('move arm down 2 cm', 'move other_arm down 2 cm',
                     'move other_arm/hand down 2 cm', 'move other_gripper down 2 cm',
                     'move other_tcp down 2 cm', 'move other_drive down 2 cm', 'other_wrist is at 0 rad'):
            result = await self.service.peer_send(self.teacher.access, text)
            self.assertEqual(result['status'], 'STARTED', text)
            self.assertIn(text, self.student.backend.sent[-1])
        count = len(self.student.backend.sent)
        result = await self.service.peer_send(self.teacher.access, 'move object_internal down 2 cm')
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertIn('structure_name', {hit['rule'] for hit in result['hits']})
        self.assertEqual(len(self.student.backend.sent), count)

    async def test_blocked_message_returns_hits_without_sending(self):
        result = await self.service.peer_send(self.teacher.access, 'cab/hinge is at 0 rad')
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual({hit['rule'] for hit in result['hits']}, {'structure_name', 'world_value'})
        self.assertFalse(self.student.backend.sent)
        self.assertEqual(self.student.budget.used['messages'], 1)
        self.assertEqual(self.tools.bridge.state.await_count, 1)
        self.assertFalse(self.tools.untagged)

    async def test_blocked_steer_is_not_sent(self):
        self.student.state = 'busy'
        self.student.backend.steer = AsyncMock(return_value={'state': 'accepted'})
        result = await self.service.peer_send(self.teacher.access, '[1, 2, 3]')
        self.assertEqual(result['status'], 'BLOCKED')
        self.student.backend.steer.assert_not_awaited()
        self.assertFalse(self.student.queued)
        # A queued correction is checked against the world at delivery, too.
        self.student.backend.steer.return_value = {'state': 'queued'}
        await self.service.peer_send(self.teacher.access, 'the opening is 0.25 m')
        state = await self.tools.bridge.state()
        state['joint_q'][1] = .25
        self.tools.bridge.state.return_value = state
        self.student.state = 'idle'
        await self.service._drain_queue(self.student)
        self.assertFalse(self.student.backend.sent)
        event = self.service.log.events[-1]
        self.assertEqual((event['session'], event['code']), (1, 'TEACHER_INPUT_BLOCKED'))
        self.assertEqual(event['hits'][0]['rule'], 'world_value')

    async def test_intervention_row_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = SessionLog(folder, 1, self.service.log.emit)
            self.service.recorders[1] = recorder
            try:
                for text in ('move the gripper down 2 cm', '[1, 2, 3]'):
                    await self.service.peer_send(self.teacher.access, text)
                rows = [json.loads(line) for line in (recorder.store.path / 'records.jsonl').read_text().splitlines()]
                records = [recorder.store.get_record(row['id'])['body'] for row in rows if row['schema'] == 'ars.intervention.v1']
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]['text_sha'], hashlib.sha256(b'move the gripper down 2 cm').hexdigest())
                self.assertEqual(records[0]['hits'], [])
                self.assertIsNone(records[0]['image_id'])
                self.assertGreater(records[0]['t'], 0)
                self.assertEqual(records[1]['hits'][0]['rule'], 'coordinate_array')
            finally:
                recorder.close()
                self.service.recorders.clear()

    async def test_budget_cap_ends_episode(self):
        self.student.budget.caps['messages'] = 0
        self.teacher.backend.turn = 'teacher-turn'   # the teacher calls ars_student_send in its turn; the student is idle
        result = await self.service.peer_send(self.teacher.access, 'try again')
        self.assertEqual(result['status'], 'BUDGET')
        self.assertFalse(self.student.backend.sent)
        self.assertEqual([s.backend.interrupted for s in (self.teacher, self.student)], [1, 0])
        event = next(e for e in self.service.log.events if e.get('code') == 'EPISODE_BUDGET_EXCEEDED')
        self.assertEqual((event['reason'], event['budget'], event['sessions']), ('budget', 'messages', [1, 2]))
        await self.service.peer_send(self.teacher.access, 'try again')
        self.assertFalse(self.student.backend.sent)
