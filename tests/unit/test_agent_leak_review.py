"""Build-tier intervention review and append-only leak flags."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.session_log import SessionLog
from ars.front.agent_terminal.tools.core import ArsTools, TOOLS
from ars.base.project.store import ProjectStore
from ars.base.records.artifacts import RunContext
from test_agent_tools import make_tools, peer_service


class LeakReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_review_fixture_and_persist_flag(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop('ARS_AGENT_REVIEW_ROOT', None)
            common = Path(folder) / 'pipeline'
            contexts = [RunContext.create(task_id=task, candidate_commit='a' * 40,
                root=common / task / 'data', cache=Path(folder) / 'cache') for task in ('episode', 'review')]
            run, review = (context.path for context in contexts)
            (run / 'episode-7-outcome.json').write_text(json.dumps({'episode_id': 7}))
            logs = {i: SessionLog(review if i == 3 else run, i, self.fail) for i in (1, 2, 3)}
            tools, _, _ = make_tools()
            tools.bridge.startup = SimpleNamespace(context=contexts[1])
            service = peer_service(tools)
            service.recorders = logs
            access = tags.access(1)._replace(session=3)
            annotations = {'image_id': 'student-camera', 'shapes': [
                {'kind': 'label', 'coords': [2, 3], 'text': 'lid'}]}
            ids = []
            try:
                for client, text, allowed in [('a', 'the lid is loose', True), ('b', '[1, 2, 3]', False)]:
                    logs[2].event(dict(kind='input', state='requested', origin='teacher', session=2,
                                       origin_session=1, client_id=client, text=text))
                    ids.append(logs[1].store.put_record('ars.intervention.v1', dict(
                        session=2, teacher_session=1, client_id=client,
                        text_sha=hashlib.sha256(text.encode()).hexdigest(),
                        hits=[] if allowed else [{'rule': 'coordinate_array', 'why': 'object coordinates'}],
                        image_id='student-camera' if allowed else None,
                        annotations=annotations if allowed else None, t=1., phase='attempt', allowed=allowed)))
                logs[1].close()
                logs[2].close()
                before = {p: p.read_bytes() for p in run.rglob('*') if p.is_file()}
                for name, args in [('ars_interventions', {}), ('ars_flag_intervention',
                                   {'intervention_id': ids[0], 'reason': 'review'})]:
                    result, failed = await tools.call(name, dict(args, run_dir=str(run)), access)
                    self.assertTrue(failed, result)
                    self.assertIn('allowed review root', result)
                os.environ['ARS_AGENT_REVIEW_ROOT'] = 'relative'
                result, failed = await tools.call('ars_interventions', {'run_dir': str(run)}, access)
                self.assertTrue(failed, result)
                self.assertIn('ARS_AGENT_REVIEW_ROOT must be an absolute', result)
                os.environ['ARS_AGENT_REVIEW_ROOT'] = str(common)
                result, failed = await tools.call('ars_interventions', {'episode': 7, 'run_dir': str(run)}, access)
                self.assertFalse(failed, result)
                listed = json.loads(result)['interventions']
                self.assertEqual([item['intervention_id'] for item in listed], ids)
                self.assertEqual([item['text'] for item in listed], ['the lid is loose', '[1, 2, 3]'])
                self.assertEqual(listed[0]['annotations'], annotations)
                self.assertEqual((listed[0]['session'], listed[0]['teacher_session']), (2, 1))
                self.assertFalse(listed[1]['allowed'])
                self.assertEqual(listed[1]['hits'][0]['rule'], 'coordinate_array')
                empty, failed = await tools.call('ars_interventions', {'episode': 8, 'run_dir': str(run)}, access)
                self.assertFalse(failed, empty)
                self.assertEqual(json.loads(empty)['interventions'], [])
                result, failed = await tools.call('ars_flag_intervention', {
                    'intervention_id': ids[0], 'reason': 'reveals hidden object state', 'run_dir': str(run)}, access)
                self.assertFalse(failed, result)
                flag = json.loads(result)
                self.assertEqual(flag['schema'], 'ars.leak-flag.v1')
                self.assertEqual(flag['flag'], dict(intervention_id=ids[0], episode_id=7,
                    reason='reveals hidden object state', severity='warning', flagged_by_session=3,
                    time=flag['flag']['time']))
                self.assertGreater(flag['flag']['time'], 0)
                outside = Path(folder) / 'outside'
                (outside / 'agent').mkdir(parents=True)
                escaped = contexts[1].path.parent / 'escaped'
                for target, message in [('relative', 'absolute'), (str(outside), 'allowed review root'),
                                        (str(escaped), 'allowed review root'), (str(run / 'tmp'), 'containing agent/')]:
                    with self.subTest(target=target):
                        if target == str(escaped):
                            try:
                                escaped.symlink_to(outside, target_is_directory=True)
                            except OSError as exc:
                                if os.name != 'nt' or getattr(exc, 'winerror', None) != 1314:
                                    raise
                                self.skipTest('Windows user lacks symbolic-link privilege')
                        for name, args in [('ars_interventions', {}), ('ars_flag_intervention',
                                          {'intervention_id': ids[0], 'reason': 'review'})]:
                            result, failed = await tools.call(name, dict(args, run_dir=target), access)
                            self.assertTrue(failed, result)
                            self.assertIn(message, result)
                result, failed = await tools.call('ars_flag_intervention', {
                    'intervention_id': ids[0], 'reason': 'review', 'severity': 'invalid', 'run_dir': str(run)}, access)
                self.assertTrue(failed, result)
                self.assertIn('severity must be', result)
                result, failed = await tools.call('ars_interventions', {}, access)
                self.assertFalse(failed, result)
                self.assertEqual(json.loads(result)['interventions'], [])
                logs[3].close()
                store = ProjectStore(logs[3].path / 'persistence')
                rows = [json.loads(line) for line in (store.path / 'records.jsonl').read_bytes().splitlines()]
                record = store.get_record(next(row['id'] for row in rows if row['schema'] == 'ars.leak-flag.v1'))
                self.assertEqual(record['body'], flag['flag'])
                self.assertEqual({p: p.read_bytes() for p in run.rglob('*') if p.is_file()}, before)
                self.assertEqual(tags.untagged({'interventions': listed}, TOOLS['ars_interventions'].fields), [])
                self.assertEqual(tags.untagged(flag, TOOLS['ars_flag_intervention'].fields), [])
                self.assertEqual(tools.untagged, {})
            finally:
                for log in logs.values():
                    log.close()

    async def test_tools_are_build_only(self):
        tools = ArsTools(None, None)
        names = {'ars_interventions', 'ars_flag_intervention'}
        self.assertTrue(names <= {item['name'] for item in tools.catalogue(tags.access(1))})
        for tier in (2, 3):
            for role in tags.ROLES:
                access = tags.access(tier, role)
                self.assertTrue(names.isdisjoint(item['name'] for item in tools.catalogue(access)))
                for name in names:
                    _, failed = await tools.call(name, {}, access)
                    self.assertTrue(failed)
