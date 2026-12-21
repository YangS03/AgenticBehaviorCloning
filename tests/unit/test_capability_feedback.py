"""The desk agent searched "stain", read 3.1.1, searched "soft wiping", read 3.2.2.1, 7.5 and 1.7, then modelled the rag
as a rigid proxy (it never called ars_scene_set_deformables) and sealed with PHY-07 (visibly deforming object
modelled rigid) reported but not blocking. 3.1.1 (then 3.1) said in its note a rigid proxy was "usually enough".
These are the agent's capability calls from its session log (session-002), replayed without a model:
- the node it read no longer carries the verdict and lists cloth and soft volumes as `related`;
- the run feedback (knowledge/feedback.py) counts what it read and used, and reports the steering incident and a
  zero-hit search as review candidates."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified.knowledge import feedback, index as ix, usage

TREE = Path(__file__).resolve().parents[2] / 'content' / 'capabilities'
DESK = [  # (tool, arguments, result) in the order session-002 called them
    ('ars_capability_search', {'text': 'stain', 'limit': 3}, {'output': '3.1.1  Stains and wiping  [leaf]\n'}),
    ('ars_capability_get', {'id': '3.1.1'}, {}),
    ('ars_capability_search', {'text': 'primitive object', 'limit': 4}, {'output': '1.1.2  Primitive objects\n'}),
    ('ars_capability_get', {'id': '1.1.2'}, {}),
    ('ars_capability_search', {'text': 'soft wiping', 'limit': 3}, {'output': '3.1.1  Stains and wiping\n'}),
    ('ars_capability_get', {'id': '3.2.2.1'}, {}),
    ('ars_capability_get', {'id': '7.5'}, {}),
    ('ars_capability_get', {'id': '1.7'}, {}),
    ('ars_capability_search', {'text': 'dish rag', 'limit': 3}, {'output': 'no hits\n'}),  # a zero-hit query
    ('ars_scene_add_object', {}, {}),
    ('ars_scene_set_contamination', {}, {}),
    ('ars_surface_state', {}, {}),
]


class DeskReplayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.index = ix.open_index(TREE, path=Path(self.tmp.name) / 'c.sqlite')
        self.addCleanup(self.index.close)

    def test_the_node_it_read_points_at_cloth_and_soft_volumes(self):
        node = ix.get(self.index, '3.1.1')
        self.assertNotIn('usually enough', json.dumps(node))
        related = {(e['type'], e['id']): e for e in node['related']}
        for target in ('3.2.1.1', '3.2.2.1'):
            e = related[('composes_with', target)]
            self.assertTrue(e['usable'] and e['when'])
        self.assertIn('3.2.1.1', [h['id'] for h in ix.search(self.index, 'soft wiping', limit=5)[0]])

    def test_feedback_reports_the_steering_incident(self):
        record = feedback.analyse(self.index, DESK, succeeded=False, fails=['PHY-07'])
        self.assertEqual(record['retrieved'], ['3.1.1', '1.1.2', '3.2.2.1', '7.5', '1.7'])
        self.assertIn('3.1.1', record['chosen'])  # its tools were called
        self.assertNotIn('3.2.2.1', record['chosen'])  # read, but ars_scene_set_deformables never called
        self.assertEqual(record['succeeded'], [])
        self.assertEqual(record['zero_hit'], ['dish rag'])
        pairs = {(i['node'], i['neighbour'], i['type']) for i in record['incidents']}
        self.assertTrue({('3.1.1', '3.2.1.1', 'composes_with'), ('3.1.1', '3.2.2.1', 'composes_with')} <= pairs, pairs)
        self.assertEqual(feedback.analyse(self.index, DESK, succeeded=False, fails=[])['incidents'], [])

    def test_run_end_records_usage_and_candidates(self):
        run = Path(self.tmp.name) / 'run'
        log = run / 'agent' / 'session-002' / 'tools.jsonl'
        log.parent.mkdir(parents=True)
        log.write_text(''.join(json.dumps({'tool': t, 'arguments': a, 'result': r}) + '\n' for t, a, r in DESK),
                       encoding='utf-8')
        summary = {'state': 'succeeded', 'stages': {'recon': {'result': {'warnings': [{'id': 'PHY-07', 'verdict': 'fail'}]}}}}
        index_path = Path(self.tmp.name) / 'shared.sqlite'
        with mock.patch.dict(os.environ, {'ARS_KNOWLEDGE_INDEX': str(index_path)}):
            short = feedback.run_feedback(run, summary, root=TREE)
        self.assertEqual((short['sessions'], short['zero_hit']), (1, 1), short)
        self.assertGreaterEqual(short['incidents'], 2)
        counts, _ = usage.counts(index_path)
        self.assertEqual(counts[('3.2.2.1', 'retrieved')], 1)
        self.assertEqual(counts[('3.1.1', 'chosen')], 1)
        self.assertEqual(counts[('3.1.1', 'succeeded')], 1)
        written = json.loads((run / 'capability-feedback.json').read_text(encoding='utf-8'))
        self.assertEqual(written['schema'], feedback.SCHEMA)
        kinds = [json.loads(x)['kind'] for x in feedback.candidates_path(index_path).read_text(encoding='utf-8').splitlines()]
        self.assertIn('zero_hit', kinds)
        self.assertIn('steering', kinds)
        self.assertEqual(feedback.run_feedback(Path(self.tmp.name) / 'empty', summary, root=TREE), {'sessions': 0})


if __name__ == '__main__':
    unittest.main()
