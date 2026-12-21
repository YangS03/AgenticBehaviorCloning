"""Trace labelling (agent_workflows_verified/flows/knowledge_growth/trace): the digest of a run folder, the card guard and the support
gate, the reply schema and the prompt templates, without models or the tree host."""
import json
import tempfile
import unittest
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.trace import digest, pipeline, schema

LOG = """# log

## Understanding
The person folds a cloth.

## Trial 1: failed
> driver: run a; failed: the gripper tipped the bottle.

The tilted gripper pushed the cap.

bt revision 1: changed grasp.method (Come from above and seat the body deep in the jaws.); changed lift.method (Lift a little first.)

## Trial 2: succeeded
> driver: run b; succeeded: success
"""


def _run_folder(folder):
    recon = Path(folder) / 'recon' / 'abc'
    (recon / 'workspace' / 'scene').mkdir(parents=True)
    (recon / 'workspace' / 'scene' / 'log.md').write_text(LOG, encoding='utf-8')
    (recon / 'workspace' / 'task.json').write_text(json.dumps(dict(name='fold', text='Fold the cloth.')), encoding='utf-8')
    pack = Path(folder) / 'packs' / 'arm2' / 'manifest.json'
    pack.parent.mkdir(parents=True)
    pack.write_text('{}', encoding='utf-8')
    (recon / 'workspace' / 'robot_spec.json').write_text(json.dumps(dict(robots=[dict(scene=dict(pack=str(pack)))])),
                                                       encoding='utf-8')
    events = recon / 'data' / 'runs' / 'pipeline' / 'p1' / 'agent' / 'session-001' / 'events.jsonl'
    events.parent.mkdir(parents=True)
    rows = [dict(kind='input', state='requested', seq=1, text='Build the scene.\nmore'),
            dict(kind='message', final=True, role='assistant', seq=2, text='Scene  built.'),
            dict(kind='tool_call', final=True, seq=3, tool='state', output='{"message": "x"}'),
            dict(kind='input', state='requested', seq=4, text='Trial 1 is running'),
            dict(kind='message', final=True, role='reasoning', seq=5, text='**Thinking**'),
            dict(kind='message', final=True, role='assistant', seq=6, text='Grasping from above now.')]
    events.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return recon


def _card(**over):
    c = dict(id='k1', title='Seat a narrow body deep in the jaws', statement='When a body is nearly as wide as the open '
             'gripper, come from above and close on it deep in the jaws, so the fingertips do not push it over.',
             example='picking up a tall bottle', depends_on='', mechanism='', applies_when='', branch=4,
             proposed_parent='4.1.2', level='sub_action', category='manipulation', strength='fail_fix_success',
             evidence=[dict(unit='L2', what='The tilted grasp tipped the bottle.'),
                       dict(unit='L3', what='The grasp from above worked.')])
    c.update(over)
    return c


class DigestTests(unittest.TestCase):
    def test_units_trials_revisions_and_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            d = digest.digest(_run_folder(folder), 'fold-run', 'host1')
        self.assertEqual([(u['id'], u['kind'], u['locator']) for u in d['units']],
                         [('L1', 'understanding', 'log.md ## Understanding'),
                          ('L2', 'trial_failed', 'log.md ## Trial 1: failed'),
                          ('L3', 'trial_succeeded', 'log.md ## Trial 2: succeeded'),
                          ('M1', 'message', 'session-001 turn 1 message 2'),
                          ('M2', 'message', 'session-001 turn 2 message 6')])
        self.assertEqual(d['units'][3]['text'], 'Scene built.')
        self.assertEqual(d['units'][4]['during'], 'Trial 1 is running')
        self.assertEqual(d['trials'], [dict(n=1, state='failed', unit='L2'), dict(n=2, state='succeeded', unit='L3')])
        self.assertEqual(d['revisions'], [dict(step='grasp', note='Come from above and seat the body deep in the jaws.'),
                                          dict(step='lift', note='Lift a little first.')])
        self.assertEqual((d['embodiment'], d['task']['text'], d['host']), (['arm2'], 'Fold the cloth.', 'host1'))
        self.assertEqual(len({u['locator'] for u in d['units']}), len(d['units']))


class GuardTests(unittest.TestCase):
    def test_clean_card_passes(self):
        self.assertEqual(pipeline.guard(_card(), {'L2', 'L3'}), '')

    def test_framework_and_sim_only_text_is_dropped(self):
        ids = {'L2', 'L3'}
        self.assertTrue(pipeline.guard(_card(statement='Replay the trial from the mark.'), ids).startswith('framework'))
        self.assertTrue(pipeline.guard(_card(example='call ars_tcp_target'), ids).startswith('framework'))
        self.assertTrue(pipeline.guard(_card(mechanism='HUM-04 fails otherwise'), ids).startswith('framework'))
        self.assertTrue(pipeline.guard(_card(statement='Release slowly or the cloth blows up.'), ids).startswith('sim_only'))
        self.assertTrue(pipeline.guard(_card(statement='Keep the solver stable.'), ids).startswith('sim_only'))
        self.assertTrue(pipeline.guard(_card(statement='Check the collision shape.'), ids).startswith('sim_only'))
        craft = _card(category='modelling', statement='Collide a small rigid bottle as one convex collision shape.')
        self.assertEqual(pipeline.guard(craft, ids), '')

    def test_evidence_must_be_units_of_the_run(self):
        self.assertTrue(pipeline.guard(_card(evidence=[dict(unit='L9', what='x')]), {'L2'}).startswith('evidence'))
        one = _card(evidence=[dict(unit='L2', what='x')])
        self.assertTrue(pipeline.guard(one, {'L2', 'L3'}).startswith('evidence'))
        self.assertEqual(pipeline.guard(dict(one, strength='single'), {'L2', 'L3'}), '')


class GateTests(unittest.TestCase):
    def test_fail_fix_success_or_two_runs(self):
        cards = {'a:k1': dict(clip='a', strength='single'), 'b:k1': dict(clip='b', strength='repeated'),
                 'a:k2': dict(clip='a', strength='fail_fix_success'), 'a:k3': dict(clip='a', strength='repeated')}
        self.assertEqual(pipeline.gate(dict(cards=['a:k1', 'b:k1']), cards, 2), '')
        self.assertEqual(pipeline.gate(dict(cards=['a:k2']), cards, 2), '')
        self.assertTrue(pipeline.gate(dict(cards=['a:k1', 'a:k3']), cards, 2).startswith('support'))


class SchemaAndPromptTests(unittest.TestCase):
    def test_reply_schema_is_strict(self):
        def walk(s):
            if s.get('type') == 'object':
                self.assertFalse(s['additionalProperties'])
                self.assertEqual(set(s['required']), set(s['properties']))
                for v in s['properties'].values():
                    walk(v)
            elif s.get('type') == 'array':
                walk(s['items'])
        walk(schema.cards())
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(schema.write(folder)['trace_cards'].is_file())

    def test_prompts_render(self):
        pipeline.render('label', run='r', task='t', units='', outline='', leaf_rules='')
        pipeline.render('cluster', outline='', cards='', hierarchies='')
        pipeline.render('judge', clusters='', leaf_rules='', hierarchies='')
        text = pipeline.render('attach', budget=4, clusters='', hierarchies='')
        self.assertIn('robot agent runs', text)
        with self.assertRaises(KeyError):
            pipeline.render('label')


class CiteTargetTests(unittest.TestCase):
    def test_split_cites_only_the_new_leaf(self):
        from ars.agent_workflows_verified.knowledge import store
        node = lambda i, kind, t, s=None: dict(id=i, parent=i.rsplit('.', 1)[0] if '.' in i else None, kind=kind,
                                               title={'en': t}, **({'statement': {'en': s}} if s else {}))
        tree = store.Tree([node('5', 'category', 'Checks'), node('5.1', 'category', 'Grip checks'),
                           node('5.1.1', 'leaf', 'Tilt the support to gauge friction',
                                'Tilt the surface slowly and read the angle at first slip.'),
                           node('5.1.2', 'leaf', 'Lift slightly to test the grip',
                                'Lift the object just clear of its support and watch for slip before the carry.')], {})
        cluster = dict(title='Try a short lift before carrying',
                       statement='Lift a newly grasped object just clear of its support and watch for slip.')
        self.assertEqual(pipeline.cite_targets(tree, cluster, ['5.1.1', '5.1.2']), ['5.1.2'])
        self.assertEqual(pipeline.cite_targets(tree, cluster, ['5.1.1']), ['5.1.1'])
        self.assertEqual(pipeline.cite_targets(tree, cluster, ['5', '5.1']), ['5', '5.1'])


class LeafLanguageTests(unittest.TestCase):
    def test_kx_sessions_write_english_leaf_prose(self):
        import types
        cfg = json.loads((pipeline.HERE / 'config.json').read_text(encoding='utf-8'))
        self.assertEqual(cfg['leaf_language'], 'en')
        with tempfile.TemporaryDirectory() as tmp:
            path = pipeline.TraceRun.kx_config(types.SimpleNamespace(dir=Path(tmp), cfg=cfg))
            written = json.loads(Path(path).read_text(encoding='utf-8'))
        self.assertEqual(written['leaf_language'], 'en')
        self.assertIn('limits', written)


if __name__ == '__main__':
    unittest.main()
