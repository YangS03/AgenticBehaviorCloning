"""Text-attach pipeline (src/ars/agent_workflows_verified/flows/knowledge_growth/text): reading units, the tree-host commands, the queue
and the growth metrics. No model is called."""
import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.text import attach, common, docs, host, metrics, passes, rank

WIKI = """{{Short description|Contact force}}'''Friction''' is the force resisting [[relative motion|sliding]].<ref>A</ref>

== Dry friction ==
Dry friction resists sliding between surfaces in contact.{{cite|x}}
{| class="wikitable"
| a || b
|}
[[File:Block.svg|thumb|A block]]

=== Kinetic friction ===
Kinetic friction acts once the surfaces slide.

== See also ==
* [[Grip]]

== References ==
{{reflist}}
"""


def tmpdir():
    return tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))


def node(id_, kind='category'):
    n = {'id': id_, 'parent': id_.rpartition('.')[0], 'kind': kind,
         'title': {'zh': '标题 ' + id_, 'en': 'title ' + id_}, 'tags': {}, 'refs': [],
         'owner': store.owner_for(id_), 'usage': {'retrieved': 0, 'chosen': 0, 'succeeded': 0}}
    if kind == 'leaf':
        n['statement'] = {'zh': '陈述 ' + id_, 'en': 'statement ' + id_}
    else:
        n['summary'] = {'zh': '概要 ' + id_, 'en': 'summary ' + id_}
    return n


class UnitsTest(unittest.TestCase):
    def test_wiki_plain_and_sections(self):
        sections = docs.wiki_sections(WIKI)
        self.assertEqual([h for h, _ in sections], ['lead', 'Dry friction', 'Kinetic friction'])
        lead = sections[0][1]
        self.assertEqual(lead, 'Friction is the force resisting sliding.')
        dry = sections[1][1]
        self.assertEqual(dry, 'Dry friction resists sliding between surfaces in contact.')

    def test_pack_sections_and_pages(self):
        units = docs.pack_sections([('a', 'x' * 10), ('b', 'y' * 10), ('c', 'z' * 25), ('a', 'w' * 5)], limit=22)
        self.assertEqual([u[0] for u in units],
                         ['§ a / § b', '§ c (part 1 of 2)', '§ c (part 2 of 2)', '§ a'])
        self.assertIn('## b\n' + 'y' * 10, units[0][2])
        again = docs.pack_sections([('a', 'x'), ('a', 'y')], limit=1)
        self.assertEqual([u[0] for u in again], ['§ a', '§ a [2]'])
        pages = docs.pack_pages(['p' * 10, '', 'q' * 10, 'r' * 30], limit=25)
        self.assertEqual([u[0] for u in pages], ['pp. 1-3', 'p. 4'])

    def test_build_and_prepare(self):
        with tmpdir() as folder:
            folder = Path(folder)
            site = folder / 'src' / 'wiki' / 'en.wikipedia.org'
            site.mkdir(parents=True)
            body = WIKI.replace('Kinetic friction acts once the surfaces slide.',
                                'Kinetic friction acts once the surfaces slide. ' * 40)
            with gzip.open(site / 'pages-000.jsonl.gz', 'wt', encoding='utf-8') as f:
                f.write(json.dumps({'pageid': 7, 'title': 'Friction', 'ns': 0, 'wikitext': body}) + '\n')
                f.write(json.dumps({'pageid': 8, 'title': 'Grip', 'ns': 0, 'wikitext': '#REDIRECT [[Friction]]'})
                        + '\n')
            counts = docs.build(folder / 'src', folder / 'units', files=False, min_chars=100)
            self.assertEqual((counts['docs'], counts['units']), (1, 1))
            unit = docs.load_unit(folder / 'units', 'wiki:en.wikipedia.org:7#1')
            self.assertEqual(unit['locator'], '§ lead / § Kinetic friction')
            line = host.items(folder / 'units', 'doc').splitlines()[0].split('\t')
            self.assertEqual(line[:3], ['wiki:en.wikipedia.org:7', 'en.wikipedia.org', 'Friction'])
            self.assertEqual(host.items(folder / 'units', 'doc', ['wiki:en.wikipedia.org:9']), '\n')  # only listed
            root = folder / 'tree'
            store.write_tree(root, [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1', 'leaf')])
            (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
            out = host.prepare(root, folder / 'units', unit['unit'], folder / 'work', 's0001')
            self.assertEqual(out['text'], unit['text'])
            self.assertTrue((folder / 'work' / 'sessions' / 's0001').is_dir())
            host.prepare(root, folder / 'units', unit['unit'], folder / 'work', 's0002')  # same section: no new line
            cards = [json.loads(l) for l in (root / store.SOURCES).read_text(encoding='utf-8').splitlines()]
            self.assertEqual([(c['id'], [s['locator'] for s in c['sections']]) for c in cards],
                             [('wiki:en.wikipedia.org:7', ['§ lead / § Kinetic friction'])])
            self.assertIn('1.1.1 ', host.outline(root))


class QueueAndMetricsTest(unittest.TestCase):
    def test_queue_order(self):
        doc_rows = [{'id': 'wiki:x:1', 'd': 3, 'n': 3, 'k': 'm', 'units': 2, 'title': 'W'},
                    {'id': 'T', 'd': 3, 'n': 2, 'k': 'd', 'units': 9, 'title': 'T'},
                    {'id': 'U', 'd': 3, 'n': 3, 'k': 'p', 'units': 5, 'title': 'U'},
                    {'id': 'wiki:x:2', 'd': 2, 'n': 1, 'k': 'd', 'units': 1, 'title': 'C'}]
        unit_rows = [{'id': 'T#1', 'd': 2, 'n': 0, 'k': ''}, {'id': 'T#2', 'd': 3, 'n': 3, 'k': 'p'},
                     {'id': 'U#1', 'd': 3, 'n': 3, 'k': 'm'}, {'id': 'U#3', 'd': 3, 'n': 2, 'k': 'f'}]
        self.assertEqual(rank.score(doc_rows[0]), 10)
        # relevance to everyday manipulation: a trade manual (r 1) of the same density falls below an everyday text
        self.assertEqual([rank.score(dict(doc_rows[0], r=r)) for r in (3, 2, 1)], [12, 10, 8])
        queue = attach.build_queue(doc_rows, unit_rows, top_docs=10, min_score=6, min_units=4)
        # text sources take turns (U, T, U) and alternate with wiki pages; the low-scoring page and unit are left out
        self.assertEqual([q['unit'] for q in queue], ['U#1', 'wiki:x:1#1', 'T#2', 'wiki:x:1#2', 'U#3'])

    def test_summarise(self):
        t0, t2 = '2024-01-01T10:00:00+00:00', '2024-01-01T12:00:00+00:00'
        logs = [{'session': 's1', 'tool': 'kx_search', 't': t0},
                {'session': 's1', 'tool': 'kx_submit', 't': t0, 'result': {'ok': True, 'ids': ['4.2.3.1', '4.2.3.2']}},
                {'session': 's1', 'tool': 'kx_submit', 't': t0,
                 'result': {'ok': False, 'ids': [], 'children': [['length: the statement has']],
                            'batch': ['fanout: 4.2.3 would have 10 children']}},
                {'session': 's1', 'tool': 'kx_refine', 't': t0,
                 'result': {'ok': True, 'node': '4.2.3.2', 'fields': ['statement']}},
                {'session': 's1', 'tool': 'kx_refine', 't': t0, 'result': {'ok': True, 'node': '1.2', 'fields': []}},
                {'session': 's1', 'tool': 'kx_report', 't': t0, 'args': {'kind': 'off_scope'}},
                {'session': 'c0001', 'tool': 'kx_flag', 't': t2, 'result': {'ok': True, 'node': '4.2.3.3.1'}}]
        redirects = {'4.2.3.1': '4.2.3.3.1', '4.2.3.2': '4.2.3.3.2'}
        results = [{'session': 's1', 'unit': 'A#1', 'source': 'A', 'title': 'A', 'exit': 0, 'credits': 2.0,
                    'end': t0, 'prompt_sha': 'abc'}]
        summary, curve = metrics.summarise(logs, results, redirects, [{'pass': 'cleanup', 'credits': 0.5}])
        self.assertEqual((summary['added'], summary['refined'], summary['cited']), (2, 1, 1))
        self.assertEqual((summary['flagged'], summary['useful']), (1, 2))  # 4.2.3.1 moved to 4.2.3.3.1, then flagged
        self.assertEqual((summary['nodes_per_credit'], summary['useful_per_credit']), (1.5, 1.0))
        self.assertEqual(summary['depth'], {5: 2})
        self.assertEqual(summary['rejections'], {'submit fanout': 1, 'submit length': 1})
        self.assertEqual(summary['reports'], {'off_scope': 1})
        self.assertEqual(summary['pass_credits'], {'cleanup': 0.5})
        self.assertEqual(summary['waves']['abc']['useful_per_credit'], 1.0)
        self.assertEqual(curve, [(t0, 's1', 2.0, 3, 2, 2, 1, 1)])

    def test_written_and_wide(self):
        with tmpdir() as folder:
            folder = Path(folder)
            root = folder / 'tree'
            nodes = [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1')] + \
                [node(f'1.1.1.1.{k}', 'leaf') for k in range(1, 11)]
            nodes[-1]['statement'] = {'zh': '先看' + '侧面' * 50 + '。', 'en': 'Look at the side first.'}
            store.write_tree(root, nodes)
            (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
            log = folder / 'work' / 'sessions' / 's0001' / 'log.jsonl'
            log.parent.mkdir(parents=True)
            rows = [{'session': 's0001', 't': 'x', 'tool': 'kx_submit', 'result': {'ok': True, 'ids': ['1.1.1.1.10']}},
                    {'session': 's0001', 't': 'x', 'tool': 'kx_refine',
                     'result': {'ok': True, 'node': '1.1.1.1.2', 'fields': ['statement']}},
                    {'session': 's0001', 't': 'x', 'tool': 'kx_refine',
                     'result': {'ok': True, 'node': '1.1.1.1.3', 'fields': []}}]
            log.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            got = host.written(root, folder / 'work')
            self.assertEqual([(r['id'], r['long'], r['l3']) for r in got],
                             [('1.1.1.1.2', False, '1.1.1'), ('1.1.1.1.10', True, '1.1.1')])
            self.assertEqual(host.written(root, folder / 'work', since='s0002'), [])
            self.assertEqual(host.wide(root), [{'parent': '1.1.1.1', 'count': 10, 'cap': 9, 'split': ''}])
            chunks = passes.chunks(got, 1)
            self.assertEqual([(l3, [r['id'] for r in items]) for l3, items in chunks],
                             [('1.1.1', ['1.1.1.1.2']), ('1.1.1', ['1.1.1.1.10'])])
            shown = {r['id']: r for r in host.show(root, ['1.1.1.1.2'])}
            self.assertEqual(passes.node_lines(got, shown).splitlines(),
                             ['- 1.1.1.1.2 leaf L5', '  path: 标题 1 > 标题 1.1 > 标题 1.1.1 > 标题 1.1.1.1 > 标题 1.1.1.1.2',
                              '  text: 陈述 1.1.1.1.2 / statement 1.1.1.1.2', '- 1.1.1.1.10 leaf L5 long'])

    def test_cleanup_tally(self):
        reply = ('2.4.1.2.19 | flagged | placement unclear between two facets\n'
                 '| `3.3.1.1.6.2` | refined | shorter wording |\n'
                 '2.1.6.2.1 — split into 2.1.6.2.1.1 and 2.1.6.2.1.2\n'
                 '2.5.3.1 | generalized | a smoothing stroke\n'
                 '2.5.3.2 | kept\n'
                 'Checked 5 nodes; kept the rest.\n')
        got = passes.tally([reply])
        self.assertEqual({k: v for k, v in got.items() if v},
                         {'flagged': 1, 'refined': 1, 'split': 1, 'generalized': 1, 'kept': 1})


    def test_reattach_groups_recorded_concepts(self):
        reports = [{'session': 's0002', 'node': '5.1', 'target': '5.1.3', 'note': 'cue A'},
                   {'session': 's0001', 'node': '4.2', 'target': '4.2.2', 'note': 'cue B'},
                   {'session': 's0002', 'node': '5.3', 'target': None, 'note': 'cue C'},
                   {'session': 's0009', 'node': '1.1', 'target': '1.1.1', 'note': 'no source'}]
        results = {'s0001': {'unit': 'u1', 'source': 'src1', 'locator': 'sec. 1', 'title': 'Doc 1'},
                   's0002': {'unit': 'u2', 'source': 'src2', 'locator': 'sec. 2', 'title': 'Doc 2'}}
        got = passes.recorded(reports, results)
        self.assertEqual([(g['session'], len(g['concepts'])) for g in got], [('s0002', 2), ('s0001', 1)])
        self.assertEqual(passes.concept_lines(got[0]['concepts']).splitlines(),
                         ['1. cue A | closest node: 5.1.3', '2. cue C | closest node: 5.3'])
        rules = passes.attach_rules()
        self.assertTrue(rules.startswith('Place each concept'), rules[:60])
        self.assertIn('pair of exclusive children', rules)
        self.assertNotIn('{{', rules)
        prompt = common.render('reattach', rules=rules, budget=5, title='Doc 2', url='https://example.org',
                               locator='sec. 2', concepts=passes.concept_lines(got[0]['concepts']))
        self.assertIn('1. cue A | closest node: 5.1.3', prompt)
        self.assertNotIn('section text (data)', prompt)  # recorded concepts only, never the section text

    def test_drivers_keep_node_budget_under_credit_cap(self):
        from unittest import mock
        reports = [{'session': 's0001', 'node': '5.1', 'target': '5.1.3', 'note': 'cue A'},
                   {'session': 's0002', 'node': '4.2', 'target': '4.2.2', 'note': 'cue B'}]
        rows = lambda cmd: ''.join(json.dumps(r) + '\n' for r in reports) if cmd == 'reports' else ''
        with tmpdir() as folder:
            local = Path(folder)
            run = mock.Mock(local=local, root='R', work='W')
            run.py.side_effect = lambda module, cmd, *a, **kw: rows(cmd)
            (local / 'results.jsonl').write_text(''.join(json.dumps(
                {'session': s, 'unit': 'u' + s, 'source': 'src1', 'locator': 'sec. 1', 'title': 'Doc', 'credits': 3,
                 'exit': 0}) + '\n' for s in ('s0001', 's0002')), encoding='utf-8')
            servers = []
            with mock.patch.object(passes, 'kx_server', lambda run, name, sha, budget, **kw: servers.append(budget)), \
                    mock.patch.object(passes, 'run_session', lambda *a, **kw: {'credits': 3}):
                passes.reattach(run, {'budget': 12}, 'abc', max_credits=5, parallel=1)
            self.assertEqual(servers, [5])  # one concept: 3 x 1 + 2 nodes; the second session would pass 5 credits
            (local / 'queue.jsonl').write_text(''.join(json.dumps({'unit': u}) + '\n' for u in ('a', 'b', 'c')),
                                               encoding='utf-8')
            seen = []
            one = lambda run, cfg, item, name, sha, budget: seen.append(budget) or \
                {'session': name, 'unit': item['unit'], 'exit': 0, 'credits': 3}
            with mock.patch.object(attach, 'one_session', one):
                attach.run_queue(run, {}, 'abc', parallel=1, max_sessions=9, max_credits=10, budget=6)
            self.assertEqual(seen, [6])  # 6 spent before + 3 expected fits 10; a second would not
            (local / 'passes.jsonl').write_text(json.dumps({'pass': 'reattach', 'session': 'x0001', 'of': 's0002',
                                                            'exit': 0, 'prompt_sha': 'old', 'credits': 1}) + '\n',
                                                encoding='utf-8')
            again = [{'session': 'x0001', 'node': '4.2', 'target': '4.2.2', 'note': 'cue B again'}]
            run.py.side_effect = lambda module, cmd, *a, **kw: ''.join(json.dumps(r) + '\n' for r in again) \
                if cmd == 'reports' and '--sub' in a else rows(cmd)
            ran = []
            with mock.patch.object(passes, 'kx_server', lambda *a, **kw: None), \
                    mock.patch.object(passes, 'run_session', lambda run, cfg, name, prompt, server, meta, **kw:
                                      ran.append((name, meta['of'], prompt)) or {'credits': 1}):
                passes.reattach(run, {'budget': 12}, 'abc', max_credits=None, parallel=1, blocked=True)
            self.assertEqual([(n, o) for n, o, _ in ran], [('x0002', 's0002')])  # under the attach session's section
            self.assertIn('1. cue B again | closest node: 4.2.2', ran[0][2])

    def test_audit_parts(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import session as expand_session
        with tmpdir() as folder:
            folder = Path(folder)
            root = folder / 'tree'
            nodes = [node('1'), node('1.1'), node('1.1.1')]
            for c in range(1, 7):  # six level-4 categories with two leaves each
                nodes.append(node(f'1.1.1.{c}'))
                nodes += [node(f'1.1.1.{c}.{k}', 'leaf') for k in (1, 2)]
            nodes[3]['split'] = {'zh': '按阶段', 'en': 'By phase'}
            nodes[-3]['flag'] = 'unclear'  # 1.1.1.6 is not sampled
            store.write_tree(root, nodes)
            (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
            log = folder / 'work' / 'sessions' / 's0001' / 'log.jsonl'
            log.parent.mkdir(parents=True)
            log.write_text(json.dumps({'session': 's0001', 't': 'x', 'tool': 'kx_submit',
                                       'result': {'ok': True, 'ids': ['1.1.1.2.1', '1.1.1.2.2']}}) + '\n',
                           encoding='utf-8')
            got = host.subtrees(root, 4, folder / 'work', seed=1, min_level=4)
            self.assertEqual([r['weighting'] for r in got],  # alternating, so a budget cut keeps both halves
                             ['uniform', 'growth', 'uniform'] if len(got) == 3 else ['uniform', 'uniform'])
            self.assertEqual(len({r['id'] for r in got}), len(got))
            self.assertNotIn('1.1.1.6', {r['id'] for r in got})
            self.assertTrue(all(r['weight'] > 0 for r in got if r['weighting'] == 'growth'))
            if len(got) == 3:  # the only grown category, unless drawn uniformly
                self.assertEqual(got[1]['id'], '1.1.1.2')
            paired = host.subtrees(root, 4, folder / 'work', seed=1, min_level=4, nodes=['1.1.1.3', '9.9', '1.1.1.1'])
            self.assertEqual([(r['id'], r['weighting']) for r in paired], [('1.1.1.3', 'paired'), ('1.1.1.1', 'paired')])
            self.assertEqual(len(host.subtrees(root, 9, None, min_level=4)), 5)  # no growth: the uniform half only
            row = [r for r in host.subtrees(root, 10, None, min_level=4) if r['id'] == '1.1.1.1'][0]
            text = passes.subtree_text(row)
            self.assertEqual(text.splitlines()[:4], ['path: 标题 1 > 标题 1.1 > 标题 1.1.1 > 标题 1.1.1.1',
                                                     'category 1.1.1.1 标题 1.1.1.1 / title 1.1.1.1: 概要 1.1.1.1',
                                                     'split: 按阶段 / By phase', 'children:'])
            self.assertIn('- 1.1.1.1.1 [leaf] 标题 1.1.1.1.1 / title 1.1.1.1.1: 陈述 1.1.1.1.1', text)
            self.assertNotIn('uniform', text)
            prompt = expand_session.render('audit', subtree=text)
            self.assertIn('"coherence"', prompt)
            self.assertIn('category 1.1.1.1', prompt)
        self.assertEqual(passes.parse_coherence('x {"coherence": 5} {"coherence": 2, "misplaced": ["1.2"], '
                                                '"reason": "one off"}'),
                         {'coherence': 2, 'misplaced': ['1.2'], 'duplicates': [], 'title_body': [], 'reason': 'one off'})
        self.assertIsNone(passes.parse_coherence('{"coherence": true}'))
        lines = [{'label': 'replay', 'weighting': 'uniform', 'coherence': 3, 'credits': 0.2},
                 {'label': 'replay', 'weighting': 'growth', 'coherence': 1, 'credits': 0.3},
                 {'label': 'replay', 'weighting': 'growth', 'coherence': None, 'credits': 0.1},
                 {'label': 'pull', 'weighting': 'uniform', 'coherence': 2, 'credits': 0.2},
                 {'label': 'pull', 'weighting': 'paired', 'coherence': 0, 'credits': 0.2}]
        got = metrics.audit_summary(lines)
        self.assertEqual(set(got), {'replay', 'pull'})
        self.assertEqual({k: got['replay'][k] for k in ('n', 'failed', 'mean', 'credits')},
                         {'n': 2, 'failed': 1, 'mean': 2.0, 'credits': 0.6})
        self.assertEqual(got['replay']['growth'], {'n': 1, 'mean': 1.0, 'scores': {'1': 1}})
        self.assertEqual(got['pull']['paired'], {'n': 1, 'mean': 0.0, 'scores': {'0': 1}})


class RepairTest(unittest.TestCase):
    def test_targets_findings_and_prompt(self):
        audits = [{'label': 'pre', 'node': '2.1', 'coherence': 1, 'reason': 'mixed', 'misplaced': ['2.1.3'],
                   'duplicates': [['2.1.1', '2.1.2']]},
                  {'label': 'post', 'node': '2.1.4', 'coherence': 0, 'reason': 'phases'},
                  {'label': 'post', 'node': '3.2', 'coherence': 2, 'reason': 'fine'},
                  {'label': 'post', 'node': '5.1', 'coherence': 1, 'reason': 'facets'},
                  {'label': 'post', 'node': '6.1', 'coherence': None}]
        self.assertEqual(passes.repair_targets(audits), {'2.1': ['2.1', '2.1.4'], '5.1': ['5.1']})  # nested folded
        self.assertEqual(passes.repair_targets(audits, exclude=['5']), {'2.1': ['2.1', '2.1.4']})
        self.assertEqual(passes.repair_targets(audits, max_score=2), {'2.1': ['2.1', '2.1.4'], '3.2': ['3.2'],
                                                                      '5.1': ['5.1']})
        self.assertEqual(passes.repair_targets(audits, nodes=['3.2', '7.7']), {'3.2': ['3.2'], '7.7': ['7.7']})
        props = [{'id': 'p1', 'status': 'rejected', 'tool': 'kx_resplit', 'parts': [{'node': '2.1.4'}],
                  'args': {'node': '2.1.4', 'split': {'zh': '按介质', 'en': 'By medium'},
                           'groups': [{'title': {'zh': '水'}, 'members': ['2.1.4.1']}]},
                  'judges': [{'verdict': 'reject', 'reason': 'cooling has no branch'}]},
                 {'id': 'p2', 'status': 'applied', 'tool': 'kx_refine', 'parts': [{'node': '2.1'}], 'args': {},
                  'judges': [{'verdict': 'accept', 'reason': 'ok'}]},
                 {'id': 'p3', 'status': 'rejected', 'tool': 'kx_move', 'parts': [{'node': '2.10'}], 'args': {},
                  'judges': [{'verdict': 'reject', 'reason': 'not here'}]}]
        text = passes.repair_findings(['2.1', '2.1.4'], audits, props)
        self.assertEqual(text.splitlines(), [
            '- audit pre of 2.1: coherence 1/3. mixed Misplaced: 2.1.3. Duplicates: 2.1.1 = 2.1.2.',
            '- audit post of 2.1.4: coherence 0/3. phases',
            '- rejected proposal p1 (kx_resplit 2.1.4 by 按介质 / By medium; group 水 [\'2.1.4.1\']). '
            'Judges: cooling has no branch'])
        self.assertEqual(passes.repair_findings(['9'], audits, props), '(none recorded)')
        row = {'path': 'p', 'id': '2.1', 'title': {'zh': '类', 'en': 'c'}, 'text': 't', 'split': '',
               'children': [{'id': f'2.1.{k}', 'kind': 'leaf', 'title': {'zh': '叶', 'en': 'l'}, 'text': 's',
                             'split': '', 'flagged': k == 2, 'children': []} for k in (1, 2)]}
        self.assertEqual(passes.subtree_text(row).splitlines()[-2:], ['- 2.1.1 [leaf] 叶 / l: s',
                                                                     '- 2.1.2 [leaf] [flagged] 叶 / l: s'])
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import proposals as kxp
        shown = kxp.brief({'tool': 'kx_move', 'args': {}, 'context': {'siblings': [
            {'id': '2.1.1', 'title': {'en': 'a'}}, {'id': '2.1.2', 'title': {'en': 'b'}, 'flag': 'unclear'}]}})
        self.assertIn('Its children now: 2.1.1 a, 2.1.2 b [flagged]', shown)
        prompt = common.render('repair', node='2.1', subtree='category 2.1', findings=text)
        self.assertIn('For a mixed leaf', prompt)
        self.assertIn('cooling has no branch', prompt)


class ParagraphLocatorTest(unittest.TestCase):
    def test_numbered_excerpt_and_ref(self):
        from ars.agent_workflows_verified.knowledge import store
        from ars.agent_workflows_verified.flows.knowledge_growth.text import docs
        text = '## Folding\nFirst line.\n\nSecond para.\nThird.'
        self.assertEqual(docs.numbered(text).splitlines()[1], '[p2] First line.')
        self.assertEqual(docs.excerpt(text, 'p3-p4'), '[p3] Second para.\n[p4] Third.')
        card = {'src1': {'id': 'src1', 'sections': [{'locator': 'sec. 3', 'gist': 'g'}]}}
        ref = {'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3', 'gist': 'g'}
        self.assertEqual(store.ref_problems(dict(ref, at='p2-p4'), card), '')
        self.assertIn('p4-p6', store.ref_problems(dict(ref, at='2-4'), card))
        self.assertTrue(store.ref_problems({'kind': 'video', 'dataset': 'd', 'segment': 's', 'at': 'p1'}, card))
        self.assertIn('[p1] ## Folding', attach.prompt_for({'title': 't', 'url': 'u', 'locator': 'l',
                                                             'kind': 'wiki', 'text': text}, 3))


class PullTest(unittest.TestCase):
    def test_numbered_best_keeps_matching_paragraphs(self):
        text = '\n'.join(['hinge door swings'] + [f'filler line {k}' for k in range(2, 20)] + ['door hinge again'])
        cut = docs.numbered_best(text, ['hinge', 'door'], keep=2)
        self.assertEqual(cut, '[p1] hinge door swings\n[...]\n[p20] door hinge again')
        self.assertEqual(docs.numbered_best('a\nb', ['a'], keep=2), docs.numbered('a\nb'))

    def test_low_corpus_hits_skip_the_corpus_stage(self):
        hit = {'units': [{'unit': 'a', 'score': 15.2}, {'unit': 'b', 'score': 9.1}]}
        self.assertEqual([u['unit'] for u in passes.corpus_units(hit, 13.0)], ['a'])
        self.assertEqual(passes.corpus_units({'units': [{'unit': 'b', 'score': 9.1}]}, 13.0), [])
        self.assertEqual(passes.corpus_units(None, 13.0), [])

    def test_sparse_corpus_size_and_evidence(self):
        with tmpdir() as folder:
            folder = Path(folder)
            root = folder / 'tree'
            nodes = [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1'), node('1.1.1.2'), node('1.1.1.3'),
                     node('1.1.2'), node('6'), node('6.1'), node('6.1.1'), node('1.2'), node('1.2.1')]
            nodes += [node(f'1.1.1.3.{k}') for k in (1, 2)] + [node(f'1.1.1.3.{k}.{j}', 'leaf') for k in (1, 2)
                                                                for j in (1, 2)]
            nodes[4]['flag'] = 'unclear'
            nodes[3]['title'] = {'zh': '拧开瓶盖', 'en': 'Unscrewing a bottle cap'}
            store.write_tree(root, nodes)
            (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
            (root / store.CHANGES).write_text(json.dumps({'t': '2000-11-21T00:00:00', 'before': {}, 'after': {
                '1.1.2': {}}}) + '\n', encoding='utf-8')
            got = host.sparse(root, 9, since='2000-11-20')
            self.assertEqual([r['id'] for r in got], ['1.1.1.1', '1.2.1'], got)  # 1.1.2 touched, 1.1.1 held, 6 out
            self.assertIn('level 4 category with 0 children', got[0]['why'])
            units = folder / 'units'
            (units / 'units').mkdir(parents=True)
            lines = [{'unit': 'a#1', 'text': 'Unscrewing a bottle cap: grip the cap and turn.'},
                     {'unit': 'b#1', 'text': 'Unrelated text about bottles.'}] + [
                {'unit': f'c#{j}', 'text': 'filler'} for j in range(20)]
            (units / 'units' / 'x.jsonl').write_text(''.join(json.dumps(u) + '\n' for u in lines), encoding='utf-8')
            hit = host.corpus(root, units, ['1.1.1.1'])[0]
            self.assertEqual([u['unit'] for u in hit['units']], ['a#1'])
            self.assertEqual(host.size(root, ['1.1.1.3'])[0], {'id': '1.1.1.3', 'below': 6, 'missing': False,
                                                                'refs': 0})
        stages = [{'stage': 'corpus', 'grown': 0, 'cited': 0}, {'stage': 'web', 'grown': 2, 'cited': 0}]
        self.assertEqual(passes.pull_evidence(stages), 'web')
        self.assertEqual(passes.pull_evidence(stages[:1]), 'no_source')
        prompt = common.render('pull-web', node='1.1', why='w', subtree='s', budget=3)
        self.assertIn('kx_source', prompt)
        self.assertIn('{{', common.render('pull', node='1.1', why='w', subtree='s', budget=3, title='t', url='u',
                                          locator='l', kind='wiki', text='[p1] {{x}}'))


class RepairNotesTest(unittest.TestCase):
    def test_notes_and_facet_prompt(self):
        self.assertEqual(passes.with_notes('(none recorded)', {'2.1.1.1': 'taken over by jacking'}, ['2.1.1.1']),
                         '- review of 2.1.1.1: taken over by jacking')
        self.assertEqual(passes.with_notes('- audit', {}, ['2.1.1']), '- audit')
        facets = common.render('repair-facets', node='2.2.4', subtree='category 2.2.4', findings='(none recorded)')
        self.assertIn('by the question it', facets)
        self.assertIn('Category 2.2.4 is a change class', facets)
        self.assertIn('A facet taken over by one method', facets)


class SessionDoneTest(unittest.TestCase):
    def test_placed_needs_a_kx_call(self):
        self.assertTrue(common.placed({'exit': 0, 'calls': {'agent_message': 2, 'kx_report': 1}}))
        self.assertFalse(common.placed({'exit': 0, 'calls': {'error': 2, 'agent_message': 2}}))  # never had its tools
        self.assertFalse(common.placed({'exit': 1, 'calls': {'kx_get': 3}}))
        self.assertTrue(common.placed({'exit': common.CAPPED, 'calls': {'kx_submit': 1}}))

    def test_session_stops_at_its_credit_cap(self):
        import sys
        from unittest import mock
        used = {'input_tokens': 2_000_000, 'cached_input_tokens': 0, 'output_tokens': 0}
        child = 'import time; print(\'{"type": "thread.started", "thread_id": "t1"}\', flush=True); time.sleep(60)'
        with tmpdir() as d:
            day = Path(d, 'sessions', '2026', '11', '22')
            day.mkdir(parents=True)
            (day / 'rollout-2000-11-22T00-00-00-t1.jsonl').write_text(json.dumps(
                {'type': 'event_msg', 'payload': {'type': 'token_count', 'info': {'total_token_usage': used}}}) + '\n',
                encoding='utf-8')
            with mock.patch.dict(os.environ, CODEX_HOME=d), mock.patch.object(common, 'POLL_S', 0.1):
                events, err, code, wall = common.run_codex(mock.Mock(proxy=None), [sys.executable, '-c', child], '', d,
                                                           30, cap=10, price=lambda t: t['input_tokens'] * 50 / 1e6)
        self.assertEqual(code, common.CAPPED)
        self.assertTrue(err.endswith('credit cap'))
        self.assertEqual(common.usage(events)[0]['input_tokens'], 2_000_000)  # the stopped session's spend counts
        self.assertLess(wall, 20)

    def api_run(self, d, **conn):
        from unittest import mock
        from ars.base.contracts.agent import codex_backend
        Path(d, 'api.key').write_text('sk-test-0123456789', encoding='utf-8')
        self.now = [0.0]
        conn = dict(base_url='https://api.example.test/v1', wire_api='responses', key_file=str(Path(d, 'api.key')), **conn)
        return mock.Mock(proxy=None, backend=codex_backend.Backend('api', conn=conn, clock=lambda: self.now[0]))

    def test_api_failures_fall_back_to_the_account(self):
        from unittest import mock
        launches = []

        def fake(run, argv, prompt, cwd, timeout, cap, price, watch=None, env=None):
            launches.append((argv, env))
            if 'model_provider="ars_api"' not in argv:
                return '{"type": "turn.completed", "usage": {"input_tokens": 3}}\n', '', 0, 1.0
            self.now[0] += 300
            return '{"type": "turn.failed", "error": {"message": "503 Service Unavailable"}}\n', 'boom', 1, 2.0

        with tmpdir() as d:
            run = self.api_run(d, codex='/tools/codex', codex_home=str(Path(d, 'home')))
            with mock.patch.object(common, '_run_once', fake), mock.patch.object(common.time, 'sleep') as sleep:
                events, err, code, wall = common.run_codex(run, ['codex', 'exec', '-'], 'p', d, 30)
        line = json.loads(events.splitlines()[-1])
        self.assertEqual((code, line['backend'], [a['backend'] for a in line['attempts']]),
                         (0, 'account', ['api', 'api', 'account']))
        self.assertEqual((line['switch']['to'], line['switch']['after_s']), ('account', 300.0))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [30])
        self.assertEqual([(a[0], (e or {}).get('CODEX_HOME')) for a, e in launches],
                         [('/tools/codex', str(Path(d, 'home')))] * 2 + [('codex', None)])
        self.assertEqual(launches[2][0], ['codex', 'exec', '-'])
        self.assertNotIn('sk-test-0123456789', events + err)

    def test_without_an_account_the_api_session_ends_unavailable(self):
        from unittest import mock
        down = '{"type": "error", "message": "Reconnecting... (error sending request)"}\n'
        launches = []

        def fake(run, argv, prompt, cwd, timeout, cap, price, watch=None, env=None):  # Codex waits until stopped
            launches.append(argv)
            out = []
            while True:
                self.now[0] += 100
                out.append(down)
                if watch(out):
                    return ''.join(out), 'stopped', 1, 1.0

        with tmpdir() as d:
            run = self.api_run(d, account_fallback=False)
            with mock.patch.object(common, '_run_once', fake), mock.patch.object(common.time, 'sleep') as sleep:
                events, err, code, wall = common.run_codex(run, ['codex', 'exec', '-'], 'p', d, 30)
        line = json.loads(events.splitlines()[-1])
        self.assertEqual((len(launches), code, [a['backend'] for a in line['attempts']]), (1, 1, ['api']))
        self.assertEqual((line['switch']['to'], line['switch']['after_s']), ('none', 300.0))
        self.assertTrue(err.startswith('api unavailable after 300.0 s: Reconnecting'), err)
        self.assertEqual((run.backend.name, sleep.call_count), ('api', 0))


if __name__ == '__main__':
    unittest.main()
