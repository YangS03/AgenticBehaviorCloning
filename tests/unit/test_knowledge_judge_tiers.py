"""Judge prompts state the burden of the proposal's own tier, the judge pass at the end of a growth run, the branch-1
vocabulary line of the video analysis prompt, the ARS repo corpus and the two-source pull stages. No model is called."""
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ars.agent_workflows_verified.flows.knowledge_growth import tree_growth
from ars.agent_workflows_verified.flows.knowledge_growth.text import docs, passes
from ars.agent_workflows_verified.flows.knowledge_growth.video import pipeline

KNOWLEDGE = Path(passes.__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2]


def tmpdir():
    return tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))


def proposal(tier, pid='p1'):
    return {'id': pid, 'status': 'queued', 'tier': tier, 'judges': [], 'session': 's0001', 'tool': 'kx_submit',
            'rationale': 'The empty category cannot say which cases it covers.', 'args': {},
            'parts': [{'kind': 'first_split', 'depth': 3, 'node': '1.1.3'}], 'context': {}, 'before': {}, 'after': {},
            'records': [['paper', 'a', 'x'], ['paper', 'b', 'y']], 'sources': 2, 'evidence': [], 'gists': []}


class BurdenText(unittest.TestCase):
    def test_describe_follows_burden(self):
        for t, b in tree_growth.BURDEN.items():
            text = tree_growth.describe(t)
            if b.records:
                self.assertIn(f'at least {b.records} cited records from {b.sources} distinct sources', text)
            if b.judges:
                self.assertIn(f'a rot risk above {b.max_rot} rejects it', text)
        self.assertIn('one independent judge must accept', tree_growth.describe('T3'))
        self.assertIn('3 independent judges must all accept', tree_growth.describe('T5'))
        self.assertNotIn('6 cited records', tree_growth.describe('T3'))

    def test_judge_prompt_states_the_proposals_tier(self):
        t3, t5 = passes.judge_prompt(proposal('T3'), 0, 1), passes.judge_prompt(proposal('T5'), 0, 3)
        self.assertIn(tree_growth.describe('T3'), t3)
        self.assertNotIn(tree_growth.describe('T5'), t3)
        self.assertIn(tree_growth.describe('T5'), t5)
        self.assertIn('reviewer 1 of 1', t3)

    def test_branch_1_is_judged_as_vocabulary(self):
        vocab = 'Judge its nodes as vocabulary, not as rules'
        b1, b2 = proposal('T3'), proposal('T3')
        b2['parts'] = [{'kind': 'first_split', 'depth': 3, 'node': '2.1.3'}]
        self.assertIn(vocab, passes.judge_prompt(b1, 0, 1))
        self.assertNotIn(vocab, passes.judge_prompt(b2, 0, 1))
        self.assertIn(tree_growth.describe('T3'), passes.judge_prompt(b1, 0, 1))  # the burden is unchanged

    def test_no_prompt_copies_a_burden(self):
        copied = re.compile(r'\b(two|three|four|five|six|\d+) (cited )?(records|sources|judges|independent judges)\b',
                            re.I)
        for f in sorted(KNOWLEDGE.glob('*/prompts/*.md')):
            self.assertIsNone(copied.search(f.read_text(encoding='utf-8')), f.name)

    def test_analysis_prompt_keeps_rules_out_of_branch_1(self):
        text = (KNOWLEDGE / 'video' / 'prompts' / 'analysis.md').read_text(encoding='utf-8')
        self.assertIn('Branch 1 is vocabulary only', text)


class FakeRun:
    def __init__(self, local, queued):
        self.local, self.root, self.queued, self.calls = Path(local), '/live', queued, []

    def py(self, module, *args, timeout=300, stdin=None):
        self.calls.append(args[:1])
        if args[0] == 'proposals':
            return ''.join(json.dumps(p) + '\n' for p in self.queued)
        if args[0] == 'judge':
            pid = args[args.index('--proposal') + 1]
            if pid == 'gone':
                raise RuntimeError('kx judge: exit 1: ValueError: gone is applied, not queued')
            p = next(p for p in self.queued if p['id'] == pid)
            return json.dumps(dict(p, status='applied', judges=[json.loads(stdin)])) + '\n'
        raise AssertionError(args)


class JudgePass(unittest.TestCase):
    CFG = {'judge': {'models': ['m1', 'm2'], 'effort': 'low', 'max_credits_per_proposal': 6}}

    def test_judges_each_with_its_tier_and_reports(self):
        prompts = []

        def session(run, cfg, name, prompt, server, meta, **kw):
            prompts.append((meta['tier'], prompt))
            return {'credits': 1.5, 'exit': 0, 'tokens': {}, 'reply':
                    '{"verdict": "accept", "exclusive": {}, "rot_risk": 0, "reason": "clear"}'}
        with tmpdir() as d, mock.patch.object(passes, 'run_session', session):
            run = FakeRun(d, [proposal('T3'), proposal('T3', 'gone')])
            out = passes.judge(run, self.CFG, max_credits=None, parallel=1)
        self.assertEqual(out, {'queued': 2, 'sessions': 2, 'credits': 3.0, 'status': {'applied': 1, 'taken': 1}})
        self.assertTrue(all(tree_growth.describe('T3') in p for _, p in prompts))

    def test_failed_session_leaves_the_proposal_queued(self):
        with tmpdir() as d, mock.patch.object(passes, 'run_session', lambda *a, **k: {
                'credits': 0, 'exit': 1, 'tokens': {}, 'reply': ''}):
            run = FakeRun(d, [proposal('T3')])
            out = passes.judge(run, self.CFG, max_credits=None, parallel=1)
        self.assertEqual(out['status'], {'queued': 1})
        self.assertNotIn(('judge',), run.calls)

    def test_empty_queue_starts_nothing(self):
        with tmpdir() as d, mock.patch.object(passes, 'run_session', side_effect=AssertionError):
            out = passes.judge(FakeRun(d, []), self.CFG, max_credits=None, parallel=1)
        self.assertEqual(out, {'queued': 0, 'sessions': 0, 'credits': 0.0, 'status': {}})


class GrowthRunJudge(unittest.TestCase):
    def fake(self, d, cfg):
        run = mock.Mock(dir=Path(d), cfg=cfg, hdir='/h/runs/K1', tree={'root': '/live'}, m={'steps': []},
                        host={'ssh': 'treehost', 'python': '/py', 'src': '/src'})
        return run

    def test_end_of_run_judges_the_queue(self):
        cfg = {'judge_queue': {'max_credits': 9}, 'codex': 'codex', 'proxy': None, 'codex_backend': 'api'}
        with tmpdir() as d, mock.patch.object(passes, 'judge', return_value={
                'queued': 3, 'sessions': 2, 'credits': 2.5, 'status': {'applied': 1, 'rejected': 1, 'queued': 1}}) as j:
            # The api backend needs a host connection; give the test its own instead of the host's ars-env.json.
            api = Path(d) / 'api.json'
            api.write_text(json.dumps(dict(base_url='http://127.0.0.1:9', wire_api='responses', key_file=str(Path(d) / 'key'),
                                           codex_home=str(Path(d) / 'provider-home'))), encoding='utf-8')
            run = self.fake(d, cfg)
            with mock.patch.dict(os.environ, {'ARS_CODEX_API': str(api)}):
                pipeline.judge_queue(run)
            spec = json.loads((Path(d) / 'judge' / 'run.json').read_text(encoding='utf-8'))
            self.assertEqual(j.call_args.kwargs, {'max_credits': 9, 'parallel': 3})
        self.assertEqual((spec['host'], spec['root'], spec['work'], spec['codex_backend']),
                         ('treehost', '/live', '/h/runs/K1/judge', 'api'))
        self.assertEqual(run.m['steps'][0]['step'], 'judge-queue')
        self.assertEqual(run.m['steps'][0]['credits'], 2.5)

    def test_off_without_config_and_failure_is_an_event(self):
        with tmpdir() as d, mock.patch.object(passes, 'judge', side_effect=RuntimeError('ssh down')) as j:
            self.assertIsNone(pipeline.judge_queue(self.fake(d, {})))
            j.assert_not_called()
            run = self.fake(d, {'judge_queue': {'max_credits': 1}, 'codex': 'codex'})
            self.assertIsNone(pipeline.judge_queue(run))
        self.assertEqual(run.m['steps'], [])
        self.assertIn('ssh down', run.event.call_args.kwargs['error'])


class RepoCorpus(unittest.TestCase):
    def test_listed_files_exist(self):
        listed = json.loads(docs.REPO_LIST.read_text(encoding='utf-8'))['files']
        self.assertTrue(listed)
        for e in listed:
            self.assertTrue((REPO / e['path']).is_file(), e['path'])
            self.assertTrue(e['about'])

    def test_one_card_per_file_code_parsed_not_run(self):
        with tmpdir() as d:
            repo, out = Path(d) / 'repo', Path(d) / 'out'
            (repo / 'pkg').mkdir(parents=True)
            (repo / 'pkg' / 'goals.py').write_text(
                '"""Goal kinds."""\nopen("ran", "w")\nKINDS = ("a", "b")\nlower = 1\n\n\ndef measure(g):\n'
                '    """Distance of the subject to its target."""\n    return g\n', encoding='utf-8')
            (repo / 'pkg' / 'SCHEMA.md').write_text('# Scene\n\nA scene holds bodies.\n\n## Bodies\n\nRigid.\n',
                                                     encoding='utf-8')
            listing = Path(d) / 'list.json'
            listing.write_text(json.dumps({'files': [{'path': 'pkg/goals.py', 'about': 'goals'},
                                                     {'path': 'pkg/SCHEMA.md', 'about': 'scene'},
                                                     {'path': 'pkg/missing.md', 'about': 'none'}]}), encoding='utf-8')
            with mock.patch.object(docs, 'REPO_LIST', listing), \
                    mock.patch.object(docs, 'REPO_URL', 'https://example.org/ars'):
                counts = docs.build(None, out, repo=repo)
            self.assertFalse((Path(d) / 'ran').exists())
            self.assertFalse((repo / 'ran').exists())
            rows = [json.loads(x) for x in (out / 'docs.jsonl').read_text(encoding='utf-8').splitlines()]
            units = [json.loads(x) for x in (out / 'units.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(counts['docs'], 2)
        self.assertEqual({r['source'] for r in rows}, {'ars:pkg/goals.py', 'ars:pkg/SCHEMA.md'})
        code = next(r for r in rows if r['kind'] == 'code')
        self.assertEqual(code['headings'], ['module', 'KINDS', 'def measure'])
        self.assertIn('/blob/', code['url'])
        self.assertTrue(all(u['site'] == 'ars-repo' for u in units))


class PullPrompts(unittest.TestCase):
    def test_only_web_sessions_read_that_the_web_is_on(self):
        self.assertIn(passes.common.WEB[False], passes._common_prompt())
        self.assertIn(passes.common.WEB[True], passes._common_prompt(web=True))
        self.assertNotIn(passes.common.WEB[False], passes._common_prompt(web=True))

    def test_queued_counts_only_this_sessions_new_proposals(self):
        rows = [{'id': 'old', 'session': 'p0016', 'status': 'rejected'}]
        run = mock.Mock(root='/live', py=lambda *a, **k: ''.join(json.dumps(r) + '\n' for r in rows))
        known = passes.proposal_ids(run)
        rows += [{'id': 'new', 'session': 'p0016', 'status': 'queued'}, {'id': 'x', 'session': 'p0017'}]
        self.assertEqual(passes.new_proposals(run, 'p0016', known), 1)


class PullStages(unittest.TestCase):
    def st(self, stage='corpus', grown=0, cited=0, queued=0, empty=True):
        return {'stage': stage, 'grown': grown, 'cited': cited, 'queued': queued, 'empty': empty}

    UNITS = [{'unit': 'ars:a.md#1'}, {'unit': 'ars:a.md#2'}, {'unit': 'ars:b.py#1'}]

    def test_second_source(self):
        self.assertEqual(passes.second_source(self.UNITS), {'unit': 'ars:b.py#1'})
        self.assertIsNone(passes.second_source(self.UNITS[:2]))
        self.assertIsNone(passes.second_source([]))

    def test_plan(self):
        plan = passes.pull_plan
        self.assertEqual(plan([self.st(cited=1)], self.UNITS, True), 'corpus2')
        self.assertEqual(plan([self.st(cited=1)], self.UNITS[:2], True), 'web')  # no second card: the web
        self.assertIsNone(plan([self.st(cited=1, empty=False)], self.UNITS, True))  # a cite grows a full category
        self.assertIsNone(plan([self.st(queued=1)], self.UNITS, True))  # queued for the judges = grown
        self.assertEqual(plan([self.st(), ], self.UNITS, True), 'web')
        self.assertEqual(plan([self.st(cited=1), self.st(cited=1)], self.UNITS, True), 'web')
        self.assertIsNone(plan([self.st(cited=1), self.st(cited=1)], self.UNITS, False))
        self.assertEqual(plan([], [], True), 'web')
        self.assertEqual(passes.pull_evidence([self.st(), self.st(queued=1)]), 'corpus')


if __name__ == '__main__':
    unittest.main()
