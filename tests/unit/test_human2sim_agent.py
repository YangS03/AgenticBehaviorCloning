"""human2sim agent: the rubric records both workflows judge with, the loader, session events and seal rows, the pipeline hook."""
import asyncio
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ars.agent_workflows_verified.driver import base, session
from ars.agent_workflows_verified.flows.human2sim.checks import ktree, params, records
from ars.agent_workflows_verified.flows.human2sim.checks import bt, card, contacts, worksites
from ars.agent_workflows_verified.rubric import loader as rubric_loader
from ars.agent_workflows_verified.rubric.loader import NOW, Rubric, RubricError, main
from ars.agent_workflows_verified import profiles as r2s_profiles
from ars.agent_workflows_verified import assemble, blocks
from ars.agent_workflows_verified.checks import MODULE_ITEMS
from ars.agent_workflows_verified.driver import editor as driver_editor
from ars.agent_workflows_verified.flows.human2sim import flow as h2s_flow
from ars.agent_workflows_verified.driver import run as driver_run
from ars.agent_workflows_verified.driver import stage as driver_stage
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver import seal as driver_seal

ROOT = Path(__file__).resolve().parents[2]


def rubric_files():
    """The shared rubric records and human2sim's own (HUM.json, requirements.json)."""
    return [*rubric_loader.RUBRIC_DIR.glob('*.json'), *rubric_loader.FLOW_DIRS[0].glob('*.json')]
SPEC = dict(status='provisioned', reason='fixture', robots=[dict(scene=dict(name='robot_1', pack='packs/x'))])
START = dict(task_text='t', inputs_dir='i', manifest='m', scene_root='s', output_root='o', env_config='e', robot_spec=SPEC,
             inputs_summary='{}', budgets={'tokens': 1}, task_path='/w/task.json', handoff_path='/w/handoff.json', plan_store='/w/plan-store', tree_overview='Tree\n- 1 Scene: s')
EVENTS = {'trial-start': dict(scene_revision='c', plan_id='p', run_id='r', budgets={}),
          'trial-failed': dict(records='{}', revised='f', driver_notes='n', knowledge='k'),
          'trial-succeeded': dict(trial={}, store='s', binding='{}', final='f', samples='samples.npz'),
          'seal-warnings': dict(rows='[]', cards='[]', scorecard='card'),
          'budget-low': dict(used='{}', caps='{}', left='{}'),
          'text-review': dict(by='driver', text='"t"', images='[]', card='c.json', path='r.json'),
          'text-confirm': dict(path='r.json', handoff='h.json', note=''),
          'context-compacted': {},
          'replay-succeeded': dict(trial='{}', driver_notes='n', request='r.json', episode_id='e', samples='samples.npz'),
          'replay-failed': dict(trial='{}', driver_notes='n', request='r.json', episode_id='e'),
          'video-analysis-check': dict(path='a.md', problems='no `## Steps` heading'),
          'video-analysis-incomplete': dict(state='budget', problems='p', path='a.md', prompt='v.md')}
TREE_ITEMS = ('HUM-08', 'HUM-09', 'HUM-10')


def temp_dir(test, prefix):
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ.get('ARS_TEST_TMP')))
    test.addCleanup(shutil.rmtree, path, True)
    return path
# The features each route's checks are judged with, for the applicability parity check: a real2sim profile's own; for the
# human2sim base the features its profiles share apart from mobile_root (the former recon_common video-human.json).
HUMAN_BASE = {k: v for k, v in session.load_profile('video-human-single')['features'].items() if k != 'mobile_root'}
R2S_FEATURES = {name: HUMAN_BASE if name == 'video-human' else session.load_profile(name)['features']
                for name in r2s_profiles.IDS}
PENDING = set()


def make_link(target, link):
    """A Windows junction (what ars_spot check runs make) or, elsewhere, a directory symlink."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rubric = Rubric()

    def test_items(self):
        self.assertEqual({i['id'] for i in self.rubric.items if 'pending' in i}, PENDING)
        self.assertLessEqual(set().union(*MODULE_ITEMS.values()), {i['id'] for i in self.rubric.items})
        for profile, features in R2S_FEATURES.items():
            with self.subTest(profile):
                absent = {f['absent'] for f in self.rubric.selectors['features'].values()}
                self.assertLessEqual(set(self.rubric.not_applicable(features).values()), absent)

    def test_single_applies_like_video_human(self):
        features = dict(session.load_profile('video-human-single')['features'])
        self.assertIs(features.pop('mobile_root'), True)
        self.assertEqual(features, R2S_FEATURES['video-human'])
        self.assertEqual(session.load_profile('video-human-single')['base'], 'video-human')

    def test_thresholds_are_named_by_items(self):
        own = {k: v for k, v in self.rubric.thresholds.items() if k not in ("notes", "unmeasured")}
        named = {k for i in self.rubric.items for k in i['thresholds']}
        self.assertEqual(set(own) - named, set())
        self.assertNotIn('version', json.dumps(self.rubric.thresholds['notes']))

    def test_levels(self):
        # rubric v2: three levels, no blocking fields; VIS-09 is the one item judged only at the seal.
        self.assertEqual({i['level'] for i in self.rubric.items}, {'warning', 'hint', 'report'})
        for field in ('fail_blocks', 'unknown_blocks', 'exceptable', 'method'):
            self.assertFalse(any(field in i for i in self.rubric.items), field)
        self.assertEqual({i['id'] for i in self.rubric.items if i['when'] == 'seal'}, {'VIS-09'})

    def test_checkers_resolve_and_own_their_items(self):
        modules = base.checker_modules()
        for item in self.rubric.items:
            if not item['checker'] or 'pending' in item:
                continue
            names = [item['checker']] if isinstance(item['checker'], str) else item['checker']
            with self.subTest(item['id']):
                checks = [n.removeprefix('checks.').split(':')[0] for n in names if n.startswith('checks.')]
                self.assertTrue(set(checks) <= modules)
                if checks:
                    self.assertIn(item['id'], set().union(*(MODULE_ITEMS[m] for m in checks)))
        for name in self.rubric.checkers(self.rubric.items):
            self.assertTrue(callable(base.checker(name)), name)

    def test_loader_now_and_validation(self):
        features = R2S_FEATURES['video-human']
        build, trial, seal = (self.rubric.applicable(features, now) for now in NOW)
        self.assertTrue(set(map(id, build)) < set(map(id, trial)) < set(map(id, seal)))
        self.assertEqual({i['when'] for i in build}, {'any'})
        self.assertIn('TSK-01', {i['id'] for i in trial})
        self.assertNotIn('TSK-01', {i['id'] for i in build})
        with self.assertRaises(RubricError):
            session.check_features(self.rubric, {'has_videos': True})
        root = Path(tempfile.mkdtemp(prefix='h2s-rubric-', dir=os.environ.get('ARS_TEST_TMP')))
        for path in rubric_files():
            (root / path.name).write_bytes(path.read_bytes())
        broken = json.loads((root / 'PHY.json').read_text(encoding='utf-8'))
        broken['items'][0]['applies'] = 'nowhere'
        (root / 'PHY.json').write_text(json.dumps(broken), encoding='utf-8')
        with self.assertRaisesRegex(RubricError, 'unknown selector'):
            Rubric(root)

    def test_cli(self):
        from contextlib import redirect_stdout
        import io
        out = io.StringIO()
        with redirect_stdout(out):
            main(['--id', 'TSK-01'])
            main(['--now', 'build'])
        self.assertIn('TSK-01 [warning]', out.getvalue())
        self.assertNotIn('exception', out.getvalue())
        self.assertIn('video-human-single at build', out.getvalue())


class Session(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = session.Session('video-human-single')

    def test_select_and_route_text(self):
        self.assertEqual(session.select('profile: video-human-single\nRobots: x'), 'video-human-single')
        self.assertIsNone(session.select('profile: video-human\nRobots: x'))
        self.assertIsNone(session.from_task('Open the jar.'))
        self.assertEqual(self.agent.route_text('profile: video-human-single\nRobots: x\n'), 'profile: video-human\nRobots: x\n')

    def test_start_says_no_robot_is_pre_assembled_when_provisioning_left_it_to_the_agent(self):
        spec = dict(status='agent', reason='No robot line in task.md', robots=[])
        text = self.agent.start(temp_dir(self, 'h2s-docs-'), **dict(START, robot_spec=spec))
        self.assertNotIn('Robots are pre-assembled', text)
        self.assertIn('- Robots: No robot is pre-assembled, robot_spec.json (agent: No robot line in task.md); compose the robots '
                      'the task names (`ars_robot_compose`, capability tree 4.2) and add them with `ars_scene_set_robots` before '
                      'the first trial (you choose every base pose)', text)

    def test_templates_fill_with_the_driver_values(self):
        docs = temp_dir(self, 'h2s-docs-')
        text = self.agent.start(docs, **START)
        self.assertTrue(text.startswith((docs / 'flows/human2sim/FLOW.md').read_text(encoding='utf-8')))  # FLOW.md is resident
        self.assertIn('robot_spec.json (provisioned: fixture; robot_1: packs/x)', text)
        self.assertIn('(`--profile video-human-single`', text)
        self.assertEqual({p.relative_to(docs).as_posix() for p in docs.rglob('*.md')},
                         {'flows/human2sim/FLOW.md', 'docs/specs/agent-tools.md',
                          *(f'refs/{n}.md' for n in ('knowledge', 'look', 'motion', 'scene', 'task-text', 'trial'))})
        self.assertEqual({n: set(v) for n, v in EVENTS.items()}, blocks.event_values())
        EVENTS_SENT = assemble.load('video-human-single').manifest['events']
        self.assertLessEqual(set(EVENTS_SENT), set(EVENTS))
        for text in [text, *(p.read_text(encoding='utf-8') for p in docs.rglob('*.md')), *(self.agent.event(n, **EVENTS[n]) for n in EVENTS_SENT)]:
            self.assertNotIn('{{', text)
            self.assertNotIn('<!--', text)

        with self.assertRaises(KeyError):
            self.agent.event('seal-warnings', rows='[]')
        with self.assertRaises(ValueError):
            self.agent.event('guides-unread')  # FLOW.md is resident: no forced guide reads, no reminder
        self.assertEqual(blocks.fill('{{a}}', a='{{b}}'), '{{b}}')

    def test_warning_cards(self):
        # rubric v2: one card per fail or unknown of an applicable warning or hint item; ids the rubric does not name
        # and report items give none; an item without a verdict is a framework card.
        ran = self.agent.seal_modules()
        verdicts = [dict(id='COL-06', target='K01', verdict='fail', reason='overlap'),
                    dict(id='PHY-05', target='K01', verdict='fail', measure=0.4),
                    dict(id='XYZ-01', target='K01', verdict='fail', reason='unlisted'),
                    dict(id='TSK-01', target='scene', verdict='unknown', reason='no trial'),
                    dict(id='VIS-01', target='K01', verdict='unknown', reason='reported only')]
        cards = self.agent.warning_cards(verdicts, ran=ran, modules=ran)
        agent = sorted(session.reason_text(c) for c in cards if c['actor'] == 'agent')
        self.assertEqual(agent, ['COL-06: fail: overlap', 'PHY-05: fail: 0.4', 'TSK-01: unknown: no trial'])
        self.assertTrue(all(c['actor'] == 'framework' and c['reason'] == 'no checker verdict'
                            for c in cards if c['id'] not in ('COL-06', 'PHY-05', 'TSK-01')))
        card = next(c for c in cards if c['id'] == 'COL-06')
        for key in ('property', 'target', 'verdict', 'measure', 'threshold', 'threshold_source', 'where', 'impact', 'actor',
                    'rework_cost', 'reason', 'level'):
            self.assertIn(key, card)
        self.assertTrue(all(c['actor'] == 'framework' for c in self.agent.warning_cards([], ran=('video',))))

    def test_real2sim_cards_like_human2sim(self):
        # real2sim seals like human2sim; rubric v2: no profile blocks, every applicable warning or hint
        # fail is a card for the agent.
        ids = sorted(self.agent.rubric.by_id)
        fails = [dict(id=i, target='scene', verdict='fail', reason='x') for i in ids]
        for name in session.real2sim_ids():
            agent = session.Session(name)
            with self.subTest(name):
                self.assertFalse(hasattr(agent, 'fail_blocks') or hasattr(agent, 'exceptable'))
                cards = agent.warning_cards(fails, ran=agent.seal_modules())
                levels = {c['level'] for c in cards}
                self.assertLessEqual(levels, {'warning', 'hint'})
                self.assertTrue(all(c['actor'] == 'agent' for c in cards))

    def test_seal_runs_every_module_with_applicable_items(self):
        modules = self.agent.seal_modules()
        self.assertEqual(modules, ['ars', 'final', 'mj', 'scan', 'static', 'task', 'video'])  # RBS runs in task
        # Items of modules that ran (or were expected) without a verdict are framework cards, never the agent's.
        cards = self.agent.warning_cards([dict(id='PHY-01', verdict='pass')], ran=['mj', 'task'], modules=modules)
        self.assertEqual([c for c in cards if c['actor'] == 'agent'], [])
        mj = {i['id'] for i in self.agent.rubric.applicable(self.agent.features) if i['level'] in ('warning', 'hint')
              and 'pending' not in i and 'checks.mj:run' in session._names(i)}
        flagged = min(mj - {'PHY-01'})
        cards = self.agent.warning_cards([dict(id='PHY-01', verdict='pass'), dict(id=flagged, verdict='unknown', reason='r')],
                                         ran=['mj'])
        self.assertEqual({c['id'] for c in cards}, mj - {'PHY-01'})
        self.assertEqual([c['actor'] for c in cards if c['id'] == flagged], ['agent'])
        self.assertEqual(self.agent.warning_cards([], ran=[]), [])

    def test_trial_start_and_budget(self):
        self.assertLessEqual(set(session.TRIAL_START), set(r2s_profiles.load('video-human')['pre_trial']))
        self.assertEqual(self.agent.trial_start_modules(), ['ars', 'mj', 'task'])
        rows = self.agent.trial_start_rows([dict(id='PHY-01', verdict='pass'), dict(id='ARS-03', verdict='fail', reason='load'),
                                            dict(id='PHY-02a', verdict='n/a')])
        self.assertEqual([(r['id'], r['verdict']) for r in rows], [('ARS-03', 'fail')])  # an ordinary unknown is no row
        unset = dict(id='ROB-03', verdict='unknown', reason='ROB-03.penetration_max_m is not set in thresholds.json')
        rows = self.agent.trial_start_rows([unset, dict(id='PHY-01', verdict='unknown', reason='no contacts')])
        self.assertEqual([r['id'] for r in rows], ['ROB-03'])  # an unset threshold is a row; another unknown is not
        self.assertTrue(session.framework_error(rows[0]))  # the driver records it instead of refusing
        self.assertFalse(session.framework_error(dict(id='ARS-03', verdict='fail', reason='load')))
        self.assertEqual([r['id'] for r in self.agent.trial_start_rows([], ran=['ars'])], ['checks.mj', 'checks.task'])
        # The refusal reads what a pre-trial run writes (`<module>.pre-trial.json`), never the full run's files.
        from ars.agent_workflows_verified.checks.common import write_module
        run_dir = Path(tempfile.mkdtemp(prefix='h2s-verdicts-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, run_dir, ignore_errors=True)
        for phase, verdict in (('pre-trial', 'pass'), ('all', 'fail')):
            ctx = SimpleNamespace(phase=phase, pre_trial=set(session.TRIAL_START), run_dir=run_dir, commit='c', tree='t')
            write_module(ctx, 'ars', [dict(id='ARS-03', target='scene', verdict=verdict, level='warning', reason='x')], {}, 0.0)
        with patch('ars.agent_workflows_verified.scene_tools.workspace.Workspace',
                   lambda scene: SimpleNamespace(run_dir=lambda commit: run_dir)):
            rows = self.agent.trial_refusal('scene', 'c')
        self.assertEqual([r['id'] for r in rows], ['checks.mj', 'checks.task'])
        sent = set()
        caps = dict(tokens=100, turns=2000)
        self.assertEqual(self.agent.budget_note(dict(tokens=10), caps, sent), '')
        self.assertIn('"tokens": 90', self.agent.budget_note(dict(tokens=90, turns=1), caps, sent))
        self.assertEqual(sent, {'tokens'})
        self.assertEqual(self.agent.budget_note(dict(tokens=95, turns=1), caps, sent), '')  # once per crossing
        note = self.agent.budget_note(dict(tokens=95, turns=1700), caps, sent)
        self.assertIn('"turns": 1700', note)
        self.assertNotIn('tokens', note)


    def test_trial_start_items_can_pass_with_the_shipped_thresholds(self):
        thresholds = self.agent.rubric.thresholds
        for item in session.TRIAL_START:
            for key in self.agent.rubric.by_id[item]['thresholds']:
                self.assertNotIn(None, thresholds[key].values(), f'{item}: {key}')
        self.assertEqual(thresholds['ROB-03'], dict(penetration_max_m=0.0025))
        self.assertIn('physics-acceptance.md', thresholds['notes']['ROB-03'])

    def test_task_body_drops_the_profile_line(self):
        self.assertEqual(self.agent.task_body('profile: video-human\nRobots: x\nOpen it.\n'), 'Robots: x\nOpen it.\n')
        self.assertEqual(self.agent.task_body('Open it.\n'), 'Open it.\n')


def package_link_problems(docs, prompt):
    """Links naming a verified doc (refs/, flows/) in the first prompt and every written doc that do not resolve to a
    written doc and one of its sections."""
    found = []
    for name, text in [('prompt', prompt), *((p.relative_to(docs).as_posix(), p.read_text(encoding='utf-8'))
                                             for p in sorted(Path(docs).rglob('*.md')))]:
        for link in re.findall(r'\]\(((?:refs|flows)/[^)\s]*)\)', text):
            target, _, anchor = link.partition('#')
            if not (Path(docs) / target).is_file():
                found.append(f'{name}: {link} is not written')
            elif anchor and anchor not in {s.anchor for s in blocks.parse(target).sections}:
                found.append(f'{name}: {link} has no section')
    return found


class PackageDocLinks(unittest.TestCase):
    """The first prompt and the written docs link verified docs by their package names, and those resolve."""

    def test_every_profile_writes_the_docs_its_links_name(self):
        for profile_id in session.profile_ids():
            with self.subTest(profile_id):
                docs = temp_dir(self, 'h2s-links-')
                prompt = session.Session(profile_id).start(docs, **START, camera_instructions='c')
                self.assertEqual(package_link_problems(docs, prompt), [])
                self.assertEqual(prompt.count(Path(docs).as_posix()), 1)  # the docs dir is named once

    def test_start_again_writes_over_the_docs(self):
        agent, docs = session.Session('video-human-single'), temp_dir(self, 'h2s-links-')
        first = agent.start(docs, **START)
        self.assertEqual(agent.start(docs, **START), first)  # a resumed session writes the same docs again
        self.assertEqual(package_link_problems(docs, first), [])


class WithoutTheTree(unittest.TestCase):
    """knowledge_tree=false: no knowledge tools, no tree in the prompts, no readable tree files; HUM-08..10 n/a."""

    def setUp(self):
        self.agent = session.Session('video-task')  # knowledge_tree=false profile
        self.root = temp_dir(self, 'h2s-notree-')

    def _notree_h2s_profiles(self):
        profiles = self.root / 'profiles'
        profiles.mkdir(exist_ok=True)
        data = json.loads((assemble.PROFILES / 'video-human-single.json').read_text(encoding='utf-8'))
        data = dict(data, id='video-human-notree', features=dict(data['features'], knowledge_tree=False))
        (profiles / 'video-human-notree.json').write_text(json.dumps(data), encoding='utf-8')
        return profiles

    def test_tree_checks_are_not_applicable(self):
        profiles = self._notree_h2s_profiles()
        with patch.object(assemble, 'PROFILES', profiles):
            notree = session.Session('video-human-notree')
        reasons = notree.for_checks().not_applicable()
        self.assertEqual({i: reasons.get(i) for i in TREE_ITEMS}, dict.fromkeys(TREE_ITEMS, 'not in this profile'))
        self.assertFalse(set(TREE_ITEMS) & set(session.Session('video-human-single').for_checks().not_applicable()))
        self.assertIs(notree.feature_values()['knowledge_tree'], False)

    def test_prompts_do_not_name_the_tree(self):
        docs = self.root / 'agent'
        profiles = self._notree_h2s_profiles()
        with patch.object(assemble, 'PROFILES', profiles):
            notree = session.Session('video-human-notree')
            events = assemble.load('video-human-notree').manifest['events']
            texts = [notree.start(docs, **START), *(notree.event(n, **EVENTS[n]) for n in events)]
        texts += [p.read_text(encoding='utf-8') for p in docs.rglob('*.md') if p.name != 'agent-tools.md']
        self.assertFalse((docs / 'refs/knowledge.md').exists())
        for text in texts:
            self.assertNotRegex(text, r'(?i)knowledge|task tree|tree\.md|bt\.json|bt-history|HUM-(08|09|10|11)')

    def test_the_agent_cannot_read_a_tree_file(self):
        from ars.front.agent_terminal.backend.codex import CodexAppServer
        from ars.front.agent_terminal.session.config import read_config
        from ars.front.agent_terminal.session.service import AgentTerminalService
        from ars.front.agent_terminal.tools.core import ArsTools
        leaf = self.root / 'tree' / 'nodes' / '2.jsonl'
        leaf.parent.mkdir(parents=True)
        leaf.write_text('{}', encoding='utf-8')
        (self.root / 'ws').mkdir()
        with patch.dict(os.environ, {'ARS_KNOWLEDGE_ROOT': str(self.root / 'tree')}):
            env = self.agent.editor_env()
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(self.root / 'ws'),
                              'ARS_AGENT_TERMINAL_SANDBOX': 'workspace-write', **env})
        access = AgentTerminalService._access(SimpleNamespace(config=config), 1)
        self.assertFalse([t['name'] for t in ArsTools.catalogue(access) if 'knowledge' in t['name']])
        backend = CodexAppServer(config, ['codex'], lambda *a, **k: None)
        backend.version, backend._request = 'test', AsyncMock(return_value={'thread': {'id': 't'}})
        asyncio.run(backend._start_thread())
        params = backend._request.call_args[0][1]
        denied = [Path(p) for p, rule in params['config']['permissions']['ars']['filesystem'].items() if rule == 'deny']
        self.assertTrue(any(leaf.resolve().is_relative_to(p) for p in denied), denied)
        self.assertNotIn('sandbox', params)  # the legacy sandbox mode would replace the permission profile
        with patch.dict(os.environ, {'ARS_KNOWLEDGE_ROOT': str(self.root / 'missing')}), self.assertRaisesRegex(RuntimeError, 'does not exist'):
            self.agent.editor_env()  # a launch snapshot without the tree would deny nothing

    def test_notree_denies_knowledge_content_and_keeps_submodule_git_readable(self):
        from ars.agent_workflows_verified.knowledge.store import CHECKOUT_ROOT
        checkout, tree = self.root / 'checkout', self.root / 'tree'
        content = checkout / 'content/knowledge'
        content.mkdir(parents=True)
        tree.mkdir()
        index = self.root / 'knowledge.sqlite'
        index.touch()
        subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
        module = checkout / 'third_party/fixture'
        gitdir = checkout / '.git/modules/third_party/fixture'
        gitdir.parent.mkdir(parents=True)
        subprocess.run(['git', 'init', '-q', '--separate-git-dir', str(gitdir), str(module)], check=True)
        with patch.dict(os.environ, {'ARS_CATALOGUE_ROOT': str(checkout), 'ARS_KNOWLEDGE_ROOT': str(tree),
                                     'ARS_KNOWLEDGE_INDEX': str(index), session.DENY_READ_ENV: ''}):
            denied = set(map(Path, self.agent.denied()))
        self.assertEqual(denied, {tree, content, CHECKOUT_ROOT.resolve(), index})
        self.assertFalse(any('.git' in path.parts for path in denied))
        self.assertEqual(subprocess.check_output(['git', '-C', str(module), 'status', '--porcelain']), b'')

    def test_tree_access_audit(self):
        (self.root / 'tree').mkdir()
        log = self.root / 'run/recon/data/x/agent/session-001/rpc.jsonl'
        log.parent.mkdir(parents=True)
        item = lambda i, kind, **fields: dict(dir='in', msg=dict(method='item/completed', params=dict(item=dict(id=i, type=kind, **fields))))
        rows = [item('1', 'agentMessage', text='I will not read content/knowledge'), item('2', 'commandExecution', command='dir', cwd='w'),
                item('3', 'mcpToolCall', tool='ars_scene_read', arguments={})]
        log.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        with patch.dict(os.environ, {'ARS_KNOWLEDGE_ROOT': str(self.root / 'tree')}):
            self.assertEqual(self.agent.tree_access(self.root / 'run'), 'none')
            rows += [item('4', 'commandExecution', command='type ' + str(self.root / 'tree' / 'x.jsonl'), cwd='w'),
                     item('5', 'commandExecution', command='python -m ars knowledge search cup', cwd='w')]
            log.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            found = self.agent.tree_access(self.root / 'run')
        self.assertEqual([f.split(':')[0] for f in found], ['session-001 commandExecution'] * 2)




class Worksites(unittest.TestCase):
    """HUM-06/07 on a generic layout: site a (one box) and site b (two boxes) 2 m apart along +X."""
    @classmethod
    def setUpClass(cls):
        cls.agent = session.Session('video-human-single')
        cls.thresholds = cls.agent.rubric.thresholds

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='h2s-worksites-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.scene = dict(objects=[dict(name='box_a', position=[0, 0, 0.8]), dict(name='box_b', position=[1.9, 0, 0.8]),
                                   dict(name='box_c', position=[2.1, 0, 0.8])], robots=[dict(name='robot_1')])
        self.sites = [dict(id='a', objects=['box_a'], frames=[10], level='observed', cue='hands at box_a'),
                      dict(id='b', objects=['box_b', 'box_c'], frames=[70], level='observed', cue='hands at box_b')]
        self.move = {'from': 'a', 'to': 'b', 'frames': [40], 'kind': 'walk+turn', 'distance_m': 2.0, 'bearing_deg': 0.0,
                     'heading_change_deg': 180.0, 'level': 'inferred', 'cue': 'ego poses 10..70', 'by': dict(base='robot_1')}
        self.log = '## Understanding\n'

    def write(self, sites=None, moves=None):
        (self.root / 'evidence').mkdir(exist_ok=True)
        embodiment = dict(sites=self.sites if sites is None else sites)
        if moves is not False:
            embodiment['relocations'] = [self.move] if moves is None else moves
        (self.root / 'evidence' / 'video.json').write_text(json.dumps(dict(
            frames=[dict(frame=f) for f in (10, 40, 70)], embodiment=embodiment)), encoding='utf-8')
        (self.root / 'scene.json').write_text(json.dumps(self.scene), encoding='utf-8')
        records.log(self.root).parent.mkdir(parents=True, exist_ok=True)
        records.log(self.root).write_text(self.log, encoding='utf-8')

    def rows(self, items=('HUM-06', 'HUM-07'), thresholds=None, **kw):
        self.write(**kw)
        return worksites.run(self.root, list(items), thresholds or self.thresholds)

    def verdicts(self, item, **kw):
        return [(r['target'], r['verdict']) for r in self.rows((item,), **kw)]

    def place(self, x_b, x_c):
        self.scene['objects'][1]['position'] = [x_b, 0, 0.8]
        self.scene['objects'][2]['position'] = [x_c, 0, 0.8]

    def test_layout_at_video_scale(self):
        self.assertEqual(self.verdicts('HUM-06'), [('a->b', 'pass')])
        self.place(1.0, 1.0)  # sites pulled together
        row, = self.rows(('HUM-06',))
        self.assertEqual(row['verdict'], 'fail')
        self.assertIn('separation 1.00 m', row['reason'])
        self.place(1.9, 2.1)
        self.move['bearing_deg'] = 90.0
        self.assertEqual(self.verdicts('HUM-06'), [('a->b', 'fail')])
        self.move.update(distance_m=0.3, bearing_deg=None)  # no bearing check below bearing_min_distance_m
        self.place(0.3, 0.3)
        self.assertEqual(self.verdicts('HUM-06'), [('a->b', 'pass')])

    def test_layout_needs_evidence(self):
        self.assertEqual(self.verdicts('HUM-06', sites=self.sites[:1], moves=[]), [('scene', 'pass')])
        self.assertEqual(self.verdicts('HUM-06', moves=False), [('scene', 'unknown')])
        self.assertEqual(self.verdicts('HUM-06', moves=[]), [('scene', 'fail')])  # site b is never reached
        null = dict(self.thresholds, **{'HUM-06': dict(self.thresholds['HUM-06'], bearing_max_deg=None)})
        self.assertEqual([r['verdict'] for r in self.rows(('HUM-06',), thresholds=null)], ['unknown'])
        self.sites[1]['objects'] = ['missing']
        self.assertEqual(self.verdicts('HUM-06'), [('scene', 'fail')])
        (self.root / 'scene.json').unlink()
        self.assertEqual([r['verdict'] for r in worksites.run(self.root, ['HUM-06', 'HUM-07'], self.thresholds)],
                         ['unknown', 'unknown'])

    def test_relocation_by_base_or_declared_fixed_base(self):
        row, = self.rows(('HUM-07',))
        self.assertEqual((row['verdict'], row['reason']), ('unknown', worksites.NO_BASE_POSE))
        self.move['by'] = dict(base='robot_9')
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'fail')])
        reason = 'one placement works both sites at video scale'
        self.move['by'] = dict(fixed=dict(cause='reach', reason=reason))
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'fail')])  # the reason is not in log.md
        self.log += f'Fixed base: {reason}.\n'
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'pass')])
        self.move['by'] = dict(fixed=dict(cause='unavailable', reason=reason))
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'pass')])
        self.log = '## Understanding\n'
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'fail')])  # every cause needs its reason in log.md
        for by in ({}, dict(fixed=dict(cause='taste', reason=reason)), dict(fixed=dict(cause='reach'))):
            self.move['by'] = by
            self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'fail')])
        self.assertEqual(self.verdicts('HUM-07', sites=self.sites[:1], moves=[]), [('scene', 'pass')])
        self.assertEqual(self.verdicts('HUM-07', moves=False), [('scene', 'unknown')])

    def test_compressed_layout_with_declared_moves(self):
        reason = 'the fixed base cannot follow the walk'
        self.log += f'Fixed base: {reason}.\n'
        self.move['by'] = dict(fixed=dict(cause='unavailable', reason=reason))
        self.place(0.5, 0.7)  # site b pulled to 0.6 m from site a
        row, = self.rows(('HUM-06',))
        self.assertEqual(row['verdict'], 'fail')  # without a declared move
        self.assertIn('separation 0.60 m in the scene vs 2.00 m in the video', row['reason'])
        self.sites[1]['moved'] = dict(translation_m=[-1.4, 0.0], rotation_deg=90.0, reason=reason)
        rows = self.rows()
        self.assertEqual([(r['id'], r['verdict']) for r in rows], [('HUM-06', 'pass'), ('HUM-07', 'pass')])
        self.assertEqual((rows[0]['measure']['video_m'], rows[0]['measure']['moved']), (0.6, ['b']))
        self.sites[1]['moved']['translation_m'] = [-1.0, 0.0]  # declared move does not match the scene
        self.assertIn('vs 1.00 m in the video layout with the declared moves', self.rows(('HUM-06',))[0]['reason'])
        self.sites[1]['moved']['translation_m'] = [-1.4, 0.0]
        self.scene['objects'][1]['position'] = self.scene['objects'][2]['position'] = [0.0, 0.6, 0.8]
        self.assertIn('bearing 90 deg in the scene vs 0 deg', self.rows(('HUM-06',))[0]['reason'])
        self.place(0.5, 0.7)
        self.move['bearing_deg'] = None
        self.assertIn('bearing_deg missing', self.rows(('HUM-06',))[0]['reason'])
        self.move['bearing_deg'] = 0.0
        self.move['by'] = dict(fixed=dict(cause='reach', reason=reason))
        self.assertEqual(self.verdicts('HUM-07'), [('a->b', 'fail')])  # reach means video scale
        self.move['by'] = dict(base='robot_1')
        self.assertEqual(self.verdicts('HUM-06'), [('a->b', 'fail')])  # a moving base keeps the video layout
        self.move['by'] = dict(fixed=dict(cause='space', reason=reason))
        del self.sites[1]['moved']['reason']
        self.assertEqual(self.verdicts('HUM-06'), [('scene', 'fail')])

    def test_session_runs_own_checkers_and_only_hum06_unknown_blocks(self):
        self.assertEqual(self.agent.own_modules(), ['h2s.bt', 'h2s.card', 'h2s.params', 'h2s.robot_draw', 'h2s.worksites'])
        self.assertNotIn('h2s.worksites', self.agent.seal_modules())
        self.write()
        own = self.agent.own_verdicts(self.root)['h2s.worksites']
        self.assertEqual([(r['id'], r['verdict']) for r in own], [('HUM-06', 'pass'), ('HUM-07', 'unknown')])
        # rubric v2: HUM-07's unknown base motion is one warning card for the agent; nothing blocks.
        cards = self.agent.warning_cards(own, ran=['h2s.worksites'], modules=['h2s.worksites'])
        self.assertEqual([(c['id'], c['verdict'], c['actor']) for c in cards], [('HUM-07', 'unknown', 'agent')])
        failed = own[:1] + [dict(own[1], verdict='fail', reason='r')]
        self.assertEqual([(c['id'], c['verdict']) for c in self.agent.warning_cards(failed, ran=['h2s.worksites'])],
                         [('HUM-07', 'fail')])
        # a module that did not run gives framework cards only
        self.assertTrue(all(c['actor'] == 'framework' for c in self.agent.warning_cards([], ran=[], modules=['h2s.worksites'])))
        fixed = session.Session('video-human-single')
        fixed.features = dict(fixed.features, mobile_root=False)
        self.assertEqual([r['id'] for r in fixed.own_verdicts(self.root)['h2s.worksites']], ['HUM-06'])

    def test_selector_and_loader(self):
        features = dict(R2S_FEATURES['video-human'])
        rubric = self.agent.rubric
        self.assertEqual(rubric.not_applicable(features)['HUM-07'], rubric.selectors['features']['mobile_root']['absent'])
        self.assertNotIn('HUM-06', rubric.not_applicable(features))
        self.assertIn('HUM-07', {i['id'] for i in rubric.applicable(dict(features, mobile_root=True), 'trial')})
        self.assertNotIn('HUM-07', {i['id'] for i in rubric.applicable(dict(features, mobile_root=True), 'build')})
        self.assertIn('HUM-06', {i['id'] for i in rubric.applicable(features, 'build')})
        self.assertFalse({'HUM-06', 'HUM-07'} & {i['id'] for i in rubric.applicable(dict(R2S_FEATURES['video-task'], mobile_root=True))})
        self.assertTrue(callable(base.checker('h2s.worksites:run')))
        from contextlib import redirect_stdout
        import io
        out = io.StringIO()
        self.write()
        with redirect_stdout(out):
            main(['--id', 'HUM-07'])
            worksites.main(['--scene', str(self.root)])
        line = next(l for l in out.getvalue().splitlines() if l.startswith('HUM-07') and '[' in l)
        self.assertNotIn('[fail blocks]', line)
        self.assertIn('HUM-06 a->b: pass', out.getvalue())

def _knode(id_, kind='category', en=None, leaf_text=None):
    row = dict(id=id_, parent=id_.rpartition('.')[0], kind=kind, title=dict(zh=en or id_, en=en or id_), tags={}, refs=[],
               owner='people', status='draft', usage=dict(retrieved=0, chosen=0, succeeded=0))
    if kind == 'leaf':
        row['statement'] = leaf_text or en or id_
    else:
        row['summary'] = dict(zh=en or id_, en=en or id_)
    return row


# A generic knowledge tree: branch shards hold levels 1-2, a level-3 node and its subtree share a shard.
KTREE = {
    '1': [_knode('1'), _knode('1.3', en='Relations'), _knode('1.4', en='States')],
    '1.3.2': [_knode('1.3.2', en='Support and containment')],
    '2': [_knode('2', en='State changes'), _knode('2.1', en='Placement')],
    '2.1.1': [_knode('2.1.1', en='Picking up'), _knode('2.1.1.1', en='Conditions'), _knode('2.1.1.2', 'choice', 'Methods'),
              _knode('2.1.1.2.1', 'leaf', 'From below'), _knode('2.1.1.4', en='Failures'), _knode('2.1.1.5', en='Observation')],
    '3': [_knode('3'), _knode('3.2', en='Purposes'), _knode('3.3', en='Order')],
    '3.2.1': [_knode('3.2.1', en='Enabling later steps')],
}


def write_ktree(root):
    (root / 'tree').mkdir(parents=True)
    (root / 'schema.json').write_text(json.dumps(dict(schema='ars.ktree.v2')), encoding='utf-8')
    for stem, rows in KTREE.items():
        (root / 'tree' / f'{stem}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return root


def bt_node(**changes):
    goal = dict(kind='object_link_axis', subject='box_a', index=2, lower=0.9, upper=1.2)
    node = dict(id='a', title='take the box from below', effect='2.1.1', purpose='3.2.1', object_class='box',
                pre=[dict(vocab='1.3.2', name='on', args=['box_a', 'shelf'])],
                post=[dict(vocab='1.3.2', name='held', args=['box_a', 'robot_1'], goal=goal)],
                constraints=[dict(name='approach', text='hand comes from below', level='observed', cue='frames 20-30')],
                attributes={**{k: dict(label='free', reason='robot may differ') for k in bt.ATTRIBUTES},
                            'post': dict(label='keep', reason='end state of the step'),
                            'order': dict(label='keep', reason='hard order 3.3.2'),
                            'constraint:approach': dict(label='free', reason='a side grasp lifts it as well')},
                steps=['s1'])
    node.update(changes)
    return node


class TaskTree(unittest.TestCase):
    """bt.json, the diff helper, HUM-08..10, the trial-failed knowledge pointer and the seal feedback on a generic
    fixture tree."""

    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix='h2s-bt-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = patch.dict(os.environ, ARS_KNOWLEDGE_ROOT=str(write_ktree(tmp / 'knowledge')),
                         ARS_KNOWLEDGE_INDEX=str(tmp / 'kindex.sqlite'))
        env.start()
        self.addCleanup(env.stop)
        self.tree = ktree.Tree()
        self.root = tmp / 'scene'
        self.rec = records.root(self.root)
        (self.rec / 'evidence').mkdir(parents=True)
        records.log(self.root).write_text('## Understanding\n', encoding='utf-8')
        self.bt = dict(schema=bt.SCHEMA, task='t', revision=1, nodes=[bt_node()])
        self.thresholds = session.Session('video-human-single').rubric.thresholds

    def verdicts(self, item, context=None):
        (self.rec / 'evidence' / 'bt.json').write_text(json.dumps(self.bt), encoding='utf-8')
        return [(r['target'], r['verdict']) for r in bt.run(self.root, [item], self.thresholds, context)]

    def reasons(self, item):
        self.verdicts(item)
        return [r['reason'] for r in bt.run(self.root, [item], self.thresholds) if r['verdict'] == 'fail']

    def test_tree_reader(self):
        self.assertEqual(self.tree.node('2.1.1.2.1')['parent'], '2.1.1.2')
        self.assertEqual([p['id'] for p in self.tree.node('2.1.1.2.1')['path']], ['2', '2.1', '2.1.1', '2.1.1.2'])
        self.assertIsNone(self.tree.node('9.9'))
        self.assertIsNone(self.tree.node('gap:no-entry'))
        self.assertNotIn('jsonl', Path(ktree.__file__).read_text(encoding='utf-8'))  # only the CLI reads the store

    def test_checker_reads_the_tree_in_one_batch(self):
        calls = []
        real = ktree.knowledge
        with patch.object(ktree, 'knowledge', side_effect=lambda c, **kw: calls.append(c) or real(c, **kw)):
            self.verdicts('HUM-08')
            rows = [r['verdict'] for r in bt.run(self.root, ['HUM-08', 'HUM-09'], self.thresholds)]
        self.assertEqual(set(rows), {'pass'})
        self.assertEqual(len(calls), 2)  # one batch per run: every node the record names
        self.assertTrue(all(c[0] == 'get' for c in calls[1]))

    def test_valid_tree_passes(self):
        for item in ('HUM-08', 'HUM-09'):
            self.assertEqual(self.verdicts(item), [('scene', 'pass'), ('a', 'pass')] if item == 'HUM-08' else [('a', 'pass')])

    def test_v1_tree_is_refused_with_what_changed(self):
        self.bt['schema'] = 'ars.h2s-bt.v1'
        self.assertIn('schema must be ars.h2s-bt.v2 (v2 has no routes or method: delete them)', self.reasons('HUM-08'))
        self.bt['schema'] = bt.SCHEMA
        self.bt['nodes'] = [bt_node(routes=[], method={})]  # leftover v1 fields are not judged
        self.assertEqual(self.verdicts('HUM-08'), [('scene', 'pass'), ('a', 'pass')])

    def test_trial_failed_pointer_names_failures_and_observation(self):
        (self.rec / 'evidence' / 'bt.json').write_text(json.dumps(dict(self.bt, nodes=[
            bt_node(), bt_node(id='b', title='put it down', effect='2.2.1.3', steps=['s2']),
            bt_node(id='c', title='gap node', effect='gap:no-entry', steps=['s3'])])), encoding='utf-8')
        self.assertEqual(bt.pointer(self.root, ['s2']), "Sub-goal b (put it down): a mapped plan step's Goal did not hold. "
                                                         'Failures: knowledge 2.2.1.4. Observation: knowledge 2.2.1.5.')
        self.assertEqual(bt.pointer(self.root, ['s3']), '')  # no failed step with a usable effect: no hint
        agent = session.Session('video-human-single')
        trial = dict(plan_steps=[dict(id='s1', step=12), dict(id='s2', step=None)])
        self.assertIn('knowledge 2.2.1.4. Observation: knowledge 2.2.1.5.', agent.knowledge_pointer(self.root, trial))
        self.assertIn('knowledge 2.2.1.4. Observation: knowledge 2.2.1.5.', agent.event('trial-failed', records='{}', revised='f', driver_notes='n',
                                                                 knowledge=agent.knowledge_pointer(self.root, trial)))
        self.assertEqual(session.Session('video-task').knowledge_pointer(self.root, trial), '')
        self.assertEqual(bt.pointer(self.root / 'missing', ['s1']), '')

    def test_seal_copies_the_knowledge_feedback(self):
        self.verdicts('HUM-08')  # writes bt.json
        records.log(self.root).write_text('# Reconstruction log\n## Understanding\nmug\ngap:no-entry no class for peeling\n\n'
                                          '## Trial 1: failed\n> driver: run e1; failed\nslipped: raised friction\n\n'
                                          '## Trial 2: succeeded\n> driver: run e2\n', encoding='utf-8')
        self.assertEqual(session.Session('video-human-single').knowledge_feedback(self.root), dict(
            effects=[dict(node='a', title='take the box from below', effect='2.1.1')],
            trials=['## Trial 1: failed\n> driver: run e1; failed\nslipped: raised friction', '## Trial 2: succeeded\n> driver: run e2'],
            gaps=['gap:no-entry no class for peeling']))
        self.assertIsNone(session.Session('video-task').knowledge_feedback(self.root))

    def test_tree_record_problems(self):
        node = self.bt['nodes'][0]
        node['effect'] = 'gap:no-entry'
        self.assertEqual(self.verdicts('HUM-08'), [('scene', 'pass'), ('a', 'fail')])  # the gap is not in log.md
        records.log(self.root).write_text('gap:no-entry nothing for this contact\n', encoding='utf-8')
        self.assertEqual(self.verdicts('HUM-08'), [('scene', 'pass'), ('a', 'pass')])
        for change in (dict(effect='2.1'), dict(purpose='2.1.1'), dict(steps=[])):
            self.bt['nodes'] = [bt_node(**change)]
            self.assertEqual(self.verdicts('HUM-08')[1], ('a', 'fail'), change)
        self.bt['nodes'] = [bt_node()]
        del self.bt['nodes'][0]['attributes']['constraint:approach']
        self.assertIn('attribute constraint:approach needs label keep|free and a reason', self.reasons('HUM-08'))
        self.bt['nodes'] = [bt_node()]
        self.assertEqual(self.verdicts('HUM-08')[0], ('scene', 'pass'))
        self.bt['revision'] = 2  # a revision without its history line
        self.assertEqual(self.verdicts('HUM-08')[0], ('scene', 'fail'))
        (self.rec / 'evidence' / 'bt-history.jsonl').write_text(json.dumps(dict(revision=2, diff=[
            dict(op='changed', node='a', field='title', reason='clearer')])) + '\n', encoding='utf-8')
        self.assertEqual(self.verdicts('HUM-08')[0], ('scene', 'fail'))  # log.md lacks the revision line
        records.log(self.root).write_text('bt revision 2: changed a.title (clearer)\n', encoding='utf-8')
        self.assertEqual(self.verdicts('HUM-08')[0], ('scene', 'pass'))

    def test_conditions_use_the_vocabulary(self):
        self.bt['nodes'][0]['pre'] = [dict(vocab='2.1', name='on', args=['box_a'])]
        self.assertEqual(self.verdicts('HUM-09'), [('a', 'fail')])
        self.bt['nodes'][0]['pre'] = [dict(gap='missing-predicate', text='box is upright')]
        self.assertEqual(self.verdicts('HUM-09'), [('a', 'fail')])
        records.log(self.root).write_text('gap:missing-predicate box is upright\n', encoding='utf-8')
        self.assertEqual(self.verdicts('HUM-09'), [('a', 'pass')])

    def test_kept_conditions_map_to_plan_goals_and_the_trial(self):
        goal = bt_node()['post'][0]['goal']
        plan = dict(steps=[dict(id='s0', done_when=dict(kind='all', of=[])), dict(id='s1', done_when=dict(kind='all', of=[goal]))])
        tsk = [dict(id='TSK-01', verdict='pass')]
        self.assertEqual(self.verdicts('HUM-10'), [('a', 'unknown')])  # no plan named
        with patch.object(bt, 'read_plan', lambda store, plan_id: plan):
            context = dict(plan=dict(store='plans', plan_id='p'), verdicts=tsk)
            self.assertEqual(self.verdicts('HUM-10', context), [('a', 'pass')])
            self.assertEqual(self.verdicts('HUM-10', dict(context, verdicts=[])), [('a', 'unknown')])
            self.assertEqual(self.verdicts('HUM-10', dict(context, verdicts=[dict(id='TSK-01', verdict='fail')])), [('a', 'fail')])
            plan['steps'][1]['done_when'] = dict(kind='all', of=[])
            self.assertEqual(self.verdicts('HUM-10', context), [('a', 'fail')])
        out, unknown = bt.keep_problems(self.bt, dict(steps=[dict(id='s1', done_when=goal)]), tsk)
        self.assertEqual((out, unknown), ({'a': []}, {}))
        node = bt_node()
        node['attributes']['constraint:approach'] = dict(label='keep', reason='changes the outcome')
        out, unknown = bt.keep_problems(dict(nodes=[node]), dict(steps=[dict(id='s1', done_when=goal)]), tsk)
        self.assertIn('no Goal predicate', unknown['a'])  # a kept path constraint has no Goal kind yet
        second = bt_node(id='b', steps=['s0'])
        out, _ = bt.keep_problems(dict(nodes=[bt_node(), second]), plan, tsk)
        self.assertIn('order is kept', ' '.join(out['b']))

    def test_revision_diff(self):
        new = json.loads(json.dumps(self.bt))
        new.update(revision=2, reasons={'a.attributes.grasp': 'the trial needs a fixed grasp', 'b': 'a new sub-goal'})
        new['nodes'][0]['attributes']['grasp'] = dict(label='keep', reason='side grasp only')
        new['nodes'].append(bt_node(id='b', title='place the box'))
        entries, missing = bt.diff(self.bt, new)
        self.assertEqual([(e['op'], e['node'], e.get('field')) for e in entries],
                         [('added', 'b', None), ('changed', 'a', 'attributes.grasp')])
        self.assertEqual(missing, [])
        new['nodes'][0]['title'] = 'take it'
        self.assertEqual([e.get('field') for e in bt.diff(self.bt, new)[1]], ['title'])
        new['reasons']['a'] = 'renamed after the trial'
        old_path, new_path = self.root / 'old.json', self.rec / 'evidence' / 'bt.json'
        old_path.write_text(json.dumps(self.bt), encoding='utf-8')
        new_path.write_text(json.dumps(new), encoding='utf-8')
        history = self.rec / 'evidence' / 'bt-history.jsonl'
        from contextlib import redirect_stdout
        import io
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(bt.main(['diff', '--old', str(old_path), '--new', str(new_path), '--history', str(history)]), 0)
        self.assertIn('log.md: bt revision 2: added b (a new sub-goal)', out.getvalue())
        self.assertEqual(json.loads(history.read_text(encoding='utf-8'))['revision'], 2)

    def test_named_knowledge_ids_exist_in_the_real_tree(self):
        # The ids people write into rubric `knowledge`, and the Failures/Observation facets the trial-failed pointer
        # builds from an effect class.
        os.environ.pop('ARS_KNOWLEDGE_ROOT')
        named = {k for i in Rubric().items for k in i.get('knowledge', ())}
        self.assertIn('1.5.1.7', named)
        tree = ktree.Tree()
        tree.prefetch([*named, '2.1.5.4', '2.1.5.5'])
        self.assertEqual(sorted(i for i in named if tree.node(i) is None), [])
        self.assertEqual([tree.node(i)['title']['en'] for i in ('2.1.5.4', '2.1.5.5')],
                         ['Failures and recovery', 'Observation and judgement'])


class Params(unittest.TestCase):
    """params.json, HUM-12/13 (static) and the optional sampled validator (stubbed check runner)."""

    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix='h2s-params-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.root, self.out = tmp / 'scene', tmp / 'variants'
        self.doc_path = records.path(self.root, 'evidence/params.json')
        self.doc_path.parent.mkdir(parents=True)
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)
        (self.root / 'scene.json').write_text(json.dumps(dict(objects=[dict(name='box_a', position=[0.1, 0.0, 0.8], mass=0.5)])),
                                              encoding='utf-8')
        self.doc = dict(schema=params.SCHEMA, params=[
            dict(path='objects/box_a/position/0', range=[-0.2, 0.4], unit='m', role='diversity',
                 evidence=dict(level='inferred', cue='table extent')),
            dict(path='objects/box_a/mass', range=[0.2, 1.0], unit='kg', role='difficulty', harder='up',
                 evidence=dict(level='inferred', cue='similar boxes'))])
        self.thresholds = session.Session('video-human-single').rubric.thresholds
        self.seen = []

    def write(self, commit=True):
        self.doc_path.write_text(json.dumps(self.doc), encoding='utf-8')
        if commit:
            self.commit()

    def commit(self):
        git = ['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t']
        subprocess.run(git + ['add', 'scene.json'], check=True)
        subprocess.run(git + ['commit', '-q', '--allow-empty', '-m', 'scene'], check=True)

    def runner(self, variant, commit):
        scene = json.loads((variant / 'scene.json').read_text(encoding='utf-8'))
        self.seen.append(commit)
        return scene['objects'][0]['position'][0] <= 0.3, {}

    def rows(self, item):
        return [(r['target'], r['verdict']) for r in params.run(self.root, [item], self.thresholds)]

    def stale(self):
        report = json.loads(records.path(self.root, 'evidence/params-validation.json').read_text(encoding='utf-8'))
        return params.stale(self.root, report)

    def test_variant_reports_paths_left_after_commit(self):
        run = subprocess.run
        def leave_untracked(args, **kwargs):
            result = run(args, **kwargs)
            if 'commit' in args:
                (self.out / 'missed.xml').touch()
            return result
        with patch.object(subprocess, 'run', leave_untracked), self.assertRaisesRegex(ValueError, 'missed.xml'):
            params.write_variant(self.root, self.out, {}, [], {})

    def test_locate(self):
        doc = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        self.assertEqual(params.locate(doc, 'objects/box_a/position/2'), (doc['objects'][0]['position'], 2))
        self.assertEqual(params.locate(doc, 'objects/0/mass'), (doc['objects'][0], 'mass'))
        with self.assertRaises(KeyError):
            params.locate(doc, 'objects/box_b/mass')

    def test_validate_prints_progress_and_child_errors(self):
        from contextlib import redirect_stderr
        import io
        self.write()
        printed = io.StringIO()
        with redirect_stderr(printed):
            report = params.validate(self.root, self.out, k=8, seed=3, runner=self.runner)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len([l for l in lines if ' variant ' in l]), 8 * len(report['rounds']), lines)
        self.assertTrue(lines[0].startswith('params: round 1: checking 8 variants'), lines)
        with patch.object(params, 'CHECKS_CLI', 'ars.no_such_checks_cli'), patch.object(base, 'read_verdicts', return_value=[]):
            passed, summary = params.check_runner(stall_s=120)(self.root, 'HEAD')
        self.assertFalse(passed)
        self.assertIn('No module named', summary['error'])

    def test_validate_shrinks_and_reproduces(self):
        self.write()
        report = params.validate(self.root, self.out, k=8, seed=3, runner=self.runner)
        self.assertTrue(report['validated'])
        self.assertLessEqual(report['ranges']['objects/box_a/position/0'][1], 0.3)
        self.assertGreater(len(report['rounds']), 1)
        self.assertEqual(len(self.seen), 8 * len(report['rounds']))
        self.assertTrue(all(len(c) == 40 for c in self.seen))  # each variant is a committed copy
        self.assertEqual(list(self.out.glob('round*')), [])  # each copy is removed after its check
        self.assertNotIn('scene_sha256', report)
        self.assertEqual(report['scene_revision'], subprocess.run(['git', '-C', str(self.root), 'rev-parse', 'HEAD'],
                                                                   capture_output=True, text=True).stdout.strip())
        saved = json.loads(records.path(self.root, 'evidence/params-validation.json').read_text(encoding='utf-8'))
        self.assertEqual((saved['seed'], saved['params_sha256']), (3, params._sha256(self.doc_path)))
        again = params.validate(self.root, Path(str(self.out) + '-2'), k=8, seed=3, runner=self.runner)
        self.assertEqual(again['ranges'], report['ranges'])
        self.assertIsNone(self.stale())
        self.doc['params'][0]['range'] = report['ranges']['objects/box_a/position/0']
        self.write(commit=False)  # params.json is a build record: never committed
        self.assertIn('params.json changed', self.stale())
        final = params.validate(self.root, Path(str(self.out) + '-3'), k=8, seed=4, runner=self.runner)
        self.assertEqual(len(final['rounds']), 1)
        self.assertIsNone(self.stale())
        self.assertEqual(self.rows('HUM-13'), [('objects/box_a/position/0', 'pass'), ('objects/box_a/mass', 'pass')])
        (self.root / 'log.md').write_text('notes\n', encoding='utf-8')
        subprocess.run(['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q',
                        '--allow-empty', '-m', 'unrelated'], check=True)
        self.assertIsNone(self.stale())  # other commits keep the validation
        scene = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        scene['objects'][0]['mass'] = 0.6
        (self.root / 'scene.json').write_text(json.dumps(scene), encoding='utf-8')
        self.assertIn('scene.json changed', self.stale())  # scene.json edited after the validation
        with self.assertRaises(ValueError):  # a validation is for a committed scene.json only
            params.validate(self.root, Path(str(self.out) + '-x'), k=8, seed=4, runner=self.runner)
        self.commit()
        self.assertIn('scene.json changed', self.stale())  # scene.json changed: validate again
        self.assertEqual({v for _, v in self.rows('HUM-12')}, {'pass'})  # HUM-12 never reads the validation

    def test_validate_keeps_copies_with_the_keep_switch(self):
        self.write()
        with patch.dict(os.environ, {'ARS_KEEP_INTERMEDIATE': '1'}):
            report = params.validate(self.root, self.out, k=2, seed=3, runner=self.runner, rounds=1)
        self.assertEqual(len(list(self.out.glob('round0-*/scene.json'))), 2)
        self.assertEqual(len(report['rounds'][0]['instances']), 2)

    def test_validate_never_removes_through_a_link(self):
        """A check run may link the copy's dependencies to the scene's (a junction on Windows); removal keeps the scene."""
        self.write()
        mesh = self.root / 'dependencies/pack/mesh.obj'
        mesh.parent.mkdir(parents=True)
        mesh.write_bytes(b'v')

        def runner(variant, commit):
            make_link(self.root / 'dependencies', variant / 'checks/ars_spot/lid/hinge/dependencies')
            return self.runner(variant, commit)
        params.validate(self.root, self.out, k=2, seed=3, runner=runner, rounds=1)
        self.assertEqual(list(self.out.glob('round*')), [])
        self.assertEqual(mesh.read_bytes(), b'v')

    def test_parallel_variant_checks_give_the_serial_report(self):
        """--jobs only changes how many variants are checked at once: same draws, verdicts, ranges and report."""
        self.write()
        reports = [params.validate(self.root, Path(f'{self.out}-{jobs}'), k=8, seed=3, runner=self.runner, jobs=jobs)
                   for jobs in (1, 4)]
        self.assertGreater(len(reports[0]['rounds']), 1)
        self.assertEqual(reports[0], reports[1])
        # Two variants with equal values written in the same second still get their own commit (verdict directory).
        values = {'objects/box_a/position/0': 0.1}
        entries = self.doc['params'][:1]
        scene = json.loads((self.root / 'scene.json').read_text(encoding='utf-8'))
        commits = {params.write_variant(self.root, self.out / name, scene, entries, values) for name in ('round0-0', 'round0-1')}
        self.assertEqual(len(commits), 2)

    def test_entries_and_harder(self):
        self.assertEqual(self.rows('HUM-12'), [('scene', 'fail')])  # no params.json
        self.assertEqual(self.rows('HUM-13'), [('scene', 'unknown')])
        self.write(commit=False)  # declared, never validated: HUM-12 is static
        self.assertEqual(self.rows('HUM-12'), [('objects/box_a/position/0', 'pass'), ('objects/box_a/mass', 'pass')])
        self.assertFalse(records.path(self.root, 'evidence/params-validation.json').exists())
        self.doc['params'][1].pop('harder')
        self.doc['params'][0]['harder'] = 'up'
        self.write()
        self.assertEqual(self.rows('HUM-13'), [('objects/box_a/position/0', 'fail'), ('objects/box_a/mass', 'fail')])
        self.doc['params'][0].update(range=[0.2, 0.4])
        self.write()
        self.assertEqual(self.rows('HUM-12'), [('objects/box_a/position/0', 'fail')])  # the video value is outside
        with self.assertRaises(ValueError):
            params.validate(self.root, self.out, k=2, seed=1, runner=self.runner)
        self.doc['params'] = [dict(path='lights/key/intensity', range=[0.5, 2], unit='1', role='diversity',
                                   evidence=dict(level='inferred', cue='c'))]
        self.write()
        report = params.validate(self.root, self.out, k=8, seed=1, runner=self.runner)
        self.assertEqual(report['unsupported'], ['lights/key/intensity'])
        self.assertEqual(self.rows('HUM-12'), [('lights/key/intensity', 'unknown')])


class TreeRubric(unittest.TestCase):
    def test_records_selectors_and_seal(self):
        agent = session.Session('video-human-single')
        rubric = agent.rubric
        self.assertEqual(agent.own_modules(), ['h2s.bt', 'h2s.card', 'h2s.params', 'h2s.robot_draw', 'h2s.worksites'])
        self.assertEqual({i['id'] for i in rubric.applicable(agent.features, 'build')} & {'HUM-08', 'HUM-10', 'HUM-12'},
                         {'HUM-08', 'HUM-12'})
        no_plan = dict(R2S_FEATURES['video-human'], has_plan=False)
        self.assertEqual(rubric.not_applicable(no_plan)['HUM-08'], rubric.selectors['features']['has_plan']['absent'])
        self.assertNotIn('HUM-12', rubric.not_applicable(no_plan))
        self.assertIn('HUM-12', rubric.not_applicable(R2S_FEATURES['video-task']))
        for name in ('h2s.bt:run', 'h2s.params:run', 'h2s.card:run'):
            self.assertTrue(callable(base.checker(name)))
        rows = [dict(id='HUM-08', target='a', verdict='unknown', reason='r'), dict(id='HUM-10', target='a', verdict='unknown'),
                dict(id='HUM-12', target='p', verdict='unknown', reason='r')]
        cards = agent.warning_cards(rows, ran=['h2s.bt', 'h2s.params'])
        self.assertEqual({c['id'] for c in cards if c['actor'] == 'agent'}, {'HUM-08', 'HUM-10', 'HUM-12'})
        self.assertIn('knowledge 2.1.1.4', agent.event('trial-failed', records='{}', revised='f', driver_notes='n',
                                                       knowledge='knowledge 2.1.1.4'))

class ChecksWrapper(unittest.TestCase):
    def test_runs_real2sim_then_prints_the_hum_rows(self):
        from contextlib import redirect_stdout
        import io
        from ars.agent_workflows_verified.driver import checks
        calls = []
        rows = {'h2s.bt': [dict(id='HUM-08', target='scene', verdict='fail', reason='no tree')],
                'h2s.params': [dict(id='HUM-13', target='x', verdict='pass', reason=None)]}
        out = io.StringIO()
        with patch.object(checks, 'run_checks', lambda argv, scene, rubric: calls.append((argv, scene, rubric.features)) or (Path('s'), 'c')), \
                patch.object(checks, 'read_verdicts', lambda *a, **k: [dict(id='TSK-01', verdict='pass')]), \
                patch.object(session.Session, 'own_verdicts', lambda self, root, verdicts, plan, ids: calls.append(verdicts) or rows), \
                redirect_stdout(out):
            self.assertEqual(checks.main(['--scene', 'root', '--only', 'mj']), 0)
        self.assertEqual(calls[0], (['--only', 'mj', '--phase', 'all', '--scene', 'root'], 'root', session.load_profile('video-human-single')['features']))
        self.assertEqual(calls[1], [dict(id='TSK-01', verdict='pass')])
        hint = rubric_loader.hint(Rubric().by_id['HUM-08'])  # a fail row is followed by its item's fix and doc
        self.assertEqual(out.getvalue().splitlines(), ['[h2s.bt] 0 pass, 1 fail, 0 unknown', '  HUM-08 scene: fail: no tree',
                                                       f"    fix: {hint['fix']}", f"    doc: {hint['doc']}",
                                                       '[h2s.params] 1 pass, 0 fail, 0 unknown'])
        self.assertEqual(base.CHECKS_CLI, 'ars.agent_workflows_verified.driver.checks')


class FixHints(unittest.TestCase):
    """Every verdict says how to fix it: rubric records carry `fix` and `doc`, `<C>` prints them after an item's first fail
    or unknown, and the trial refusal and seal rows carry them."""

    def test_docs_resolve_and_blocking_items_have_hints(self):
        rubric = Rubric()
        for item in rubric.items:
            if 'doc' in item:
                self.assertIsNone(rubric_loader.doc_problem(item['doc']), item['id'])
        for profile in (p for p in session.profile_ids() if assemble.load(p).flow == 'human2sim'):  # the doc `<C>` prints is written
            with self.subTest(profile=profile):
                docs = Path(tempfile.mkdtemp(prefix='h2s-hint-docs-', dir=os.environ.get('ARS_TEST_TMP')))
                self.addCleanup(shutil.rmtree, docs, True)
                agent = session.Session(profile)
                agent.start(docs, **START, camera_instructions='c')
                for item in agent.rubric.items:  # an item that does not apply may point to a guide the profile drops
                    if 'doc' in item and agent.rubric.applies(item, agent.features)[0]:
                        name, _, anchor = rubric_loader.hint(item)['doc'].partition('#')
                        self.assertTrue((docs / name).is_file(), (item['id'], name))
                        self.assertIn(anchor, rubric_loader.anchors(docs / name), item['id'])
        needed = set(session.TRIAL_START)
        self.assertEqual(sorted(i for i in needed if not {'fix', 'doc'} <= set(rubric.by_id[i])), [])

    def test_loader_refuses_bad_hints(self):
        root = Path(tempfile.mkdtemp(prefix='h2s-hints-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, root, True)
        for change, message in ((dict(doc='refs/trial.md#no-such-heading'), 'has no section #no-such-heading'),
                                (dict(doc='src/ars/agent_workflows_verified/refs/trial.md#running-a-trial'),
                                 'is not a verified doc'),
                                (dict(doc='../../../../README.md#ars'), 'is not a verified doc'),
                                (dict(doc='refs/none.md#a'), 'is not a verified doc'),
                                (dict(doc='refs/trial.md'), 'is not <file>.md#<anchor>'),
                                (dict(fix=' '), 'fix must be a non-empty string'),
                                (dict(knowledge=['2.1', 'rolling']), 'knowledge must list node ids'),
                                (dict(knowledge=[]), 'knowledge must list node ids'),
                                (dict(hint='x'), 'fields must be')):
            for path in rubric_files():
                (root / path.name).write_bytes(path.read_bytes())
            data = json.loads((root / 'ROB.json').read_text(encoding='utf-8'))
            data['items'][0].update(change)
            (root / 'ROB.json').write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaisesRegex(RubricError, message):
                Rubric(root)

    def test_checks_print_fix_and_doc_for_a_failing_scene(self):
        from contextlib import redirect_stdout
        import io
        from test_r2s_checks import build
        from ars.agent_workflows_verified.driver import checks
        box, scene = build(drop='door_hinge.axis')  # GEN-02 fails and ART-11 (info) fails: the hinge axis has no evidence tag
        self.addCleanup(box.cleanup)
        rubric = Rubric()
        gen02, art11, col01 = (rubric_loader.hint(rubric.by_id[i]) for i in ('GEN-02', 'ART-11', 'COL-01'))

        def run(*argv):
            out = io.StringIO()
            with redirect_stdout(out):
                checks.main(['--scene', str(scene), *argv])
            return out.getvalue().splitlines()

        lines = run('--only', 'static')
        first = next(n for n, line in enumerate(lines) if line.startswith('WARNING GEN-02 '))
        self.assertEqual(lines[first + 1:first + 3], [f"  fix: {gen02['fix']}", f"  doc: {gen02['doc']}"], lines)
        self.assertEqual(sum(line.endswith(gen02['fix']) for line in lines), 1)  # once per item
        self.assertNotIn(f"  fix: {col01['fix']}", lines)  # COL-01 passes: nothing extra
        lines = run('--id', 'ART-11')  # one item: only the module that writes it, only its rows; a hint fail is HINT
        self.assertEqual([line.split()[1] for line in lines if line.startswith(('WARNING ', 'UNKNOWN ', 'HINT '))], ['ART-11'])
        self.assertIn(f"  fix: {art11['fix']}", lines)

    def test_short_view_prints_measure_and_hints_once(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        part = dict(target='a', verdict='fail', measure={'depth_m': 0.04}, threshold={'max_m': 0.001}, reason='overlap')
        cells = [dict(id='PHY-01', target='a', verdict='fail', reason='overlap', fix='P', doc='Q', parts=[part]),
                 dict(id='PHY-01', target='b', verdict='fail', reason='overlap', fix='P', doc='Q'),
                 dict(id='XYZ-01', target='scene', verdict='unknown', reason='no trial', fix='F1', doc='D1'),
                 dict(id='XYZ-02', target='scene', verdict='unknown', reason='no trial', fix='F2'),
                 dict(id='XYZ-03', target='scene', verdict='unknown', reason='no checker verdict for this commit', fix='F3'),
                 dict(id='COL-01', target='a', verdict='pass', fix='C', doc='D')]
        cells[0]['knowledge'] = cells[1]['knowledge'] = '1.5.1.7'
        self.assertEqual(scorecard.short({'cells': cells}).splitlines()[1:], [
            'WARNING PHY-01 x2 [a,b]: overlap measured={"depth_m":0.04} threshold={"max_m":0.001} needs: scene.json:objects,ground_height',
            '  fix: P', '  doc: Q', '  knowledge: 1.5.1.7',
            'UNKNOWN no trial: 2 [XYZ-01,XYZ-02]', '  XYZ-01 fix: F1', '  XYZ-01 doc: D1', '  XYZ-02 fix: F2',
            'UNKNOWN no checker verdict for this commit: 1 [XYZ-03]',  # the module did not run: no item fix
            'full: scorecard.json'])

    def test_refusal_rows_carry_fix_and_doc(self):
        agent = session.Session('video-human-single')
        rows = agent.trial_start_rows([dict(id='ROB-03', verdict='fail', reason='depth 0.004 m')], ran=['ars', 'mj', 'task'])
        self.assertEqual(rows, [dict(id='ROB-03', target=None, verdict='fail', reason='depth 0.004 m',
                                     **rubric_loader.hint(agent.rubric.by_id['ROB-03']))])
        self.assertIn('ROB-03.penetration_max_m', rows[0]['fix'])
        self.assertEqual(rows[0]['doc'], 'refs/trial.md#running-a-trial')
        from ars.agent_workflows_verified.driver.trial import TRIAL_START_ROWS
        phy = agent.trial_start_rows([dict(id='PHY-02a', verdict='fail', reason='moving')], ran=['ars', 'mj', 'task'])
        self.assertNotIn('1.5.1.7', TRIAL_START_ROWS.format(rows=json.dumps(phy)))  # node ids only in the check output
        self.assertIn('  knowledge: 1.1.1.5, 1.5.1.7, 1.5.1.9', rubric_loader.line(agent.rubric.by_id['PHY-02a'], full=True))
        notree = session.Session('video-task')  # a profile without the tree never sees node ids
        self.assertNotIn('knowledge', [c for c in notree.for_checks().items() if c['id'] == 'PHY-02a'][0])
        self.assertEqual([c for c in agent.for_checks().items() if c['id'] == 'PHY-01'][0]['knowledge'], '1.5.1.7')
        self.assertNotIn('fix', agent.trial_start_rows([], ran=['ars'])[0])  # a missing module is no item: no hint
        sealed = [c for c in agent.warning_cards([dict(id='GEN-06', verdict='fail', reason='external path')], ran=['static'])
                  if c['id'] == 'GEN-06']
        self.assertEqual({k: sealed[0][k] for k in ('fix', 'doc')}, rubric_loader.hint(agent.rubric.by_id['GEN-06']))
        self.assertIn(rubric_loader.hint(agent.rubric.by_id['GEN-06'])['fix'],
                      agent.event('seal-warnings', rows=json.dumps(sealed), cards=json.dumps(sealed), scorecard='card'))


class OwnRubricInChecks(unittest.TestCase):
    """The shared checkers judge with the rubric the agent's checks command passes: a threshold changed in a copy of
    the rubric changes the verdicts."""

    def setUp(self):
        from test_r2s_checks import build
        self.box, self.scene = build()
        self.addCleanup(self.box.cleanup)

    def strict_copy(self, source):
        """A copy of a rubric directory whose COL-05 allows no convex piece."""
        target = self.box.root / f'strict-{source.parent.name}'
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('archive'))
        data = json.loads((target / 'thresholds.json').read_text(encoding='utf-8'))
        data['COL-05']['max_convex_pieces'] = 0
        (target / 'thresholds.json').write_text(json.dumps(data), encoding='utf-8')
        return target

    def col05(self, rubric=None):
        """COL-05 rows of human2sim's checks.py --shared-only (rubric dir `rubric`)."""
        from contextlib import redirect_stdout
        import io
        from ars.agent_workflows_verified.driver import checks
        from ars.agent_workflows_verified.checks.common import head
        scene = str(self.scene)
        with patch.object(session, 'Rubric', lambda: Rubric(rubric or rubric_loader.RUBRIC_DIR)), redirect_stdout(io.StringIO()):
            checks.main(['--scene', scene, '--shared-only', '--only', 'static', '--no-scorecard'])
        return [v for v in base.read_verdicts(scene, head(scene), ['static']) if v['id'] == 'COL-05']

    def test_checks_judge_with_the_callers_rubric(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        default = self.col05()
        self.assertEqual({v['verdict'] for v in default}, {'pass'})
        self.assertEqual(default[0]['threshold']['max_convex_pieces'], 64)
        self.assertEqual({v['verdict'] for v in self.col05(self.strict_copy(rubric_loader.RUBRIC_DIR))}, {'fail'})
        cells = scorecard.build(Workspace(self.scene), rubric=session.Session('video-human-single').for_checks())[0]['cells']
        self.assertLessEqual({'HUM-06', 'RUL-01'}, {c['id'] for c in cells})


class Contacts(unittest.TestCase):
    def test_coverage(self):
        nodes = [dict(id='a', post=[dict(name='clear_of', args=['pin', 'drawer'])]),
                 dict(id='b', post=[dict(name='in', args=['spoon', 'drawer'])])]
        scene = dict(objects=[dict(name='pin'), dict(name='spoon'), dict(name='drawer')])
        rows = [dict(id='c1', object='pin', relation='in_way'), dict(id='c2', object='spoon/handle', node='b'),
                dict(id='c3', object='cup'), dict(id='c4', object='spoon', node='z')]
        boxes = dict(pin=[[0, 0, 0], [.2, .2, .2]], spoon=[[.1, .1, .1], [.3, .3, .3]])
        asked = []
        report = contacts.coverage(rows, nodes, scene, lambda objects: asked.append(objects) or (boxes, boxes))
        without = contacts.coverage(rows, None, scene)  # no bt.json: no node mapping, no default target
        self.assertNotIn('mapped', without)
        self.assertIsNone(without['in_way'][0]['target'])
        self.assertEqual(asked, [['pin', 'spoon']])  # target: the last node's first post arg (where it ends up)
        self.assertEqual([(m['id'], m['nodes'], m['by']) for m in report['mapped']], [('c1', ['a'], 'args'), ('c2', ['b'], 'node')])
        self.assertEqual([u['id'] for u in report['unmapped']], ['c3', 'c4'])
        self.assertEqual(report['missing_objects'], [dict(id='c3', object='cup')])
        (way,) = report['in_way']
        self.assertEqual((way['target'], way['gap_m'], way['overlap_frac']), ('spoon', 0., .125))

    def test_particle_cloth_is_known_and_not_inspected(self):
        # `ars inspect` measures shapes; a particle cloth is a scene entity without one, named in place of a gap.
        scene = dict(objects=[dict(name='towel_rack'), dict(name='mug')], cloths=[dict(name='cloth')])
        rows = [dict(id='c1', object='cloth', relation='in_way', target='towel_rack'),
                dict(id='c2', object='mug', relation='in_way', target='towel_rack')]
        asked = []
        boxes = dict(mug=[[0, 0, 0], [.1, .1, .1]], towel_rack=[[.2, 0, 0], [.3, .1, .1]])
        report = contacts.coverage(rows, None, scene, lambda objects: asked.append(objects) or (boxes, boxes))
        self.assertEqual(report['missing_objects'], [])
        self.assertEqual(asked, [['mug', 'towel_rack']])
        cloth, mug = report['in_way']
        self.assertIn('particle entity', cloth['no_box'])
        self.assertNotIn('gap_m', cloth)
        self.assertAlmostEqual(mug['gap_m'], .1)


def _upright(name):
    return dict(kind='object_link_axis', subject=name + '/body', index=2, axis=2, lower=.94, upper=1.)


class TaskCard(unittest.TestCase):
    """HUM-14..16 and the card -> plan done_when mapping (card.py) on the desk-wipe case: the person first clears two
    bottles off the table; the card keeps them standing instead and scores the sponge pick-up and the clean table."""
    CLEAN = dict(kind='surface_clean', surface='table', threshold=.1)
    PAD = dict(kind='object_link_axis', subject='sponge/pad', index=2, lower=.5, upper=.6)

    def setUp(self):
        self.root = temp_dir(self, 'h2s-card-')
        self.scene = self.root / 'scene'
        keep = dict(kind='all', of=[_upright('green_bottle'), _upright('pink_bottle')])
        self.card = dict(
            schema=card.SCHEMA, statement='Wipe the brown stain off the table with the sponge. Leave both bottles standing.',
            difficulty='The sponge must cover the whole stain right beside two bottles that tip over easily.', human_s=20,
            steps=[dict(id='grip', text='The sponge is lifted off the table.', goal=self.PAD, video=dict(frames=[150, 195])),
                   dict(id='wipe', text='At most a tenth of the stain is left.', goal=self.CLEAN,
                        video=dict(frames=[195, 376], contacts=['c3']))],
            keep=[dict(id='upright', text='Both bottles stand upright.', goal=keep, video=dict(frames=[0, 40]))],
            adjustments=[dict(id='a1', kind='keep_instead', text='The bottles stay on the table and must stay upright.',
                              why='The person only moved them to make room; the video is about the clean table.',
                              frames=[0, 40], replaces=dict(contacts=['c1'], nodes=['a']), keep='upright',
                              objects=['green_bottle', 'pink_bottle'])])
        self.inventory = dict(schema='ars.h2s-inventory.v1', objects=[dict(id=n, role='touched') for n in
                                                                       ('green_bottle', 'pink_bottle', 'sponge')])
        self.contacts = [dict(id='c1', object='green_bottle', role='incidental', why='moved aside to make room'),
                         dict(id='c3', object='sponge', role='core')]
        self.bt = dict(nodes=[dict(id='a', attributes=dict(post=dict(label='free', reason='incidental, adjustment a1'))),
                              dict(id='b', attributes=dict(post=dict(label='keep', reason='the clean table')))])
        self.objects = dict(objects=[dict(name='green_bottle'), dict(name='pink_bottle'), dict(name='sponge')],
                            statics=[dict(name='table')])
        self.plan = dict(steps=[dict(id=i, done_when=g) for i, g in card.goals(self.card).items()])
        self.task = dict(name='wipe', text=self.card['statement'],
                         goal=dict(kind='hold_for', seconds=.2, of=[self.plan['steps'][-1]['done_when']]))
        self.thresholds = Rubric().thresholds

    def write(self):
        files = {records.path(self.scene, 'evidence/task-card.json'): self.card,
                 self.scene / 'evidence/video.json': dict(contacts=self.contacts),
                 records.path(self.scene, 'evidence/bt.json'): self.bt, self.scene / 'scene.json': self.objects,
                 self.root / 'task.json': self.task, records.path(self.scene, 'evidence/inventory.json'): self.inventory}
        for path, doc in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc), encoding='utf-8')

    def rows(self, items=card.ITEMS, plan=True):
        self.write()
        with patch.object(bt, 'read_plan', lambda store, plan_id: self.plan):
            ctx = dict(plan=dict(store='plan-store', plan_id='p') if plan else None)
            return {r['id']: (r['verdict'], r['reason']) for r in card.run(self.scene, items, self.thresholds, ctx)}

    def test_goals_join_every_keep_condition(self):
        keep = dict(kind='always', of=[self.card['keep'][0]['goal']])
        self.assertEqual(card.goals(self.card), dict(grip=dict(kind='all', of=[self.PAD, keep]),
                                                     wipe=dict(kind='all', of=[self.CLEAN, keep])))
        self.assertEqual(card.goals(dict(self.card, keep=[])), dict(grip=self.PAD, wipe=self.CLEAN))
        self.assertTrue(bt.goal_in(card.goals(self.card)['wipe'], self.task['goal']))

    def test_good_card_passes(self):
        self.assertEqual(self.rows(['HUM-14', 'HUM-15', 'HUM-16']), {i: ('pass', None) for i in ('HUM-14', 'HUM-15', 'HUM-16')})

    def evaluate(self, tilts):
        """Each card step's done_when over samples where the green bottle tilts by `tilts` (cos of the angle) and the
        sponge is lifted and the table clean from the second sample on: (first met per step, holds at the end)."""
        from ars.base.tasks.goals import GoalEvaluator, goal_moments
        from ars.base.tasks.definition import Goal

        def sample(i, tilt):
            half = math.acos(tilt) / 2  # a rotation about x (xyzw): the body z axis keeps z component `tilt`
            upright, tilted = [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, math.sin(half), 0, 0, math.cos(half)]
            pad = [0, 0, .55 if i else 0, 0, 0, 0, 1]
            return dict(time_s=i * .1, body_names=['green_bottle/body', 'pink_bottle/body', 'sponge/pad'],
                        body_q=[tilted, upright, pad], surface_state=dict(table=dict(remaining=.05 if i else 1.)))
        samples = [sample(i, t) for i, t in enumerate(tilts)]
        goals = card.goals(self.card)
        moments = goal_moments([dict(name=k, goal=g) for k, g in goals.items()], samples)
        end = {}
        for name, goal in goals.items():
            evaluator = GoalEvaluator(Goal.parse(goal))
            end[name] = [evaluator(s).success for s in samples][-1]
        return {m['name']: m['sample'] for m in moments}, end

    def test_keep_condition_holds_throughout(self):
        # never toppled: both steps are met at sample 1 and hold to the end
        self.assertEqual(self.evaluate([1., 1., .99, 1., 1.]), (dict(grip=1, wipe=1), dict(grip=True, wipe=True)))
        # toppled at sample 2 and set upright again: the keep condition was broken, so no step holds at the end
        self.assertEqual(self.evaluate([1., 1., .3, 1., 1.]), (dict(grip=1, wipe=1), dict(grip=False, wipe=False)))
        # toppled before the steps are met: they are never met, even after it is set back up
        self.assertEqual(self.evaluate([1., .3, 1., 1., 1.]), (dict(grip=None, wipe=None), dict(grip=False, wipe=False)))

    def review(self, **fields):
        """Write a confirmed blind task-text review of the current statement, with `fields` replaced."""
        text = self.card['statement']
        doc = dict(schema=card.REVIEW_SCHEMA, by='worker', text_before=text, views=['table_view'],
                   reading={k: [] for k in card.READING},
                   diff=[dict(kind='hidden', detail='the bottles must stay standing', edit='Leave both bottles standing.')],
                   text_after=text, confirmed=dict(text=text, decisions=[dict(diff=0, verdict='kept', why='the person kept them up')]))
        doc.update(fields)
        path = records.path(self.scene, card.REVIEW)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), encoding='utf-8')
        return doc

    def test_text_review_is_advice(self):
        """HUM-17: the blind task-text review (refs/task-text.md), written by the scene worker or the driver's reader and
        confirmed by the main agent; advice only, one round per run."""
        self.write()
        hum17 = lambda: card.run(self.scene, ['HUM-17'], self.thresholds)[0]
        self.assertEqual(hum17()['verdict'], 'unknown')
        request = card.review_request(self.scene)  # the reader gets the statement only, never steps or reasons
        self.assertEqual((request['text'], request['path']), (self.card['statement'], records.path(self.scene, card.REVIEW)))
        self.assertIsNone(card.review_request(self.root / 'no-scene'))
        self.review()
        self.assertIsNone(card.review_request(self.scene))  # one round: a review exists
        row = hum17()
        self.assertEqual((row['verdict'], row['measure']['diff'], row['measure']['decisions']), ('pass', {'hidden': 1}, ['kept']))
        self.review(confirmed=None)
        self.assertEqual((hum17()['verdict'], hum17()['reason']), ('fail', 'the main agent has not confirmed the edits'))
        self.review(confirmed=dict(text='Wipe the table.', decisions=[dict(diff=0, verdict='reworded', why='w')]))
        self.assertEqual(hum17()['reason'], 'the card statement is not the confirmed text')
        self.review(confirmed=dict(text=self.card['statement'], decisions=[]))
        self.assertEqual(hum17()['reason'], 'diff [0]: no confirmed decision with a why')
        self.review(reading=dict(referents=[]), diff=[dict(kind='other')])
        self.assertEqual(card.review_problems(json.loads(records.path(self.scene, card.REVIEW).read_text()), self.card['statement'])[0][:2],
                         ['reading has no actions, end_conditions, keep_conditions, ambiguities',
                          'diff [0]: kind is not one of hidden, referent, leak, contradiction'])
        # capture failure ('no start views'): reported clearly as advice-only fail, and eligible for one retry
        self.review(status=card.NO_START_VIEWS, error='scene has no designated cameras', views=[], confirmed=None)
        self.assertEqual((hum17()['verdict'], hum17()['reason'], hum17()['measure']['status']),
                         ('fail', 'no start views: scene has no designated cameras', card.NO_START_VIEWS))
        self.assertIsNone(card.review_request(self.scene))
        self.assertIsNotNone(card.review_request(self.scene, retry_missing_views=True))
        item = Rubric().by_id['HUM-17']
        self.assertEqual(item['level'], 'hint')
        fail = dict(id='HUM-17', target='scene', verdict='fail', reason='r')
        cards = session.Session('video-human-single').warning_cards([fail], ran=['h2s.card'])
        self.assertEqual([c['level'] for c in cards if c['id'] == 'HUM-17'], ['hint'])
        # HUM-19: separate advice-only rubric item for difficulty, step camera-judgeability, human time, added props
        hum19 = Rubric().by_id['HUM-19']
        self.assertEqual(hum19['level'], 'hint')

    def test_form(self):
        # no length cap: four sentences are fine, an internal name is not
        self.card['statement'] = 'Wipe the table. Then wipe it again. Then dry it. Then put the green_bottle back.'
        self.card['steps'][1]['video'] = {}
        del self.card['difficulty']
        self.assertEqual(self.rows(['HUM-14'])['HUM-14'][0], 'fail')
        self.assertEqual(card.form_problems(self.card, self.thresholds['HUM-14'], self.objects),
                         ['statement uses internal names: green_bottle',
                          'no difficulty line', 'step wipe: no video evidence (frames or contacts)'])
        limits = dict(self.thresholds['HUM-14'], line_words_max=None)
        self.assertEqual(card.run(self.scene, ['HUM-14'], {'HUM-14': limits})[0]['verdict'], 'unknown')

    def test_plan_mapping(self):
        self.assertEqual(self.rows(['HUM-15'], plan=False)['HUM-15'][0], 'unknown')
        self.plan['steps'].reverse()
        self.assertIn('are not the card steps', self.rows(['HUM-15'])['HUM-15'][1])
        self.plan['steps'].reverse()
        self.plan['steps'][1]['done_when'] = self.CLEAN  # the keep condition is missing from the wipe step
        self.assertEqual(self.rows(['HUM-15'])['HUM-15'][1], 'plan step wipe: done_when is not the card Goal (card.py goals)')
        self.plan['steps'][1]['done_when'] = card.goals(self.card)['wipe']
        self.task['text'] = 'Wipe the wooden table as the person does in the video.'
        self.assertEqual(self.rows(['HUM-15'])['HUM-15'][1], 'task.json text is not the card statement')

    def test_adjustments(self):
        self.card['steps'][1]['video']['contacts'] = ['c1', 'c3']
        self.assertEqual(self.rows(['HUM-16'])['HUM-16'][1], "step wipe rests on incidental contacts ['c1']")
        self.card['steps'][1]['video']['contacts'] = ['c3']
        self.card['adjustments'][0]['replaces'] = dict(nodes=['a'])
        self.assertEqual(self.rows(['HUM-16'])['HUM-16'][1], 'incidental contact c1 is in no drop_step or keep_instead adjustment')
        self.card['adjustments'][0]['replaces'] = dict(contacts=['c1'], nodes=['b'])
        self.assertEqual(self.rows(['HUM-16'])['HUM-16'][1], 'adjustment a1: task-tree node b is not free')
        self.card['adjustments'] = [dict(id='a2', kind='add_prop', text='A green mat by the table.', why='free space',
                                         frames=[0], object='mat'), dict(id='a3', kind='swap_robot')]
        kinds = ', '.join(card.ADJUSTMENTS)
        self.assertEqual(card.adjustment_problems(self.card, self.contacts, self.bt, self.objects)[:2],
                         ['adjustment a2: prop mat is not in scene.json', f"adjustment a3: kind 'swap_robot' is not one of {kinds}"])

    def test_adjustment_objects_are_advice(self):
        # F6: FLOW.md asks every adjustment to name its objects; HUM-16 warns (still pass) when `objects` is missing or
        # names an id the inventory does not list, and a real HUM-16 problem still fails with the advice in measure.
        del self.card['adjustments'][0]['objects']
        self.assertEqual(self.rows(['HUM-16'])['HUM-16'],
                         ('pass', 'advice: adjustment a1: no `objects` (the inventory ids it affects)'))
        self.card['adjustments'][0]['objects'] = ['green_bottle', 'bottle_3']
        self.assertEqual(self.rows(['HUM-16'])['HUM-16'],
                         ('pass', "advice: adjustment a1: objects ['bottle_3'] are not inventory ids"))
        self.card['steps'][1]['video']['contacts'] = ['c1', 'c3']
        self.write()
        row, = card.run(self.scene, ['HUM-16'], self.thresholds, {})
        self.assertEqual((row['verdict'], row['measure']['warnings']),
                         ('fail', ["adjustment a1: objects ['bottle_3'] are not inventory ids"]))

    def test_wetlab_goals_already_true_at_the_start_block(self):
        from ars.base.tasks.goals import GoalEvaluator
        from ars.base.tasks.definition import Goal
        flat = [0, 0, 0, math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]  # 90 deg about x: body z horizontal
        state = dict(time_s=0., body_names=[f'tube_{i}/body' for i in range(1, 7)] + ['tube_6/lid', 'pipette/body'],
                     body_q=[[.03 * i, 0, .8, 0, 0, 0, 1] for i in range(1, 7)] + [[.18, 0, .82, *flat[3:]], [0, .2, .78, *flat[3:]]])
        holds = lambda goal: GoalEvaluator(Goal.parse(goal))(state).success
        lying = dict(kind='object_link_axis', subject='pipette/body', index=2, axis=2, lower=-.1, upper=.1)
        lifted = dict(kind='object_link_axis', subject='tube_6/body', index=2, lower=.855, upper=2.)
        closed = dict(kind='object_link_axis', subject='tube_6/lid', index=2, axis=2, lower=.94, upper=1.)
        picked = dict(kind='object_link_axis', subject='pipette/body', index=2, lower=.9, upper=2.)
        parts = [_upright(f'tube_{i}') for i in range(1, 6)] + [lying, lifted, closed]
        goal = dict(kind='hold_for', seconds=.2, of=[dict(kind='all', of=parts)])
        steps = [('pick', picked), *[(f'back_{i}', _upright(f'tube_{i}')) for i in range(1, 6)], ('lift', lifted), ('close', closed)]
        problems = card.start_problems(steps, goal, holds)
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(problems[0].startswith('steps back_1, back_2, back_3, back_4, back_5 already hold at the start'), problems[0])
        self.assertIn("6 of the final Goal's 8 parts already hold at the start and measure nothing", problems[1])
        for text in problems:
            self.assertIn('5 of them are the same check on different instances', text)
        # Posed as the change: tube_6 lifted and closed, the rack kept upright as a keep condition, one round scored.
        keep = dict(kind='always', of=[dict(kind='all', of=parts[:5])])
        self.assertEqual(card.start_problems([('pick', dict(kind='all', of=[picked, keep])), ('lift', lifted)],
                                             dict(kind='all', of=[lifted, closed, keep]), holds), [])
        # Lifting the tube does not require the pipette to leave its initial pose.
        self.assertTrue(card.start_problems([], dict(kind='all', of=[dict(kind='once', of=[lifted]), lying]), holds))
        self.assertEqual(len(card.start_problems([('keep', keep)], None, holds)), 1)  # only keep conditions: nothing scored
        # Through the checker: HUM-18 fails, and the seal shows it as a warning card (rubric v2: nothing blocks).
        self.card['steps'] = [dict(id=i, text='A step.', goal=g) for i, g in steps]
        self.task['goal'] = goal
        self.write()
        rows = card.run(self.scene, ['HUM-18'], self.thresholds, dict(start=holds))
        self.assertEqual([(r['id'], r['verdict'], len(r['measure']['problems'])) for r in rows], [('HUM-18', 'fail', 2)])
        agent = session.Session('video-human-single')
        item = agent.rubric.by_id['HUM-18']
        self.assertEqual((item['level'], item['when']), ('warning', 'trial'))
        cards = agent.warning_cards(rows, ran=['h2s.card'])
        self.assertEqual([(c['id'], c['actor']) for c in cards if c['id'] == 'HUM-18'], [('HUM-18', 'agent')])

    def test_no_card(self):
        self.write()
        records.path(self.scene, 'evidence/task-card.json').unlink()
        rows = card.run(self.scene, card.ITEMS, self.thresholds)
        self.assertEqual([(r['id'], r['verdict']) for r in rows],
                         [('HUM-14', 'fail'), ('HUM-15', 'unknown'), ('HUM-16', 'unknown'), ('HUM-17', 'unknown'),
                          ('HUM-18', 'unknown'), ('HUM-19', 'unknown')])

    def test_playground_card(self):
        from ars.base.tasks.definition import Goal
        example = ROOT / 'examples/cleaning/h2s-task-design'
        posed = json.loads((example / 'card.json').read_text(encoding='utf-8'))
        scene = json.loads((example / 'scene.json').read_text(encoding='utf-8'))
        self.assertEqual(card.form_problems(posed, self.thresholds['HUM-14'], scene), [])
        for goal in card.goals(posed).values():
            Goal.parse(goal)

    def test_cli_prints_the_goals(self):
        self.write()
        out = subprocess.run([os.sys.executable, '-m', 'ars.agent_workflows_verified.flows.human2sim.checks.card', 'goals', '--scene', str(self.scene)],
                             capture_output=True, text=True, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')))
        self.assertEqual(json.loads(out.stdout), card.goals(self.card))


class Instructions(unittest.TestCase):
    def test_pushed_prompts_send_the_agent_to_the_capability_tree(self):
        for flow in ('human2sim', 'real2sim'):
            text = (blocks.ROOT / 'flows' / flow / 'FLOW.md').read_text(encoding='utf-8')
            for word in ('framework source', '`ars_capability_search`', '`ars_capability_get`', '`use` links'):
                self.assertIn(word, text, flow)

    def test_requirements_cite_the_rubric(self):
        """The loader refuses requirements.json citing an unknown or exempt item; exempt engineering items are named in the
        trial reference instead."""
        rubric = Rubric()
        deliver = (blocks.ROOT / 'refs/trial.md').read_text(encoding='utf-8')
        self.assertEqual([i for i in rubric.requirements['exempt'] if i not in deliver], [])
        root = Path(tempfile.mkdtemp(prefix='h2s-req-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, root, True)

        def broken(change, message):
            for path in rubric_files():
                (root / path.name).write_bytes(path.read_bytes())
            name, edit = change
            data = json.loads((root / name).read_text(encoding='utf-8'))
            edit(data)
            (root / name).write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaisesRegex(RubricError, message):
                Rubric(root)

        broken(('requirements.json', lambda d: d['groups'][0]['items'][0]['checks'].append('HUM-99')), 'unknown item HUM-99')
        broken(('requirements.json', lambda d: d['groups'][0]['items'][0]['checks'].append('FRM-03')), 'exempt FRM-03 is cited')


class StopTrials(Exception):
    """Ends a fixture trial loop (PipelineHook.trial_loop)."""


class PipelineHook(unittest.TestCase):
    def setUp(self):
        watch = patch('ars.base.process.stability.StabilityWatch.for_repo')
        self.watch = watch.start().return_value
        self.watch.wait.return_value = dict(failure=None)
        self.addCleanup(watch.stop)
        self.root = Path(tempfile.mkdtemp(prefix='h2s-pipeline-', dir=os.environ.get('ARS_TEST_TMP')))
        self.inputs = self.root / 'inputs'
        self.inputs.mkdir()
        (self.inputs / 'demo.mp4').write_bytes(b'')
        proc = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=((str(self.root) + '\n').encode(), b'')))
        git = patch('ars.agent_workflows_verified.driver.stage.asyncio.create_subprocess_exec', return_value=proc)
        git.start()
        self.addCleanup(git.stop)

    def pipeline(self, first_line):
        from ars.agent_workflows_verified.driver.run import Pipeline
        (self.inputs / 'task.md').write_text(first_line + '\nRobots: fixture robot.\nOpen the jar.', encoding='utf-8')
        return Pipeline(self.inputs, self.root / 'run', ports=SimpleNamespace())

    def test_renderer_line_follows_the_host_choice(self):
        """The build session's `Renderer here:` line ({{renderer}}) is the render registry's host choice, the rule the
        render tools' `renderer: auto` follows: OVRTX installed, missing, and the run/host preference override."""
        from functools import partial
        from ars.world.render.registry import host_choice
        spec = dict(status='provisioned', reason='fixture', robots=[])
        values = dict(task_text='t', inputs_dir=self.inputs, manifest='m', scene_root='s', output_root='o',
                      env_config='e', robot_spec=spec, inputs_summary='{}', budgets={'tokens': 1})

        def prompt(choice):
            pipeline = self.pipeline('profile: video-human-single')
            pipeline.ports = SimpleNamespace(renderer_choice=choice) if choice else SimpleNamespace()
            return driver_stage.recon_prompt(pipeline, pipeline.profile, values, self.root, self.root / 'store',
                                             self.root / 'handoff.json')

        def line(installed, environ):
            text = prompt(partial(host_choice, environ, installed=installed, vram=48 * 10**9, driver='595.112.07'))
            return next(row for row in text.splitlines() if row.startswith('- Renderer here: '))
        self.assertIn('`auto` = `ovrtx_fast` (stills and videos), `check` = `ovrtx_reference` (lighting', line(True, {}))
        missing = line(False, {})
        self.assertIn('`auto` = `nyx_fast` (stills and videos), `check` = `nyx_reference`', missing)
        self.assertIn('; OVRTX not installed', missing)
        override = line(True, {'ARS_RENDERER_PREFERENCE': 'nyx'})
        self.assertIn('`nyx_fast`', override)
        self.assertIn('ARS_RENDERER_PREFERENCE=nyx', override)
        self.assertIn('- Renderer here: `auto` (stills and videos) and `check`', prompt(None))  # no host port

    def test_worker_sessions_get_the_renderer_line(self):
        """Workers render too (ars_recording_render): every worker role's text carries the build session's line."""
        from ars.agent_workflows_verified.driver.session import Session
        given = dict(worker_id='w1', branch='b', base='HEAD', brief='x', scope='all', budget_tokens=1, timeout_s=1,
                     result_path='r.json', frames='none', inputs_dir='i')
        for profile_id in ('video-human-single', 'video-human-multi'):
            with self.subTest(profile_id):
                delegation = Session(profile_id).delegation(self.root / profile_id, scene_root='s', renderer='LINE-X')
                for role in delegation['roles'] or [None]:
                    text = delegation['prompt'](dict(given, role=role))
                    self.assertIn('- Renderer here: LINE-X', text)

    def test_human2sim_profile_runs_on_its_base(self):
        pipeline = self.pipeline('profile: video-human-single')
        self.assertEqual((pipeline.profile['id'], pipeline.agent.id, pipeline.route_source), ('video-human', 'video-human-single', 'override'))
        self.assertEqual(pipeline.task_text, 'Robots: fixture robot.\nOpen the jar.')
        from ars.base.contracts.agent import budgets
        self.assertEqual(pipeline.limits, budgets.resolve(None, 'video-human-single'))  # its own profiles entry, not the base's
        spec = dict(status='provisioned', reason='fixture', robots=[])
        values = dict(task_text=pipeline.task_text, inputs_dir=self.inputs, manifest='m', scene_root='s', output_root='o',
                      env_config='e', robot_spec=spec, inputs_summary='{}', budgets={'tokens': 1})
        text = driver_stage.recon_prompt(pipeline, pipeline.profile, values, self.root, self.root / 'store', self.root / 'handoff.json')
        self.assertTrue(text.startswith('# human2sim flow'))
        self.assertIn('{"plan_id":"<sha256>","start":"cold"}', text)
        self.assertNotIn('Open the jar.', text)  # the task reaches the agent once, inside the input summary
        self.assertIn('Records `<D>`: `' + str(records.root('s')) + '`', text)
        self.assertNotIn('RECON_AGENT.md', text)
        pipeline.save()
        summary = json.loads((self.root / 'run/summary.json').read_text(encoding='utf-8'))
        self.assertEqual((summary['agent'], summary['agent_features']['knowledge_tree']), ('video-human-single', True))

    def test_the_card_statement_is_the_episode_task(self):
        pipeline = self.pipeline('profile: video-human-single')
        scene = self.root / 'scene.json'
        scene.write_text('{}', encoding='utf-8')
        posed = driver_trial.task(pipeline, dict(name='jar', text=' Open the jar. '), scene)
        self.assertEqual((posed['text'], posed['instructions']), ('Open the jar.', ['Open the jar.']))
        self.assertEqual(driver_trial.task(pipeline, dict(name='jar'), scene)['text'], pipeline.task_text)

    def _setup_text_review_scene(self, ws_name='ws', *, cameras=('table_view', 'wrist_view')):
        ws = self.root / ws_name
        scene = ws / 'scene'
        scene.mkdir(parents=True, exist_ok=True)
        (scene / 'scene.json').write_text(json.dumps(dict(
            camera_rig=dict(cameras=[dict(id=c) for c in cameras]),
            objects=[dict(name='cup', position=[0.0, 0.0, 0.8])],
        )), encoding='utf-8')
        posed = dict(schema=card.SCHEMA, statement='Wipe the stain off the table.', difficulty='d', human_s=20,
                     steps=[dict(id='wipe', text='The table is clean.', goal={}, video=dict(frames=[1]))],
                     adjustments=[dict(id='a', kind='add_prop', object='mat', text='A mat.', why='video-only reason')])
        path = records.path(scene, 'evidence/task-card.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(posed), encoding='utf-8')
        return ws, scene

    def _mock_view_editor(self, *, cameras=('table_view', 'wrist_view'), start_state='start', live_state='moved',
                          capture_error=None, turn=None, restore_state=None):
        state = dict(pose=live_state, resets=0, captures=0, generations=1)

        async def reload_scene(request_id, value, *, origin, reuse=False):
            state['resets'] += 1
            state['pose'] = start_state
            state['generations'] += 1
            return dict(status='RELOADED', lease=dict(policy='kept'))

        async def designated_cameras(names):
            state['captures'] += 1
            err = capture_error(state) if callable(capture_error) else capture_error
            if err is not None:
                raise err
            return [dict(camera=n, raw=b'\x89PNG-' + f"{n}:{state['pose']}".encode(), mime='image/png') for n in names]

        async def episode_restore(path):
            if callable(restore_state):
                state['pose'] = restore_state(path)
            else:
                state['pose'] = restore_state or 'restored'
            return dict(step=10, generation=state['generations'] + 1, restore_s=0.01)

        bridge = SimpleNamespace(
            manifest=lambda: dict(designated_cameras=list(cameras)),
            designated_cameras=designated_cameras,
            state=AsyncMock(side_effect=lambda: dict(generation=state['generations'], step=0)),
        )
        reloader = SimpleNamespace(reload=reload_scene, deferred=None)
        episode = SimpleNamespace(restore=episode_restore) if restore_state is not None else SimpleNamespace(restore=None)
        startup = SimpleNamespace(reloader=reloader, episode=episode, config=None)
        service = SimpleNamespace(interrupt=AsyncMock(), stop=AsyncMock(), tools=SimpleNamespace(bridge=bridge))
        editor = SimpleNamespace(ready=AsyncMock(), lease_ready=SimpleNamespace(clear=lambda: None, set=lambda: None),
                                 startup=startup, service=service, port=7, turn=turn or AsyncMock())
        return editor, state

    def test_text_review_before_the_first_trial(self):
        """HUM-17: the driver resets/restores to the trial start state (not the moved live state), captures one still
        per solver camera keyed to the scene hash (ignoring stale VIS-10 stills), gives only statement + views to the
        fresh reader (which never renders), then the build session confirms; one round per run."""
        pipeline = self.pipeline('profile: video-human-single')
        ws, scene = self._setup_text_review_scene('ws-start', cameras=('table_view', 'wrist_view'))
        # Stale VIS-10 still must never be handed to the blind reader.
        (scene / 'evidence/final').mkdir(parents=True)
        (scene / 'evidence/final/stale.png').write_bytes(b'\x89PNG-stale')
        (scene / 'evidence/final/final_render.json').write_text(json.dumps(dict(comparisons=[
            dict(frame=1, camera='table_view', still='evidence/final/stale.png', side_by_side='evidence/final/pair.png')])),
            encoding='utf-8')
        prompts = []

        async def turn(session, prompt):
            prompts.append((session, prompt))
            review = records.path(scene, card.REVIEW)
            if session == 'reader':
                review.write_text(json.dumps(dict(schema=card.REVIEW_SCHEMA, text_after='t')), encoding='utf-8')
            else:
                review.write_text(json.dumps(dict(json.loads(review.read_text()), confirmed=dict(text='t'))), encoding='utf-8')
        # Move an object in the live sim before capture: driver must reset to trial start state before rendering.
        editor, state = self._mock_view_editor(cameras=('table_view', 'wrist_view'), start_state='trial-start',
                                               live_state='moved-by-demo', turn=turn)
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start:
            turns = [asyncio.run(h2s_flow.text_review(pipeline, editor, 'build', scene, ws / 'handoff.json',
                                                      workspace=ws))
                     for _ in range(2)]
        self.assertEqual(turns, [True, False])
        self.assertEqual((state['resets'], state['captures'], state['pose']), (1, 1, 'trial-start'))
        start.assert_awaited_once_with(editor.service, port=7, tier=1, proxy=None)
        editor.service.interrupt.assert_awaited_once_with('reader', if_running=True)
        editor.service.stop.assert_awaited_once_with('reader')
        (reader, prompt), (build, confirm) = prompts
        self.assertEqual((reader, build), ('reader', 'build'))
        # Verify the saved stills came from the trial start state, not the moved live state or stale VIS-10 file.
        h = h2s_flow.start_views_hash(scene)
        cache_dir = ws / h2s_flow.START_VIEWS_DIR / h[:16]
        manifest = json.loads((cache_dir / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual([v['camera'] for v in manifest['views']], ['table_view', 'wrist_view'])
        for row in manifest['views']:
            data = Path(row['path']).read_bytes()
            self.assertEqual(data, b'\x89PNG-' + f"{row['camera']}:trial-start".encode())
            self.assertIn(json.dumps(row['path'])[1:-1], prompt)
        self.assertIn('Wipe the stain off the table.', prompt)
        for forbidden in ('The table is clean.', 'A mat.', 'video-only reason', 'stale.png', 'pair.png',
                          'Open the jar.', 'render the designated cameras'):
            self.assertNotIn(forbidden, prompt)
        self.assertEqual(prompt.count('"camera": "table_view"'), 1)
        self.assertEqual(prompt.count('"camera": "wrist_view"'), 1)
        self.assertIn(str(records.path(scene, card.REVIEW)), confirm)
        self.assertIn(str(ws / 'handoff.json'), confirm)

    def test_text_review_start_views_from_prefix_checkpoint(self):
        """Prefix-replay / boundary-checkpoint starts: capture_start_views resets to step 0 then restores the trial's
        initial boundary checkpoint before rendering the solver cameras."""
        pipeline = self.pipeline('profile: video-human-single')
        ws, scene = self._setup_text_review_scene('ws-prefix', cameras=('table_view',))
        (ws / 'task.json').write_text(json.dumps(dict(goal=dict(kind='all', of=[]))), encoding='utf-8')
        editor, state = self._mock_view_editor(cameras=('table_view',), start_state='step-0', live_state='after-demo',
                                               restore_state=lambda p: f'ckpt:{Path(p).name}')
        prepared = dict(from_trial=1, first=0, at_command=5, commands=[], held={}, samples_path=str(ws / 's.npz'),
                        checkpoint=dict(path=str(ws / 'in-hand.ckpt'), step=10, label='in_hand', bytes=128))
        built = dict(plan_id='p' * 64, start=dict(from_trial=1, at_mark='in_hand'))
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.segments.prepare', return_value=prepared):
            out = asyncio.run(h2s_flow.capture_start_views(pipeline, None, editor, ws, scene, None, built))
        self.assertEqual((state['resets'], state['captures']), (1, 1))
        self.assertEqual(Path(out['views'][0]['path']).read_bytes(), b'\x89PNG-table_view:ckpt:in-hand.ckpt')

    def test_text_review_start_views_cold_start(self):
        """The documented "start":"cold" handoff (the blind review refused it with "start must be an
        object"): the views are the reset state, with no prefix to prepare."""
        pipeline = self.pipeline('profile: video-human-single')
        ws, scene = self._setup_text_review_scene('ws-cold', cameras=('table_view',))
        editor, state = self._mock_view_editor(cameras=('table_view',), start_state='step-0', live_state='after-demo')
        built = dict(plan_id='p' * 64, start='cold')
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.segments.prepare') as prepare:
            out = asyncio.run(h2s_flow.capture_start_views(pipeline, None, editor, ws, scene, None, built))
        prepare.assert_not_called()
        self.assertEqual((state['resets'], state['captures']), (1, 1))
        self.assertEqual(Path(out['views'][0]['path']).read_bytes(), b'\x89PNG-table_view:step-0')

    def test_text_review_scene_change_invalidates_stills(self):
        """Start views are keyed to the current scene hash: unchanged scenes reuse cached views, and a scene edit
        invalidates the cache and re-renders fresh stills."""
        pipeline = self.pipeline('profile: video-human-single')
        ws, scene = self._setup_text_review_scene('ws-cache', cameras=('table_view',))
        version = [1]
        editor, state = self._mock_view_editor(cameras=('table_view',), start_state='v1', live_state='moved')
        orig_designated = editor.service.tools.bridge.designated_cameras

        async def versioned_capture(names):
            state['captures'] += 1
            return [dict(camera=n, raw=b'\x89PNG-' + f'{n}:v{version[0]}'.encode(), mime='image/png') for n in names]
        editor.service.tools.bridge.designated_cameras = versioned_capture

        first = asyncio.run(h2s_flow.capture_start_views(pipeline, None, editor, ws, scene))
        second = asyncio.run(h2s_flow.capture_start_views(pipeline, None, editor, ws, scene))
        self.assertFalse(first['cached'])
        self.assertTrue(second['cached'])
        self.assertEqual(first['scene_hash'], second['scene_hash'])
        self.assertEqual((state['resets'], state['captures']), (1, 1))

        # Scene edit changes scene.json -> hash changes -> cache misses and driver resets + re-renders.
        version[0] = 2
        (scene / 'scene.json').write_text(json.dumps(dict(
            camera_rig=dict(cameras=[dict(id='table_view')]),
            objects=[dict(name='cup', position=[0.2, 0.0, 0.8])],
        )), encoding='utf-8')
        third = asyncio.run(h2s_flow.capture_start_views(pipeline, None, editor, ws, scene))
        self.assertFalse(third['cached'])
        self.assertNotEqual(third['scene_hash'], first['scene_hash'])
        self.assertEqual((state['resets'], state['captures']), (2, 2))
        self.assertEqual(Path(first['views'][0]['path']).read_bytes(), b'\x89PNG-table_view:v1')
        self.assertEqual(Path(third['views'][0]['path']).read_bytes(), b'\x89PNG-table_view:v2')
        self.assertNotEqual(first['views'][0]['path'], third['views'][0]['path'])
        self.assertIsNotNone(orig_designated)

    def test_text_review_capture_failure_skips_reader_and_retries_once(self):
        """No text-only reading: if start-view capture fails, the reader does not run, 'no start views' is recorded,
        text-confirm notifies the build session to fix it, and the driver retries once (succeeding if fixed, or
        stopping with 'no start views' if capture fails again)."""
        pipeline = self.pipeline('profile: video-human-single')

        # Case A: capture fails once, build agent fixes the camera, retry succeeds, reader runs and build confirms.
        ws_a, scene_a = self._setup_text_review_scene('ws-fail-fix', cameras=())
        fixed = [False]
        turns_a = []

        async def turn_a(session, prompt):
            turns_a.append((session, prompt))
            review = records.path(scene_a, card.REVIEW)
            if session == 'build' and not fixed[0]:
                self.assertIn('no start views', prompt)
                rec = json.loads(review.read_text(encoding='utf-8'))
                self.assertEqual((rec['status'], rec['views']), (card.NO_START_VIEWS, []))
                fixed[0] = True
                (scene_a / 'scene.json').write_text(json.dumps(dict(
                    camera_rig=dict(cameras=[dict(id='table_view')]))), encoding='utf-8')
            elif session == 'reader':
                review.write_text(json.dumps(dict(schema=card.REVIEW_SCHEMA, by='worker', text_after='t')), encoding='utf-8')
            else:
                review.write_text(json.dumps(dict(json.loads(review.read_text()), confirmed=dict(text='t'))), encoding='utf-8')

        editor_a, state_a = self._mock_view_editor(cameras=(), start_state='fixed-start', live_state='moved', turn=turn_a)
        editor_a.service.tools.bridge.manifest = lambda: dict(designated_cameras=['table_view'] if fixed[0] else [])
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start_a:
            ran_a = asyncio.run(h2s_flow.text_review(pipeline, editor_a, 'build', scene_a, ws_a / 'handoff.json',
                                                     workspace=ws_a))
        self.assertTrue(ran_a)
        start_a.assert_awaited_once()
        self.assertEqual([s for s, _ in turns_a], ['build', 'reader', 'build'])
        self.assertIn('table_view', turns_a[1][1])
        self.assertEqual(state_a['captures'], 1)

        # Case B: capture fails on both attempt 1 and the single retry -> reader never runs, 'no start views' stays.
        ws_b, scene_b = self._setup_text_review_scene('ws-fail-twice', cameras=('table_view',))
        turns_b = []

        async def turn_b(session, prompt):
            turns_b.append((session, prompt))

        editor_b, state_b = self._mock_view_editor(
            cameras=('table_view',), capture_error=lambda _: ValueError('renderer unavailable'), turn=turn_b)
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start_b:
            ran_b = asyncio.run(h2s_flow.text_review(pipeline, editor_b, 'build', scene_b, ws_b / 'handoff.json',
                                                     workspace=ws_b))
            # A subsequent call on the same run does not re-trigger capture or confirm.
            ran_b2 = asyncio.run(h2s_flow.text_review(pipeline, editor_b, 'build', scene_b, ws_b / 'handoff.json',
                                                      workspace=ws_b))
        self.assertEqual((ran_b, ran_b2), (True, False))
        start_b.assert_not_awaited()
        self.assertEqual(state_b['captures'], 2)
        self.assertEqual([s for s, _ in turns_b], ['build'])
        self.assertIn('renderer unavailable', turns_b[0][1])
        rec_b = json.loads(records.path(scene_b, card.REVIEW).read_text(encoding='utf-8'))
        self.assertEqual((rec_b['status'], rec_b['attempt'], rec_b['views']), (card.NO_START_VIEWS, 2, []))
        hum17 = card.run(scene_b, ['HUM-17'], Rubric().thresholds)[0]
        self.assertEqual((hum17['verdict'], hum17['measure']['status']), ('fail', card.NO_START_VIEWS))

    def test_text_review_worker_path_uses_driver_capture_after_live_move(self):
        """Worker and finisher paths use the same driver capture_start_views() after resetting the moved live scene:
        any ungrounded review without a matching driver scene_hash is ignored and re-run on the driver's capture,
        tagged by role ('worker' / 'finisher'); capture failure still skips the reader."""
        # 1. single-worker ('worker'): even if a worker wrote an ungrounded review during build and live objects moved
        #    during playtesting, the driver resets to trial start, captures, hands views to the reader, and stamps hash.
        single = self.pipeline('profile: video-human-single')
        ws_w, scene_w = self._setup_text_review_scene('ws-worker', cameras=('table_view', 'wrist_view'))
        records.path(scene_w, card.REVIEW).write_text(json.dumps(dict(
            schema=card.REVIEW_SCHEMA, by='worker', text_before='stale', views=['live_self_render'], text_after='stale',
        )), encoding='utf-8')
        prompts_w = []

        async def turn_w(session, prompt):
            prompts_w.append((session, prompt))
            review = records.path(scene_w, card.REVIEW)
            if session == 'reader':
                review.write_text(json.dumps(dict(schema=card.REVIEW_SCHEMA, by='worker', text_after='t')), encoding='utf-8')
            else:
                review.write_text(json.dumps(dict(json.loads(review.read_text()), confirmed=dict(text='t'))), encoding='utf-8')
        editor_w, state_w = self._mock_view_editor(
            cameras=('table_view', 'wrist_view'), start_state='trial-start', live_state='moved-by-playtest', turn=turn_w)
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start_w:
            turns_w = [asyncio.run(h2s_flow.text_review(single, editor_w, 'build', scene_w, ws_w / 'handoff.json',
                                                        workspace=ws_w)) for _ in range(2)]
        self.assertEqual(turns_w, [True, False])
        self.assertEqual((state_w['resets'], state_w['captures'], state_w['pose']), (1, 1, 'trial-start'))
        start_w.assert_awaited_once()
        (r_sess, r_prompt), (b_sess, _) = prompts_w
        self.assertEqual((r_sess, b_sess), ('reader', 'build'))
        self.assertIn('"by":"worker"', r_prompt)
        self.assertNotIn('live_self_render', r_prompt)
        h_w = h2s_flow.start_views_hash(scene_w)
        saved_w = json.loads(records.path(scene_w, card.REVIEW).read_text(encoding='utf-8'))
        self.assertEqual(saved_w['scene_hash'], h_w)
        manifest_w = json.loads((ws_w / h2s_flow.START_VIEWS_DIR / h_w[:16] / 'manifest.json').read_text(encoding='utf-8'))
        for row in manifest_w['views']:
            self.assertEqual(Path(row['path']).read_bytes(), b'\x89PNG-' + f"{row['camera']}:trial-start".encode())
            self.assertIn(json.dumps(row['path'])[1:-1], r_prompt)

        # 2. multi-worker ('finisher'): same driver capture after live move, tagged "by":"finisher".
        multi = self.pipeline('profile: video-human-multi')
        ws_f, scene_f = self._setup_text_review_scene('ws-finisher', cameras=('table_view',))
        prompts_f = []

        async def turn_f(session, prompt):
            prompts_f.append((session, prompt))
            review = records.path(scene_f, card.REVIEW)
            if session == 'reader':
                review.write_text(json.dumps(dict(schema=card.REVIEW_SCHEMA, by='finisher', text_after='t')), encoding='utf-8')
            else:
                review.write_text(json.dumps(dict(json.loads(review.read_text()), confirmed=dict(text='t'))), encoding='utf-8')
        editor_f, state_f = self._mock_view_editor(
            cameras=('table_view',), start_state='trial-start', live_state='moved-by-finisher', turn=turn_f)
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start_f:
            ran_f = asyncio.run(h2s_flow.text_review(multi, editor_f, 'build', scene_f, ws_f / 'handoff.json',
                                                     workspace=ws_f))
        self.assertTrue(ran_f)
        self.assertEqual((state_f['resets'], state_f['captures'], state_f['pose']), (1, 1, 'trial-start'))
        start_f.assert_awaited_once()
        self.assertIn('"by":"finisher"', prompts_f[0][1])

        # 3. Capture failure on the worker path skips the reader and records 'no start views'.
        ws_wf, scene_wf = self._setup_text_review_scene('ws-worker-fail', cameras=('table_view',))
        editor_wf, state_wf = self._mock_view_editor(
            cameras=('table_view',), capture_error=lambda _: ValueError('no camera renderer'))
        with patch('ars.agent_workflows_verified.flows.human2sim.flow.start_agent', AsyncMock(return_value='reader')) as start_wf:
            ran_wf = asyncio.run(h2s_flow.text_review(single, editor_wf, 'build', scene_wf, ws_wf / 'handoff.json',
                                                      workspace=ws_wf))
        self.assertTrue(ran_wf)
        start_wf.assert_not_awaited()
        self.assertEqual(state_wf['captures'], 2)
        rec_wf = json.loads(records.path(scene_wf, card.REVIEW).read_text(encoding='utf-8'))
        self.assertEqual((rec_wf['status'], rec_wf['attempt']), (card.NO_START_VIEWS, 2))

    def test_behaviour_script_opt_in_reaches_editor_and_recon_commands(self):
        from ars.agent_workflows_verified.driver.editor import Editor
        from ars.agent_workflows_verified.scene_tools import rec
        from ars.agent_workflows_verified.checks.ars import _rest
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        from ars.base.process.watched import RunResult
        profile_id = 'video-human-single'
        from ars.agent_workflows_verified import assemble as verified
        profile = json.loads((verified.PROFILES / (profile_id + '.json')).read_text(encoding='utf-8'))
        for allowed in (False, True):
            stage_dir = self.root / str(allowed)
            stage_dir.mkdir()
            (stage_dir / (profile_id + '.json')).write_text(json.dumps(dict(profile, behaviour_scripts=allowed)))
            with patch.object(verified, 'PROFILES', stage_dir):
                pipeline = self.pipeline('profile: ' + profile_id)
            pipeline.ports = Mock(warm_python=None)  # the real interpreter in env.json
            pipeline.candidate = 'fixture'
            stage = SimpleNamespace(root=stage_dir, caps=dict(tokens=1), command=AsyncMock(side_effect=RuntimeError('rec init')))
            with patch.object(driver_stage, 'prepare_inputs', return_value=({}, '')), self.assertRaisesRegex(RuntimeError, 'rec init'):
                asyncio.run(h2s_flow.recon(pipeline, stage))
            workspace = stage_dir / 'workspace'
            editor = Editor(pipeline, stage, workspace / 'scene/scene.json', workspace)
            pipeline.ports.create_app.side_effect = RuntimeError('editor constructed')
            with patch.dict(os.environ, {'ARS_SPARE_WORKER': '1'}):
                pipeline.ports.spare_enabled.side_effect = lambda env: env.get('ARS_SPARE_WORKER', '1') != '0'
                with self.assertRaisesRegex(RuntimeError, 'editor constructed'):
                    asyncio.run(editor.open())
            self.assertIs(pipeline.ports.EditorStartup.call_args.kwargs['allow_ik_objectives'], allowed)
            self.assertIs(editor.startup.spares, pipeline.ports.SparePool.return_value)
            with patch.dict(os.environ, {'ARS_SPARE_WORKER': '0'}):
                editor_off = Editor(pipeline, stage, workspace / 'scene/scene.json', workspace)
                editor_off.startup = None
                pipeline.ports.EditorStartup.return_value = SimpleNamespace(spares=None)
                with self.assertRaisesRegex(RuntimeError, 'editor constructed'):
                    asyncio.run(editor_off.open())
            self.assertIsNone(editor_off.startup.spares)
            # rec init stores the run environment and base profile pin in workspace.json.
            meta = workspace / 'scene/.recon'
            meta.mkdir(parents=True)
            config = dict(env=json.loads((workspace / 'env.json').read_text()), profile=r2s_profiles.pin('video-human'),
                          ars={'candidate': 'fixture'}, output_root=str(stage_dir))
            (meta / 'workspace.json').write_text(json.dumps(config))
            ws = Workspace(meta.parent)
            ws.scene_json.write_text('{}')
            with patch.object(ws, 'ars_roots', return_value=(stage_dir, stage_dir)), patch.object(rec, 'head', return_value='fixture'), \
                    patch('ars.agent_workflows_verified.scene_tools.workspace.watched_run', return_value=RunResult(1, '', 'fixture', None)) as run:
                rec.ars_load(ws)
                _rest(SimpleNamespace(ws=ws), dict(steps=1, om=SimpleNamespace(model=None)),
                      dict(joint={}, folder=stage_dir, target='fixture', item='PHY-02b'), {})
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual([argv[4] for argv in commands], ['run', 'commands'])
            self.assertEqual(['--allow-ik-objectives' in argv for argv in commands], [allowed, allowed])

    def test_driver_runs_trial_start_checks_before_each_trial(self):
        pipeline = self.pipeline('profile: video-human-single')
        (self.root / 'scene').mkdir()
        (self.root / 'scene/scene.json').write_text('{}')
        pipeline.ports.SceneRepo = Mock()
        commands = []
        stage = SimpleNamespace(command=AsyncMock(side_effect=lambda *args: commands.append(args)))
        rows = [dict(id='ARS-03', target=None, verdict='fail', reason='load')]
        checked = {}
        with patch.object(pipeline.agent, 'trial_refusal', return_value=rows) as refusal:
            for commit in ('c0ffee', 'beef'):
                found, _ = asyncio.run(driver_trial.trial_start(pipeline, stage, self.root / 'scene', commit, 'id', checked))
                self.assertEqual(found, rows)  # recorded on the trial by the caller; the trial runs
        self.assertEqual(self.watch.wait.call_count, 2)
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[1][commands[1].index('--only') + 1], 'ars,mj')
        self.assertEqual(commands[0][:5], ('-m', 'ars.agent_workflows_verified.driver.checks', '--profile', 'video-human-single', '--shared-only'))
        self.assertEqual(commands[0][commands[0].index('--phase') + 1], 'pre-trial')
        self.assertEqual(commands[0][commands[0].index('--only') + 1], 'ars,mj,task')
        self.assertEqual([c.kwargs['reuse_from'] for c in refusal.call_args_list], [None, 'c0ffee'])

    def h2s_ports(self, **extra):
        from ars.base.tasks.goals import GoalEvaluator
        from ars.base.tasks.definition import Goal
        return SimpleNamespace(SceneRepo=SimpleNamespace(open=lambda path: SimpleNamespace(head=lambda: 'c0ffee')),
                               evidence_identity=lambda *a, **k: 'id', Goal=Goal,
                               OnlineEvaluator=lambda goal: SimpleNamespace(evaluator=GoalEvaluator(goal)), **extra)

    def test_no_trial_is_refused_at_the_start(self):
        # rubric v2: goals that already hold at the start (HUM-18) warn at the seal; the trial loop has no refusal hook.
        import inspect
        self.assertNotIn('refuse_start', inspect.signature(driver_trial.agent_trials).parameters)
        self.assertFalse(hasattr(h2s_flow, 'start_refusal'))
        self.assertEqual(session.Session('video-human-single').rubric.by_id['HUM-18']['when'], 'trial')

    def test_step_progress_ranks_trials_by_plan_steps_reached(self):
        # Two failed trials with the same final-Goal reward: the one that reached step 6 of 9 scores higher than the
        # one that reached step 2, the plateau counts it as progress, and the notes say how far each got.
        from ars.agent_workflows_verified.driver import plateau as plateaus
        pipeline = self.pipeline('profile: video-human-single')
        pipeline.ports = self.h2s_ports()
        lifted = lambda i: dict(kind='object_link_axis', subject=f'box_{i}/body', index=2, lower=.5, upper=2.)
        goals = {f's{i}': lifted(i) for i in range(1, 10)}
        samples = [dict(t_s=0., state=dict(time_s=0., body_names=[f'box_{i}/body' for i in range(1, 10)],
                                           body_q=[[0, 0, .25, 0, 0, 0, 1]] * 9))]

        def trial(reached):
            return dict(outcome=dict(state='failed', reason='finished'), score=.75, gap=.08,
                        plan_steps=[dict(id=f's{i}', step=10 * i if i <= reached else None) for i in range(1, 10)])
        plateau, far, near = plateaus.Plateau(), trial(6), trial(2)
        with patch.object(driver_trial, 'step_goals', return_value=goals):
            driver_trial.plateau_add(pipeline, plateau, near, samples, 'store', 'p')
            driver_trial.plateau_add(pipeline, plateau, far, samples, 'store', 'p')
        self.assertEqual((near['goal_score'], far['goal_score']), (.75, .75))
        self.assertGreater(far['score'], near['score'])
        self.assertEqual((far['step_progress']['reached'], near['step_progress']['reached']), (6, 2))
        self.assertEqual(far['step_progress']['next'], 's7')
        self.assertEqual((far['plateau']['best_trial'], far['plateau']['trials_since_best']), (2, 0))
        self.assertIn('Plan steps reached in order: 6 of 9; next s7', driver_trial.trial_notes(far))
        # A step first held before the one before it is out of order: progress stops there.
        shuffled = dict(trial(6), plan_steps=[dict(id='s1', step=50), dict(id='s2', step=10)] + trial(6)['plan_steps'][2:])
        with patch.object(driver_trial, 'step_goals', return_value=goals):
            driver_trial.plateau_add(pipeline, plateaus.Plateau(), shuffled, samples, 'store', 'p')
        self.assertEqual(shuffled['step_progress']['reached'], 1)

    def test_a_fall_below_every_support_is_a_scene_error(self):
        # wetlab T5: with implicit_ground false a dropped pipette fell to z = -5398 m; the trial reports it with a hint.
        pipeline = self.pipeline('profile: video-human-single')
        scene = self.root / 'scene'
        scene.mkdir()
        (scene / 'scene.json').write_text(json.dumps(dict(ground_height=0., implicit_ground=False)), encoding='utf-8')
        samples = [dict(t_s=t, state=dict(body_names=['table/top', 'pipette/body'], body_q=[[0, 0, .75, 0, 0, 0, 1], [0, 0, z, 0, 0, 0, 1]]))
                   for t, z in ((0., .8), (1., .2), (30., -5398.))]
        trial = dict(outcome=dict(state='failed'), plateau=dict(trial=1, score=0., gap=None, best_score=0., best_gap=None,
                                                                trials_since_best=0, best_trial=1))
        driver_trial.falls(trial, scene, samples)
        self.assertEqual([(r['body'], r['lowest_z'], r['ground']) for r in trial['scene_errors']], [('pipette/body', -5398., False)])
        notes = driver_trial.trial_notes(trial)
        self.assertIn('Scene error: pipette/body fell to z = -5398.0 m at 30.0 s', notes)
        self.assertIn('turn the ground on with ars_scene_set_ground', notes)
        (scene / 'scene.json').write_text(json.dumps(dict(ground_height=0.)), encoding='utf-8')  # the default: ground on
        caught = dict(outcome=dict(state='failed'))
        driver_trial.falls(caught, scene, samples[:2])
        self.assertNotIn('scene_errors', caught)

    def trial_loop(self, pipeline, rollout, refusal=(), task_tree=None):
        """Run Pipeline._trial_agent of `pipeline` on a fixture workspace until `rollout` raises StopTrials; returns
        (prompts of the trial-failed handoffs, stage, workspace). `task_tree`: the scene's evidence/bt.json."""
        from ars.agent_workflows_verified.driver.stage import digest
        workspace, scene = self.root / 'ws', self.root / 'scene'
        workspace.mkdir()
        scene.mkdir()
        if task_tree is not None:
            records.path(scene, 'evidence/bt.json').parent.mkdir(parents=True)
            records.path(scene, 'evidence/bt.json').write_text(json.dumps(task_tree), encoding='utf-8')
        (workspace / 'task.json').write_text('{}', encoding='utf-8')
        (scene / 'scene.json').write_text('{}', encoding='utf-8')
        repo = SimpleNamespace(head=lambda: 'c0ffee')
        pipeline.ports = SimpleNamespace(SceneRepo=SimpleNamespace(open=lambda path: repo), evidence_identity=lambda *a, **k: 'id',
                                         TaskError=type('TaskError', (Exception,), {}))
        stage = SimpleNamespace(check=lambda: None, command=AsyncMock(), reason=None, blocked=None, infra_retries=0,
                                caps=dict(tokens=100), usage=lambda: dict(wall_s=0., tokens=0, turns=0))
        prompts = []

        async def handoff(session, text, path, fields=()):
            prompts.append(text)
            return dict(plan_id='p', start='cold')
        reloader = SimpleNamespace(reload=AsyncMock(return_value=dict(status='RELOADED')))
        editor = SimpleNamespace(lease_ready=asyncio.Event(), ready=AsyncMock(), rollout=lambda task, **k: rollout(prompts),
                                 handoff=handoff, startup=SimpleNamespace(reloader=reloader))
        task = dict(scene_sha256=digest(scene / 'scene.json'), budgets={})
        with patch.object(pipeline.agent, 'trial_refusal', return_value=list(refusal)), \
                patch.object(driver_trial, 'task', return_value=task), \
                patch('ars.agent_workflows_verified.driver.trial.log_trial'), self.assertRaises(StopTrials):
            asyncio.run(driver_trial.agent_trials(pipeline, stage, editor, 1, workspace, scene, self.root / 'store', dict(plan_id='p', start='cold')))
        return prompts, stage, workspace

    def framework_bugs(self, pipeline):
        from ars.agent_workflows_verified.driver.stage import FRAMEWORK_BUGS
        path = pipeline.out / FRAMEWORK_BUGS
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.is_file() else []

    def test_failed_trials_report_the_plateau_and_never_stop(self):
        pipeline = self.pipeline('profile: video-human-single')
        diagnostics = str(self.root / 'trial-diagnostics.json')

        async def rollout(prompts):  # every trial fails at the same reward and gap: no progress after the first
            if len(prompts) > 3:
                raise StopTrials
            return dict(outcome=dict(state='failed', reason='finished'),
                        health=dict(severity='INVALID', flags=['PEN_FAIL'] if prompts else ['NONFINITE']), score=.5, gap=.2,
                        diagnostics=dict(path=diagnostics, summary={}))
        prompts, stage, workspace = self.trial_loop(pipeline, rollout)
        self.assertEqual(len(prompts), 4)  # trials 1..4 each get a revision turn; nothing blocks
        self.assertIsNone(stage.blocked)
        self.assertTrue(prompts[0].startswith('Trial failed. Immutable records: '), prompts[0])
        self.assertIn('Trial 2: progress 0.5, gap 0.2', prompts[1])
        self.assertIn('1 trials since the last progress (trial 1', prompts[1])
        self.assertIn('3 trials since the last progress (trial 1', prompts[3])
        self.assertIn(diagnostics, prompts[1])
        self.assertNotIn('{{', prompts[1])
        self.assertNotIn('The physical identity of this trial', prompts[0])  # trial 1 had no revision before it
        self.assertIn('equals the previous trial\'s: only the policy changed', prompts[1])
        self.assertIn('Your last policy-only revision took', prompts[1])
        self.assertNotIn('Your last scene revision', prompts[1])
        first, second = (json.loads((workspace / f'candidate-{n:04d}.json').read_text()) for n in (0, 1))
        self.assertNotIn('revision', first)
        self.assertEqual((second['revision']['scene_changed'], second['trial_start_checks_reused_from']), (False, 'c0ffee'))
        trials = [json.loads(p.read_text()) for p in sorted(workspace.glob('trial-*.json'))]
        self.assertEqual(len(trials), 4)
        self.assertEqual(trials[0]['framework_diagnostics'][0]['flags'], ['NONFINITE'])  # recorded, no framework bug
        self.assertEqual(trials[1]['framework_diagnostics'][0]['flags'], ['PEN_FAIL'])
        self.assertEqual([b['reason'] for b in self.framework_bugs(pipeline) if b['kind'] == 'health'], ['PEN_FAIL'] * 3)

    def test_failed_trial_names_knowledge_of_the_task_tree_effects(self):
        pipeline = self.pipeline('profile: video-human-single')

        async def rollout(prompts):
            if prompts:
                raise StopTrials
            return dict(outcome=dict(state='failed', reason='finished'), score=.5, gap=.2, plan_steps=[dict(id='s1', step=None)])
        prompts, _, _ = self.trial_loop(pipeline, rollout, task_tree=dict(schema=bt.SCHEMA, nodes=[bt_node()]))
        self.assertIn('Failures: knowledge 2.1.1.4. Observation: knowledge 2.1.1.5.', prompts[0])

    def test_unusable_task_tree_steps_keep_the_trial_failed_handoff(self):
        pipeline = self.pipeline('profile: video-human-single')

        async def rollout(prompts):
            if prompts:
                raise StopTrials
            return dict(outcome=dict(state='failed', reason='finished'), score=.5, gap=.2, plan_steps=[dict(id='s1', step=None)])
        prompts, _, _ = self.trial_loop(pipeline, rollout, task_tree=dict(schema=bt.SCHEMA, nodes=[bt_node(steps=[{}])]))
        self.assertTrue(prompts[0].startswith('Trial failed. Immutable records: '), prompts[0])
        self.assertNotIn('knowledge 2.1.1', prompts[0])

    def test_truncated_task_tree_never_fails_the_seal(self):
        pipeline = self.pipeline('profile: video-human-single')
        scene = self.root / 'scene'
        records.path(scene, 'evidence/bt.json').parent.mkdir(parents=True)
        records.path(scene, 'evidence/bt.json').write_text('{"nodes": [', encoding='utf-8')
        pipeline.summary = dict(stages=dict(recon=dict(result=dict(recon='r', commit='c', plan_id='p', scene=str(scene / 'scene.json')))))
        pipeline.ports = SimpleNamespace(canonical=lambda m: b'{}', read_scene_manifest=lambda s: {}, read_scene_plan_id=lambda s: 'p',
                                         read_scene_rest=lambda s: None)
        sealed = asyncio.run(driver_seal.seal(pipeline, SimpleNamespace(root=self.root, command=AsyncMock())))
        self.assertEqual(sealed['plan_id'], 'p')
        self.assertNotIn('task', sealed)

    def test_the_seal_writes_the_task_a_rollout_takes(self):
        pipeline = self.pipeline('profile: video-human-single')
        scene, task = self.root / 'scene', dict(instructions=['Lift the cup.'], goal=dict(schema='ars.goal.v2'), budgets=dict(max_steps=9))
        pipeline.summary = dict(stages=dict(recon=dict(result=dict(recon='r', commit='c', plan_id='p', task=task, scene=str(scene / 'scene.json')))))
        pipeline.ports = SimpleNamespace(canonical=lambda m: b'{}', read_scene_manifest=lambda s: {}, read_scene_plan_id=lambda s: 'p',
                                         read_scene_rest=lambda s: None)
        sealed = asyncio.run(driver_seal.seal(pipeline, SimpleNamespace(root=self.root, command=AsyncMock())))
        self.assertEqual(json.loads(Path(sealed['task']).read_text()), dict(task, text=pipeline.flow.episode_text(pipeline, task)))

    def test_trial_start_framework_errors_never_refuse(self):
        pipeline = self.pipeline('profile: video-human-single')
        rows = [dict(id='ROB-03', target='scene', verdict='unknown', reason='ROB-03.penetration_max_m is not set in thresholds.json'),
                dict(id='checks.task', target=None, verdict='unknown', reason='check module did not run (no verdicts file)')]
        turn, started = AsyncMock(), []

        async def rollout(prompts):
            started.append(1)
            raise StopTrials
        with patch.object(driver_editor, 'agent_turn', turn):
            _, stage, workspace = self.trial_loop(pipeline, rollout, refusal=rows)
        turn.assert_not_called()
        self.assertEqual(started, [1])
        candidate = json.loads((workspace / 'candidate-0000.json').read_text())
        self.assertEqual([r['id'] for r in candidate['framework_diagnostics']], ['ROB-03', 'checks.task'])
        self.assertEqual([b['item'] for b in self.framework_bugs(pipeline) if b['kind'] == 'trial-start checks'],
                         ['ROB-03', 'checks.task'])

    def test_reused_trial_start_verdicts_equal_a_full_run(self):
        # D4: an item whose rubric evidence the physical identity covers keeps its verdict; the rest re-run.
        from ars.base.project import bundle
        agent = session.Session('video-human-single')
        self.assertEqual(session.PHYSICAL_EVIDENCE['S'], {bundle.CAMERAS, bundle.LIGHTING})
        self.assertEqual(session.PHYSICAL_EVIDENCE['O'], bundle.PROVENANCE)
        self.assertFalse(session.physical_evidence(dict(evidence='S:lighting')))
        self.assertFalse(session.physical_evidence(dict(evidence='S:objects,camera_rig')))
        self.assertFalse(session.physical_evidence(dict(evidence='S;log.md')))
        self.assertTrue(session.physical_evidence(dict(evidence='S:objects;MJCF:body')))
        self.assertTrue(session.physical_evidence(dict(evidence='T:robots.*.initial_contacts')))
        self.assertFalse(session.physical_evidence(dict(evidence='T:robots.*.prepare')))
        reusable, rerun = agent.trial_start_reusable()
        self.assertEqual((reusable, rerun), (set(session.TRIAL_START) - {'PHY-02a', 'PHY-02b'}, ['ars', 'mj']))
        from ars.agent_workflows_verified.checks.common import write_module
        root = Path(tempfile.mkdtemp(prefix='h2s-reuse-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)

        def run(commit, modules, task_verdict):
            rows = dict(ars=[dict(id='ARS-03', target='scene', verdict='fail', level='warning', reason='load')],
                        mj=[dict(id='PHY-01', target='box', verdict='pass', level='warning', reason=None),
                            dict(id='PHY-02a', target='box', verdict='unknown', level='warning', reason='no contacts')],
                        task=[dict(id='ROB-03', target='panda', verdict=task_verdict, level='warning', reason='contact')])
            ctx = SimpleNamespace(phase='pre-trial', pre_trial=set(session.TRIAL_START), run_dir=root / commit, commit=commit,
                                  tree='t', rubric_sha='r', rubric_version='0.17')
            for module in modules:
                write_module(ctx, module, rows[module], {}, 0.0)
        run('a', ['ars', 'mj', 'task'], 'pass')
        run('b', ['ars', 'mj', 'task'], 'fail')  # the full re-run on the policy-only revision b
        run('c', rerun, 'pass')
        with patch('ars.agent_workflows_verified.scene_tools.workspace.Workspace',
                   lambda scene: SimpleNamespace(run_dir=lambda commit: root / commit)):
            self.assertEqual(sorted(r['id'] for r in agent.trial_refusal('scene', 'b')), ['ARS-03', 'ROB-03'])
            self.assertEqual([r['id'] for r in agent.trial_refusal('scene', 'c', reuse_from='a')], ['ARS-03'])

    def test_trial_notes_give_plan_steps_identity_and_revision_costs(self):
        pipeline = self.pipeline('profile: video-human-single')
        goals = []

        def moments(rows, states):
            goals.append((rows, states))
            return [dict(name=r['name'], sample=index if index < 2 else None) for index, r in enumerate(rows)]
        plan = dict(steps=[dict(id='lever', done_when='g1'), dict(id='note', text='no condition'), dict(id='slide', done_when='g2'),
                           dict(id='clamp', done_when='g3')])
        pipeline.ports = SimpleNamespace(ProjectStore=lambda path: path, read_plan=lambda store, plan_id: plan, goal_moments=moments)
        trial = dict(outcome=dict(state='failed', reason='scripted'),
                     plateau=dict(trial=2, score=.5, gap=.2, best_score=.5, best_gap=.2, trials_since_best=1, best_trial=1))
        driver_trial.plan_steps(pipeline, trial, self.root / 'store', 'p', [dict(state=dict(step=k)) for k in (0, 425, 537)])
        self.assertEqual(trial['plan_steps'], [dict(id='lever', step=0), dict(id='slide', step=425), dict(id='clamp', step=None)])
        self.assertEqual([r['goal'] for r in goals[0][0]], ['g1', 'g2', 'g3'])
        revisions = [dict(wall_s=900.0, tokens=2000, turns=9, scene_changed=True),
                     dict(wall_s=300.0, tokens=500, turns=3, scene_changed=False)]
        notes = driver_trial.trial_notes(trial, revisions, revisions[-1])
        self.assertIn('lever 0, slide 425, clamp None', notes)
        self.assertIn('only the policy changed', notes)
        self.assertIn('Your last scene revision took 900.0 s wall, 9 agent turns and 2000 tokens', notes)
        self.assertIn('Your last policy-only revision took 300.0 s wall, 3 agent turns and 500 tokens', notes)
        pipeline.ports.read_plan = lambda store, plan_id: (_ for _ in ()).throw(ValueError('plan hash mismatch'))
        broken = dict(trial)
        del broken['plan_steps']
        driver_trial.plan_steps(pipeline, broken, self.root / 'store', 'p', [])
        self.assertEqual(broken['plan_steps_error'], 'ValueError: plan hash mismatch')
        self.assertNotIn('Plan steps', driver_trial.trial_notes(broken))

    def segment_loop(self, confirmation_succeeds, diverged=None, not_held=(), trial_error=None, refusal=None, worker_exit=None, replay_error=None, restore_drop=False):
        """_trial_agent with a segment start: trial 1 replays a prefix (its report lists `not_held`) and succeeds, or
        ends with Outcome state error and reason `trial_error`; trial 2 is the driver-only confirmation replay (its report
        carries `diverged`); `refusal` is the ValueError prepare raises instead. The prompts, candidates and trial
        records written, until the first handoff (its text in self.handoff)."""
        from ars.agent_workflows_verified.driver import segment as segments
        from ars.agent_workflows_verified.driver.stage import digest
        pipeline = self.pipeline('profile: video-human-single')
        workspace, scene = self.root / 'ws', self.root / 'scene'
        workspace.mkdir()
        scene.mkdir()
        (workspace / 'task.json').write_text('{"goal": {}}', encoding='utf-8')
        (scene / 'scene.json').write_text('{}', encoding='utf-8')
        repo = SimpleNamespace(head=lambda: 'c0ffee')
        pipeline.ports = SimpleNamespace(SceneRepo=SimpleNamespace(open=lambda path: repo), evidence_identity=lambda *a, **k: 'id',
                                         ProjectStore=lambda path: path, read_plan=lambda store, plan_id: dict(steps=[]),
                                         Goal=SimpleNamespace(parse=lambda goal: SimpleNamespace(to_dict=lambda: goal)),
                                         command_class=lambda kind, command: 'control')
        stage = SimpleNamespace(check=lambda: None, command=AsyncMock(), reason=None, blocked=None,
                                caps=dict(tokens=100), usage=lambda: dict(wall_s=0., tokens=0, turns=0))
        report = dict(diagnostic_errors={}, mode='replay', from_trial=1, first_command=0, requested_command=3, kept_command=3, kept_step=40, skipped_queries=0,
                      episode_ended=False, plan_steps=[], not_held=[], diverged=None, mismatched=[], mismatched_count=0,
                      max_object_position_m=0., max_object_rotation_rad=0., object_drift={}, exceeded=None, replay_s=.1)
        prompts, extras, replays = [], [], []

        async def rollout(task, trial_prompt, before_prompt=None, **kwargs):
            prompts.append(trial_prompt('r'))
            extras.append(None if before_prompt is None else await before_prompt())
            n = len(prompts)
            outcome = self.root / f'episode-{n}-outcome.json'
            outcome.write_text('{}')
            (self.root / f'episode-{n}-commands.json').write_text(json.dumps(dict(commands=[{}] * 5)))
            ok = n != 2 or confirmation_succeeds
            result = (dict(state='error', reason=trial_error) if trial_error and n == 1 else
                       dict(state='succeeded' if ok else 'failed', reason='goal' if ok else 'confirmation replay ended'))
            if (replay_error or restore_drop) and n == 1:result = editor.startup.episode.outcome
            if worker_exit and n == 1:  # the worker died: no samples (policy_agent/rollout.recon_rollout)
                return dict(outcome=result, outcome_path=str(outcome), task_path=str(outcome), worker_exit=worker_exit,
                            score=0., gap=1.)
            return dict(outcome=result,
                        outcome_path=str(outcome), task_path=str(outcome), samples_path='s.npz', score=1., gap=0.)

        class Finalize(Exception):
            pass

        async def handoff(session, text, path, fields=()):
            self.handoff = text
            raise Finalize(text)

        async def replay(bridge, prepared, **kwargs):
            replays.append(prepared)
            if replay_error:raise replay_error
            return dict(report, not_held=list(not_held)) if len(replays) == 1 else dict(report, diverged=diverged)
        reloader = SimpleNamespace(reload=AsyncMock(return_value=dict(status='RELOADED')))
        editor = SimpleNamespace(lease_ready=asyncio.Event(), ready=AsyncMock(), rollout=rollout, handoff=handoff,
                                 startup=SimpleNamespace(reloader=reloader, episode=SimpleNamespace(active=False, sample=None,
                                     resume=AsyncMock(side_effect=ValueError('identity changed')), replay_evidence=AsyncMock(), limit_replay=AsyncMock())),
                                 service=SimpleNamespace(tools=SimpleNamespace(bridge='bridge')))
        if restore_drop:
            stage.infra_retries = 0
            editor.startup.episode.resume.side_effect = [ConnectionError('lost paired restore'), ValueError('identity changed')]
        if replay_error or restore_drop:
            episode = editor.startup.episode
            episode.active, episode.coord, episode.usage = True, lambda: {'step': 10}, lambda: {}
            async def finish(state, reason, coord, usage):
                episode.active = False
                episode.outcome = dict(state=state, reason=reason, coord=coord, usage=usage)
            episode.finish = finish
        prepared = dict(from_trial=1, first=0, at_command=3, commands=[{}] * 4, source='trial-0000.json', samples_path='s.npz',
                        held={}, checkpoint=dict(path='saved.npz', step=40))
        task = dict(scene_sha256=digest(scene / 'scene.json'), budgets={})
        start = dict(from_trial=1, at_command=3)
        with patch.object(pipeline.agent, 'trial_refusal', return_value=[]), patch.object(driver_trial, 'task', return_value=task), \
                patch.object(segments, 'prepare', return_value=prepared, side_effect=refusal), patch.object(segments, 'replay', replay), \
                patch('ars.agent_workflows_verified.driver.trial.read_samples', return_value=[dict(step=0, time_s=0.)]), \
                patch.object(driver_trial, 'diagnose'), patch.object(driver_trial, 'plan_steps'), \
                patch('ars.agent_workflows_verified.driver.diagnostics.task_objects', return_value={}), \
                patch('ars.agent_workflows_verified.driver.trial.log_trial'), self.assertRaises(Finalize):
            asyncio.run(driver_trial.agent_trials(pipeline, stage, editor, 1, workspace, scene, self.root / 'store', dict(plan_id='p', start=start)))
        self.reloads = reloader.reload.call_args_list
        records = [json.loads(path.read_text()) for path in sorted(workspace.glob('trial-*.json'))]
        candidates = [json.loads(path.read_text()) for path in sorted(workspace.glob('candidate-[0-9][0-9][0-9][0-9].json'))]
        return prompts, extras, replays, records, candidates

    def test_segment_trial_success_is_confirmed_by_a_driver_only_replay(self):
        prompts, extras, replays, records, candidates = self.segment_loop(confirmation_succeeds=True)
        self.assertEqual(len(prompts), 2)
        self.assertIn('The driver replayed trial 1 commands 0..3 (requested 0..3)', extras[0])
        self.assertIsNone(extras[1])  # the confirmation replay sends the agent no prompt
        self.assertEqual(len(replays[1]['commands']), 5)  # the whole chain of trial 1
        self.assertEqual((replays[1]['from_trial'], replays[1]['at_command']), (1, 4))
        self.assertEqual(candidates[0]['start'], dict(from_trial=1, at_command=3))
        self.assertEqual((candidates[1].get('start'), candidates[1]['confirms_trial']), (None, 1))
        self.assertEqual(records[0]['segment']['kept_command'], 3)
        self.assertEqual(records[1]['confirmation']['of_trial'], 1)
        self.assertIn('plateau', records[0])
        self.assertNotIn('plateau', records[1])  # the driver's replay is no agent attempt
        self.assertNotIn('good prefix', extras[0])

    def test_prefix_whose_held_step_does_not_hold_again_hands_over_to_the_agent(self):
        prompts, extras, replays, records, candidates = self.segment_loop(confirmation_succeeds=True, not_held=['lever'])
        self.assertIn('Not a good prefix: plan steps lever held before the boundary in trial 1 but not in this replay. ', extras[0])
        self.assertTrue(extras[0].endswith('Continue the trial from this state; the F1 evaluator has run since step 0. '))
        self.assertEqual(records[0]['segment']['not_held'], ['lever'])

    def test_confirmation_that_succeeds_passes_however_it_differs_from_the_record(self):
        diverged = dict(rule='goal band', command=40, name='robot_motion', step=900,
                        detail='Goal leaf goal.0 (surface_clean desk, band <= 0.18) fails in the source and not in the replay')
        prompts, extras, replays, records, candidates = self.segment_loop(confirmation_succeeds=True, diverged=diverged)
        self.assertEqual(len(prompts), 2)  # no third trial: the finalize handoff follows
        self.assertEqual((records[1]['outcome']['state'], records[1]['confirmation']['diverged']), ('succeeded', diverged))

    def test_failed_confirmation_makes_the_next_trial_a_full_cold_start(self):
        prompts, extras, replays, records, candidates = self.segment_loop(confirmation_succeeds=False)
        self.assertEqual(len(prompts), 3)
        self.assertNotIn('confirmation replay', prompts[1])
        self.assertIn("The driver's confirmation replay of trial 1", prompts[2])
        self.assertIn('did not reproduce the success (confirmation replay ended)', prompts[2])
        self.assertEqual(extras, [extras[0], None, None])
        self.assertEqual(len(replays), 2)  # trial 3 replays nothing
        self.assertIsNone(records[1]['confirmation']['diverged'])  # the replay agreed with the record and still failed
        self.assertEqual(candidates[2]['start'], 'cold')
        self.assertEqual([('segment' in r, 'confirmation' in r) for r in records], [(True, False), (False, True), (False, False)])

    def test_refused_prefix_requires_a_new_handoff_before_rollout(self):
        result = self.segment_loop(True, refusal=ValueError('the task Goal changed'))
        self.assertEqual(result, ([], [], [], [], []))
        self.assertIn('trial start refused: the task Goal changed', self.handoff)
        self.assertIn('"start":"cold"', self.handoff)

    def test_prefix_trial_error_goes_back_to_the_agent(self):
        error = 'ValueError: new worker/generation requires evaluator reset'
        prompts, extras, replays, records, candidates = self.segment_loop(confirmation_succeeds=True, trial_error=error)
        self.assertEqual(len(prompts), 1)  # no driver retry
        self.assertEqual(records[0]['framework_error'], 'feasibility trial: '+error)
        self.assertIn(f'ended in a framework error ({error}); the error is ours', self.handoff)
        bugs = [json.loads(line) for line in (self.root/'run'/'framework-bugs.jsonl').read_text().splitlines()]
        self.assertEqual([(b['kind'], b['trial']) for b in bugs], [('segment trial', 1)])

    def test_restore_disconnect_reconnects_and_retries_same_agent_trial(self):
        with patch('ars.agent_workflows_verified.driver.stage.INFRA_DELAYS', [0]):
            _, extras, _, records, candidates = self.segment_loop(True, restore_drop=True)
        self.assertIsNone(extras[0])
        self.assertNotIn('reuse', self.reloads[1].kwargs)
        self.assertEqual([row['outcome']['state'] for row in records], ['succeeded', 'succeeded'])
        self.assertEqual([row.get('confirms_trial') for row in candidates], [None, 1])
        diagnostics = (self.root/'run'/'framework-bugs.jsonl').read_text().splitlines()
        restores = [d for d in map(json.loads, diagnostics) if d['kind'] == 'checkpoint restore']
        self.assertEqual([(d['trial'], d['reason']) for d in restores], [(1, 'lost paired restore')])

    def test_prefix_diagnostic_error_reaches_revision_handoff(self):
        _, extras, _, records, _ = self.segment_loop(False, replay_error=ValueError('missing operand'))
        self.assertEqual(extras, [None])
        self.assertEqual(records[0]['outcome']['state'], 'error')
        self.assertIn('prefix replay: ValueError: missing operand', self.handoff)

    def test_trial_whose_worker_died_goes_back_to_the_agent(self):
        error = 'TimeoutError: timed out; trial end: RuntimeError: worker connection closed; reconnect before retrying'
        died = dict(returncode=3221225477, stderr='worker-0010-stderr.log', ntstatus='0xC0000005')
        prompts, extras, replays, records, candidates = self.segment_loop(True, trial_error=error, worker_exit=died)
        self.assertEqual(len(prompts), 1)  # no driver retry
        self.assertEqual((records[0]['worker_exit'], records[0]['framework_error']), (died, 'feasibility trial: '+error))
        self.assertIn(f'ended in a framework error ({error}); the error is ours', self.handoff)
        self.assertIn('0xC0000005', self.handoff)
        bugs = [json.loads(line) for line in (self.root/'run'/'framework-bugs.jsonl').read_text().splitlines()]
        self.assertEqual([(b['kind'], b['trial'], b['returncode']) for b in bugs], [('worker exit', 1, 3221225477)])

    def test_turn_loop_sends_budget_low_once_per_crossing(self):
        from ars.agent_workflows_verified.driver.editor import Editor
        agent = session.Session('video-human-single')
        low = agent.event('budget-low', used='{"tokens": 85}', caps='{"tokens": 100}', left='{"tokens": 15}')
        # Crossing mid-turn steers the running turn; crossed before the turn rides on the prompt; never twice.
        for before, after, expected in ((10, 85, ['go', low]), (85, 95, ['go\n\n' + low]), (10, 10, ['go'])):
            stage = SimpleNamespace(name='recon', caps=dict(tokens=100), last_usage=dict(tokens=before), budget_low=set())
            editor = Editor(SimpleNamespace(agent=agent), stage, 'scene.json', '.')
            polls = iter(range(100))

            def check(stage=stage, editor=editor, polls=polls):
                n = next(polls)
                if n == 2:
                    stage.last_usage = dict(tokens=after)
                if n == 6:
                    editor.completed.add(1)
            stage.check = check
            sent = []

            async def send(text, session, sent=sent):
                sent.append(text)
            editor.service = SimpleNamespace(send=send)
            editor.lease_ready.set()
            asyncio.run(editor.turn(1, 'go'))
            self.assertEqual(sent, expected)

    def test_bare_video_human_is_refused(self):
        # video-human is only the human2sim base profile; a real2sim profile runs on the same Session layer.
        with self.assertRaisesRegex(ValueError, 'video-human-multi or video-human-single'):
            self.pipeline('profile: video-human')
        pipeline = self.pipeline('profile: video-task')
        self.assertEqual((pipeline.agent.id, pipeline.agent.workflow), ('video-task', 'real2sim'))
        pipeline.save()
        self.assertEqual(json.loads((self.root / 'run/summary.json').read_text(encoding='utf-8'))['agent'], 'video-task')


if __name__ == '__main__':
    unittest.main()
