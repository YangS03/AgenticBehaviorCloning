"""agent_workflows_verified: the package text passes lint, every profile's sessions and events render, and lint catches
each rule on a small fixture package."""
import io
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified import assemble, blocks, profiles
from ars.base.contracts.agent import docs_index

NEED = '<!-- need: contract: the driver reads this file | evidence: pipeline.py:1 -->'


def sample(names):
    """Values for exactly the placeholders a session or event is given (frontmatter `values`)."""
    return {name: f'<{name}>' for name in names}


def temp_dir(test, prefix):
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ.get('ARS_TEST_TMP')))
    test.addCleanup(shutil.rmtree, path, True)
    return path


def front(**fields):
    return '---\n' + ''.join(f'{k}: {v}\n' for k, v in fields.items()) + '---\n'


SESSION = dict(reader='build', mode='resident', stage='build', order=20, variants='all', values='[scene_root]',
               description='The build session opening text.')


class Fixture(unittest.TestCase):
    """A minimal package: one flow with one variant, one session file, one ref, one event."""

    def setUp(self):
        self.root = temp_dir(self, 'verified-lint-')
        (self.root / 'driver').mkdir()
        (self.root / 'driver/trial.py').write_text('', encoding='utf-8')
        self.files = {
            'refs/scene.md': front(name='scene', description='Scene layers and how to fix them.', mode='on_demand',
                                   readers='[build]', stage='build', order=110)
                             + f'# Scene\n\n## Layers\n{NEED}\nFix a problem in its own layer.\n',
            'events/trial-start.md': front(mode='event', reader='build', stage='trial', order=10, flows='[demo]',
                                           variants='all', sent_by='driver/trial.py', values='[run_id]',
                                           description='A trial started with its run id.')
                                     + f'# trial-start\n{NEED}\nTrial {{{{run_id}}}} started.\n',
            'flows/demo/FLOW.md': front(reader='build', mode='resident', stage='build', order=10, variants='[one]',
                                        readers='[build]', description='The demo flow main logic.')
                                  + f'# Demo flow\n{NEED}\nThe goal.\n\n## Rules\n{NEED}\nRead [layers](refs/scene.md#layers).\n',
            'flows/demo/sessions/build.md': front(**SESSION) + f'# build\n{NEED}\nScene at {{{{scene_root}}}}.\n',
        }
        self.write()

    def write(self):
        for name, text in self.files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding='utf-8')

    def lint(self):
        self.rows = []
        return blocks.lint(self.root, checkout=self.root, tools={'ars_scene_commit'}, rubric={'HUM-14'},
                           features={'replay'}, rows=self.rows)

    def assertFlags(self, fragment):
        found = self.lint()
        self.assertTrue(any(fragment in p for p in found), found)

    def test_clean(self):
        self.assertEqual(self.lint(), [])

    def test_manifest_is_derived_from_the_frontmatter(self):
        self.files['flows/demo/sessions/extra.md'] = front(**dict(SESSION, order=30, variants='[one]')) + f'# extra\n{NEED}\nMore.\n'
        self.write()
        self.assertEqual(blocks.manifest('demo', 'one', self.root), {
            'schema': 'ars.agent-flow.v1', 'flow': 'demo', 'variant': 'one',
            'sessions': {'build': {'resident': ['flows/demo/FLOW.md', 'flows/demo/sessions/build.md',
                                                'flows/demo/sessions/extra.md'],
                                   'docs': ['flows/demo/FLOW.md', 'refs/scene.md']}},
            'events': ['trial-start']})
        self.assertEqual(blocks.render('flows/demo/sessions/build.md', root=self.root), 'Scene at {{scene_root}}.\n')
        with self.assertRaisesRegex(ValueError, 'no variant demo/two'):
            blocks.manifest('demo', 'two', self.root)

    def test_shared_parts_join_only_sessions_with_an_entry_file(self):
        """A session exists when a file names it as its only reader (its entry); a shared part (several readers) joins
        the sessions that exist in the variant, and lint flags a shared reader with no entry anywhere."""
        self.files['flows/demo/FLOW.md'] = self.files['flows/demo/FLOW.md'].replace('variants: [one]', 'variants: [one, two]')
        self.files['flows/demo/sessions/solo.md'] = front(**dict(SESSION, reader='solo', order=10, variants='[one]', values='[]')) \
            + f'# solo\n{NEED}\nSolo role.\n'
        self.files['flows/demo/sessions/pair.md'] = front(**dict(SESSION, reader='pair', order=10, variants='[two]', values='[]')) \
            + f'# pair\n{NEED}\nPair role.\n'
        self.files['flows/demo/sessions/line.md'] = front(**dict(SESSION, reader='[solo, pair]', values='[]')) \
            + f'# line\n{NEED}\nShared.\n'
        self.write()
        self.assertEqual(self.lint(), [])
        for variant, role in (('one', 'solo'), ('two', 'pair')):
            sessions = blocks.manifest('demo', variant, self.root)['sessions']
            self.assertEqual(sorted(sessions), sorted(['build', role]))
            self.assertEqual(sessions[role]['resident'], [f'flows/demo/sessions/{role}.md', 'flows/demo/sessions/line.md'])
        self.files['flows/demo/sessions/line.md'] = self.files['flows/demo/sessions/line.md'].replace('[solo, pair]', '[solo, pair, trio]')
        self.write()
        self.assertFlags("line.md: reader ['trio'] has no entry file")

    def test_frontmatter_schema(self):
        self.files['refs/scene.md'] = self.files['refs/scene.md'].replace('mode: on_demand', 'mode: resident').replace(
            'stage: build', 'stage: later\ncolour: red')
        self.files['flows/demo/sessions/build.md'] = self.files['flows/demo/sessions/build.md'].replace(
            'variants: all', 'variants: [two]').replace('order: 20', 'order: soon')
        self.files['events/trial-start.md'] = self.files['events/trial-start.md'].replace('driver/trial.py', 'driver/none.py')
        self.files['refs/plain.md'] = f'# Plain\n\n## A\n{NEED}\nText.\n'
        self.files['flows/demo/notes.md'] = f'# Notes\n{NEED}\nText.\n'
        self.write()
        for fragment in ("refs/scene.md: mode 'resident': a ref file is 'on_demand'", "refs/scene.md: stage 'later'",
                         "refs/scene.md: frontmatter has unknown fields ['colour']",
                         "build.md: variants ['two'] are not variants of ['demo']", "build.md: order 'soon'",
                         "sent_by 'driver/none.py'", 'refs/plain.md: no frontmatter', 'flows/demo/notes.md: not a kind'):
            self.assertFlags(fragment)

    def test_frontmatter_counts_toward_no_budget(self):
        self.files['refs/scene.md'] = self.files['refs/scene.md'].replace(
            'description: Scene layers and how to fix them.', 'description: ' + 'd' * 150) + 'x' * (6 * 1024 - 120) + '\n'
        self.write()
        self.assertEqual(self.lint(), [])
        self.assertNotIn('description', blocks.render('refs/scene.md', None, self.root))

    def test_render_strips_needs_and_resolves_features(self):
        self.files['refs/scene.md'] += f'\n## Replay <!-- replay -->\n{NEED}\nOnly replay.\n\n## Both\n{NEED}\nalpha\nzeta <!-- !replay -->\n'
        self.write()
        on = blocks.render('refs/scene.md', lambda f: True, self.root)
        off = blocks.render('refs/scene.md', lambda f: False, self.root)
        self.assertNotIn('need:', on + off)
        self.assertIn('## Replay\n', on)
        self.assertNotIn('Replay', off)
        self.assertIn('alpha\n', on)
        self.assertNotIn('zeta', on)
        self.assertIn('zeta\n', off)
        self.assertEqual(blocks.render('events/trial-start.md', root=self.root), 'Trial {{run_id}} started.\n')

    def test_missing_need(self):
        self.files['refs/scene.md'] += '\n## Extra\nNo need here.\n'
        self.write()
        self.assertFlags('## Extra: no need comment')

    def test_bad_need_type(self):
        self.files['refs/scene.md'] += '\n## Extra\n<!-- need: internals: how the renderer works inside -->\nText.\n'
        self.write()
        self.assertFlags("need type 'internals'")

    def test_preamble_needs_a_need(self):
        self.files['flows/demo/FLOW.md'] = self.files['flows/demo/FLOW.md'].replace(NEED + '\nThe goal.', 'The goal.', 1)
        self.write()
        self.assertFlags('preamble: no need comment')

    def test_need_needs_evidence(self):
        self.files['refs/scene.md'] += '\n## Extra\n<!-- need: goal: the agent places objects with it -->\nText.\n'
        self.write()
        self.assertFlags('need has no `| evidence: ...`')

    def test_budgets_count_every_tagged_line(self):
        self.files['refs/scene.md'] += f'\n## Big <!-- !replay -->\n{NEED}\n' + 'x' * 6700 + '\n'
        self.write()
        self.assertEqual(self.lint(), [])
        row = next(r for r in self.rows if r['name'] == 'refs/scene.md')
        self.assertGreater(row['size'], row['cap'])

    def test_standalone_comment_is_not_a_tag(self):
        self.files['refs/scene.md'] += '<!-- reviewer note -->\n'
        self.write()
        self.assertEqual(self.lint(), [])
        self.assertIn('<!-- reviewer note -->', blocks.render('refs/scene.md', lambda f: False, self.root))

    def test_file_for_other_features_renders_empty(self):
        tree = front(name='tree', description='Only for replay profiles.', mode='on_demand', readers='[build]',
                     stage='build', order=120)
        self.files['refs/tree.md'] = tree + f'# Tree <!-- replay -->\n\n## A\n{NEED}\nText.\n'
        self.files['refs/gated.md'] = tree.replace('name: tree', 'name: gated')[:-4] + 'features: [replay]\n---\n' \
            + f'# Gated\n\n## A\n{NEED}\nText.\n'
        self.write()
        self.assertEqual(self.lint(), [])
        for name in ('refs/tree.md', 'refs/gated.md'):
            self.assertEqual(blocks.render(name, lambda f: False, self.root), '')
            self.assertIn('Text.', blocks.render(name, lambda f: True, self.root))

    def test_placeholders_in_a_doc_need_every_session_value(self):
        self.files['flows/demo/sessions/worker.md'] = front(**dict(SESSION, reader='worker', values='[scene_root, ars_root]')) \
            + f'# worker\n{NEED}\nWorker.\n'
        self.files['refs/scene.md'] = self.files['refs/scene.md'].replace('readers: [build]', 'readers: [build, worker]')
        self.files['refs/scene.md'] += 'Scene {{scene_root}}, inputs {{inputs_dir}}, checkout {{ars_root}}.\n'
        self.write()
        found = self.lint()
        self.assertIn("refs/scene.md ## Layers: placeholders ['ars_root', 'inputs_dir'] have no value there", found)
        self.assertFalse(any('is not a registered agent tool' in p for p in found), found)

    def test_nested_orphans_and_profiles(self):
        self.files['refs/sub/x.md'] = f'# X\n\n## A\n{NEED}\nText.\n'
        self.files['refs/y.md'] = front(name='y', description='Read by no session at all.', mode='on_demand',
                                        readers='[nobody]', stage='build', order=1) + f'# Y\n\n## A\n{NEED}\nText.\n'
        (self.root / 'profiles').mkdir()
        (self.root / 'profiles/p.json').write_text(json.dumps(dict(id='p', flow='demo', variant='two', base='p',
                                                                   features={'wings': True}, behaviour_scripts=False,
                                                                   **dict.fromkeys(profiles.RUN))))
        self.write()
        self.assertFlags('refs/sub/x.md: not a kind of agent text')
        self.assertFlags('refs/y.md: no variant uses it')
        self.assertFlags('profiles/p.json: no variant demo/two')
        self.assertFlags("profiles/p.json: unknown features ['wings']")

    def test_budgets(self):
        self.files['refs/scene.md'] += f'\n## Big\n{NEED}\n' + 'x' * 6700 + '\n'
        self.files['events/trial-start.md'] += 'y' * 1600 + '\n'
        self.files['flows/demo/sessions/build.md'] += 'z' * 12400 + '\n'
        self.files['refs/scene.md'] = self.files['refs/scene.md'].replace('Scene layers and how to fix them.', 'd' * 201)
        self.write()
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.lint(), [])
        self.assertIn('WARNING refs/scene.md description: 201 chars, cap 200, overrun 1', err.getvalue())
        over = [r['name'] for r in self.rows if r['overrun']]
        self.assertIn('refs/scene.md', over)
        self.assertIn('events/trial-start.md', over)
        self.assertTrue(any('session build resident' in name for name in over))

    def test_file_count_per_kind_and_flow_bytes(self):
        for i in range(6):
            self.files[f'refs/r{i}.md'] = front(name=f'r{i}', description='One more reference doc.', mode='on_demand',
                                                readers='[build]', stage='build', order=200 + i) \
                + f'# R{i}\n\n## A\n{NEED}\n' + 'r' * 6000 + '\n'
        for i in range(10):
            self.files[f'flows/demo/sessions/s{i}.md'] = front(**dict(SESSION, reader=f's{i}')) \
                + f'# s{i}\n{NEED}\n' + 's' * 1000 + '\n'
        self.write()
        found = self.lint()
        self.assertIn('ref files: 7, over 6', found)
        self.assertIn('session files of demo: 11, over 10', found)
        row = next(r for r in self.rows if r['name'] == 'flow demo')
        self.assertGreater(row['overrun'], 0)
        self.assertEqual(row['overrun'], row['size'] - 40960)

    def test_unresolved_links_and_entries(self):
        self.files['flows/demo/FLOW.md'] += f'\n## More\n{NEED}\nSee [x](refs/scene.md#nope) and [y](<ARS>/missing.md).\n'
        self.files['flows/demo/sessions/build.md'] += 'Read [none](refs/none.md).\n'
        self.write()
        self.assertFlags('refs/scene.md has no section #nope')
        self.assertFlags('link <ARS>/missing.md is not in the checkout')
        self.assertFlags('refs/none.md is not a package text file')

    def test_task_words_only_in_shared_files(self):
        (self.root / 'task-words.txt').write_text('# words\nsink\n', encoding='utf-8')
        self.files['flows/demo/FLOW.md'] += f'\n## Example\n{NEED}\nA sink example is fine here.\n'
        self.write()
        self.assertEqual(self.lint(), [])
        self.files['refs/scene.md'] += 'Put the sinks on the wall.\n'
        self.write()
        self.assertFlags("task word 'sink' in a shared file")

    def test_tool_names_and_rubric_ids(self):
        self.files['refs/scene.md'] += 'Call `ars_scene_commit`, then `ars_scene_teleport`; see HUM-14 and HUM-99.\n'
        self.write()
        found = self.lint()
        self.assertIn('refs/scene.md: ars_scene_teleport is not a registered agent tool', found)
        self.assertIn('refs/scene.md: HUM-99 is not a rubric item', found)
        self.assertFalse(any('ars_scene_commit' in p or 'HUM-14 ' in p for p in found), found)

    def test_feature_tags(self):
        self.files['refs/scene.md'] += 'a <!-- replay -->\nb <!-- replay -->\nc <!-- !replay -->\nd <!-- replay -->\ne <!-- wings -->\n'
        self.write()
        self.assertFlags('## Layers: 5 feature-tagged lines')
        self.assertFlags("unknown feature ['wings']")

    def test_placeholders(self):
        self.files['events/trial-start.md'] += 'And {{scene_root}}.\n'
        self.files['flows/demo/sessions/build.md'] += 'Also {{run_id}}.\n'
        self.files['flows/demo/FLOW.md'] += 'Root {{scene_root}}, run {{run_id}}.\n'
        self.write()
        self.assertFlags("events/trial-start.md preamble: placeholders ['scene_root'] have no value there")
        self.assertFlags("flows/demo/sessions/build.md preamble: placeholders ['run_id'] have no value there")
        self.assertFlags("flows/demo/FLOW.md ## Rules: placeholders ['run_id'] have no value there")

    def test_orphans_and_versioned_names(self):
        self.files['refs/look-v2.md'] = front(name='look-v2', description='A versioned look doc.', mode='on_demand',
                                              readers='[nobody]', stage='build', order=1) + f'# Look\n\n## A\n{NEED}\nText.\n'
        self.write()
        self.assertFlags('refs/look-v2.md: versioned file name')
        self.assertFlags('refs/look-v2.md: no variant uses it')

    def test_usage_credits_the_file_of_a_section_read(self):
        runs = []
        for i, read in enumerate((['refs/scene.md#layers'], [])):
            run = temp_dir(self, 'verified-usage-')
            assemble.write_bundle(run / 'bundle.json', 'build', dict(docs=[dict(name='refs/scene.md'), dict(name='flows/demo/FLOW.md')]))
            (run / 'agent').mkdir()
            row = dict(tool='ars_docs_read', receipts=[{'docs_read': [{'name': n, 'bytes': 1} for n in read]}])
            (run / 'agent/tools.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
            runs.append(run)
        self.assertEqual(blocks.usage(runs), {'refs/scene.md': 1, 'flows/demo/FLOW.md': 0})


class Package(unittest.TestCase):
    """The real package text."""

    def test_rubric_data_matches_the_rubric_loader(self):
        """blocks reads the rubric files without importing agent_workflows (no directory cycle); same answers."""
        from ars.agent_workflows_verified.rubric.loader import RUBRIC_DIR, Rubric
        rubric = Rubric()
        self.assertEqual(blocks.RUBRIC_DIR.resolve(), RUBRIC_DIR.resolve())
        self.assertEqual(blocks.rubric_ids(), set(rubric.by_id))
        self.assertEqual(blocks.feature_defaults(), {f: rubric.feature({}, f) for f in rubric.selectors['features']})
        self.assertEqual(blocks.checkout_root().resolve(), Path(__file__).resolve().parents[2])
        profiles = temp_dir(self, 'verified-profiles-')
        data = json.loads((assemble.PROFILES / 'video-human-single.json').read_text(encoding='utf-8'))
        for features in (dict(data['features'], wings=True), dict(data['features'], replay='yes')):
            (profiles / 'video-human-single.json').write_text(json.dumps(dict(data, features=features)), encoding='utf-8')
            with mock.patch.object(assemble, 'PROFILES', profiles),                     self.assertRaisesRegex(ValueError, 'features must be booleans'):
                assemble.load('video-human-single')

    def test_lint_clean(self):
        self.assertEqual(blocks.lint(), [])

    def test_registered_tools_read_from_source_match_the_registry(self):
        from ars.front.agent_terminal.tools.core import TOOLS
        self.assertEqual(blocks.registered_tools(), set(TOOLS))

    def test_profiles_load(self):
        from ars.agent_workflows_verified.driver.base import base_profile as recon_profile
        for profile_id in assemble.profile_ids():
            profile = assemble.load(profile_id)
            recon = recon_profile(profile.base)
            self.assertEqual(recon['workflow'], profile.flow, profile_id)

    def test_every_session_and_event_renders(self):
        for profile_id in assemble.profile_ids():
            profile = assemble.load(profile_id)
            for name in profile.manifest['sessions']:
                docs = temp_dir(self, 'verified-docs-') / 'agent'
                bundle = assemble.session(profile_id, name, sample(blocks.session_values(profile.flow, name)), docs=docs)
                self.assertNotIn('<!-- need', bundle.text, (profile_id, name))
                self.assertNotIn('{{', bundle.text, (profile_id, name))
                self.assertEqual(sorted(docs_index.indexed(docs)), sorted(bundle.docs), (profile_id, name))
                record = json.loads((docs.parent / 'bundle.json').read_text(encoding='utf-8'))['sessions'][name]
                self.assertEqual(record['resident_bytes'], blocks.size(bundle.text))
                self.assertEqual([b['block'] for b in record['resident']], profile.manifest['sessions'][name]['resident'])
                described = docs_index.descriptions(docs)
                self.assertEqual({n for n in bundle.docs if n != assemble.TOOL_DOC}, set(described), (profile_id, name))
                for doc in bundle.docs.values():
                    self.assertNotIn('<!-- need', doc)
                    self.assertTrue(doc.strip())
                if not profile.feature('knowledge_tree'):
                    self.assertNotIn('refs/knowledge.md', bundle.docs, (profile_id, name))
            for name in profile.manifest.get('events', ()):
                text = assemble.event(profile_id, name, sample(blocks.event_values()[name]))
                self.assertTrue(text.strip(), (profile_id, name))
                self.assertNotIn('{{', text, (profile_id, name))
            with self.assertRaises(ValueError):
                assemble.event(profile_id, 'guides-unread', {})

    def test_index_is_current(self):
        """INDEX.md is what `blocks map` writes now (run it after a text change)."""
        self.assertEqual((blocks.ROOT / blocks.INDEX).read_text(encoding='utf-8'), blocks.index_text())

    def test_show_prints_the_agent_text(self):
        values = {v: '{{%s}}' % v for v in blocks.session_values('human2sim', 'build')}
        self.assertEqual(blocks.show('video-human-single', 'build'), assemble.session('video-human-single', 'build', values).text)
        self.assertIn('{{used}}', blocks.show('video-human-single', 'budget-low'))
        self.assertIn('Task: {{task_text}}', blocks.show('teacher_student/default', 'teacher'))
        with self.assertRaisesRegex(ValueError, 'no session or event'):
            blocks.show('video-human-single', 'delegation')

    def test_teacher_sessions_render(self):
        for name in ('teacher', 'teacher-alone'):
            text = assemble.flow_session('teacher_student', 'default', name, dict(task_text='Stack the cubes.', attempts=8)).text
            self.assertIn('Stack the cubes.', text)
            self.assertNotIn('<!-- need', text)


if __name__ == '__main__':
    unittest.main()
