"""Video-labelling pipeline (agent_workflows_verified/flows/knowledge_growth/video): schemas, QC, frame sampling, annotation adapters and
the prompt templates, without models, video files or the frame host."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ars.agent_workflows_verified.flows.knowledge_growth.video import adapters, frames, ledger, pipeline, qc, schema, transport


def _analysis(**over):
    A = dict(schema='ars.video-analysis.v2', status='final', skip_reason='',
             clip=dict(id='c', duration_s=20.0, view='egocentric', setting='kitchen', skill_level='casual'),
             scene=dict(objects=[dict(id='o1', name='kettle', structural_class='free rigid', parts=[], initial_state='')],
                        environment=[]),
             hierarchy=dict(activity='making tea', tasks=[dict(id='T1', label='pour water', t=[0, 20], purpose='', steps=[
                 dict(id='T1.S1', label='lift the vessel', t=[1, 8], purpose='', why_this_way='', alternatives_not_taken=[],
                      sub_actions=[dict(id='T1.S1.A1', label='grip handle', t=[1, 3], purpose='', micro=[])])])]),
             role_timeline=[], contacts=[], env_contacts=[], state_changes=[], gaze=[], errors_corrections=[],
             constraints=[], cannot_judge=[], annotation_comparison=[], frames_used=[],
             cards=[dict(id='K1', title='tilt before pouring', example='用水壶倒水', statement='a handled vessel is tilted about its rim',
                         depends_on='', mechanism='', applies_when='', branch=2, proposed_parent='2.1', level='step',
                         evidence=[dict(t=[2, 4], what='the hand tilts the vessel')])],
             session_decision=dict(next='fresh', reason=''))
    A.update(over)
    return A


class LabelTests(unittest.TestCase):
    def test_write_and_lookup_clip(self):
        from ars.agent_workflows_verified.knowledge import store
        from ars.agent_workflows_verified.flows.knowledge_growth.video import labels
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            root, folder = Path(tmp), Path(tmp) / 'labels'
            (root / 'schema.json').write_text(json.dumps(dict(schema=store.SCHEMA)))
            store.write_tree(root, [dict(id='1', parent='', refs=[dict(source='vid-c', kind='video', locator='2-4')])])
            candidate = dict(source='test', episode_index=0, origin=90, duration_s=45)
            window = dict(video='/film.mp4', origin=100, duration_s=20, annotation='pour')
            row = labels.record('c', candidate, window, {'decision': 'keep'}, _analysis(), 'run', 'sha', 'final')
            labels.write(folder, [row])
            links = labels.assignments([dict(id='r1C1', cards=['c:K1'], written=['2'], refined=['3'])])
            labels.write(folder, links=links)
            labels.write(folder, [row], links)
            got, = labels.lookup(root, folder, video='/film.mp4', episode=0)
            self.assertEqual([got], labels.lookup(root, folder, source='vid-c'))
            self.assertEqual(labels.lookup(root, folder, video='/film.mp4', episode=1), [])
            self.assertEqual((got['window_s'], got['episode_range_s']), ([100, 120], [90, 135]))
            self.assertEqual((got['analysis'], got['clusters']), (_analysis(), links['vid-c']))
            self.assertEqual((got['node_ids'], [n['id'] for n in got['cited_nodes']]), (['2', '3'], ['1']))
            self.assertEqual(len(store.read_shard(folder / 'index.jsonl')), 2)


class SchemaTests(unittest.TestCase):
    def test_every_object_is_strict(self):
        def walk(s, where):
            if s.get('type') == 'object':
                self.assertFalse(s['additionalProperties'], where)
                self.assertEqual(sorted(s['required']), sorted(s['properties']), where)
                for k, v in s['properties'].items():
                    walk(v, f'{where}.{k}')
            elif s.get('type') == 'array':
                walk(s['items'], where + '[]')
        for name, f in schema.ALL.items():
            walk(f(), name)

    def test_write(self):
        with tempfile.TemporaryDirectory() as d:
            paths = schema.write(d)
            self.assertEqual(set(paths), set(schema.ALL))
            self.assertEqual(json.loads(paths['analysis'].read_text())['properties']['schema']['enum'],
                             ['ars.video-analysis.v2'])


class QcTests(unittest.TestCase):
    def test_clean_reply_passes(self):
        r = qc.check(_analysis(), 20.0)
        self.assertEqual(r['errors'], [])
        self.assertEqual(r['counts'], dict(tasks=1, steps=1, sub_actions=1, micro=0))

    def test_time_and_card_errors(self):
        A = _analysis()
        A['hierarchy']['tasks'][0]['steps'][0]['t'] = [9, 30]
        A['cards'][0]['statement'] = 'tilt by 30 degrees'
        A['cards'][0]['proposed_parent'] = 'branch two'
        errors = ' | '.join(qc.check(A, 20.0)['errors'])
        for part in ('outside the clip', 'digits in the card text', 'proposed_parent must be a tree id'):
            self.assertIn(part, errors)

    def test_object_names_and_restatement_are_warnings(self):
        A = _analysis()
        A['cards'][0]['statement'] = 'a kettle is tilted about its rim'
        ann = '1.0-8.0 lift the vessel\n1.0-3.0 grip handle\n0.0-20.0 pour water'
        r = qc.check(A, 20.0, ann)
        self.assertEqual(r['errors'], [])
        self.assertTrue(any('object names' in w for w in r['warnings']))
        self.assertTrue(any(w.startswith('RESTATE') for w in r['warnings']))
        self.assertEqual(r['restatement']['label_restate'], 1.0)

    def test_skipped_needs_reason(self):
        self.assertIn('a skipped clip needs skip_reason', qc.check(_analysis(status='skipped', cards=[]), 20.0)['errors'])


class FramesTests(unittest.TestCase):
    def test_plan_interval_and_thinning(self):
        self.assertEqual(frames.plan(0, 2, 0.5, 48), [0.0, 0.5, 1.0, 1.5, 2.0])
        t = frames.plan(0, 60, 0.1, 48)
        self.assertEqual((len(t), t[0], t[-1]), (48, 0.0, 60.0))

    def test_layout_fits_the_sheet(self):
        cols, rows = frames.layout(100, 256, 144)
        self.assertLessEqual(cols * 256, frames.MAX_SIDE)
        self.assertLessEqual(rows * 144, frames.MAX_SIDE)


class AdapterTests(unittest.TestCase):
    def test_full_annotation_from_parquet_to_tool(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from ars.agent_workflows_verified.flows.knowledge_growth.video import tools

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'dataset'
            folder.mkdir()
            video = folder / 'videos--demo.mp4'
            video.touch()
            os.utime(video, (1, 1))
            caption = 'detailed motion ' * 600 + 'last movement'
            note = 'context ' * 40 + 'last detail'
            pq.write_table(pa.Table.from_pylist([
                dict(file='demo', start_s=4, end_s=8, caption=caption),
                dict(file='another-demo', start_s=3, end_s=9, caption='unrelated'),
            ]), folder / 'actions.parquet')
            (folder / 'catalog.jsonl').write_text(json.dumps(dict(file=video.name, note=note)))
            with patch.object(adapters, 'duration', return_value=(20, 30, 0)):
                c, = adapters.discover(root, root)
            header = f'file: {video.name}; note: {note}'
            self.assertEqual(c['annotation'], f'{header}\n4.0-8.0 {caption} | file=demo')
            clips = root / 'clips.json'
            clips.write_text(json.dumps({'c': {'annotation': pipeline.clip_annotation(c, [2, 10])}}))
            server = tools.Server(clips, pipeline.HERE / 'config.json', root / 'calls.jsonl')
            content, error = server.call('annotation', {'clip': 'c'})
            self.assertFalse(error)
            self.assertEqual(content[0]['text'], f'{header}\nTimed lines (clip time s):\n2.0-6.0 {caption} | file=demo')

    def test_lerobot_shared_video_episodes(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'dataset'
            meta = folder / 'catalog/mono/meta'
            shard = meta / 'episodes/chunk-000/file-000.parquet'
            shard.parent.mkdir(parents=True)
            (meta / 'info.json').write_text('{"codebase_version":"v3.0"}')
            (folder / 'catalog/README.md').write_text('---\nlicense: cc-by-4.0\n---')
            camera = 'videos/camera'
            video = folder / 'data/mono' / camera / 'chunk-002/file-003.mp4'
            video.parent.mkdir(parents=True)
            video.touch()
            os.utime(video, (1, 1))
            (folder / 'data/frames.parquet').write_bytes(b'frame tables must be skipped')

            def write(path, rows):
                pq.write_table(pa.Table.from_pylist(rows), path)

            write(shard, [{'episode_index': i, camera + '/chunk_index': chunk, camera + '/file_index': 3,
                           camera + '/from_timestamp': 10 * i, camera + '/to_timestamp': 10 * i + 10}
                          for i, chunk in enumerate([2, 2, 4])])
            write(meta.parent / 'catalog.parquet', [dict(episode_index=1, setting='kitchen')])
            write(meta / 'tasks.parquet', [dict(task_index=8, task='prepare tea')])
            caption = 'lift the cup ' * 800 + 'set it down'
            write(meta / 'subtasks.parquet', [dict(subtask_index=7, subtask=caption)])
            write(meta / 'actions.parquet', [dict(episode_index=1, task_index=8, subtask_index=7,
                                                  timestamp_start=3, timestamp_end=7)])
            with patch.object(adapters, 'duration', return_value=(20, 30, 0)):
                first, second = adapters.discover(root, root)
            self.assertEqual(second['licence'], 'cc-by-4.0')
            self.assertNotEqual(first['id'], second['id'])
            with patch.object(frames, 'run', return_value={'frames': [], 'sheets': []}) as sample:
                adapters._sheet_one((second, root, dict(short_s=20, short_tiles=4, short_width=128)))
            self.assertEqual(sample.call_args.args[:4], (str(video), 10, 0, 9.8))
            self.assertEqual([(c['video'], c['origin'], c['duration_s']) for c in (first, second)],
                             [(str(video), 0, 10), (str(video), 10, 10)])
            self.assertNotIn('prepare tea', pipeline.clip_annotation(first, [2, 6]))
            annotation = pipeline.clip_annotation(second, [2, 6])
            self.assertIn('setting: kitchen', annotation)
            self.assertIn('1.0-4.0 prepare tea', annotation)
            self.assertIn(caption, annotation)

    def test_recording_keys(self):
        self.assertEqual(adapters._keys('videos--LATAM_ID_D_10.mp4'), ['videos--LATAM_ID_D_10', 'LATAM_ID_D_10'])
        self.assertIn('demo--episode0', adapters._keys('demo--episode0--cam_head.mp4'))
        self.assertNotIn('cam_head', adapters._keys('demo--episode0--cam_head.mp4'))
        self.assertFalse(adapters._names('videos/LATAM_ID_D_10.mp4', 'LATAM_ID_D_1'))
        self.assertTrue(adapters._names('annotations--01_cooking.ass', '01_cooking'))

    def test_subtitles_and_records(self):
        with tempfile.TemporaryDirectory() as d:
            srt = Path(d) / 'a.srt'
            srt.write_text('1\n00:00:01,500 --> 00:00:03,000\nhello <i>there</i>\n\n2\n00:01:00,000 --> 00:01:02,000\nbye\n')
            self.assertEqual(adapters.subtitles(srt), [(1.5, 3.0, 'hello there'), (60.0, 62.0, 'bye')])
            ass = Path(d) / 'a.ass'
            ass.write_text('[Events]\nDialogue: 0,0:00:02.86,0:00:04.76,Default,,0,0,90,,{\\i1}Taking an egg\n')
            self.assertEqual(adapters.subtitles(ass), [(2.86, 4.76, 'Taking an egg')])
        recs = [dict(segment_start_time='00:01.5', segment_end_time='00:03.0', caption='polish'),
                dict(frame_interval=[30, 60], instruction='fold'), dict(x=1)]
        self.assertEqual(adapters.timed(recs, fps=30), [(1.5, 3.0, 'polish'), (1.0, 2.0, 'fold')])


class PipelineTests(unittest.TestCase):
    def test_covered_from_ledger_and_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger.access(root, [ledger.entry('set/movie', 'set', span, 'K01') for span in ([0, 10], [10, 20])])
            cards = [dict(id='vid-old', title='set: tree', file='set/tree', window_s=[0, 20]),
                     dict(id='vid-legacy-w1', title='set: legacy', url='https://example.org/clip', window_s=[0, 20])]
            (root / 'sources.jsonl').write_text('\n'.join(map(json.dumps, cards)))
            c = dict(id='whole', source='set', video='set/movie', duration_s=20)
            pool = [c, dict(c, id='over', duration_s=40, origin=5, windows=[[14, 24], [4, 14]]),
                    dict(c, id='partial', duration_s=40, windows=[[14, 24], [15, 25]]),
                    dict(c, id='half', duration_s=40, windows=[[15, 25]]),
                    dict(c, id='tree', video='set/tree'), dict(c, id='legacy', video='set/legacy'),
                    dict(c, id='other', video='set/other', windows=[])]
            self.assertEqual(ledger.covered('local', root, root, pool), ['whole', 'over', 'tree', 'legacy'])

    def test_covered_cli_uses_configured_short_clip_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ledger.access(root, [ledger.entry('set/movie', 'set', [2, 6], 'K01')])
            cfg = dict(frame_host='local', derived=d, tree=dict(root=d), clip=dict(min_s=20))
            path = root / 'config.json'
            path.write_text(json.dumps(cfg))
            c = dict(id='short', source='set', video='set/movie', duration_s=20)
            out = subprocess.check_output([sys.executable, '-m', ledger.__name__, 'covered', '--config', str(path)],
                                          input=json.dumps([c, dict(c, id='long', duration_s=21)]), text=True)
            self.assertEqual(json.loads(out), ['short'])

    def test_pick_excludes_final_and_cited_windows_unless_requested(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            entry = ledger.entry('F:/archive/set/nested/v.mp4', 'set', [100, 120], 'round-1', 1)
            self.assertEqual(ledger.access(root, [entry, entry]), 1)
            card = dict(id='vid-previous', title='set: video', file='set/nested/v.mp4', window_s=[140, 160])
            (root / 'sources.jsonl').write_text(json.dumps(card))
            run = pipeline.Run.__new__(pipeline.Run)
            run.window_ledger = lambda: ledger.access(root, tree=root)
            run.cfg = dict(pick=dict(max_recording_s=240), clip=dict(min_s=10, max_s=60))
            run.dir = root
            (root / 'rounds/r01').mkdir(parents=True)
            run.cfg.update(models=dict(select='select'), timeouts=dict(select=1))
            run.m = dict(clips={}, steps=[])
            video = dict(id='long', video='/host/set/nested/v.mp4', source='set', duration_s=80,
                         origin=100, annotation='')
            covered = dict(video, id='covered', duration_s=20)
            other = dict(covered, id='other', video='/host/set/elsewhere/v.mp4')
            tri = dict(long=dict(decision='keep', windows=[dict(t=t) for t in
                                 ([0, 20], [9, 29], [10, 30], [20, 40], [40, 60])]))
            for allow, ids, windows in [(False, ['long', 'other'], [2, 3]),
                                        (True, ['long', 'covered', 'other'], list(range(5)))]:
                run.load_labelled(allow)
                self.assertCountEqual([c['id'] for c in pipeline.pick(run, [video, covered, other], 1)], ids)
                self.assertEqual([k for _, k, _, _ in pipeline._windows(run, {'long': video}, tri)], windows)
                replies = [dict(clip=f'long-w{k}') for k in range(5)]
                with patch.object(run, 'codex', return_value=({}, dict(selected=replies))):
                    chosen = pipeline.select(run, 1, {'long': video}, tri, 5, q={'set': 5})
                self.assertEqual([clip for clip, *_ in chosen], [f'long-w{k}' for k in windows])

    def test_ledger_backfill_portable_and_legacy_finals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            portable, old = root / 'portable', root / 'old'
            portable.mkdir()
            (portable / 'a.json').write_text('{}')
            row = dict(video='source/movie', t=[2, 4], source='source', analysis='a.json', status='final')
            (portable / 'labels.jsonl').write_text('\n'.join(map(json.dumps, [row, dict(row, t=[5, 8], status='failed')])))
            rnd = old / 'rounds/r01'
            rnd.mkdir(parents=True)
            (rnd / 'clips.json').write_text(json.dumps(dict(a=dict(video='/host/source/movie', origin=90, duration_s=4))))
            clips = dict(a=dict(source='source', status='final', round=1, session='w0'), b=dict(status='skipped'))
            (old / 'manifest.json').write_text(json.dumps(dict(schema='ars.video-pipeline-run.v1', clips=clips)))
            for count in (2, 0):
                self.assertEqual(ledger.access(root, ledger.historical([portable, old])), count)
            self.assertCountEqual(ledger.access(root)[1], [('source/movie', 2, 4), ('source/movie', 90, 94)])

    def test_backfill_kgrow_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'labels'
            folder.mkdir()
            rows = [dict(source=f'vid-film-w{i}', file='set/movie', dataset='set', window_s=[20 * i, 20 * i + 20],
                         run='K101', analysis_status=status) for i, status in enumerate(('final', 'skipped', 'final'))]
            for row in rows:
                (folder / (row['source'] + '.json')).write_text(json.dumps(row))
            (folder / 'index.jsonl').write_text('\n'.join(json.dumps({k: row[k] for k in ('source', 'file', 'window_s')})
                                                         for row in rows))
            run = root / 'runs/K101'
            rnd = run / 'rounds/r01'
            rnd.mkdir(parents=True)
            clips = {f'film-w{i}': dict(status='final', round=1, source='set') for i in (0, 3)}
            (run / 'manifest.json').write_text(json.dumps(dict(schema='ars.video-pipeline-run.v1', run='K101', clips=clips)))
            (rnd / 'clips.json').write_text(json.dumps({clip: dict(video='set/movie', origin=start, duration_s=20)
                                                        for clip, start in zip(clips, (0, 60))}))
            cfg = root / 'config.json'
            cfg.write_text(json.dumps(dict(frame_host='local', derived=d)))
            for count in (3, 0):
                out = subprocess.check_output([sys.executable, '-m', ledger.__name__, 'backfill', '--config',
                                               str(cfg), d], text=True)
                self.assertEqual(json.loads(out), count)
            self.assertCountEqual(ledger.access(root)[1], [('set/movie', 0, 20), ('set/movie', 40, 60), ('set/movie', 60, 80)])

    def test_ssh_transport_retries(self):
        def result(rc, err=b''):
            return subprocess.CompletedProcess(['ssh'], rc, stdout=b'data', stderr=err)

        success, drop = result(0), result(255)
        cases = ([drop, result(1, b'kex_exchange_identification: Connection closed'), success],
                 [result(23, b'bad remote argument')], [result(255, b'Connection refused\nars-remote-exit\n')],
                 [drop] * 5)
        for replies in cases:
            with self.subTest(replies=replies), patch.object(subprocess, 'run', side_effect=replies) as call, \
                 patch.object(transport.time, 'sleep') as sleep:
                events = []
                got = transport.ssh('host', 'cmd', lambda **e: events.append(e), data=b'payload', timeout=12)
                self.assertIs(got, replies[-1])
                self.assertEqual(call.call_count, len(replies))
                self.assertEqual([c.kwargs['input'] for c in call.call_args_list], [b'payload'] * len(replies))
                self.assertEqual([e['wait_s'] for e in events], [c.args[0] for c in sleep.call_args_list])
                self.assertEqual(len(events), len(replies) - 1)

    def test_ssh_transport_keepalive_and_timeout(self):
        with patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired(['ssh'], 12)) as call:
            with patch.object(transport.time, 'sleep') as sleep:
                got = transport.ssh('host', 'cat log', lambda **e: None, timeout=12)
        self.assertEqual(call.call_count, 1)  # a command that outran its timeout is not run again
        sleep.assert_not_called()
        self.assertEqual(got.returncode, 255)
        self.assertIn(b'timed out after 12 s', got.stderr)
        argv = call.call_args.args[0]
        self.assertIn('ServerAliveInterval=15', argv)
        self.assertLess(argv.index('ServerAliveInterval=15'), argv.index('host'))

    def test_resume_after_worker_label_failure_at_clip_limit(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.video import labels

        def host_module(module, args, data=None, **kwargs):
            if module == 'labels':
                with patch.object(sys, 'stdin', io.StringIO(data.decode())):
                    labels.main(args)
            return '{}'

        with tempfile.TemporaryDirectory() as d, patch.object(pipeline.Run, 'ssh', return_value='sha'), \
             patch.object(pipeline.Run, 'py', side_effect=host_module):
            folder = Path(d)
            rdir = folder / 'rounds' / 'r01'
            rdir.mkdir(parents=True)
            cfg = json.loads((pipeline.HERE / 'config.json').read_text(encoding='utf-8'))
            cfg['workers']['analysis'] = 2
            cfg.update(sources=d, derived=str(folder / 'derived'), tree=dict(root=d))
            cfg['saturation']['fetch_queue'] = str(folder / 'queue.md')
            (folder / 'config.json').write_text(json.dumps(dict(cfg, frame_host='local')))
            rows = [dict(id=str(i), source='test', name='film', video=f'film-{i}.mp4', annotation='',
                         url='film.mp4', licence='test', duration_s=20) for i in range(10)]
            tri = {r['id']: dict(decision='keep') for r in rows}
            (folder / 'cands.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            (folder / 'picked.json').write_text(json.dumps(list(tri)))
            (folder / 'triage.json').write_text(json.dumps(tri))
            run = pipeline.Run(d, cfg)
            run.outline = ''
            chosen = [(r['id'] + '-w0', r, [0, 20], 'test') for r in rows]

            def analysis(step, workdir, *args, **kw):
                workdir.mkdir(parents=True, exist_ok=True)
                return dict(thread='t', rc=0, credits=1, s=1, usage={}, tools={}), _analysis()

            def publish(records):
                if records[0]['source'] == 'vid-0-w0':
                    raise RuntimeError('label connection dropped')

            with patch.object(run, 'frame_service') as service, patch.object(pipeline, 'prefetch_overview', return_value={'spans': [], 'transfer_s': 0}), \
                 patch.object(run, 'codex', side_effect=analysis) as calls, \
                 patch.object(run, 'save_labels', side_effect=publish), patch.object(pipeline.time, 'sleep'):
                service.return_value.endpoint = {}
                with self.assertRaisesRegex(RuntimeError, 'label connection dropped'):
                    pipeline.analyse(run, 1, chosen, tri)
            manifest = folder / 'manifest.json'
            saved = json.loads(manifest.read_text())
            self.assertEqual(calls.call_count, 10)
            self.assertEqual([r['status'] for r in saved['clips'].values()], ['final'] * 10)
            self.assertEqual(saved['rounds'], [])

            steps = []
            def cluster(run, rnd, cards):
                steps.append('cluster')
                self.assertEqual({c['clip'] for c in cards}, set(saved['clips']))
                return [dict(cards[0], id='r1C1', cards=[c['uid'] for c in cards])]

            def judge(*args):
                steps.append('judge')
                return {'r1C1': dict(verdict='new')}

            def attach(*args):
                steps.append('attach')
                return {'r1C1': ['2.1.1']}, {}, []

            args = ['--run', d, '--config', str(folder / 'config.json'), '--clips', '10']
            with patch.object(pipeline, 'analyse', side_effect=AssertionError('repeated analysis')), \
                 patch.object(pipeline, 'cluster', cluster), patch.object(pipeline, 'judge', judge), \
                 patch.object(pipeline, 'attach', attach):
                pipeline.main(args)
                pipeline.main(args)
            self.assertEqual(steps, ['cluster', 'judge', 'attach'])
            rnd, = json.loads(manifest.read_text())['rounds']
            self.assertEqual((rnd['round'], rnd['cards'], rnd['written']), (1, 10, ['2.1.1']))
            run.ledger_host = 'local'
            run.load_labelled(False)
            self.assertEqual(pipeline.pick(run, rows, 1), [])

    def test_continuing_run_records_each_launch(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / 'cands.jsonl').write_text('')
            configs = []
            for i, args in enumerate((['--rounds', '0'], ['--reattach', d])):
                cfg = json.loads((pipeline.HERE / 'config.json').read_text(encoding='utf-8'))
                cfg['tree']['root'] = f'/tree/{i}'
                path = folder / f'config-{i}.json'
                path.write_text(json.dumps(cfg), encoding='utf-8')
                configs.append(cfg)
                with patch.object(pipeline.Run, 'ssh', return_value=f'sha{i}'), \
                     patch.object(pipeline.Run, 'py', return_value='{}'), patch.object(pipeline.Run, 'window_ledger', return_value=(0, [])), \
                     patch.object(pipeline, 'now', return_value=f't{i}'):
                    pipeline.main(['--run', d, '--config', str(path), *args])

            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual((manifest['code_sha'], manifest['config']), ('sha0', configs[0]))
            self.assertEqual(manifest['launches'], [
                dict(started=f't{i}', code_sha=f'sha{i}', config=configs[i], tree_root=f'/tree/{i}', stages=stages)
                for i, stages in enumerate((['outline', 'pick'], ['reattach', 'stats']))])

    def test_clip_annotation_shifts_into_the_window(self):
        c = dict(annotation='note: x\n0.0-5.0 a\n12.0-18.0 b\n40.0-50.0 c')
        self.assertEqual(pipeline.clip_annotation(c, [10.0, 30.0]), 'note: x\nTimed lines (clip time s):\n2.0-8.0 b')

    def test_prompts_render(self):
        pipeline.render('analysis', widths='192', max_frames=48, outline='1 x')
        pipeline.render('triage', max_windows=3, context='')
        pipeline.render('select', n=3, quotas='', labelled='', triage='', focus='')
        pipeline.render('cluster', outline='', cards='', hierarchies='')
        pipeline.render('judge', clusters='', leaf_rules='', hierarchies='')
        pipeline.render('attach', budget=4, clusters='', hierarchies='')
        with self.assertRaises(KeyError):
            pipeline.render('judge')

    def test_pick_fills_the_budget_across_sources(self):
        run = type('R', (), {})()
        run.cfg = dict(clip=dict(min_s=15), pick=dict(max_recording_s=2400))
        cands = [dict(id=f'{s}{i}', source=s, duration_s=d, annotation='') for s, d, n in
                 (('a', 1500, 5), ('b', 300, 30), ('c', 60, 100), ('d', 3000, 2)) for i in range(n)]
        got = pipeline.pick(run, cands, 1.0)
        hours = sum(c['duration_s'] for c in got) / 3600
        self.assertTrue(0.9 <= hours <= 1.15, hours)
        self.assertEqual({c['source'] for c in got}, {'a', 'b', 'c'})  # d: longer than any share

    def test_short_recording_and_short_window(self):
        run = pipeline.Run.__new__(pipeline.Run)
        run.cfg = dict(clip=dict(min_s=15, max_s=60), pick=dict(max_recording_s=2400))
        run.m = dict(clips={})
        short = dict(id='short', source='a', duration_s=6, annotation='')
        long = dict(short, id='long', duration_s=90)
        picked = pipeline.pick(run, [short, long], 1)
        self.assertCountEqual(picked, [short, long])
        tri = dict(short=dict(decision='keep', windows=[dict(t=[1, 2]), dict(t=[3, 5])]),
                   long=dict(decision='keep', windows=[dict(t=[30, 34])]))
        wins = pipeline._windows(run, {c['id']: c for c in picked}, tri)
        self.assertEqual([(c['id'], k, t) for c, k, t, _ in wins],
                         [('short', 0, [0, 6]), ('long', 0, [24.5, 39.5])])

    def test_round_clusters_rebuild_numbering(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'a.json').write_text(json.dumps(dict(cards=[dict(id='K1'), dict(id='K2')])), encoding='utf-8')
            r = d / 'rounds' / 'r01'
            for sub, name, body in (('cluster/c0', 'reply_00.json', dict(clusters=[dict(title='x', cards=['ghost:K9']),
                                                                                  dict(title='y', cards=['c:K1'])])),
                                    ('cluster/c1', 'reply_00.json', dict(clusters=[dict(title='z', cards=['c:K2'])])),
                                    ('judge/j0', 'reply_00.json', dict(verdicts=[dict(cluster='r1C2', verdict='new')]))):
                (r / sub).mkdir(parents=True)
                (r / sub / name).write_text(json.dumps(body), encoding='utf-8')
            src = pipeline.Run.__new__(pipeline.Run)
            src.dir, src.m = d, dict(clips=dict(c=dict(round=1, status='final', analysis=str(d / 'a.json'))))
            cls, vs = pipeline.round_clusters(src, 1)
            self.assertEqual([(c['id'], c['title']) for c in cls], [('r1C1', 'y'), ('r1C2', 'z')])
            self.assertEqual(vs['r1C2']['verdict'], 'new')

    def test_dropped_requests_are_sent_again(self):
        run = pipeline.Run.__new__(pipeline.Run)
        run.cfg, events = dict(transport_waits_s=[0, 0]), []
        run.event = lambda **e: events.append(e)
        replies = iter([(dict(n=0, s=1.0, credits=0.5, transient='503 Service Unavailable'), None),
                        (dict(n=1, s=2.0, credits=1.0, transient=''), dict(ok=True))])
        run._codex_once = lambda *a: next(replies)
        rec, out = run.codex('cluster', '.', 'p', 'm', 'clusters')
        self.assertEqual((out, rec['s'], rec['credits'], len(rec['transport_retries'])), (dict(ok=True), 3.0, 1.5, 1))
        self.assertEqual(events[0]['step'], 'transport-retry')
        self.assertFalse(pipeline._TRANSIENT.search('output does not match the schema'))
        self.assertTrue(pipeline._TRANSIENT.search('unexpected status 502 Bad Gateway'))

    def test_api_failures_fall_back_to_the_account(self):
        from ars.base.contracts.agent import codex_backend
        key, launches, events, now = 'sk-test-0123456789', [], [], [0.0]
        down = 'Reconnecting... waiting for network (Connection failed: error sending request)'

        class FakeApiCodex:  # first launch: 401 and exit; second: Codex waits for the service until it is stopped
            def __init__(self, cmd, stdin, stdout, stderr, cwd, env):
                launches.append(cmd)
                self.out, self.pid, self.stdin, self.code = stdout, 0, open(os.devnull, 'wb'), None
                if len(launches) == 1:
                    self.out.write(json.dumps(dict(type='turn.failed', error=dict(message='401 Unauthorized'))) + '\n')
                    self.code = 1

            def wait(self, timeout=None):
                if self.code is None:
                    now[0] += 100
                    self.out.write(json.dumps(dict(type='error', message=down)) + '\n')
                    self.out.flush()
                    raise subprocess.TimeoutExpired('codex', timeout)
                return self.code

            def kill(self):
                self.code = -9

        def fake_account(cmd, input, stdout, stderr, cwd, env, timeout):
            launches.append(cmd)
            Path(cmd[cmd.index('-o') + 1]).write_text(json.dumps(dict(clusters=[])), encoding='utf-8')
            stdout.write(json.dumps(dict(type='thread.started', thread_id='t1')) + '\n')
            stdout.write(json.dumps(dict(type='turn.completed', usage=dict(input_tokens=10, output_tokens=2))) + '\n')
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as d:
            (Path(d) / 'api.key').write_text(key, encoding='utf-8')
            run = pipeline.Run.__new__(pipeline.Run)
            run.cfg = dict(effort=dict(cluster='low'), codex='codex', proxy=None, credits_per_mtok=dict(m=[1, 1, 1]))
            run.schemas, run.launch, run.stage = dict(clusters='schema.json'), dict(backend_switches=[]), lambda s: None
            run.event = lambda **e: events.append(e)
            run.backend = codex_backend.Backend('api', conn=dict(base_url='https://api.example.test/v1', wire_api='responses',
                                                                 key_file=str(Path(d) / 'api.key')), clock=lambda: now[0])
            with patch.object(pipeline.subprocess, 'Popen', FakeApiCodex), patch.object(pipeline, '_stop', lambda p: p.kill()), \
                    patch.object(pipeline.subprocess, 'run', fake_account), patch.object(pipeline.time, 'sleep') as sleep:
                rec, out = run.codex('cluster', Path(d) / 'c0', 'p', 'm', 'clusters')
            logged = json.dumps([events, rec, run.launch]) + ''.join(p.read_text() for p in (Path(d) / 'c0').glob('*'))
        self.assertEqual((out, rec['backend'], [(r['backend'], r['error'][:7]) for r in rec['transport_retries']]),
                         (dict(clusters=[]), 'account', [('api', '401 Una'), ('api', 'Reconne')]))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [30])
        self.assertEqual([e['step'] for e in events], ['transport-retry', 'backend-switch'])
        self.assertEqual((run.launch['backend_switches'][0]['after_s'], run.backend.name), (300.0, 'account'))
        self.assertEqual(['model_provider="ars_api"' in c for c in launches], [True, True, False])
        self.assertNotIn(key, logged)

    def test_without_an_account_the_api_call_ends_unavailable(self):
        from ars.base.contracts.agent import codex_backend
        launches, events, now = [], [], [0.0]

        class DownApi:  # Codex waits for an unreachable service until it is stopped
            def __init__(self, cmd, stdin, stdout, stderr, cwd, env):
                launches.append((cmd, env))
                self.out, self.pid, self.stdin, self.code = stdout, 0, open(os.devnull, 'wb'), None

            def wait(self, timeout=None):
                if self.code is None:
                    now[0] += 100
                    self.out.write(json.dumps(dict(type='error', message='Reconnecting... (error sending request)')) + '\n')
                    self.out.flush()
                    raise subprocess.TimeoutExpired('codex', timeout)
                return self.code

            def kill(self):
                self.code = -9

        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as d:
            (Path(d) / 'api.key').write_text('sk-test', encoding='utf-8')
            exe, home = str(Path(d) / 'tools' / 'codex'), str(Path(d) / 'provider-home')
            run = pipeline.Run.__new__(pipeline.Run)
            run.cfg = dict(effort=dict(cluster='low'), codex='codex', proxy=None, credits_per_mtok=dict(m=[1, 1, 1]))
            run.schemas, run.launch, run.stage = dict(clusters='schema.json'), dict(backend_switches=[]), lambda s: None
            run.event = lambda **e: events.append(e)
            run.backend = codex_backend.Backend('api', conn=dict(
                base_url='https://api.example.test/v1', wire_api='responses', key_file=str(Path(d) / 'api.key'),
                codex=exe, codex_home=home, account_fallback=False), clock=lambda: now[0])
            with patch.object(pipeline.subprocess, 'Popen', DownApi), patch.object(pipeline, '_stop', lambda p: p.kill()), \
                    patch.object(pipeline.subprocess, 'run', side_effect=AssertionError('no account here')):
                rec, out = run.codex('cluster', Path(d) / 'c0', 'p', 'm', 'clusters')
        self.assertEqual((out, rec['backend'], rec['rc'], rec['error'][:31]),
                         (None, 'api', 'api-fallback', 'api unavailable after 300.0 s: '))
        self.assertEqual([(e['step'], e['to']) for e in events], [('api-unavailable', 'none')])
        self.assertEqual([(c[0], e['CODEX_HOME']) for c, e in launches], [(exe, home)])
        self.assertNotIn('sk-test', json.dumps([c for c, _ in launches]))  # a dedicated home holds the key
        self.assertEqual((run.backend.name, run.backend.failing_since), ('api', None))

    def test_saturated_recordings_are_swapped_for_fresh_ones(self):
        run = type('R', (), {})()
        run.cfg = dict(clip=dict(min_s=15), pick=dict(max_recording_s=2400), saturation=dict(min_clips=6))
        by = {i: dict(id=i, source=i[0], duration_s=600, annotation='') for i in ('s1', 's2', 's3', 'k1', 'n1', 'n2', 'n3', 's4')}
        run.m = dict(fetch_requests=[dict(source='s')], clips=dict(c=dict(cand='s1')), fresh=['s4', 'n1', 'n2', 'n3'],
                     rounds=[])
        run.event = lambda **e: None
        picked = ['s1', 's2', 's3', 'k1']
        self.assertTrue(pipeline.swap_saturated(run, by, picked))
        self.assertEqual(sorted(picked), ['k1', 'n1', 'n2', 'n3'])  # 30 min out (s1's clip stays labelled), 30 in
        self.assertFalse(pipeline.swap_saturated(run, by, picked))

    def test_excluded_sources_explore_and_return(self):
        with tempfile.TemporaryDirectory() as d:
            run = type('R', (), {})()
            run.dir, events = Path(d), []
            (run.dir / 'rounds' / 'r03').mkdir(parents=True)
            run.cfg = dict(clip=dict(min_s=15, max_s=60), saturation=dict(min_clips=2), explore=dict(rounds=3, min_rounds=2),
                           models=dict(select='m'), timeouts=dict(select=1))
            run.event = lambda **e: events.append(e)
            by = {i: dict(id=i, source=i[0], duration_s=600, annotation='') for i in ('s1', 's2', 't1', 'k1')}
            tri = {i: dict(decision='keep', priority=3, windows=[dict(t=[0, 30])]) for i in by}
            run.m = dict(swaps=[dict(t='1', out_sources=['s', 't'])], returns=[], steps=[],
                         rounds=[dict(round=1, nodes_by_source=dict(k=1.0)), dict(round=2, nodes_by_source=dict(k=1.0))],
                         clips={f'k{r}': dict(round=r, source='k', cand='k1', status='final', nodes=0.5) for r in (1, 2)})
            self.assertEqual(pipeline.excluded(run), {'s', 't'})
            run.m['clips']['s1-w0'] = dict(round=1, source='s', cand='s1', status='final', nodes=2.0, explore=True)
            run.codex = lambda *a, **k: (dict(), dict(selected=[dict(clip='t1-w0', cand='t1'), dict(clip='s2-w0', cand='s2')]))
            got = pipeline.explore_select(run, 3, by, tri, 1)  # one clip: t has no exploration clip yet
            self.assertEqual([(x[0], x[3].startswith(pipeline.EXPLORE)) for x in got], [('t1-w0', True)])
            picked = ['k1']
            self.assertFalse(pipeline.explore_returns(run, by, tri, picked))  # s: one round only
            run.m['clips']['s2-w0'] = dict(round=2, source='s', cand='s2', status='final', nodes=1.0, explore=True)
            self.assertTrue(pipeline.explore_returns(run, by, tri, picked))  # 1.5 per clip over two rounds > the pool median 1.0
            self.assertEqual((sorted(picked), pipeline.excluded(run)), (['k1', 's1', 's2'], {'t'}))
            self.assertEqual(run.m['returns'][0]['explore_nodes_per_clip'], 1.5)

    def test_attach_session_without_kx_is_sent_again_then_queued(self):
        with tempfile.TemporaryDirectory() as d:
            run = pipeline.Run.__new__(pipeline.Run)
            run.dir, run.hdir, run.m, events, calls = Path(d), '/h', dict(steps=[]), [], []
            run.cfg = dict(attach=dict(clusters_per_session=10, budget_per_session=4), models=dict(attach='m'),
                           timeouts=dict(attach=1), workers=dict(attach=1))
            run.event = lambda **e: events.append(e)
            run.kx_server = lambda sess, budget: ['ssh']
            run.ssh = lambda cmd, *a, **k: 'n' if cmd.startswith('test -s') else ''
            run.codex = lambda *a, **k: calls.append(a[1]) or (dict(), dict(results=[dict(cluster='c1', outcome='rejected', nodes=[])]))
            sleep, pipeline.time.sleep = pipeline.time.sleep, lambda s: None
            try:
                cl = dict(id='c1', proposed_parent='2.1', branch=2, level='step', title='t', statement='s', depends_on='',
                          mechanism='', applies_when='')
                pipeline.attach(run, 1, [cl], {'c1': dict(verdict='new', parent='2.1')}, {})
            finally:
                pipeline.time.sleep = sleep
            self.assertEqual([Path(c).name for c in calls], ['a0', 'a0-retry'])
            self.assertEqual([e['step'] for e in events], ['kx-unavailable'] * 2)
            self.assertEqual(run.attach_outcomes[0]['outcome'], 'kx_unavailable')
            self.assertIn('kx_unavailable', pipeline.QUEUED)

    def test_locator(self):
        self.assertEqual(pipeline._locator([1, 2.25]), 'clip 1.0-2.2 s')
        self.assertEqual(pipeline._locator(None), '')


class CiteTargetTests(unittest.TestCase):
    def test_written_nodes_cite_the_closest_new_leaf(self):
        from ars.agent_workflows_verified.knowledge import store
        from ars.agent_workflows_verified.flows.knowledge_growth.video import pipeline as vp, treeops
        node = lambda i, kind, t, s=None: dict(id=i, parent=i.rsplit('.', 1)[0] if '.' in i else None, kind=kind,
                                               title={'en': t}, **({'statement': {'en': s}} if s else {}))
        tree = store.Tree([node('5', 'category', 'Checks'), node('5.1', 'category', 'Grip checks'),
                           node('5.1.1', 'leaf', 'Tilt the support to gauge friction',
                                'Tilt the surface slowly and read the angle at first slip.'),
                           node('5.1.2', 'leaf', 'Lift slightly to test the grip',
                                'Lift the object just clear of its support and watch for slip before the carry.')], {})
        cl = dict(title='Try a short lift before carrying',
                  statement='Lift a newly grasped object just clear of its support and watch for slip.')
        self.assertEqual(treeops.cite_targets(tree, cl, ['5.1.1', '5.1.2']), ['5.1.2'])
        self.assertEqual(treeops.cite_targets(tree, cl, ['5.1.1']), ['5.1.1'])
        self.assertEqual(treeops.cite_targets(tree, cl, ['5', '5.1']), ['5', '5.1'])
        ev = [dict(source='s', locator='l', gist='g')]
        self.assertEqual(vp.cite_requests(cl, ['5.1.1', '5.1.2'], [], ev),
                         [dict(ev[0], among=['5.1.1', '5.1.2'], title=cl['title'], statement=cl['statement'])])
        self.assertEqual(vp.cite_requests(cl, None, ['5.1'], ev), [dict(ev[0], node='5.1')])


class ReattachSelectionTest(unittest.TestCase):
    def test_retried(self):
        r = pipeline.retried
        self.assertTrue(r(None) and r('no_fitting_parent') and r('kx_unavailable'))  # untried here, or still queued
        self.assertFalse(r('written') or r('review') or r('nothing_new'))           # placed or judged by a pass here
        self.assertTrue(r('review', retry=('review',)))
        self.assertEqual([o for o in (None, 'kx_unavailable', 'no_fitting_parent', 'written')
                          if r(o, only=('kx_unavailable',))], ['kx_unavailable'])

if __name__ == '__main__':
    unittest.main()
