"""Offline analysis, coverage and growth bookkeeping."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ars.agent_workflows_verified.flows.knowledge_growth.video import coverage, label_io, ledger, pipeline, tools, treeops
from test_knowledge_video import _analysis


class TwoStageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def json(self, name, data):
        p = self.root / name
        p.write_text(json.dumps(data), encoding='utf-8')
        return p

    def test_local_frame_host(self):
        import av
        from PIL import Image
        video = self.root / 'recording.mp4'
        with av.open(str(video), 'w') as container:
            stream = container.add_stream('mpeg4', rate=4)
            stream.width, stream.height = 64, 48
            for i in range(8):
                frame = av.VideoFrame.from_image(Image.new('RGB', (64, 48), (i * 10, 0, 0)))
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        config = json.loads((pipeline.HERE / 'config.json').read_text())
        config['frame_host'] = 'local'
        clips = self.json('clips.json', dict(c=dict(video=str(video), origin=1, duration_s=0.75)))
        server = tools.Server(clips, self.json('config.json', config), self.root / 'vf.jsonl')
        with patch.object(tools.transport, 'ssh', side_effect=AssertionError):
            content = server.frames(dict(clip='c', t0=0, t1=0.5, width=192, interval=0.25))
        self.assertEqual(content[1]['mimeType'], 'image/jpeg')
        self.assertEqual(next(label_io.rows(server.log))['frames'], 3)

    def test_label_list_resume_and_index(self):
        cfg = json.loads((pipeline.HERE / 'config.json').read_text())
        cfg['workers']['analysis'] = 1
        cfg.update(frame_host='local', derived=str(self.root), tree=dict(root=str(self.root)))
        videos = self.json('videos.jsonl', dict(video='test/movie.mp4', t=[10, 30], source='test', domain='2',
                                                licence='CC0', annotation=''))
        outline = self.root / 'outline.txt'
        outline.write_text('SAVED OUTLINE')
        args = ['label', '--videos', str(videos), '--out', str(self.root / 'out'), '--outline', str(outline),
                '--frame-host', 'local', '--config', str(self.json('config.json', cfg))]
        rec = dict(rc=0, thread=None, credits=0, s=0, usage={}, tools={})
        def reply(step, folder, *args, **kwargs):
            folder.mkdir(parents=True, exist_ok=True)
            return rec, _analysis()
        with patch.object(pipeline.Run, 'ssh', side_effect=AssertionError), patch.object(pipeline, 'prefetch_overview', return_value=dict(spans=[], transfer_s=None)), \
                patch.object(pipeline.Run, 'codex', side_effect=reply) as model:
            self.assertEqual(pipeline.main(args), 0)
            self.assertEqual(pipeline.main(args), 0)
            args[args.index('--out') + 1] = str(self.root / 'next')
            self.assertEqual(pipeline.main(args), 0)
            model.assert_called_once()
            self.assertEqual(pipeline.main([*args, '--allow-relabel']), 0)
            self.assertEqual(model.call_count, 2)
        self.assertIn('SAVED OUTLINE', model.call_args.args[2])
        row, = label_io.indexed_labels([self.root / 'out'])
        self.assertEqual(ledger.access(self.root)[1], [('test/movie.mp4', 10, 30)] * 2)
        self.assertEqual((row['video'], row['t'], row['domain']), ('test/movie.mp4', [10, 30], '2'))
        self.assertEqual(json.loads(Path(row['analysis']).read_text()), _analysis())

    def test_coverage(self):
        tree = self.root / 'tree'
        tree.mkdir()
        (tree / '1.jsonl').write_text('\n'.join(json.dumps(dict(id=i, parent=p))
            for i, p in [('1', ''), ('1.1', '1'), ('1.2', '1')]))
        def recording(source, name, setting, activity, leaf='1.1', length=125):
            return dict(file=f'{source}/{name}.mp4', recording=name, dataset=source, duration_s=length,
                        domains=[leaf], licence='CC0', bytes=123, triage=dict(setting=setting, activity=activity,
                        windows=[dict(t=[65, 100], why=activity)]))

        files = [recording('a', 'old', 'home', 'wash'), recording('a', 'other', 'yard', 'sweep'),
                 recording('b', 'same', 'home', 'wash'), recording('b', 'new', 'shop', 'fold'),
                 recording('c', 'third', 'shop', 'polish'), recording('a', 'short', 'yard', 'dig', '1.2', 44)]
        labels = [dict(video='/data/a/old.mp4', source='a', t=[65, 100])] * 2
        rows, shortfall = coverage.plan(coverage.leaves(self.root), files, labels, required=())
        self.assertEqual([(r['video'], r['t']) for r in rows if r['domain'] == '1.1'],
                         [('b/new.mp4', [65, 100]), ('c/third.mp4', [65, 100])])
        self.assertEqual(shortfall, [dict(domain='1.2', clips=2, shortfall=1)])
        short = [r['t'] for r in rows if r['domain'] == '1.2']
        self.assertEqual(len(short), 2)
        self.assertLessEqual(short[0][1], short[1][0])
        self.assertTrue(all(15 <= b-a <= 60 for a, b in short))

        (tree / 'new.jsonl').write_text(json.dumps(dict(id='1.3', parent='1')))
        new = recording('d', 'arrival', 'lab', 'inspect', '1.3', 45)
        rows, _ = coverage.plan(coverage.leaves(self.root), [*files, new], labels, required=('b/same.mp4',))
        self.assertEqual(sum(r['domain'] == '1.3' for r in rows), 3)
        whole = sorted(r['t'] for r in rows if r['video'] == 'b/same.mp4')
        self.assertEqual((whole[0][0], whole[-1][1]), (0, 125))
        self.assertEqual([t[0] for t in whole[1:]], [t[1] for t in whole[:-1]])
        self.assertTrue(all(15 <= b-a <= 60 for a, b in whole))
        self.assertTrue({'b/new.mp4', 'c/third.mp4'} <= {r['video'] for r in rows})

    def test_ledger_claims(self):
        key = label_io.identity('/host/source/m.mp4', 'source', [5, 25])
        self.assertEqual(key, label_io.identity('F:/videos/source/m.mp4', 'source', [5., 25.]))
        req = dict(keys=[key], owner='first', action='claim')
        self.assertEqual(treeops.label_ledger(self.root, req), [key])
        treeops.label_ledger(self.root, dict(req, action='attaching'))
        with self.assertRaisesRegex(ValueError, 'attaching'):
            treeops.label_ledger(self.root, req)
        treeops.label_ledger(self.root, dict(req, action='done'))
        self.assertEqual(treeops.label_ledger(self.root, dict(req, owner='second')), [])

    def test_once_per_clip_hierarchy(self):
        analysis = _analysis()
        hierarchy = analysis['hierarchy']
        sub = hierarchy['tasks'][0]['steps'][0]['sub_actions'][0]
        sub['micro'] = [dict(t=[1, 2]), dict(t=[6, 7]), dict(t=[15, 16])]
        cards = [dict(clip='a', uid=f'a:{i}', hierarchy=hierarchy, evidence=[dict(t=t)])
                 for i, t in enumerate(([1, 2], [6, 7]))]
        block = pipeline.hierarchy_text(cards)
        for name, fields in [('cluster', dict(outline='', cards='')), ('judge', dict(clusters='', leaf_rules='')),
                             ('attach', dict(budget=1, clusters=''))]:
            with self.subTest(name=name):
                prompt = pipeline.render(name, **fields, hierarchies=block)
                self.assertEqual(prompt.count('Clip action hierarchy for a (cards a:0, a:1)'), 1)
                self.assertEqual(prompt.count(json.dumps(hierarchy, ensure_ascii=False)), 1)
                self.assertIn('evidence times', prompt)
                self.assertNotIn('clip action hierarchy', pipeline.render(name, **fields, hierarchies='').lower())

    def test_grow_skips_attached_cards(self):
        analysis = _analysis()
        analysis['cards'].append(dict(analysis['cards'][0], id='placed'))
        src = self.root / 'old-run'
        session = src / 'rounds/r01/analysis/w1'
        session.mkdir(parents=True)
        (session / 'a.analysis.json').write_text(json.dumps(analysis))
        (session.parent.parent / 'clips.json').write_text(json.dumps(dict(a=dict(video='/disk/source/m.mp4',
                                                                             origin=10, duration_s=20))))
        cfg = json.loads((pipeline.HERE / 'config.json').read_text())
        cfg['tree']['root'] = str(self.root)
        rec = dict(source='source', licence='CC0', url='movie', status='final', session='w1')
        (src / 'manifest.json').write_text(json.dumps(dict(config=cfg, clips={'a': rec},
            rounds=[dict(cluster_detail=[dict(cards=['a:placed'], written=['node'])])])))
        cfg_path = self.json('cfg.json', cfg)

        def tree(run, cmd, req=None, **kwargs):
            if cmd == 'label-ledger':
                return treeops.label_ledger(self.root, req)
            return {}

        with patch.object(pipeline.Run, 'ssh', return_value='sha'), patch.object(pipeline.Run, 'treeops', tree), \
                patch.object(pipeline, 'cluster', return_value=[]) as cluster:
            for name in ('grow-one', 'grow-two'):
                argv = ['grow', '--labels', str(session.parent), '--run', str(self.root / name), '--config', str(cfg_path)]
                self.assertEqual(pipeline.main(argv), 0)
        cluster.assert_called_once()
        card, = cluster.call_args.args[2]
        self.assertEqual(card['id'], analysis['cards'][0]['id'])
        self.assertEqual(card['hierarchy'], analysis['hierarchy'])

    def grow_run(self, replies):
        cfg = json.loads((pipeline.HERE / 'config.json').read_text())
        calls = []

        def codex(step, workdir, prompt, *args, **kwargs):
            calls.append(prompt)
            return dict(reply_ok=True), replies.pop(0)
        return SimpleNamespace(dir=self.root, cfg=cfg, outline='', prompts=pipeline.PROMPTS, from_labels=True,
                               m=dict(steps=[]), codex=codex, event=lambda **e: None), calls

    def test_incomplete_cluster_reply_is_sent_again(self):
        cards = [dict(uid=u, branch='b', title=u) for u in ('a:1', 'a:2', 'a:3', 'a:4')]
        bad = dict(clusters=[dict(cards=['a:1', 'a:2', 'x:9']), dict(cards=['a:2'])], unclustered=[dict(card='a:4')])
        good = dict(clusters=[dict(title='t', cards=['a:2'])], unclustered=[dict(card='a:3')])
        run, calls = self.grow_run([bad, good])
        clusters = pipeline.cluster(run, 1, cards)
        self.assertEqual([c['cards'] for c in clusters], [['a:1'], ['a:2']])
        self.assertEqual(len(calls), 2)
        self.assertIn('- a:2 [', calls[1])
        self.assertIn('- a:3 [', calls[1])
        self.assertNotIn('- a:1 [', calls[1])
        self.assertNotIn('- a:4 [', calls[1])
        run, calls = self.grow_run([bad] * 3)
        clusters = pipeline.cluster(run, 1, cards)
        self.assertEqual(len(calls), 3)
        self.assertEqual([(c['id'], c['cards'], c.get('title')) for c in clusters],
                         [('r1C1', ['a:1'], None), ('r1C2', ['a:2'], 'a:2'), ('r1C3', ['a:3'], 'a:3')])
        run, calls = self.grow_run([None] * 3)
        with self.assertRaisesRegex(RuntimeError, 'got no reply'):
            pipeline.cluster(run, 1, cards)

    def test_judge_resends_clusters_without_verdict(self):
        clusters = [dict(id=f'r1C{k}', branch='b', proposed_parent='p', level='leaf', title='t', statement='s',
                         depends_on='', mechanism='', applies_when='', cards=[]) for k in (1, 2)]
        run, calls = self.grow_run([dict(verdicts=[dict(cluster='r1C1')]), dict(verdicts=[dict(cluster='r1C2')])])
        run.treeops = lambda *a, **k: {}
        run.grow_cards = {}
        self.assertEqual(set(pipeline.judge(run, 1, clusters)), {'r1C1', 'r1C2'})
        self.assertIn('left out these clusters: r1C2', calls[1])
