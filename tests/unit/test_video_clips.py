"""Offline human2sim clip selection and input writer."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from ars.agent_workflows_verified.driver import input_edit
from ars.agent_workflows_verified.driver.inputs import write_input
from ars.agent_workflows_verified.flows.knowledge_growth.video import clips, coverage

CFG = clips.read(Path(clips.__file__).with_name('config.json'))['clips']


def video(path, frames, rate):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=rate)
        for i, pixels in enumerate(frames):
            if i == 0:
                stream.height, stream.width = pixels.shape
                stream.pix_fmt = 'yuv420p'
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format='gray')))
        container.mux(stream.encode(None))


class ClipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def label(self, start, length, steps, changes=()):
        cid = f'clip-{start}'
        task = dict(label='prepare the shoe', t=[0, length], steps=[dict(label=s, t=t) for s, t in steps])
        data = dict(clip=dict(id=cid, view='egocentric', setting='workbench'), hierarchy=dict(activity='shoe', tasks=[task]),
                    scene=dict(objects=[dict(id=id_, name=name, structural_class=cls) for id_, name, cls in
                                        [('shoe', 'blue shoe', 'free rigid'), ('glue', 'glue', 'liquid'),
                                         ('shelf', 'shelf', 'fixture')]]), cannot_judge=[dict(what='glue', why='hidden')],
                    state_changes=[dict(object=obj, t=t, kind='pose', to='on shelf', confidence='high') for obj, t in changes],
                    contacts=[], role_timeline=[])
        path = self.root / (cid + '.json')
        path.write_text(json.dumps(data), encoding='utf-8')
        return dict(t=[start, start+length], path=str(path), analysis=str(path))

    def test_candidates_and_gates(self):
        first = self.label(0, 100, [('walk to the bin', [0, 40]), ('lift', [40, 90])],
                           [('shoe.collar', [45, 50]), ('horseshoe', [55, 60])])
        second = self.label(100, 100, [('position', [i, i+5]) for i in range(0, 100, 5)], [('glue', [5, 9])])
        tl = clips.timeline([second, first])
        spans = list(clips.candidates(tl, CFG['limits']))
        self.assertTrue(all(30 <= b-a <= 300 and len(clips.inside(tl['steps'], (a, b))) <= 10 for a, b in spans))
        self.assertNotIn([100, 200], spans)
        for span, gate in [([0, 40], 'locomotion'), ([100, 130], 'material')]:
            self.assertIn(span, spans)
            self.assertIn(gate, clips.gates(tl, span, True, [], CFG['gates']))
        self.assertEqual([c['classes'] for c in tl['changes']], [['free rigid'], [], ['liquid']])
        self.assertEqual(tl['changes'][-1]['t'], [105, 109])
        self.assertFalse(clips.eligible(dict(view='wrist', dataset='a'), CFG))
        self.assertFalse(clips.eligible(dict(view='ego', dataset='dobbe-homes-of-new-york'), CFG))

    def test_reply_validation(self):
        ok, low = CFG['accept'], dict(CFG['accept'], substantive=CFG['accept']['substantive'] - 1)
        entries = [dict(rank=1, start_s=a, end_s=b, scores=s) for a, b, s in [(20, 60, ok), (55, 90, ok), (70, 90, ok), (-1, 40, ok), (60, 90, low)]]
        tl = dict(bounds=[0, 100], steps=[], tasks=[], changes=[])
        kept, dropped = clips.validate(entries, [dict(rank=1, span=[20, 90])], tl, CFG, [])
        self.assertEqual(kept, entries[:1])
        self.assertEqual([r['reason'] for r in dropped], ['overlap', 'duration', 'outside_chain', 'scores'])

    def test_shot_cut(self):
        rng = np.random.default_rng(12)
        dark = rng.integers(0, 64, (48, 192), dtype=np.uint8)
        light = rng.integers(180, 255, dark.shape, dtype=np.uint8)
        for abrupt in (False, True):
            path = self.root / f'{abrupt}.mp4'
            video(path, (np.roll(light if abrupt and i >= 25 else dark, i, axis=1) for i in range(50)), 5)
            track = clips.motion_track(path, [0, 10], CFG['gates']['cut_l1'])
            self.assertEqual(track['cuts'], [5.0] if abrupt else [])

    def test_write_input_round_trip(self):
        path = self.root / 'source.mp4'
        video(path, (np.full((48, 64), i % 256, dtype=np.uint8) for i in range(400)), 10)
        root = self.root / 'input'
        info = write_input(root, path, [5, 25], 'egocentric')
        files = {'videos/ego.mp4', 'timestamps/ego.json', 'cameras.json', 'task.md', 'manifest.json'}
        files.update(f'frames/ego/{n}.png' for n in range(0, 201, 25))
        self.assertEqual({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}, files)
        self.assertEqual(info['frames'], 201)
        self.assertEqual(clips.read(root / 'timestamps/ego.json')['t_s'], [i/10 for i in range(201)])
        self.assertEqual((root / 'task.md').read_text(), input_edit.start_text())  # media only: no task, robot or source line
        files.remove('manifest.json')
        self.assertEqual({r['path']: r['sha256'] for r in clips.read(root / 'manifest.json')['files']},
                         {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files})

    def test_coverage_share(self):
        rows = [dict(file=f'{d}/v.mp4', recording='v', dataset=d, embodiment=e, view='ego', duration_s=130,
                     bytes=1, domains=['d'], licence='CC BY-NC') for d, e in
                [('a', 'human'), ('b', 'handheld-gripper'), ('abc-130k', 'human')]]
        existing = dict(video=rows[0]['file'], source='a', t=[0, 30], existing_analysis={'schema': 'ars.video-analysis.v2'})
        plan, _ = coverage.plan({'d'}, rows, [existing], target=0, h2s_share=3, h2s_max_s=150)
        self.assertEqual([r['t'] for r in plan], [[0, 30], [30, 80], [80, 130]])
        self.assertEqual(plan[0]['existing_analysis'], existing['existing_analysis'])
        self.assertTrue(all(r['h2s'] and r['source'] == 'a' for r in plan))
