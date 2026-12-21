"""Offline LeRobot conversion end to end (README "Recording and replay": LeRobot rollout -> ARS input directory).

A tiny LeRobot rollout (12 steps at 10 fps, a 16-wide action and state in degrees as in lerobot/full_folding, one
camera video) is written to disk, converted with the converter CLI (examples/converters/real2sim-inputs/lerobot.py),
and read back the way the pipeline reads an input directory: the recording v2 validator, the input summary the
agent sees, and the profile router. Checks fields, lengths, fps and units; a rollout whose state clock differs
from the action clock is refused.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ars.agent_workflows_verified.driver.input_summary import summarize
from ars.agent_workflows_verified.profiles import route
from ars.base.contracts.recording.streams import streams, validate

ROOT = Path(__file__).resolve().parents[2]
CONVERTER = ROOT / 'examples/converters/real2sim-inputs/lerobot.py'
DATASET, STEPS, FPS, START, WIDTH, HEIGHT = 'lerobot/full_folding', 12, 10., 4.0, 64, 48


def converter():
    spec = importlib.util.spec_from_file_location('playground_lerobot', CONVERTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(offset):
    return [[offset + step + j / 10 for j in range(16)] for step in range(STEPS)]


def write_rollout(folder, state_shift=0.):
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder.mkdir(parents=True)
    times = [START + i / FPS for i in range(STEPS)]
    pq.write_table(pa.table({'timestamp': times, 'frame_index': list(range(STEPS)), 'action': rows(10.)}),
                   folder / 'actions.parquet')
    pq.write_table(pa.table({'timestamp': [t + state_shift for t in times], 'frame_index': list(range(STEPS)),
                             'observation.state': rows(-20.)}), folder / 'states.parquet')
    (folder / 'videos').mkdir()
    with av.open(str(folder / 'videos/top.mp4'), 'w') as container:
        stream = container.add_stream('mpeg4', rate=int(FPS))
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, 'yuv420p'
        for i in range(STEPS):
            image = np.full((HEIGHT, WIDTH, 3), 20 * i, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    meta = dict(source_dataset=DATASET, source_url='https://example.invalid/dataset', source_revision='r0',
                episode_index=3, license='apache-2.0', robot='bimanual arm', main_view='top',
                views=[dict(name='top', file='videos/top.mp4', fps=FPS, codec='mpeg4')],
                task_instruction='Fold the towel.', scene_description='a table')
    (folder / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')


class LeRobotRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        root = Path(cls.tmp.name)
        cls.rollout, cls.out = root / 'rollout', root / 'inputs'
        write_rollout(cls.rollout)
        cls.result = subprocess.run([sys.executable, '-B', str(CONVERTER), str(cls.rollout), str(cls.out)],
                                 capture_output=True, text=True, timeout=120)
        cls.spec = json.loads((CONVERTER.parent / 'lerobot_streams.json').read_text(encoding='utf-8'))[DATASET]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr[-3000:])

    def test_recording_fields_lengths_and_units(self):
        self.assertEqual(json.loads(self.result.stdout.strip().splitlines()[-1])['samples'], STEPS)
        recording = json.loads((self.out / 'recording.json').read_text(encoding='utf-8'))
        validate(recording)
        self.assertEqual(recording['schema'], 'ars.recording.v2')
        self.assertEqual(recording['source']['dataset'], DATASET)
        self.assertEqual(recording['source']['episode'], 3)
        self.assertEqual(recording['principal_camera'], 'top')
        np.testing.assert_allclose(recording['control']['t_s'], [i / FPS for i in range(STEPS)], atol=1e-9)
        view = streams(recording)
        self.assertEqual(set(view), set(self.spec['streams']))
        for name, stream in view.items():
            self.assertEqual(len(stream['values']), STEPS, name)
            self.assertTrue(all(len(row) == len(stream['names']) for row in stream['values']), name)
        action, state = rows(10.), rows(-20.)
        # Arm joints: degrees in the dataset, radians in the recording; grippers keep raw values.
        self.assertAlmostEqual(view['right_arm']['values'][5][2], action[5][2] * math.pi / 180)
        self.assertAlmostEqual(view['left_arm']['values'][0][0], action[0][8] * math.pi / 180)
        self.assertEqual(view['right_gripper']['values'][7], [action[7][7]])
        self.assertEqual(view['right_arm']['unit'], 'rad')
        # The initial pose is the first recorded state.
        np.testing.assert_allclose(view['right_arm']['initial'], np.radians(state[0][0:7]))
        self.assertEqual(view['left_gripper']['initial'], [state[0][15]])

    def test_video_and_timestamps(self):
        self.assertEqual((self.out / 'videos/top.mp4').read_bytes(), (self.rollout / 'videos/top.mp4').read_bytes())
        track = json.loads((self.out / 'timestamps/top.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose(track['t_s'], [i / FPS for i in range(STEPS)], atol=1e-9)
        self.assertEqual(track['control_sample'], list(range(STEPS)))
        self.assertEqual(track['dropped_samples'], [])
        self.assertLess(max(abs(x) for x in track['control_offset_ms']), 1e-6)
        recording = json.loads((self.out / 'recording.json').read_text(encoding='utf-8'))
        self.assertEqual(recording['alignment']['top']['frames'], STEPS)
        self.assertEqual(len(list((self.out / 'frames/top').glob('*.png'))), len(recording['cameras']['top']['frames']))
        manifest = json.loads((self.out / 'manifest.json').read_text(encoding='utf-8'))
        for entry in manifest['files']:
            self.assertEqual(hashlib.sha256((self.out / entry['path']).read_bytes()).hexdigest(), entry['sha256'])

    def test_pipeline_reads_it_back(self):
        task = (self.out / 'task.md').read_text(encoding='utf-8')
        self.assertTrue(task.startswith('profile: video-replay\n'))
        summary = summarize(self.out, task)
        video, = summary['videos']
        self.assertEqual((video['fps'], video['frames']), (FPS, STEPS))
        self.assertAlmostEqual(video['duration_s'], (STEPS - 1) / FPS)
        self.assertEqual(summary['recording']['samples'], STEPS)
        self.assertAlmostEqual(summary['recording']['duration_s'], (STEPS - 1) / FPS)
        self.assertEqual({s['name']: s['width'] for s in summary['recording']['streams']},
                         {name: len(s['names']) for name, s in self.spec['streams'].items()})
        self.assertEqual(route(self.out, task), ({'video-replay'}, 'video-replay'))

    def test_mismatched_state_clock_is_refused(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            rollout = Path(tmp) / 'rollout'
            write_rollout(rollout, state_shift=.05)
            with self.assertRaisesRegex(ValueError, 'states.timestamp'):
                converter().convert(rollout, Path(tmp) / 'out')


if __name__ == '__main__':
    unittest.main()
