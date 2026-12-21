import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ars.base.contracts.recording.streams import KINDS

INPUTS = Path(__file__).resolve().parents[2] / 'examples' / 'converters' / 'real2sim-inputs'


def _load(name):
    spec = importlib.util.spec_from_file_location(f'playground_{name}', INPUTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lerobot = _load('lerobot')
SPECS = json.loads(lerobot.SPEC_FILE.read_text(encoding='utf-8'))


class LeRobotConvertTests(unittest.TestCase):
    def test_named_hands_and_base(self):
        dataset = SPECS['unitreerobotics/G1_WBT_Inspire_Put_Drinks_Into_Fridge']
        wanted = {'left_hand', 'right_hand', 'base_pose', 'left_hand_state', 'right_hand_state', 'base_pose_state', 'recomputed_ee_valid_state'}
        spec = dict(streams={k:v for k,v in dataset['streams'].items() if k in wanted})
        columns = dict(actions={}, states={})
        for name, entry in spec['streams'].items():
            width = len(entry['names'])
            first = [float(i) for i in range(width)]
            second = [v + .25 for v in first]
            if entry['role'] == 'state':first = [v + .1 for v in first]
            columns['actions' if entry['role']=='action' else 'states'][entry['column']] = [first, second] if width > 1 else [first[0], second[0]]
        streams, initial = lerobot.apply_spec(columns, spec)
        self.assertEqual(set(streams), wanted)
        self.assertEqual(streams['left_hand']['names'], ['thumb_oc', 'thumb_lat', 'index', 'middle', 'ring', 'little'])
        self.assertEqual(streams['right_hand']['kind'], 'hand')
        self.assertEqual(streams['base_pose']['rotation'], 'quat_xyzw')
        self.assertEqual(streams['base_pose_state']['source'], 'observation.state.state_base_pose[0:7]')
        self.assertEqual(initial['left_hand'], [.1, 1.1, 2.1, 3.1, 4.1, 5.1])
        self.assertEqual(initial['base_pose'], initial['base_pose_state'])
        self.assertNotEqual(streams['left_hand']['values'][0], initial['left_hand'])

    def test_degrees_preserve_grippers_and_side_order(self):
        spec = SPECS['lerobot/full_folding']
        action = [180.] * 7 + [45.] + [90.] * 7 + [60.]
        state = [0.] * 7 + [20.] + [-90.] * 7 + [30.]
        columns = dict(actions={'action': [action]}, states={'observation.state': [state]})
        streams, initial = lerobot.apply_spec(columns, spec)
        self.assertEqual(streams['right_arm']['names'][0], 'right_joint_1.pos')
        self.assertAlmostEqual(streams['right_arm']['values'][0][0], math.pi)
        self.assertAlmostEqual(streams['left_arm']['values'][0][0], math.pi / 2)
        self.assertEqual(streams['right_gripper']['values'], [[45.]])
        self.assertEqual(initial['right_gripper'], [20.])
        self.assertAlmostEqual(initial['left_arm'][0], -math.pi / 2)
        self.assertEqual(action[0], 180.)

    def test_dataset_specs(self):
        for dataset, spec in SPECS.items():
            with self.subTest(dataset=dataset):
                self.assertTrue(spec['streams'])
                if 'robots_line' in spec:
                    self.assertIsInstance(spec['robots_line'], str)
                    self.assertTrue(spec['robots_line'].strip())
            for name, stream in spec['streams'].items():
                with self.subTest(dataset=dataset, stream=name):
                    self.assertIn('column', stream)
                    self.assertEqual(len(stream['slice']), 2)
                    self.assertTrue(all(type(i) is int for i in stream['slice']))
                    start, stop = stream['slice']
                    self.assertLess(start, stop)
                    self.assertIn(stream['kind'], KINDS)
                    self.assertIn(stream['role'], ('action', 'state'))
                    self.assertEqual(len(stream['names']), stop - start)
                    if stream['kind'].startswith(('base_', 'ee_')):
                        self.assertIn('frame', stream)
                    if stream['kind'] in ('base_pose', 'ee_pose', 'ee_delta'):
                        self.assertIn('rotation', stream)
                    if 'state_stream' in stream:
                        self.assertIn(stream['state_stream'], spec['streams'])
                        self.assertEqual(spec['streams'][stream['state_stream']]['role'], 'state')

    def test_robots_line_in_task(self):
        dataset = 'lerobot/aloha_static_coffee'
        meta = dict(source_dataset=dataset, source_url='test', source_revision='test',
            episode_index=0, license='test', robot='Source robot', task_instruction='Move object',
            views=[dict(name='front', file='front.mp4')])
        columns = dict(actions={'timestamp': [0.], 'action': [[0.] * 14]},
                       states={'timestamp': [0.], 'observation.state': [[0.] * 14]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(lerobot, '_videos'):
            root = Path(tmp)
            lerobot._write(root / 'meta.json', meta)
            lerobot._write(root / 'control.json', columns)
            fallback = dict(SPECS[dataset])
            fallback.pop('robots_line')
            custom = dict(fallback, robots_line='Spec robot')
            lerobot._write(root / 'spec.json', {dataset: custom})
            for label, spec, expected in (
                ('default', None, SPECS[dataset]['robots_line']),
                ('fallback', fallback, 'Source robot.'),
                ('spec', custom, 'Spec robot'),
            ):
                with self.subTest(case=label):
                    out = root / label
                    lerobot.convert(root, out, spec=spec, recording_only=False)
                    self.assertIn('Robots: ' + expected, (out / 'task.md').read_text().splitlines())
            out = root / 'cli'
            with patch.object(sys, 'argv', ['lerobot', str(root), str(out),
                    '--spec', str(root / 'spec.json'), '--robots', 'CLI robot']):
                lerobot.main()
            self.assertIn('Robots: CLI robot', (out / 'task.md').read_text().splitlines())
