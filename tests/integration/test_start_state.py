"""Seeded task start states on a worker TaskEnv: same seed same start, checked draws, owner-only values.

Scene: the powered fan with a free block beside it and a block stacked on another. The stacked block's range is wider
than its support, so some draws leave it unsupported: the rest check rejects them and the next attempt is drawn.
ARS_TEST_DEVICE selects the device (cpu default; cuda runs the same checks on the GPU).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from ars.env import EnvConfig, open_env

ROOT = Path(__file__).resolve().parents[2]
BLOCKS = [dict(name='block', position=[.35, 0., .05], half_extents=[.05, .05, .05], density=500.),
          dict(name='base', position=[-.35, 0., .05], half_extents=[.05, .05, .05], density=500.),
          dict(name='top', position=[-.35, 0., .15], half_extents=[.05, .05, .05], density=500.)]
SPEC = {'objects': [{'bodies': ['block'], 'x_m': [-.03, .03], 'y_m': [-.03, .03], 'yaw_deg': [-30, 30]},
                    {'bodies': ['top'], 'x_m': [-.07, .07]}],
        'joints': [{'joint': 'fan/toggle', 'offset': [-.1, .05]}],
        'attempts': 12, 'settle_steps': 30}


def scene(folder, start=SPEC, threads=None):
    shutil.copytree(ROOT/'examples/articulated/powered-joint', folder)
    path = folder/'scene.json'
    data = json.loads(path.read_bytes())
    data['bodies'] = BLOCKS
    if threads:
        path_behavior = folder/'behavior.json'
        path_behavior.write_text(json.dumps(dict(json.loads(path_behavior.read_bytes()), threads=threads)))
    path.write_text(json.dumps(data))
    task = json.loads((folder/'task.json').read_bytes())
    task.update(scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), start_state=start)
    (folder/'task.json').write_text(json.dumps(task))
    return path, folder/'task.json'


def pose(observation, label):
    names = observation['body_names']
    return np.asarray(observation['body_q'][names.index(label)], float)


class SeededStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP'])
        cls.device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        cls.source = scene(Path(cls.tmp.name)/'scene')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def episodes(self, seeds, tier='privileged'):
        out = []
        with open_env(self.source, EnvConfig(device=self.device, tier=tier, use_cuda_graph=False)) as env:
            for seed in seeds:
                observation, status = env.reset(seed)
                self.assertFalse(status.done)
                out.append((observation, env.start_state, env.evaluate()))
        return out

    def test_same_seed_same_start(self):
        first = self.episodes([3, 4, 3])
        again = self.episodes([3])
        (a, ra, _), (b, rb, _), (c, rc, _) = first
        self.assertEqual(ra, rc)                        # same seed, same worker
        self.assertEqual(ra, again[0][1])               # same seed, fresh worker
        self.assertNotEqual(ra['digest'], rb['digest'])  # another seed, another start
        self.assertEqual(a['step'], 0)
        np.testing.assert_array_equal(np.asarray(a['body_q']), np.asarray(c['body_q']))
        np.testing.assert_array_equal(np.asarray(a['body_q']), np.asarray(again[0][0]['body_q']))
        # The drawn offset is where the block starts (yaw about its own origin, the default pivot).
        moved = ra['objects'][0]
        self.assertAlmostEqual(float(pose(a, 'block')[0]), .35 + moved['x_m'], places=5)
        self.assertAlmostEqual(float(pose(a, 'block')[1]), moved['y_m'], places=5)

    def test_checked_draws(self):
        rows = self.episodes(range(6))
        rejected = [r for _, record, _ in rows for r in record['rejected']]
        self.assertTrue(any(r['reason'] == 'settle' for r in rejected), rejected)  # the wide stack range falls off
        for observation, record, _ in rows:
            self.assertFalse(record['fallback'])
            top, base = pose(observation, 'top'), pose(observation, 'base')
            # accepted: still resting on its support, never started inside it
            self.assertLess(np.abs(top[:2] - base[:2]).max(), .05 + 1e-6)
            self.assertAlmostEqual(float(top[2]), .15, delta=.002)
            for row in record['rejected']:
                self.assertLess(row['attempt'], record['attempt'])

    def test_screwed_pair_moves_as_a_whole(self):
        # The top block is screwed one turn into the base: the hidden thread carrier has to move with the pair, or the
        # rest check rejects every draw and the episode falls back to the scene's own start.
        thread = dict(id='screw', part=dict(body='top', anchor=[0, 0, -.05], axis=[0, 0, -1]),
                      counterpart=dict(body='base', anchor=[0, 0, .053], axis=[0, 0, -1]),
                      lead=.003, handedness='right', turns=1.5, initial_turns=1.)
        source = scene(Path(self.tmp.name)/'screwed', threads=[thread], start={'objects': [
            {'bodies': ['base', 'top'], 'x_m': [-.03, .03], 'y_m': [-.03, .03], 'yaw_deg': [-30, 30]}]})
        with open_env(source, EnvConfig(device=self.device, tier='privileged', use_cuda_graph=False)) as env:
            for seed in range(3):
                observation, _ = env.reset(seed)
                record = env.start_state
                self.assertEqual((record['fallback'], record['rejected']), (False, []))
                moved = record['objects'][0]
                for name, z in (('base', .05), ('top', .15)):
                    np.testing.assert_allclose(pose(observation, name)[:3],
                                               [-.35 + moved['x_m'], moved['y_m'], z], atol=1e-4)

    def test_policy_never_sees_the_draw(self):
        (observation, record, _), = self.episodes([5], tier='policy')
        self.assertIsNotNone(record)                    # the owner keeps it
        self.assertNotIn('body_q', observation)
        self.assertNotIn('joint_q', observation)
        text = json.dumps(observation)
        self.assertNotIn(record['digest'], text)
        self.assertNotIn('start_state', text)


if __name__ == '__main__':
    unittest.main()
