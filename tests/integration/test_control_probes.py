"""The probe rollouts behind EFF-07/08 and RBS-03/04 (app.evaluation.control_probes) on a recorded TaskEnv episode: a
rerun reproduces it, a mid-episode restore on a fresh worker continues it identically, and derived streams replay
from the reset with finite states."""
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from ars.app.evaluation.control_probes import probe
from ars.base.records.samples import read_samples
from ars.env import EnvConfig, open_env

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT/'examples/playground/rl-reach/task.json'
PLAN = [dict(actuator1=.4, actuator2=.3, actuator4=-1.9), 12, dict(actuator8=0.), 8, dict(actuator6=2.0, actuator7=.3), 10]


def finite(rows):
    return all(math.isfinite(v) for row in rows for q in row['body_q'] for v in q)


class ControlProbes(unittest.TestCase):
    def test_rerun_resume_and_derived_streams(self):
        config = EnvConfig(device=os.environ.get('ARS_TEST_DEVICE', 'cpu'))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            with open_env(TASK, config) as env:
                env.reset()
                for item in PLAN:
                    if isinstance(item, dict):
                        env.step(dict(name='actuators', payload=dict(instance='arm', values=item)))
                    else:
                        env.step(dict(name='step', payload=dict(count=item)))
                env._trial('finish')
                env.active = False
                samples = Path(tmp)/'episode.npz'
                shutil.copyfile(env.samples, samples)
            kinds = ['rerun', 'resume', 'truncate', 'time_compression', 'oscillation', 'limit_pull', 'sweep']
            record = probe(TASK, samples, kinds, config=config, work=Path(tmp)/'streams', reruns=1, resume_steps=10)
            runs = record['runs']
            rerun, = runs['rerun']
            self.assertTrue(rerun['stream_identical'], rerun)
            self.assertTrue(rerun['identical'], rerun)
            self.assertEqual(rerun['first_success'], record['recorded']['first_success'])
            resume = runs['resume']
            self.assertEqual(resume['resume_steps'], 10)
            self.assertEqual(resume['compare']['steps'], 10)
            self.assertTrue(resume['compare']['identical'], resume['compare'])
            self.assertEqual(runs['truncate']['applicable'], record['recorded']['first_success'] is not None)
            self.assertFalse(runs['sweep']['applicable'])
            for kind in ('time_compression', 'oscillation', 'limit_pull'):
                run = runs[kind]
                self.assertTrue(run['applicable'] and not run.get('error'), (kind, run))
                rows = read_samples(run['samples'], ('step', 'body_q'))
                self.assertGreater(len(rows), 5, kind)
                self.assertTrue(finite(rows), kind)
            self.assertEqual(read_samples(runs['time_compression']['samples'], ('step',))[-1]['step'], 15)


if __name__ == '__main__':
    unittest.main()
