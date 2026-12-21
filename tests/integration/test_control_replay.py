"""A TaskEnv episode records its applied control stream in the samples file; app.evaluation.control_replay replays it
on a fresh worker to the same commands and state, from the reset or from a mid-episode checkpoint, and a checkpoint
resume continues the source's stream."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from ars.app.evaluation.control_replay import replay
from ars.base.records.control_stream import contiguous, read_control
from ars.env import EnvConfig, open_env

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT/'examples/playground/rl-reach/task.json'
PLAN = [dict(actuator1=.4, actuator2=.3, actuator4=-1.9), 12, dict(actuator8=0.), 8, dict(actuator6=2.0, actuator7=.3), 10]


class ControlReplay(unittest.TestCase):
    def test_record_resume_and_replay(self):
        config = EnvConfig(device=os.environ.get('ARS_TEST_DEVICE', 'cpu'))
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            with open_env(TASK, config) as env:
                env.reset()
                for k, item in enumerate(PLAN):
                    if isinstance(item, dict):
                        env.step(dict(name='actuators', payload=dict(instance='arm', values=item)))
                    else:
                        env.step(dict(name='step', payload=dict(count=item)))
                    if k == 1:
                        ref = env.checkpoint()
                env._trial('finish')
                env.active = False
                samples = Path(tmp)/'episode.npz'
                shutil.copyfile(env.samples, samples)
                stream = read_control(samples)
                self.assertIsNone(contiguous(stream))
                self.assertEqual((int(stream['arrays']['tick'][0]), int(stream['arrays']['tick'][-1])), (0, 29))
                # Resume from the checkpoint at step 12 and redo the rest: the stream continues the source's prefix.
                env.restore(ref)
                for item in PLAN[2:]:
                    if isinstance(item, dict):
                        env.step(dict(name='actuators', payload=dict(instance='arm', values=item)))
                    else:
                        env.step(dict(name='step', payload=dict(count=item)))
                env._trial('finish')
                env.active = False
                resumed = read_control(env.samples)
                for name in stream['arrays']:
                    if name != 'generation':
                        self.assertEqual(stream['arrays'][name].tolist(), resumed['arrays'][name].tolist(), name)
            result = replay(TASK, samples, config=config)
            # From the mid-episode checkpoint: the resumed replay continues the recorded stream to the same end.
            resumed_replay = replay(TASK, samples, config=config, start=ref)
        self.assertTrue(result['stream_identical'], result)
        self.assertEqual(result['compare']['steps'], 31)
        self.assertTrue(result['compare']['identical'], result['compare'])
        self.assertTrue(resumed_replay['stream_identical'], resumed_replay)
        self.assertEqual(resumed_replay['compare']['last_step'], 30)
        self.assertTrue(resumed_replay['compare']['identical'], resumed_replay['compare'])


if __name__ == '__main__':
    unittest.main()
