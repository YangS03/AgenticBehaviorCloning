"""Worker TaskEnv on a powered fan and an FBA sheet."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from ars.env import EnvConfig, open_env

ROOT = Path(__file__).resolve().parents[2]


class TaskEpisode(unittest.TestCase):
    def episode(self, folder, goal, label, steps, success_step):
        scene = folder/'scene.json'
        data = json.loads(scene.read_bytes())
        rig = json.loads((ROOT/'tests/fixtures/camera-rig.json').read_bytes())
        rig['cameras'] = rig['cameras'][:1]
        data.update(camera_rig=rig, camera_renderer='newton_warp')
        scene.write_text(json.dumps(data))
        task = folder/'task.json'
        task.write_text(json.dumps(dict(schema='ars.task.v1', name=label, scene=scene.name,
                             scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(), goal=goal,
                             instructions=[label], max_steps=steps+1)))
        with open_env((scene,task), EnvConfig(device=os.environ.get('ARS_TEST_DEVICE','cpu'))) as env:
            _, initial = env.reset(seed=7)
            self.assertFalse(initial.done)
            result = env.step(dict(name='step',payload=dict(count=steps)))
            self.assertTrue(result.terminated, result.eval)
            self.assertEqual(result.reward, 1.)
            self.assertEqual(result.eval,env.evaluate())
            self.assertEqual(result.eval.step,success_step)
            image, = env.render().values()
            self.assertGreater(len(image),100)
            ref = env.checkpoint()
            _, restored = env.restore(ref)
            self.assertEqual(restored,result.eval)
        self.assertEqual(env.close()['status'],'CLOSED')

    def test_fan(self):
        source = ROOT/'examples/articulated/powered-joint'
        goal = json.loads((source/'task.json').read_bytes())['goal']
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as tmp:
            folder = Path(tmp)/'fan'
            shutil.copytree(source,folder)
            self.episode(folder,goal,'fan-speed',100,30)

    def test_falling_sheet(self):
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as tmp:
            folder = Path(tmp)
            shutil.copyfile(ROOT/'examples/soft-goods/deformables/fba/cloth.json',folder/'scene.json')
            goal = dict(kind='particle_set_axis',subject='neutral_sheet/tip',index=2,stat='mean',upper=.45)
            self.episode(folder,goal,'sheet-fall',40,5)
