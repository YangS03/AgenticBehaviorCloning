"""MuJoCo 4 elasto-plastic springs (springyield) through ARS scenes on MuJoCo C (cpu) and MuJoCo-Warp (cuda:0).

The playground wire: the plastic joint's spring rest must end at peak deflection minus the yield angle, the elastic twin
must spring back. The plastic state must survive a checkpoint round trip (it is part of mjSTATE_INTEGRATION) and return
to the compiled rest on reset. A tendon springyield must reach the compiled model too."""
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
TENDON = """<mujoco model="tendon"><compiler angle="radian"/><worldbody><body name="base"><geom type="box" size=".02 .02 .02" mass="1"/>
<body name="a"><joint name="ja" type="slide" axis="1 0 0"/><geom type="sphere" size=".01" mass=".1"/></body></body></worldbody>
<tendon><fixed name="t" stiffness="10" springlength="0" springyield=".03"><joint joint="ja" coef="1"/></fixed></tendon>
<keyframe><key name="home"/></keyframe></mujoco>"""


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXAMPLE = load('plasticity_example', ROOT / 'examples/mechanics/mujoco4-plasticity/run.py')


def plastic(rigid):
    return np.array(rigid.mj_data.plastic) if rigid.use_mujoco_cpu else rigid.mjw_data.plastic.numpy()[0].astype(float)


class Plasticity(unittest.TestCase):
    def example(self, device):
        with tempfile.TemporaryDirectory() as tmp:
            report = EXAMPLE.run(tmp, device=device)
        p, e = report['plastic'], report['elastic']
        self.assertLess(p['rest_error_deg'], .01)
        self.assertGreater(p['rest_deg'][0], 10.)   # the root joint yielded and kept the bend
        self.assertGreater(p['tip_drop_m'], 2.5 * e['tip_drop_m'])
        self.assertLess(e['tip_drop_m'], .05)   # the elastic twin springs back to its gravity sag
        return report

    def build(self, tmp, device, checkpoints=False):
        config, _ = load_project(EXAMPLE.scene(Path(tmp), camera=False))
        ex = compile_scene(config, device=device, use_cuda_graph=False, cache=Path(tmp) / 'cache', checkpoints=checkpoints)
        self.addCleanup(ex.close)
        return ex

    def drive(self, ex, start, steps):
        for step in range(start, start + steps):
            target = EXAMPLE.press(step / EXAMPLE.CONTROL_HZ)
            ex.robots.set_actuator_controls('rig', {'press_plastic': target, 'press_elastic': target})
            ex.step()

    def checkpoint_and_reset(self, device):
        with tempfile.TemporaryDirectory() as tmp:
            ex = self.build(tmp, device, checkpoints='boundaries')   # capture/restore at paused boundaries
            rigid = ex.solver
            rest = plastic(rigid).copy()
            self.drive(ex, 0, 120)   # mid-press: the root joint has yielded
            saved, at_save = ex.capture_checkpoint(), plastic(rigid).copy()
            self.assertGreater(np.abs(at_save - rest).max(), math.radians(5))
            self.drive(ex, 120, 200)
            reference = (plastic(rigid).copy(), ex.state_0.joint_q.numpy().copy())
            ex.restore_checkpoint(saved)
            np.testing.assert_array_equal(plastic(rigid), at_save)
            self.drive(ex, 120, 200)
            np.testing.assert_array_equal(plastic(rigid), reference[0])
            np.testing.assert_array_equal(ex.state_0.joint_q.numpy(), reference[1])
            ex.reset()
            np.testing.assert_array_equal(plastic(rigid), rest)

    def tendon(self, device):
        packs = load('ex_s1_fixtures', ROOT / 'tests/fixtures/ex_s1_fixtures.py')
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(packs.MODELS, {'t/tendon.xml': TENDON}), patch.dict(packs.PACKS, {'tendon': ('t/tendon.xml', {'home': 'home'})}):
                fixture = packs.build(tmp)
            config = packs.scene(model_robots=[packs.instance(fixture, 'tendon', 'tendon', position=(0, 0, .5))])
            ex = compile_scene(SceneConfig.from_dict(config), device=device, use_cuda_graph=False, cache=Path(tmp))
            try:
                m = ex.solver.mj_model
                self.assertEqual(m.nplastic, 2)   # a tendon spring rest is a [low, high] deadband: two plastic entries
                self.assertAlmostEqual(float(m.tendon_springyield[0]), .03, places=6)
                self.assertEqual(int(m.tendon_plasticadr[0]), 0)
            finally:
                ex.close()

    def test_cpu(self):
        self.example('cpu')
        self.checkpoint_and_reset('cpu')
        self.tendon('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        cpu, cuda = self.example('cpu'), self.example('cuda:0')
        self.assertLess(max(abs(a - b) for a, b in zip(cpu['plastic']['rest_deg'], cuda['plastic']['rest_deg'])), .01)
        self.checkpoint_and_reset('cuda:0')
        self.tendon('cuda:0')


if __name__ == '__main__':
    unittest.main()
