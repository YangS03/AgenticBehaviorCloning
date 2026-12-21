"""Isolated free-body pairs and a damped selector on the lane's MuJoCo backend."""
from dataclasses import replace
import math
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene


EXAMPLE = Path(__file__).resolve().parents[2] / 'examples/mechanics/passive-forces/scene.json'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


def pair(law, substeps):
    bodies = [dict(name=name, half_extents=[.01]*3, position=[x, 0, .2], density=7800.)
              for name, x in [('catch', 0.), ('part', .08)]]
    return SceneConfig.from_dict(dict(schema_version=1, solver='mujoco', bodies=bodies, gravity=0.,
                                      control_hz=100., substeps=substeps, passive_forces=law))


class PassiveForceTests(unittest.TestCase):
    def build(self, config, checkpoints=False):
        live = compile_scene(config, device=DEVICE, use_cuda_graph=DEVICE != 'cpu',
                             cache=Path(os.environ['ARS_TEST_TMP']), checkpoints=checkpoints)
        self.addCleanup(live.close)
        return live

    def test_magnetic_snap(self):
        for steps in (4, 8):
            row = dict(body_a='catch', body_b='part', clamp_distance=.03, force_at_clamp=2., exponent=4.)
            e = self.build(pair(dict(magnets=[row]), steps))
            for i in range(100):
                e.step()
                x = e.state_1.body_q.numpy()[:, 0]
                f = e.state_1.body_f.numpy()[:, 0]
                r = x[1] - x[0]
                expected = 2*(.03/max(.03,r))**4
                np.testing.assert_allclose(f, [expected, -expected], rtol=2e-5)
                if r <= .0205:
                    break
            self.assertLessEqual(r, .0205)
            print(f'magnet substeps={steps} contact by {(i+1)/100:g} s')

    def test_linear_spring_frequency(self):
        law = dict(linear_springs=[dict(body_a='catch', body_b='part', rest_length=.07, stiffness=4.)])
        expected = math.sqrt(2*4/(7800*.02**3))/(2*math.pi)
        for steps in (4, 8):
            e = self.build(pair(law, steps))
            gap = []
            for _ in range(190):
                e.step()
                gap.append(np.diff(e.state_0.body_q.numpy()[:, 0])[0]-.07)
            crossings = [i - gap[i]/(gap[i+1]-gap[i]) for i in range(len(gap)-1) if gap[i] < 0 <= gap[i+1]]
            frequency = 100 / np.mean(np.diff(crossings))
            print(f'spring substeps={steps} {frequency:.6f} Hz vs {expected:.6f}')
            self.assertAlmostEqual(frequency, expected, delta=.005*expected)

    def test_detent_click_restore(self):
        config, _ = load_project(EXAMPLE)
        for substeps in (4, 8):
            self.check_click(replace(config, substeps=substeps))

    def check_click(self, config):
        e = self.build(config, 'boundaries')
        drive = lambda torque: e.robots.set_actuator_controls('knob', {'hand': torque})
        coord = e.model_bindings[0].coordinates['turn']
        angle = lambda: float(e.state_0.joint_q.numpy()[coord])
        drive(.02)
        e.step(60)
        held = angle()
        self.assertAlmostEqual(held, math.asin(.5)/(2*math.pi), delta=.005)
        drive(.08)
        for _ in range(100):
            e.step()
            if angle() > .52:
                break
        self.assertGreater(angle(), .52)
        drive(0.)
        checkpoint = e.capture_checkpoint()
        e.step(100)
        self.assertAlmostEqual(angle(), 1., delta=.01)
        print(f'detent substeps={config.substeps} held={held:.7f} rad settled={angle():.7f} rad')
        goal = Goal.parse(dict(kind='relative_pose', subject='knob/dial', frame='knob/housing', position=[0, 0, .025],
                               quaternion=[0, 0, math.sin(.5), math.cos(.5)], position_tolerance=.001,
                               angle_tolerance=.01))
        goal.bind(config)
        self.assertTrue(GoalEvaluator(goal)(e.snapshot()).success)
        expected = e.capture_checkpoint()
        e.restore_checkpoint(checkpoint)
        e.step(100)
        self.assertEqual(e.capture_checkpoint().fields, expected.fields)
        e.reset()
        self.assertAlmostEqual(angle(), 0., delta=1e-6)
