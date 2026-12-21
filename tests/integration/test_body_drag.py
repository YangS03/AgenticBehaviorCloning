"""Generic body spatial drag through the simulation (editor articulation handles), on the articulation-debug scene.

The scene (examples/dev/articulation-debug/cabinet.py) has a correct cabinet, a copy with deliberately wrong
joints and a Franka Panda. A link is pulled by a spring; only its joints, limits and contacts decide the motion,
so the correct drawer slides out to its limit while the misconfigured one does not follow. The Franka is driven
through its TCP target: it is not described as an articulation and its links are refused.
"""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = '0' * 40
spec = importlib.util.spec_from_file_location('articulation_cabinet', ROOT / 'examples/dev/articulation-debug/cabinet.py')
cabinet = importlib.util.module_from_spec(spec); spec.loader.exec_module(cabinet)


SCENE = None


def setUpModule():
    # One generated scene for both classes, under a short run directory (see cabinet.write_source).
    global SCENE
    ctx = RunContext.create(task_id='bd', candidate_commit=HEAD, repository=ROOT)
    SCENE = cabinet.build(ctx.temporary / 'ad', ROOT)


def yaw(q):
    return 2 * math.atan2(q[2], q[3])


class BodyDragPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.config.enable_cuda = False
        cls.ctx = RunContext.create(task_id='body-drag', candidate_commit=HEAD, repository=ROOT)
        cls.e = compile_scene(load_project(SCENE)[0], device='cpu', use_cuda_graph=False, cache=cls.ctx.cache)
        cls.labels = [str(label) for label in cls.e.model.body_label]

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def setUp(self):
        self.e.release_body(); self.e.reset(); self.e.step(20)

    def label(self, entity, link):
        (match,) = [label for label in self.labels if label.startswith(entity + '/') and label.split('/')[-1] == link]
        return match

    def pose(self, label):
        with self.e.read_state() as state:
            return state.body_q.numpy()[self.labels.index(label)].astype(float)

    def pull(self, label, position, quaternion, steps=200):
        result = self.e.drag_body(label, [float(v) for v in position], [float(v) for v in quaternion], generation=self.e.generation)
        self.assertEqual(result['body'], label)
        self.e.step(steps)
        return self.pose(label)

    def test_correct_drawer_slides_out_along_its_axis_and_stops_at_the_limit(self):
        label = self.label('cabinet', 'drawer'); start = self.pose(label); carcass = self.pose(self.label('cabinet', 'carcass'))
        end = self.pull(label, start[:3] + [.5, 0, 0], start[3:])
        self.assertAlmostEqual(end[0] - start[0], .3, delta=.01)  # range 0..0.3 m
        np.testing.assert_allclose(end[1:3], start[1:3], atol=3e-3)  # no motion across the slide
        np.testing.assert_allclose(self.pose(self.label('cabinet', 'carcass')), carcass, atol=1e-6)  # carcass is welded

    def test_misconfigured_drawer_does_not_follow_an_outward_pull(self):
        label = self.label('cabinet_misconfigured', 'drawer'); start = self.pose(label)
        end = self.pull(label, start[:3] + [.5, 0, 0], start[3:])
        self.assertLess(abs(end[0] - start[0]), .005)  # its slide axis is z: x is a constrained direction

    def test_right_door_turns_about_its_hinge_up_to_the_limit(self):
        label = self.label('cabinet', 'right_door'); start = self.pose(label)
        turn = [0, 0, math.sin(1.), math.cos(1.)]  # +2 rad about z, beyond the 1.6 rad limit
        end = self.pull(label, start[:3], turn, steps=300)
        self.assertGreater(yaw(end[3:]), 1.4); self.assertLess(yaw(end[3:]), 1.6 + .03)
        np.testing.assert_allclose(end[:3], start[:3], atol=3e-3)  # the hinge holds the anchor

    def test_misconfigured_right_door_cannot_open_outwards(self):
        label = self.label('cabinet_misconfigured', 'right_door'); start = self.pose(label)
        end = self.pull(label, start[:3], [0, 0, math.sin(1.), math.cos(1.)], steps=300)
        self.assertLess(yaw(end[3:]), .03)  # range -1.6..0: the limit stops it at 0

    def test_robot_link_is_refused(self):
        robots = [binding.instance for binding in self.e.model_bindings]
        self.assertEqual(robots, ['arm'])
        link = next(label for label in self.labels if label.startswith('arm/') and self.e._body_drag.movable(self.labels.index(label)))
        with self.assertRaisesRegex(ValueError, "robot 'arm'"):
            self.e.drag_body(link, self.pose(link)[:3].tolist(), self.pose(link)[3:].tolist(), generation=self.e.generation)
        self.assertIsNone(self.e._body_drag.dragger); self.assertIsNone(self.e.body_drag_state())

    def test_welded_body_is_refused_and_release_drops_the_kernel(self):
        with self.assertRaisesRegex(ValueError, 'welded'):
            self.e.drag_body(self.label('cabinet', 'carcass'), [0, 0, 0], [0, 0, 0, 1], generation=self.e.generation)
        self.assertIsNone(self.e._body_drag.dragger)
        label = self.label('cabinet', 'drawer'); p = self.pose(label).tolist()
        self.e.drag_body(label, p[:3], p[3:], generation=self.e.generation)
        self.assertIsNotNone(self.e._body_drag.dragger)
        self.assertEqual(self.e.body_drag_state()['body'], label)
        self.e.release_body()
        self.assertIsNone(self.e._body_drag.dragger); self.assertIsNone(self.e.body_drag_state())
        with self.assertRaisesRegex(ValueError, 'generation'):
            self.e.drag_body(label, p[:3], p[3:], generation=self.e.generation + 1)


class BodyDragService(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='body-drag-service', candidate_commit=HEAD, repository=ROOT)
        self.e = compile_scene(load_project(SCENE)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(self.e.close)
        self.s = CommandService(self.e, RunContext.create(task_id='body-drag-service-run', candidate_commit=HEAD, repository=ROOT))

    def send(self, name, payload):
        self.n = getattr(self, 'n', 0) + 1
        return self.s.execute(dict(schema='ars.command.v1', request_id='r' + str(self.n), generation=self.e.generation, name=name, payload=payload))

    def test_description_is_read_from_the_model(self):
        r = self.send('articulation_info', {})
        self.assertEqual(r['status'], 'APPLIED', r)
        info = r['data']; entities = {e['entity_id']: e for e in info['entities']}
        self.assertEqual(sorted(entities), ['cabinet', 'cabinet_misconfigured'])  # the robot is TCP-controlled: not described
        self.assertTrue(all(e['kind'] == 'object' for e in entities.values()))
        self.assertFalse(any(b['label'].startswith('arm/') for e in entities.values() for b in e['bodies']))
        self.assertTrue(info['drag']['supported'])
        for name, axis, limits in (('cabinet', [1., 0., 0.], (0., .3)), ('cabinet_misconfigured', [0., 0., 1.], (0., .3))):
            (slide,) = [j for j in entities[name]['joints'] if j['type'] == 'PRISMATIC']
            self.assertEqual(slide['dofs'][0]['axis'], axis)
            self.assertAlmostEqual(slide['dofs'][0]['lower'], limits[0]); self.assertAlmostEqual(slide['dofs'][0]['upper'], limits[1])
        bodies = {b['link_id'].split('/')[-1]: b for b in entities['cabinet']['bodies']}
        self.assertFalse(bodies['carcass']['movable']); self.assertTrue(bodies['drawer']['movable'])
        self.assertTrue(all(not e['equalities'] and not e['actuators'] for e in entities.values()))

    def test_drag_release_and_history_through_commands(self):
        self.assertNotIn('body_drag', self.s.publish_state())  # idle state unchanged
        label = next(l for l in map(str, self.e.model.body_label) if l.startswith('cabinet/') and l.endswith('/drawer'))
        with self.e.read_state() as state: p = state.body_q.numpy()[list(map(str, self.e.model.body_label)).index(label)].tolist()
        r = self.send('body_drag', dict(body=label, position=[p[0] + .2, p[1], p[2]], quaternion=p[3:]))
        self.assertEqual(r['status'], 'APPLIED', r)
        held = self.s.publish_state()['body_drag']
        self.assertEqual(held['body'], label); self.assertTrue(held['active'])
        self.assertEqual(self.send('body_drag', dict(body='no/such/body', position=[0, 0, 0], quaternion=[0, 0, 0, 1]))['status'], 'REJECTED')
        labels = list(map(str, self.e.model.body_label))
        arm = next(l for i, l in enumerate(labels) if l.startswith('arm/') and self.e._body_drag.movable(i))
        r = self.send('body_drag', dict(body=arm, position=[0, 0, 0], quaternion=[0, 0, 0, 1]))
        self.assertEqual(r['status'], 'REJECTED'); self.assertIn("robot 'arm'", r['error'])
        self.assertEqual(self.s.publish_state()['body_drag']['body'], label)  # the held drawer drag is untouched
        r = self.send('release_body_drag', {})
        self.assertEqual(r['status'], 'APPLIED', r)
        self.assertNotIn('body_drag', self.s.publish_state())
        self.assertIsNone(self.e._body_drag.dragger)


if __name__ == '__main__':
    unittest.main()
