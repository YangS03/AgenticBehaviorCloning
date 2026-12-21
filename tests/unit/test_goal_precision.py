import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ars.app.evaluation.trial import Trial
from ars.base.tasks.definition import Budgets, Goal
from ars.base.tasks.goals import BOUND_ULPS, FLOAT32_EPS, GoalEvaluator, at_most, held_for, within
from ars.world.physics.probes.step_watch import GOAL, Watcher

CLOCK = SimpleNamespace(monotonic=lambda: 0.)
NAMES = ['drill', 'can', 'table']
# L2b: the drill and the can stand upright on the table: their z axis along the table's (cosine in [cos 20 deg, 1]).
UPRIGHT = [dict(kind='object_link_axis', subject=name, frame='table', index=2, axis=2, lower=math.cos(math.radians(20)), upper=1.)
           for name in ('drill', 'can')]
SIDEWAYS = [dict(kind='object_link_axis', subject=name, frame='table', index=0, axis=0, lower=.99, upper=1.)
            for name in ('drill', 'can')]
GOAL_RAW = dict(kind='hold_for', seconds=1., of=[dict(kind='all', of=UPRIGHT + SIDEWAYS)])


def quaternion(scale, angle=1.1):
    """A yaw of `angle` as float32 components scaled `scale` off unit length (float32 state drift)."""
    q = np.array([0, 0, math.sin(angle/2)*scale, math.cos(angle/2)*scale], dtype=np.float32)
    return [float(v) for v in q]


def snapshot(step, scale=1 + 6e-8):
    q = quaternion(scale)
    return dict(worker_session_id='w', generation=0, step=step, time_s=step/60, body_names=NAMES,
                body_q=[[0, 0, 1, *q], [.2, 0, 1, *q], [0, 0, 0, *q]], playback=dict(running=False), health=dict(valid=True))


def raw_cosine(state):
    """The L2b reading: the x-axis direction cosine from the unnormalised quaternions, no clamp."""
    def matrix(q):
        x, y, z, w = q
        return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    a, b = matrix(state['body_q'][0][3:]), matrix(state['body_q'][2][3:])
    return sum(b[k][0]*a[k][0] for k in range(3))


def make_trial(goal=GOAL_RAW):
    task = SimpleNamespace(goal=Goal.parse(goal), budgets=Budgets(), max_steps=100000)
    payload = dict(task='task.json', period_s=1/60, agents=False, usage={}, samples=None, plan_goals={}, rollout=False,
                   goal_evaluation=False)
    with patch('ars.app.evaluation.trial.load_task', return_value=task):
        return Trial(payload, 60)


class GoalPrecisionTests(unittest.TestCase):
    def test_l2b_reproduced_raw_cosine_exceeds_one(self):
        # The case itself: the unnormalised projection is above the bound by about one float32 epsilon.
        excess = raw_cosine(snapshot(0)) - 1
        self.assertGreater(excess, 5e-8)
        self.assertLess(excess, 2*FLOAT32_EPS)

    def test_bounded_cosines_are_clamped_and_round_off_is_inside(self):
        verdict = GoalEvaluator(Goal.parse(dict(kind='all', of=UPRIGHT + SIDEWAYS)))(snapshot(0))
        self.assertTrue(verdict.success, verdict.metrics)
        for label in ('goal.2', 'goal.3'):
            self.assertLessEqual(verdict.metrics[label + '.value'], 1.)

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_trial_ends_on_the_l2b_samples_and_the_goal_watcher_agrees(self):
        trial = make_trial()
        trial.start(snapshot(51668))
        watcher = Watcher(dict(name='g', kind='goal'), GOAL, lambda state, cache: [trial.goal_view()[f] for f in GOAL])
        for step in range(51669, 51748):
            if trial.verdict is not None:break
            trial.observe(snapshot(step))
            watcher.record(step, watcher.read(None, {}))
        self.assertEqual(trial.verdict['state'], 'succeeded')
        self.assertIn(trial.verdict['coord']['step'], (51728, 51729))   # hold_for 1 s at 60 Hz samples
        view = trial.goal_view()
        self.assertEqual((view['success'], view['met'], view['predicates'], view['unmet']), (1., 4, 4, []))
        self.assertEqual(watcher.last[1:4], [1., 4., 4.])

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_goal_view_names_the_failing_leaf_with_its_value(self):
        trial = make_trial()
        state = snapshot(0)
        state['body_q'][0][3:] = quaternion(1., angle=1.6)   # the drill turned 29 deg against the table
        trial.start(state)
        view = trial.goal_view()
        self.assertEqual(view['success'], 0.)
        self.assertEqual([row['label'] for row in view['unmet']], ['goal.0.2'])
        self.assertLess(view['unmet'][0]['value'], .99)
        self.assertEqual((view['unmet'][0]['lower'], view['unmet'][0]['upper']), (.99, 1.))

    def test_real_excess_still_fails(self):
        for value in (1 + 10*FLOAT32_EPS, 1.0001):
            self.assertFalse(within(value, .9, 1.))
        self.assertTrue(within(1 + (BOUND_ULPS - .5)*FLOAT32_EPS, .9, 1.))
        self.assertTrue(within(np.float32(1) + np.float32(FLOAT32_EPS), .9, 1.))
        self.assertFalse(within(np.float64(1) + 1e-9, .9, 1.))          # float64 values take float64's epsilon
        self.assertTrue(at_most(.02 + 1e-9, .02))
        self.assertFalse(at_most(.0201, .02))
        self.assertFalse(within(2, 0, 1))                                # integer counts compare exactly
        self.assertTrue(within(1000.0001, 0, 1000.))                     # the slack scales with the bound

    def test_slack_is_relative_without_an_absolute_floor(self):
        # Review of 1150e0d9c: max(1, |bound|) gave 4.8e-7 of slack to every bound, so an empty piece (0 m^3) passed a
        # 4e-7 m^3 lower bound. The slack is relative to the bound's own scale.
        self.assertFalse(within(0., 4e-7, 1e-5))
        self.assertTrue(within(4e-7 * (1 - FLOAT32_EPS), 4e-7, 1e-5))
        self.assertFalse(within(4e-7 * (1 - 10*FLOAT32_EPS), 4e-7, 1e-5))
        self.assertFalse(within(1e-12, -1., 0.))                         # a 0 bound compares exactly
        self.assertTrue(within(0., -1., 0.))

    def test_hold_for_uses_the_comparator(self):
        # float32 time: 1 s held over 60 samples reads 0.99999994 s.
        held = float(np.float32(61/60)) - float(np.float32(1/60))
        self.assertLess(held, 1.)
        self.assertTrue(held_for(held, 1.))
        self.assertFalse(held_for(1. - 1/60, 1.))
        evaluator = GoalEvaluator(Goal.parse(dict(kind='hold_for', seconds=1., of=[UPRIGHT[0]])))
        for step in (1, 61):
            state = snapshot(step)
            state['time_s'] = float(np.float32(step/60))
            verdict = evaluator(state)
        self.assertTrue(verdict.success, verdict.metrics)

    def test_particle_axis_in_a_body_frame_normalises_its_quaternion(self):
        from ars.base.tasks.particle_goals import particle_value
        tilt = [1.01*math.sin(.25), 0, 0, 1.01*math.cos(.25)]   # 0.5 rad about x, 1% off unit length
        state = dict(body_names=['table'], body_q=[[0, 0, 0, *tilt]],
                     particle_spans=[dict(name='cloth', start=0, end=2)], particle_q=[[0, 0, .5], [0, 0, .7]])
        goal = SimpleNamespace(kind='particle_set_axis', subject='cloth', frame='table', index=2, stat='mean')
        self.assertAlmostEqual(particle_value(goal, state), .6*math.cos(.5), places=12)

    @patch('ars.app.evaluation.trial.time', CLOCK)
    def test_goal_view_of_an_unmet_relative_pose_shows_its_tolerances(self):
        pose = dict(kind='relative_pose', subject='drill', frame='table', position=[1, 0, 1], quaternion=[0, 0, 0, 1],
                    position_tolerance=.01, angle_tolerance=.1)
        trial = make_trial(pose)
        trial.start(snapshot(0))
        [row] = trial.goal_view()['unmet']
        self.assertEqual((row['kind'], row['position_tolerance'], row['angle_tolerance']), ('relative_pose', .01, .1))
        self.assertNotIn('lower', row)
        self.assertGreater(row['position_error'], .9)

    def test_worker_goal_view_without_a_trial(self):
        import threading
        from ars.app.runtime.session.worker import _Controller
        owner = SimpleNamespace(trial_lock=threading.Condition(), trial=None)
        self.assertIsNone(_Controller.goal_view(owner))
        owner.trial = SimpleNamespace(goal_view=lambda: dict(success=1.))
        self.assertEqual(_Controller.goal_view(owner), dict(success=1.))

    def test_goal_program_agrees_with_the_host_evaluator(self):
        try:
            import torch
            from ars.app.learning.tasks.goal.rewards import GoalProgram
        except ImportError as exc:
            self.skipTest(f'torch unavailable: {exc}')
        goal = Goal.parse(dict(kind='all', of=UPRIGHT + SIDEWAYS))
        state = snapshot(0)
        program = GoalProgram(goal, {'body_names': NAMES}, 1, 'cpu')
        body_q = torch.tensor([state['body_q']], dtype=torch.float32)
        result = program(body_q, torch.zeros((1, 0)), torch.zeros(1), torch.zeros((1, 0)))
        self.assertTrue(bool(result.success[0]))
        self.assertEqual(bool(result.success[0]), GoalEvaluator(goal)(state).success)


if __name__ == '__main__':
    unittest.main()
