"""app.learning.tasks.goal.rewards / app.learning.init_state.samplers: the batched goal agrees exactly with GoalEvaluator; reward signs; SGS sampler."""
import importlib.util
import math
import os
import signal
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from ars.base.contracts.learning.rl_task import REWARD_TERMS
from ars.base.tasks.goals import GoalEvaluator
from ars.app.learning.tasks.goal.rewards import GoalProgram, Reward, RewardInputs
from ars.app.learning.init_state.samplers import ResetSampler
from ars.base.tasks.definition import Goal

BODIES = ['table', 'cup', 'arm/link0/hand', 'bowl']
GOAL = {'kind': 'all', 'of': [
    {'kind': 'body_axis', 'subject': 'cup', 'index': 0, 'lower': -.7, 'upper': .8},
    {'kind': 'object_link_axis', 'subject': 'cup', 'frame': 'bowl', 'index': 1, 'lower': -1., 'upper': 1.},
    {'kind': 'object_link_axis', 'subject': 'cup', 'frame': 'world', 'index': 2, 'axis': 2, 'lower': -.6, 'upper': 1.},
    {'kind': 'relative_pose', 'subject': 'arm/hand', 'frame': 'bowl', 'position': [.1, 0., .2],
     'quaternion': [0., 0., 0., 1.], 'position_tolerance': 1.8, 'angle_tolerance': 2.5},
    {'kind': 'joint', 'subject': 'gripper', 'index': 1, 'lower': -.8, 'upper': .8},
    {'kind': 'once', 'of': [{'kind': 'body_axis', 'subject': 'bowl', 'index': 2, 'lower': -.5, 'upper': 1.}]},
    {'kind': 'hold_for', 'seconds': .03, 'of': [{'kind': 'body_axis', 'subject': 'arm/hand', 'index': 1, 'lower': -.8, 'upper': .9}]},
    {'kind': 'always', 'of': [{'kind': 'body_axis', 'subject': 'table', 'index': 0, 'lower': -.97, 'upper': .97}]},
]}
# A keep condition alone, so its own reward (zero once broken) is compared too.
ALWAYS = {'kind': 'always', 'of': [{'kind': 'object_link_axis', 'subject': 'cup', 'frame': 'world', 'index': 2, 'axis': 2,
                                    'lower': -.9, 'upper': 1.}]}


def snapshot(body_q, joint_q, time_s):
    return {'body_names': BODIES, 'body_q': body_q.tolist(), 'joint_q': joint_q.tolist(), 'time_s': time_s,
            'effectors': [{'id': 'gripper', 'coordinates': [3, 5]}]}


def random_states(rng, worlds):
    body_q = rng.uniform(-1, 1, (worlds, len(BODIES), 7)).astype(np.float32)
    quat = rng.normal(size=(worlds, len(BODIES), 4))
    body_q[..., 3:] = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    return body_q, rng.uniform(-1, 1, (worlds, 8)).astype(np.float32)


class GoalAgreement(unittest.TestCase):
    def test_open_intervals_and_quorums(self):
        leaves = [dict(kind='body_axis',subject='cup',index=0,lower=1),
                  dict(kind='body_axis',subject='cup',index=1,upper=0)]
        bodies = torch.tensor([[[x,y,0,0,0,0,1]] for x,y in [(1.,-1.),(0.,-1.),(0.,1.)]])
        snapshot = dict(body_names=['cup'])
        joints = torch.zeros((3,0))
        for rule in [dict(kind='any'),dict(kind='at_least',fraction=.75),dict(kind='at_least',k=2)]:
            goal = Goal.parse(dict(rule,of=leaves))
            program = GoalProgram(goal,snapshot,3,'cpu')
            result = program(bodies,joints,torch.zeros(3),joints)
            host = [GoalEvaluator(goal)(dict(snapshot,body_q=q.tolist())) for q in bodies]
            self.assertEqual(result.success.tolist(),[v.success for v in host])
            self.assertEqual(result.reward.tolist(),[v.reward for v in host])
            self.assertTrue(torch.isfinite(result.errors).all())
            self.assertEqual(program.interval_error(bodies,joints,joints).tolist(),[0.,1.,2.])
        with self.assertRaisesRegex(ValueError,'host-only'):
            GoalProgram(Goal.parse(dict(kind='sequence',of=leaves)),snapshot,3,'cpu')

    def test_success_and_reward_match_goal_evaluator(self):
        for raw in (GOAL, ALWAYS):
            with self.subTest(goal=raw['kind']):
                self.agree(Goal.parse(raw))

    def agree(self, goal):
        rng, worlds, dt = np.random.default_rng(3), 512, .01
        body_q, joint_q = random_states(rng, worlds)
        program = GoalProgram(goal, snapshot(body_q[0], joint_q[0], 0.), worlds, 'cpu')
        joint_qd = torch.zeros(joint_q.shape)
        evaluators = [GoalEvaluator(goal) for _ in range(worlds)]
        hits = 0
        for step in range(8):
            if step:  # drift the states; some worlds keep, some lose their hold
                body_q[..., :3] += rng.normal(0, .05, body_q[..., :3].shape).astype(np.float32)
                joint_q += rng.normal(0, .05, joint_q.shape).astype(np.float32)
            time_s = np.full(worlds, step * dt)
            result = program(torch.from_numpy(body_q), torch.from_numpy(joint_q), torch.from_numpy(time_s), joint_qd)
            verdicts = [ev(snapshot(body_q[w], joint_q[w], step * dt)) for w, ev in enumerate(evaluators)]
            self.assertEqual(result.success.tolist(), [v.success for v in verdicts], f'step {step}')
            np.testing.assert_allclose(result.reward.numpy(), [v.reward for v in verdicts], rtol=0, atol=1e-12)
            hits += int(result.success.sum())
        self.assertGreater(hits, 0)  # the batch exercises both outcomes
        self.assertLess(hits, 8 * worlds)
        # reset clears the latches and timers like GoalEvaluator.reset
        program.reset(torch.arange(0, worlds, 2))
        for ev in evaluators[::2]:
            ev.reset()
        result = program(torch.from_numpy(body_q), torch.from_numpy(joint_q), torch.from_numpy(np.full(worlds, 8 * dt)), joint_qd)
        self.assertEqual(result.success.tolist(), [ev(snapshot(body_q[w], joint_q[w], 8 * dt)).success for w, ev in enumerate(evaluators)])

    def test_progress_discounted_telescoping_and_episode_boundaries(self):
        gamma = .8
        for device in (['cpu', 'cuda:0'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                goal = Goal.parse({'kind': 'body_axis', 'subject': 'cup', 'index': 0, 'lower': 1., 'upper': 3.})
                body = torch.zeros((4, 4, 7), device=device)
                body[..., 6] = 1.
                joint = torch.zeros((4, 8), device=device)
                program = GoalProgram(goal, {'body_names': BODIES}, 4, device)
                section = {'kind': 'terms', 'terms': dict.fromkeys(REWARD_TERMS, 0.), 'abnormal': {'joint_vel_factor': 2.}}
                section['terms']['progress'] = 1.
                reward = Reward(section, RewardInputs(2, (0., 0., 0.), (), (0,), (math.inf,)), device)
                action = torch.zeros((4, 1), device=device)
                active = torch.ones(4, dtype=torch.bool, device=device)
                initial = previous = torch.full((4,), 8., dtype=torch.float64, device=device)
                total = torch.zeros_like(previous)
                # Last transition: success, abnormal, time-out, continuing success (termination disabled below).
                for step, position in enumerate((9., 7., 5.)):
                    body[:, 1, 0] = position
                    error = program.interval_error(body, joint, joint)
                    np.testing.assert_allclose(error.cpu().numpy(), np.full(4, position - 3.), rtol=0, atol=1e-12)
                    result = program(body, joint, torch.zeros(4, device=device), joint)
                    host = GoalEvaluator(goal)(snapshot(body[0].cpu().numpy(), joint[0].cpu().numpy(), 0.))
                    self.assertEqual(result.success.tolist(), [host.success] * 4)
                    np.testing.assert_allclose(result.reward.cpu().numpy(), [host.reward] * 4, rtol=0, atol=1e-12)
                    success = torch.tensor([step == 2, False, False, False], device=device)
                    faults = torch.tensor([0, int(step == 2), 0, 0], device=device)
                    args = dict(goal=result, success=success, body_q=body, joint_qd=joint, action=action,
                                prev_action=action, faults=faults, previous_error=previous, error=error,
                                gamma=gamma, active=active)
                    value, abnormal, terms = reward(**args)
                    boundary = error.clone()
                    if step == 2:
                        boundary[0] = 0.  # only the success end has a zero terminal potential; abnormal keeps its error
                    expected = previous - gamma * boundary
                    torch.testing.assert_close(value.double(), expected, rtol=0, atol=1e-6)
                    total += gamma ** step * value.double()
                    previous = error
                # Sum gamma^t F_t = -Psi(s0) + gamma^T Psi(sT), Psi = -error.
                torch.testing.assert_close(total, initial - gamma ** 3 * boundary, rtol=0, atol=1e-6)
                continuing, _, _ = reward(**{**args, 'terminate_on_success': False})
                self.assertAlmostEqual(continuing[0].item(), (args['previous_error'] - gamma * error)[0].item(), places=6)
                reset, _, _ = reward(**{**args, 'previous_error': error, 'active': ~active})
                self.assertEqual(reset.tolist(), [0.] * 4)

    def test_per_world_bounds(self):
        rng, worlds = np.random.default_rng(4), 64
        goal = Goal.parse({'kind': 'all', 'of': [GOAL['of'][0]]})
        body_q, joint_q = random_states(rng, worlds)
        program = GoalProgram(goal, snapshot(body_q[0], joint_q[0], 0.), worlds, 'cpu')
        joint_qd = torch.zeros(joint_q.shape)
        lower = rng.uniform(-1, 0, worlds)
        program.set_bounds(torch.arange(worlds), 'goal.0', lower, lower + .5)
        result = program(torch.from_numpy(body_q), torch.from_numpy(joint_q), torch.zeros(worlds), joint_qd)
        expected = [GoalEvaluator(Goal.parse({'kind': 'all', 'of': [{**GOAL['of'][0], 'lower': float(lower[w]), 'upper': float(lower[w]) + .5}]}))(
            snapshot(body_q[w], joint_q[w], 0.)).success for w in range(worlds)]
        self.assertEqual(result.success.tolist(), expected)
        self.assertEqual(program.errors(torch.from_numpy(body_q), torch.from_numpy(joint_q), joint_qd).shape, (worlds, 1))


class RewardTerms(unittest.TestCase):
    def test_signs_and_abnormal(self):
        section = {'kind': 'terms', 'terms': {'success': 1., 'dist_to_goal': .1, 'reach': .1, 'action_l2': 1e-4, 'action_rate': 1e-3,
                             'joint_vel': 1e-2, 'abnormal': 100., 'progress': 0., 'time': 0.}, 'abnormal': {'joint_vel_factor': 2.}}
        reward = Reward(section, RewardInputs(tcp_body=2, tcp_local=(0., 0., .1), reach_bodies=(1,), dofs=(0, 1),
                                              velocity_limit=(1., math.inf)), 'cpu')
        rng, worlds = np.random.default_rng(5), 4
        body_q, _ = random_states(rng, worlds)
        body_q = torch.from_numpy(body_q)
        qd = torch.zeros(worlds, 3)
        goal = GoalProgram(Goal.parse(GOAL), snapshot(body_q[0].numpy(), np.zeros(8), 0.), worlds, 'cpu')(
            body_q, torch.zeros(worlds, 8), torch.zeros(worlds), qd)
        qd[1, 0] = 2.5  # beyond 2x its 1 rad/s limit
        success = torch.tensor([True, False, False, False])
        faults = torch.tensor([0, 0, 2, 0])
        a = torch.zeros(worlds, 2)
        r, abnormal, terms = reward(goal=goal, success=success, body_q=body_q, joint_qd=qd, action=a, prev_action=a, faults=faults)
        self.assertEqual(abnormal.tolist(), [False, True, True, False])
        self.assertTrue((terms[:, 1:] <= 0).all())  # REWARD_TERMS order: success first, penalties after
        self.assertTrue(torch.allclose(r, terms @ torch.tensor([section['terms'][k] for k in REWARD_TERMS])))
        r_fail, _, _ = reward(goal=goal, success=torch.zeros(worlds, dtype=torch.bool), body_q=body_q, joint_qd=qd, action=a, prev_action=a, faults=faults)
        self.assertEqual((r - r_fail).tolist(), [1., 0., 0., 0.])

    def test_abnormal_step_is_never_a_success(self):
        """SGS success &= ~abnormal: a goal reached on an abnormal step pays no success term and keeps its real terminal
        potential; a normal success still counts (success term 1, zero terminal potential)."""
        section = {'kind': 'terms', 'terms': {'success': 100., 'dist_to_goal': 0., 'reach': 0., 'action_l2': 0., 'action_rate': 0.,
                             'joint_vel': 0., 'abnormal': 100., 'progress': 1., 'time': .01}, 'abnormal': {'joint_vel_factor': 2.}}
        reward = Reward(section, RewardInputs(2, (0., 0., 0.), (), (0,), (1.,)), 'cpu')
        worlds = 3
        body_q = torch.zeros(worlds, 3, 7)
        body_q[..., 6] = 1.
        qd = torch.zeros(worlds, 3)
        qd[1, 0] = 2.5                                        # beyond 2x its 1 rad/s limit: abnormal
        faults = torch.tensor([0, 0, 1])                      # a world fault: abnormal
        goal = SimpleNamespace(errors=torch.zeros(worlds, 0))
        success, a = torch.ones(worlds, dtype=torch.bool), torch.zeros(worlds, 2)
        error, previous = torch.full((worlds,), .2, dtype=torch.float64), torch.full((worlds,), .5, dtype=torch.float64)
        r, abnormal, terms = reward(goal=goal, success=success, body_q=body_q, joint_qd=qd, action=a, prev_action=a,
                                    faults=faults, previous_error=previous, error=error, gamma=.99,
                                    active=torch.ones(worlds, dtype=torch.bool))
        self.assertEqual(abnormal.tolist(), [False, True, True])
        self.assertEqual(terms[:, REWARD_TERMS.index('success')].tolist(), [1., 0., 0.])
        torch.testing.assert_close(terms[:, REWARD_TERMS.index('progress')],
                                   torch.tensor([.5, .5 - .99 * .2, .5 - .99 * .2]))
        torch.testing.assert_close(r, torch.tensor([100. + .5 - .01, .5 - .99 * .2 - 100. - .01, .5 - .99 * .2 - 100. - .01]))

    def test_sgs_eq5(self):
        """Reward kind 'sgs' = SGS App. A.3.2 Eq. 5 on hand-computed worlds: 100 [success] - 1 [failure]
        - 1e-5 C(|a|^2) - 1e-4 C(|a - a_prev|^2) - 1e-4 C(|qd_arm|^2), C(x) = min(x, 1e4), on the action as given
        (unclamped); no reach, distance, progress or time term."""
        reward = Reward({'kind': 'sgs', 'abnormal': {'joint_vel_factor': 2.}},
                        RewardInputs(tcp_body=2, tcp_local=(0., 0., .1), reach_bodies=(1,), dofs=(0, 1),
                                     velocity_limit=(1., math.inf)), 'cpu')
        worlds = 6
        body_q = torch.zeros(worlds, 3, 7)
        body_q[..., 6] = 1.
        body_q[:, 1, 0] = .7                                  # the goal object is 0.7 m from the TCP: no reach term
        goal = SimpleNamespace(errors=torch.full((worlds, 2), 3.))   # a goal error: no distance term
        qd = torch.zeros(worlds, 3)
        qd[:, 2] = 9.                                         # not an arm DOF (inputs.dofs): ignored
        qd[1, 0] = 2.5                                        # beyond 2x its 1 rad/s limit: failure
        qd[3, :2] = torch.tensor([.5, 30.])                   # DOF 1 declares no limit: |qd|^2 = 900.25
        a, previous = torch.zeros(worlds, 2), torch.zeros(worlds, 2)
        a[2], previous[2] = torch.tensor([5., -3.]), torch.tensor([4., -1.])     # raw actions: |a|^2 = 34, rate 5
        a[4], previous[4] = torch.tensor([200., 0.]), torch.tensor([-200., 0.])  # 4e4 and 1.6e5: both capped at 1e4
        success = torch.tensor([True, True, False, False, False, True])
        failed = torch.tensor([False, False, False, False, False, True])  # the caller's failure (workspace exit)
        r, abnormal, terms = reward(goal=goal, success=success, body_q=body_q, joint_qd=qd, action=a, prev_action=previous,
                                    faults=torch.zeros(worlds, dtype=torch.int32), failed=failed)
        self.assertEqual(abnormal.tolist(), [False, True, False, False, False, True])
        expected = [100., -1. - 1e-4 * 6.25, -1e-5 * 34. - 1e-4 * 5., -1e-4 * 900.25, -1e-5 * 1e4 - 1e-4 * 1e4, -1.]
        torch.testing.assert_close(r, torch.tensor(expected), rtol=1e-6, atol=1e-7)
        column = lambda name: terms[:, REWARD_TERMS.index(name)].tolist()
        self.assertEqual(column('success'), [1., 0., 0., 0., 0., 0.])   # a failure step is never a success
        self.assertEqual(column('abnormal'), [0., -1., 0., 0., 0., -1.])
        self.assertEqual(column('action_l2'), [0., 0., -34., 0., -1e4, 0.])
        self.assertEqual(column('action_rate'), [0., 0., -5., 0., -1e4, 0.])
        for name in ('dist_to_goal', 'reach', 'progress', 'time'):
            self.assertEqual(column(name), [0.] * worlds, name)


class ProgressPotential(unittest.TestCase):
    """interval_error measures direction-cosine leaves as angles; the progress term zeroes e_next only on success."""
    TOL = math.radians(5.)

    def program(self, device='cpu', worlds=3):
        goal = Goal.parse({'kind': 'all', 'of': [
            {'kind': 'body_axis', 'subject': 'bowl', 'index': 0, 'lower': -.5, 'upper': .5},
            {'kind': 'object_link_axis', 'subject': 'cup', 'frame': 'world', 'index': 2, 'axis': 2,
             'lower': math.cos(self.TOL), 'upper': 1.},
            {'kind': 'object_link_axis', 'subject': 'cup', 'frame': 'table', 'index': 0, 'lower': -.2, 'upper': .2},
            {'kind': 'joint', 'subject': 'gripper', 'index': 1, 'lower': 0., 'upper': .4},
        ]})
        return GoalProgram(goal, {'body_names': BODIES, 'effectors': [{'id': 'gripper', 'coordinates': [3, 5]}]},
                           worlds, device)

    def states(self, angles, bowl_x=0., cup_x=0., gripper=.2, device='cpu'):
        """Cup tilted about world x by ``angles`` (deg, one per world); table and bowl at identity."""
        w = len(angles)
        body = torch.zeros((w, len(BODIES), 7), dtype=torch.float64, device=device)
        body[..., 6] = 1.
        half = torch.tensor([math.radians(a) / 2 for a in angles], dtype=torch.float64, device=device)
        body[:, 1, 3], body[:, 1, 6] = torch.sin(half), torch.cos(half)
        body[:, 3, 0], body[:, 1, 0] = bowl_x, cup_x
        joint = torch.zeros((w, 8), dtype=torch.float64, device=device)
        joint[:, 5] = gripper
        return body, joint, torch.zeros_like(joint)

    def test_direction_cosine_leaf_in_angle_half_widths(self):
        for device in (['cpu', 'cuda:0'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                program = self.program(device)
                half = math.degrees(self.TOL) / 2
                error = program.interval_error(*self.states([0., 180., 60.], device=device))
                torch.testing.assert_close(error.cpu(), torch.tensor([0., (180. - 5.) / half, (60. - 5.) / half],
                                                                     dtype=torch.float64), rtol=0, atol=1e-9)
                self.assertAlmostEqual(error[1].item(), 70., places=9)  # a flipped gear (was ~1050 in cos units)
                inside = program.interval_error(*self.states([4.9, -4.9, 2.], device=device))
                self.assertEqual(inside.tolist(), [0., 0., 0.])
                # an interval that does not start at cos = 1: [acos u, acos l] = [60, 120] deg, half-width 30 deg
                program.set_bounds(torch.arange(3, device=device), 'goal.1', [-.5] * 3, [.5] * 3)
                error = program.interval_error(*self.states([90., 30., 150.], device=device))
                torch.testing.assert_close(error.cpu(), torch.tensor([0., 1., 1.], dtype=torch.float64), rtol=0, atol=1e-9)

    def test_position_and_joint_leaves_keep_their_units(self):
        program = self.program()
        # bowl x .8 (body_axis [-.5, .5], half .5), cup x -.5 in the table frame ([-.2, .2], half .2), gripper .6
        # ([0, .4], half .2); the cup is upright so the angle leaf adds nothing.
        error = program.interval_error(*self.states([0.] * 3, bowl_x=.8, cup_x=-.5, gripper=.6))
        expected = (.8 - .5) / .5 + (.5 - .2) / .2 + (.6 - .4) / .2
        torch.testing.assert_close(error, torch.full((3,), expected, dtype=torch.float64), rtol=0, atol=1e-6)

    def test_progress_terminal_potential(self):
        gamma = .9
        section = {'kind': 'terms', 'terms': dict.fromkeys(REWARD_TERMS, 0.), 'abnormal': {'joint_vel_factor': 2.}}
        section['terms']['progress'] = 1.
        reward = Reward(section, RewardInputs(2, (0., 0., 0.), (), (0,), (math.inf,)), 'cpu')
        worlds = 6
        body = torch.zeros((worlds, len(BODIES), 7))
        body[..., 6] = 1.
        program = self.program(worlds=worlds)
        joint = torch.zeros((worlds, 8))
        goal = program(body, joint, torch.zeros(worlds), joint)
        zeros = torch.zeros((worlds, 1))
        previous = torch.tensor([30., 30., 30., 30., 30., 30.], dtype=torch.float64)
        error = torch.tensor([0., 50., 20., 10., 10., 40.], dtype=torch.float64)
        # worlds: success, abnormal, normal step (a time-out is the same step: truncation is not termination),
        # success and abnormal at once, success without termination, inactive (first step after a reset)
        success = torch.tensor([True, False, False, True, True, False])
        faults = torch.tensor([0, 1, 0, 1, 0, 0])
        active = torch.tensor([True, True, True, True, True, False])
        args = dict(goal=goal, success=success, body_q=body, joint_qd=zeros, action=zeros, prev_action=zeros,
                    faults=faults, previous_error=previous, error=error, gamma=gamma, active=active)
        value, abnormal, terms = reward(**args)
        self.assertEqual(abnormal.tolist(), [False, True, False, True, False, False])
        # an abnormal step is never a success (SGS success &= ~abnormal): world 3 keeps its real terminal potential
        expected = [30. - 0., 30. - gamma * 50., 30. - gamma * 20., 30. - gamma * 10., 30. - 0., 0.]
        torch.testing.assert_close(value, torch.tensor(expected), rtol=0, atol=1e-5)
        torch.testing.assert_close(terms[:, REWARD_TERMS.index('progress')], torch.tensor(expected), rtol=0, atol=1e-5)
        # Success does not end the episode: e_next = 0 only where the episode ends in success.
        value, _, _ = reward(**{**args, 'terminate_on_success': False})
        expected[4] = 30. - gamma * 10.
        torch.testing.assert_close(value, torch.tensor(expected), rtol=0, atol=1e-5)


class AbsoluteActions(unittest.TestCase):
    """RLEnv._joint_target: linear clamped maps onto joint_target; the joint range and speed projection is the
    control stack's (world.physics.control.setpoints), not the action map's."""

    def env(self, device, gripper=False):
        from ars.app.learning.tasks.goal.env import RLEnv
        from ars.world.physics.control.actions import range_reference
        env = RLEnv.__new__(RLEnv)
        env.arm_ch, env.arm_actions = torch.tensor([0, 1], device=device), 2
        env.joint_mode = 'absolute'
        env.q_ref = torch.tensor([[.2, .9]], device=device)
        env.scale = torch.tensor([.5, .5], device=device)
        env.grip_ch = env.grip = torch.tensor([2, 3] if gripper else [], dtype=torch.long, device=device)
        if gripper:
            env.grip_ref, env.grip_half = range_reference(torch.tensor([0., 0.], device=device),
                                                          torch.tensor([255., .04], device=device))
        return env

    def test_one_linear_gripper_command_spans_every_gripper_range(self):
        env = self.env('cpu', gripper=True)
        previous = torch.zeros((5, 4))
        actual = env._joint_target(torch.tensor([[0., 0., a] for a in (-1., -.5, 0., .5, 1.)]), previous)
        torch.testing.assert_close(actual[:, 2], torch.tensor([0., 63.75, 127.5, 191.25, 255.]))
        torch.testing.assert_close(actual[:, 3], torch.tensor([0., .01, .02, .03, .04]))

    def test_delta_gripper_builds_on_its_previous_waypoint(self):
        """Delta mode: every motor incl. the gripper is a joint_target delta (RL-SETTINGS 1); 0 holds."""
        env = self.env('cpu', gripper=True)
        env.joint_mode = 'delta'
        env.joint_step = torch.tensor([.1, .1])
        env.grip_step = torch.tensor([10., .002])
        previous = torch.tensor([[.2, .9, 100., .02]]).expand(5, 4)
        actual = env._joint_target(torch.tensor([[0., 0., a] for a in (-2., -.5, 0., .5, 2.)]), previous)
        torch.testing.assert_close(actual[:, 2], torch.tensor([90., 95., 100., 105., 110.]))
        torch.testing.assert_close(actual[:, 3], torch.tensor([.018, .019, .02, .021, .022]))
        torch.testing.assert_close(actual[:, :2], previous[:, :2])

    def test_infinite_actions_reach_the_scaled_bounds(self):
        for device in (['cpu', 'cuda:0'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                env = self.env(device)
                previous = env.q_ref.clone()
                positive = env._joint_target(torch.full((1, 2), float('inf'), device=device), previous)
                negative = env._joint_target(torch.full((1, 2), -float('inf'), device=device), previous)
                torch.testing.assert_close(positive, torch.tensor([[.7, 1.4]], device=device))
                torch.testing.assert_close(negative, torch.tensor([[-.3, .4]], device=device))

    def test_infinite_actions_end_inside_the_joint_range(self):
        """The joint range clamp the action map no longer applies: the control stack's waypoint keeps it."""
        import numpy as np
        import warp as wp
        from ars.world.physics.control.setpoints import JointSetpoints
        env = self.env('cpu')
        previous = env.q_ref.clone()
        ctrl = wp.array(previous.reshape(-1).numpy(), dtype=float, device='cpu')
        lower, upper = np.array([-1., -1.]), np.array([1., 1.])
        for sign, expected in ((1., [.7, 1.]), (-1., [-.3, .4])):
            setpoints = JointSetpoints(ctrl, np.arange(2).reshape(1, 2), np.full(2, 100.), np.zeros(2), lower, upper, .002)
            setpoints.set(env._joint_target(torch.full((1, 2), sign * float('inf')), previous))
            torch.testing.assert_close(setpoints.target, torch.tensor([expected]))


class ActorMeanMetrics(unittest.TestCase):
    def test_mean_trend_and_reset_boundaries(self):
        from ars.app.learning.ppo.runner import _action_metrics
        mean = torch.tensor([0., .2, .4, -.4, -.2, 0.]).view(-1, 1, 1)
        dones = torch.zeros((6, 1, 1), dtype=torch.bool)
        self.assertEqual(_action_metrics(mean, dones, 'absolute')['delta_action_sign_flip_rate'], .5)
        dones[2] = True
        self.assertEqual(_action_metrics(mean, dones, 'absolute')['delta_action_sign_flip_rate'], 0.)
        mean[0] = 4.
        self.assertAlmostEqual(_action_metrics(mean, dones, 'absolute')['action_saturation_fraction'], 1 / 6)


class Policy(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
    def test_heteroscedastic_gaussian(self):
        from ars.app.learning.ppo.policy import HeteroscedasticActorCritic
        cfg = dict(init_noise_std=.3, min_action_std=.01, max_action_std=2., actor_hidden_dims=[8], critic_hidden_dims=[8])
        policy = HeteroscedasticActorCritic(5, 6, 2, **cfg)
        obs = torch.randn(4, 5)
        policy.act(obs)
        torch.testing.assert_close(policy.action_std, torch.full((4, 2), .3))
        with torch.no_grad():
            policy.actor[-1].bias[2:] = torch.tensor([-1000., 1000.])
        actions = policy.act(obs)
        normal = torch.distributions.Normal(policy.act_inference(obs), torch.tensor([.01, 2.]))
        torch.testing.assert_close(policy.action_mean, normal.mean)
        torch.testing.assert_close(policy.action_std, normal.stddev)
        torch.testing.assert_close(policy.entropy, normal.entropy().sum(-1))
        torch.testing.assert_close(policy.get_actions_log_prob(actions), normal.log_prob(actions).sum(-1))
        policy.entropy.sum().backward()
        self.assertTrue(torch.isfinite(policy.actor[-1].weight.grad).all())
        restored = HeteroscedasticActorCritic(5, 6, 2, **cfg)
        restored.load_state_dict(policy.state_dict())
        restored.act(obs)
        torch.testing.assert_close(restored.action_mean, normal.mean)
        torch.testing.assert_close(restored.action_std, normal.stddev)

    def test_stop_signals(self):
        from ars.app.learning.ppo.runner import _Stop, _stop_signals
        previous = [signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)]
        with self.assertRaises(_Stop), _stop_signals():
            if os.name == 'nt':
                signal.raise_signal(signal.SIGTERM)
            else:
                os.kill(os.getpid(), signal.SIGTERM)
        self.assertEqual(previous, [signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)])


class Sampler(unittest.TestCase):
    def test_sgs_kernel(self):
        from ars.base.contracts.learning.rl_task import DEFAULT_SAMPLER
        s = ResetSampler(DEFAULT_SAMPLER, ['trajectory'] * 4, seed=0, device='cpu')
        counts = torch.tensor([0, 50, 90, 100])
        s.record(torch.arange(4).repeat_interleave(100), (torch.arange(100) < counts[:, None]).flatten())
        np.testing.assert_allclose(s.probabilities(), [.069015, .485675, .376294, .069015], atol=5e-7)
        s.params.update(kappa=10., T=.5)
        p, eps = counts.double() / 100, DEFAULT_SAMPLER['eps']
        w = ((p + eps) * (1 - p + eps)) ** 5
        weights = w.clamp(min=eps) + eps
        for temperature in (.5, 1.):
            s.params['T'] = temperature
            torch.testing.assert_close(s.probabilities(), weights / weights.sum())

    def test_sgs_prefers_medium_success_and_keeps_every_state(self):
        families = ['reaching'] * 3 + ['replay']
        s = ResetSampler({'kind': 'sgs', 'H': 4, 't': .5, 'kappa': 1., 'eps': 1e-4, 'T': 2.}, families, seed=0, device='cpu')
        s.record(torch.tensor([0] * 6 + [1] * 4 + [2] * 4), torch.tensor([True] * 6 + [True, False] * 2 + [False] * 4))
        self.assertEqual(s.fill.tolist(), [4, 4, 4, 0])
        self.assertEqual(s.episodes.tolist(), [6, 4, 4, 0])
        p = s.probabilities()
        self.assertEqual(int(p.argmax()), 1)  # 50 % success
        self.assertTrue((p > 0).all())
        ids = s.sample(1000)
        self.assertEqual(int(ids.max()) < 4, True)
        stats = s.stats()
        self.assertEqual(set(stats['families']), {'reaching', 'replay'})
        u = ResetSampler({'kind': 'uniform'}, families, seed=0, device='cpu')
        self.assertTrue(torch.allclose(u.probabilities(), torch.full((4,), .25, dtype=torch.float64)))

    @staticmethod
    def _trajectory_rows(taus=(0., .25, .3, .31, .5, 1.)):
        provenance = [dict(trajectory_id=name, tau=t) for name in ('a', 'b') for t in taus] + [{}]
        return ['trajectory'] * (len(provenance) - 1) + ['reaching'], provenance

    def test_sgs_paper_formula_on_a_toy_buffer(self):
        """SGS arXiv 2610.12465 Eq. 1-2 + App. B.2 by hand: p_i = mean of row i's last H outcomes."""
        from ars.base.contracts.learning.rl_task import DEFAULT_SAMPLER
        self.assertEqual(DEFAULT_SAMPLER, {'kind': 'sgs', 'H': 100, 't': .5, 'kappa': 1., 'eps': 1e-4, 'T': 2.})
        families, provenance = self._trajectory_rows()  # 12 trajectory rows with tau, 1 row without
        s = ResetSampler({**DEFAULT_SAMPLER, 'H': 4}, families, seed=0, device='cpu', provenance=provenance)
        # row 2: 6 outcomes, the ring keeps the last 4 (F, T, T, F) -> 0.5; row 3 (tau 0.31, next to row 2) gets 1 of 1;
        # row 12: 0 of 2; all others unseen -> p 0. Neighbouring rows on one trajectory share nothing.
        s.record(torch.tensor([2] * 6 + [3, 12, 12]), torch.tensor([True, True, False, True, True, False, True, False, False]))
        p = torch.zeros(13, dtype=torch.float64)
        p[2], p[3] = .5, 1.
        torch.testing.assert_close(s.success_rate(), p)
        self.assertEqual(s.fill.tolist(), [0, 0, 4, 1] + [0] * 8 + [2])
        t, kappa, eps, temperature = .5, 1., 1e-4, 2.
        w = (p + eps) ** (kappa * t) * (1 - p + eps) ** (kappa * (1 - t))  # Eq. 1
        logits = torch.log(torch.clamp(w, min=eps) + eps)                     # l = log(w + eps), B.2 w >= eps
        expected = torch.exp(logits / temperature) / torch.exp(logits / temperature).sum()  # Eq. 2 softmax(l / T)
        torch.testing.assert_close(s.probabilities(), expected)
        self.assertEqual(int(s.probabilities().argmax()), 2)
        state = s.state_dict()  # the ring buffers go into the trainer checkpoint
        r = ResetSampler({**DEFAULT_SAMPLER, 'H': 4}, families, seed=1, device='cpu', provenance=provenance)
        r.load_state_dict(state)
        torch.testing.assert_close(r.probabilities(), expected)
        self.assertTrue(torch.equal(r.sample(64), s.sample(64)))

    def test_record_where_matches_record(self):
        from ars.base.contracts.learning.rl_task import DEFAULT_SAMPLER
        families, provenance = self._trajectory_rows()
        section = {**DEFAULT_SAMPLER, 'H': 4}
        a = ResetSampler(section, families, seed=0, device='cpu', provenance=provenance)
        b = ResetSampler(section, families, seed=0, device='cpu', provenance=provenance)
        gen = torch.Generator().manual_seed(1)
        for _ in range(5):
            ids = torch.randint(13, (32,), generator=gen)
            mask = torch.rand(32, generator=gen) < .7
            hits = torch.rand(32, generator=gen) < .4
            a.record(ids[mask], hits[mask])
            b.record_where(mask, ids, hits)
        for name in ('hits', 'fill', 'ptr', 'episodes'):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        torch.testing.assert_close(a.probabilities(), b.probabilities())
