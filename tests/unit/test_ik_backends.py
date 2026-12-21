"""IK backends on prepared Menagerie arms (Franka Panda and the non-Franka UFactory xArm7): accuracy, continuity,
determinism, limits and speed."""
import itertools
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ik_support import Arm, backend, menagerie_available, mink_available, ok

ARMS = ('franka-panda', 'ufactory-xarm7')


def low_points(arm):
    """Low translate-drag goals around the base at the home TCP orientation (robot-local, model-generic scale)."""
    p_home, q_home = arm.fk(arm.home)
    reach = float(np.linalg.norm(p_home[:2])) + 0.1
    return p_home, q_home, [np.array([r * reach * math.cos(a), r * reach * math.sin(a), z * p_home[2]])
                            for z in (0.1, 0.3) for r in (0.45, 0.65, 0.9) for a in np.radians([-60, 0, 60])]


@unittest.skipUnless(menagerie_available(), 'Menagerie submodule checkout required')
class LocalLM(unittest.TestCase):
    def arm(self, pack, **options):
        return Arm(backend(pack, 'local_lm', options))

    def test_gripper_contact_does_not_block_arm_ik(self):
        for pack, closed, opened in (('franka-panda', 0., .04), ('yam', -.00205, .037524), ('arx-l5', 0., .044)):
            arm = self.arm(pack)
            target = arm.home.copy()
            target[0] += .22
            for gap in (closed, (closed + opened) / 2, opened):
                with self.subTest(pack=pack, gap=gap):
                    arm.qpos[-2:] = gap, gap if pack == 'franka-panda' else -gap
                    arm.kin.set_base(arm.qpos)
                    result = arm.solve(arm.home, arm.fk(target))
                    self.assertTrue(ok(result) and result.collision_free)
                    self.assertEqual(result.restarts, 0)
                    if pack == 'franka-panda':
                        self.assertFalse(arm.kin.proximity(arm.home, .01))
                        # Link 5 intersects the hand with the wrist folded back.
                        folded = [1.536, .475, .31, -1.393, -1.136, .099, -.367]
                        self.assertGreater(arm.kin.contacts(folded), 0)
                        self.assertTrue(any(d < -.01 for d, _ in arm.kin.proximity(folded, .01)))

    def test_single_solves_reach_reachable_targets(self):
        for pack in ARMS:
            with self.subTest(pack=pack):
                # Without the continuity guard the solver may switch configuration: this measures reachability.
                arm = self.arm(pack, max_joint_jump=None)
                cases = arm.targets(per=12)
                seeds = arm.contorted(len(cases))
                for label, starts in (('home', [arm.home] * len(cases)), ('contorted', seeds)):
                    results = [arm.solve(s, goal) for s, (_, _, goal) in zip(starts, cases)]
                    success = np.mean([ok(r) for r in results])
                    self.assertGreaterEqual(success, 0.93, f'{pack} {label} success {success:.3f}')
                    self.assertLessEqual(np.percentile([r.position_error_m for r in results], 90), 1e-3)
                    for r in results:
                        self.assertTrue(np.isfinite(r.q).all())
                        self.assertTrue(np.all(r.q >= arm.lower - 1e-12) and np.all(r.q <= arm.upper + 1e-12))

    def test_translate_drags_to_low_points_keep_position_and_continuity(self):
        for pack in ARMS:
            with self.subTest(pack=pack):
                arm = self.arm(pack)
                p_home, q_home, points = low_points(arm)
                position_ok, worst, jumps, times = [], 0., [], []
                for point in points:
                    goals = arm.line(p_home, point, q_home)
                    started = time.perf_counter()
                    rows = arm.drag(goals + goals[::-1], arm.home)
                    times.append((time.perf_counter() - started) / len(rows))
                    position_ok += [r.position_error_m < 1e-3 for r, _ in rows]
                    worst = max(worst, rows[len(goals) - 1][0].position_error_m)
                    jumps += [j for _, j in rows]
                self.assertGreaterEqual(np.mean(position_ok), 0.99, pack)
                self.assertLessEqual(worst, 1e-3, pack)
                # Default continuity: no accepted solution jumps more than max_joint_jump from the previous one.
                self.assertLessEqual(max(jumps), 0.5 + 1e-9, pack)
                self.assertLessEqual(np.mean(times), 0.005 if pack == 'franka-panda' else 0.01, pack)

    def test_budget_holds_on_drags_into_unreachable_low_points(self):
        # Drags past the reachable region near the base (repair + polish every frame) stay within the solve budget
        # (overrun <= one iteration; 2x is the guard against unbounded phases) and keep the position.
        budget = 0.03
        for pack in ARMS:
            with self.subTest(pack=pack):
                arm = self.arm(pack)
                p_home, q_home = arm.fk(arm.home)
                reach = float(np.linalg.norm(p_home[:2])) + 0.1
                for point in (np.array([0.3 * reach, 0., 0.1 * p_home[2]]), np.array([0.5 * reach, 0., 0.06 * p_home[2]])):
                    rows = arm.drag(arm.line(p_home, point, q_home), arm.home, budget=budget)
                    self.assertLessEqual(max(r.time_ms for r, _ in rows), 2e3 * budget, (pack, point))
                    self.assertLess(rows[-1][0].position_error_m, 1e-3, (pack, point))
                    # Continuity: inside the trust region (it grows with the goal step from the seed's TCP).
                    self.assertTrue(all(j <= r.trust_radius_rad + 1e-9 for r, j in rows), (pack, point))

    def test_drag_frames_do_a_fixed_amount_of_work(self):
        # Simulate slower iterations without sleeping: fixed work must finish before the safety deadline.
        arm = self.arm('franka-panda')
        p_home, q_home = arm.fk(arm.home)
        point = np.array([0.3 * (float(np.linalg.norm(p_home[:2])) + 0.1), 0., 0.1 * p_home[2]])
        runs = []
        for tick in (0., .001):
            clock = itertools.count(step=tick)
            with patch('ars.world.robots.ik.problem.time.perf_counter', side_effect=lambda: next(clock)):
                runs.append(arm.drag(arm.line(p_home, point, q_home), arm.home, budget=.03))
        for rows in runs:
            self.assertLessEqual(max(r.restarts for r, _ in rows), arm.b.options['drag_restarts'])
        self.assertEqual([r.q.tobytes() for r, _ in runs[0]], [r.q.tobytes() for r, _ in runs[1]])

    def test_deterministic_for_same_target_and_seed(self):
        arm = self.arm('franka-panda')
        _, _, goal = arm.targets(per=2)[0]
        seed = arm.contorted(1, seed=5)[0]
        first, second = arm.solve(seed, goal), arm.solve(seed, goal)
        self.assertEqual(first.q.tobytes(), second.q.tobytes())
        self.assertEqual((first.restarts, first.iterations), (second.restarts, second.iterations))

    def test_configuration_switch_is_reported_not_taken(self):
        arm = self.arm('franka-panda')
        free = self.arm('franka-panda', max_joint_jump=None)
        reported = 0
        for (_, _, goal), seed in zip(arm.targets(per=8), arm.contorted(48, seed=3)):
            guarded, unguarded = arm.solve(seed, goal), free.solve(seed, goal)
            if guarded.switch_jump_rad is not None:
                reported += 1
                self.assertGreater(guarded.switch_jump_rad, 0.5)
                self.assertFalse(ok(guarded) and guarded.collision_free)
            if not ok(guarded) and ok(unguarded) and np.max(np.abs(unguarded.q - seed)) > 0.5:
                # The far solution exists but the continuous one was kept (and the switch was reported).
                self.assertIsNotNone(guarded.switch_jump_rad)
        self.assertGreater(reported, 0)

    def test_options_are_validated(self):
        for options in ({'unknown': 1}, {'max_joint_jump': 0}, {'restarts': 1.5}, {'orientation_weight': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                backend('franka-panda', 'local_lm', options)
        with self.assertRaisesRegex(ValueError, 'require an objective'):
            backend('franka-panda', 'local_lm', params={'x': 1})


@unittest.skipUnless(menagerie_available() and mink_available(), 'mink optional dependencies or Menagerie missing')
class Mink(unittest.TestCase):
    def test_drag_frames_do_a_fixed_amount_of_work(self):
        arm = Arm(backend('franka-panda', 'mink'))
        p_home, q_home = arm.fk(arm.home)
        point = np.array([0.3 * (float(np.linalg.norm(p_home[:2])) + 0.1), 0., 0.1 * p_home[2]])
        runs = []
        for tick in (0., .001):
            clock = itertools.count(step=tick)
            timer = SimpleNamespace(perf_counter=lambda: next(clock))
            with patch('ars.world.robots.ik.problem.time', timer), patch('ars.world.robots.ik.mink_backend.time', timer):
                runs.append(arm.drag(arm.line(p_home, point, q_home), arm.home, budget=.03))
        self.assertEqual([r.q.tobytes() for r, _ in runs[0]], [r.q.tobytes() for r, _ in runs[1]])
        self.assertEqual([(r.iterations, r.restarts) for r, _ in runs[0]],
                         [(r.iterations, r.restarts) for r, _ in runs[1]])

    def test_joint_path_drags_and_position_success(self):
        # Accuracy is asserted on budget-free solves: the work is then bounded by the deterministic restart schedule
        # (seeded by the target), not by the wall clock, so the rates are reproducible on a loaded host (CUDA runs).
        # The wall-clock budget is checked separately for what it guarantees (it holds, and it only truncates work),
        # with a wide margin on the budgeted success rate.
        budget = 0.05
        for pack in ARMS:
            with self.subTest(pack=pack):
                arm = Arm(backend(pack, 'mink'))
                cases = arm.targets(per=6)
                full = [arm.solve(arm.home, goal) for _, _, goal in cases]
                self.assertGreaterEqual(np.mean([r.position_error_m < 1e-3 for r in full]), 0.97, pack)
                again = arm.solve(arm.home, cases[0][2])
                self.assertEqual((again.q.tobytes(), again.restarts, again.iterations), (full[0].q.tobytes(), full[0].restarts, full[0].iterations))
                budgeted = [arm.solve(arm.home, goal, budget=budget) for _, _, goal in cases]
                self.assertLessEqual(max(r.time_ms for r in budgeted), 2e3 * budget, pack)
                quick = [(b, f) for b, f in zip(budgeted, full) if b.time_ms < 0.5e3 * budget]
                self.assertTrue(quick, pack)
                for b, f in quick:  # far from the deadline: the budget changed nothing
                    self.assertEqual((b.q.tobytes(), b.restarts), (f.q.tobytes(), f.restarts), pack)
                # Measured 0.92 (Franka) / 1.00 (xArm7) at 50 ms; 0.78 / 0.86 at 20 ms (a 2.5x slower host).
                self.assertGreaterEqual(np.mean([r.position_error_m < 1e-3 for r in budgeted]), 0.75, pack)
                success, position = [], []
                for _, q_goal, _ in cases[::3]:
                    path = [arm.fk((1 - t) * arm.home + t * q_goal) for t in np.linspace(0, 1, 40)]
                    rows = arm.drag(path + path[::-1], arm.home, budget=None)
                    success += [ok(r) for r, _ in rows]; position += [r.position_error_m < 1e-3 for r, _ in rows]
                # Orientation yields first (elastic penalty 1e2 < 1e3) and continuity is kept, so full-pose success is lower.
                self.assertGreaterEqual(np.mean(position), 0.95, pack)
                self.assertGreaterEqual(np.mean(success), 0.88, pack)
                times = []
                for _, q_goal, _ in cases[::6]:
                    path = [arm.fk((1 - t) * arm.home + t * q_goal) for t in np.linspace(0, 1, 40)]
                    started = time.perf_counter()
                    q, cpu_ms = arm.home, []
                    for goal in path + path[::-1]:
                        # Process CPU includes BLAS workers but excludes host stalls.
                        cpu_started = time.process_time()
                        result = arm.solve(q, goal, previous=q, budget=0.03)
                        cpu_ms.append((time.process_time() - cpu_started) * 1e3)
                        q = result.q
                    times.append((time.perf_counter() - started) / len(cpu_ms))
                    self.assertLessEqual(max(cpu_ms), 2e3 * 0.03, pack)
                self.assertLessEqual(np.mean(times), 0.01, pack)

    def test_translate_drag_keeps_position(self):
        arm = Arm(backend('franka-panda', 'mink'))
        p_home, q_home, points = low_points(arm)
        rows = [row for point in points[:9:2] for row in arm.drag(arm.line(p_home, point, q_home), arm.home)]
        self.assertGreaterEqual(np.mean([r.position_error_m < 1e-3 for r, _ in rows]), 0.98)
        self.assertLessEqual(max(j for _, j in rows), 0.5 + 1e-9)


CONTINUOUS_XML = """<mujoco><compiler angle="radian"/><worldbody><body name="l1"><joint name="a" axis="0 0 1"/>
  <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" contype="0" conaffinity="0"/>
  <body name="l2" pos=".3 0 0"><joint name="b" axis="0 1 0" range="-1 1"/>
   <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" contype="0" conaffinity="0"/>
   <body name="l3" pos=".3 0 0"><joint name="c" axis="0 0 1"/>
    <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" contype="0" conaffinity="0"/>
    <body name="l4" pos=".2 0 0"><joint name="d" type="slide" axis="1 0 0"/>
     <geom type="box" size=".02 .02 .02" contype="0" conaffinity="0"/><site name="tip" pos=".1 0 0"/></body></body></body></body>
 </worldbody><actuator><position name="a" joint="a"/><position name="b" joint="b"/>
 <position name="c" joint="c" ctrlrange="-3 3"/><position name="d" joint="d"/></actuator></mujoco>"""


class ContinuousJoints(unittest.TestCase):
    """A hinge with neither joint nor actuator limit is periodic: every solution is reported within pi of where the
    motion starts (an unbounded search wound the Kinova Gen3 continuous joints 1.2e4 rad: 2.5e6 motion steps)."""

    def setUp(self):
        import os
        import tempfile
        from pathlib import Path
        from ars.world.robots.ik import create_backend
        from ars.world.robots.ik.problem import IkProblem
        folder = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        (folder / 'chain.xml').write_text(CONTINUOUS_XML, encoding='utf-8')
        binding = SimpleNamespace(kinematic_xml=str(folder / 'chain.xml'), ranges=dict(a=None, b=None, c=(-3., 3.), d=None),
                                  semantics={}, instance='arm', mount_pose=(0., 0., 0., 0., 0., 0., 1.),
                                  coordinates=dict(a=0, b=1, c=2, d=3))
        self.problem = IkProblem.from_binding(binding, dict(site='tip', joints=list('abcd'), actuators=list('abcd')))
        self.solver = create_backend('local_lm', self.problem)
        self.qpos = np.array(self.problem.home_full)
        self.solver.kin.set_base(self.qpos)

    def test_only_unlimited_hinges_are_periodic(self):
        # b: joint range; c: actuator ctrlrange; d: an unlimited slide (a mobile base axis) is not periodic
        self.assertEqual(self.problem.periodic, (True, False, False, False))

    def test_a_wound_solution_comes_back_within_pi_of_the_seed(self):
        truth = np.array([.4, .3, .2, .05])
        goal = tuple(v.copy() for v in self.solver.kin.pose(truth))
        seed = truth + [.01, 0., 0., 0.]
        wound = truth + [2 * math.pi * 3, 0., 0., 0.]
        with patch.object(self.solver, '_core', return_value=(wound, 1)):
            result = self.solver.solve(seed, goal, qpos=self.qpos)
        np.testing.assert_allclose(result.q, truth, atol=1e-9)
        self.assertLess(result.joint_jump_rad, .02)
        self.assertLess(result.position_error_m, 1e-9)

    def test_stretched_pose_is_reached_the_short_way(self):
        from ars.world.robots.parts.playtest import scenarios as playtest_scenarios
        home = np.array(self.problem.home)
        p, wxyz = self.solver.kin.pose(home)
        live = home + [.1, 0., .1, 0.]
        rig = SimpleNamespace(config=dict(grasp_quaternion_xyzw=dict(value=[*wxyz[1:], wxyz[0]], source='test')),
                              problem=self.problem, self_collision=SimpleNamespace(depths=lambda q: np.zeros(1)),
                              kin=SimpleNamespace(local=SimpleNamespace(backend=self.solver)),
                              joints=lambda: dict(zip(self.problem.joints, live)), live_qpos=lambda: self.qpos.copy())
        # the search winds the continuous joint by 2000 turns (pose unchanged)
        wound = SimpleNamespace(x=home + [2 * math.pi * 2000, 0., 0., 0.], success=True)
        with patch.object(playtest_scenarios, 'minimize', return_value=wound):
            q, search = playtest_scenarios.stretched(rig)
        self.assertIsNotNone(q, search)
        self.assertLess(abs(q['a'] - live[0]), math.pi)
        self.assertAlmostEqual(q['a'], home[0], places=6)


if __name__ == '__main__':
    unittest.main()
