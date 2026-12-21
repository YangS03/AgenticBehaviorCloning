"""Unit tests for ars.base.sim.health (pure grading over sampled per-world signals)."""
import json
import unittest

import numpy as np

from ars.base.sim import health
from ars.base.sim.health import HealthState, Thresholds, grade, grade_step, report, reset


def rows(n, dt=0.01, worlds=1, **overrides):
    """n quiet samples; overrides map key -> array (n, worlds) or callable(i) -> value."""
    out = []
    for i in range(n):
        row = dict(step=np.full(worlds, i), time_s=np.full(worlds, i * dt))
        for key, value in overrides.items():
            row[key] = value(i) if callable(value) else np.asarray(value)[i]
        out.append(row)
    return out


class Rules(unittest.TestCase):
    def test_quiet_run_is_ok(self):
        rep = grade(rows(300, energy_j=lambda i: np.array([1.0])))
        self.assertEqual(rep['severity'], 'OK')
        self.assertEqual(rep['flags'], [])
        self.assertIsNone(rep['first_failure'])
        self.assertEqual(rep['schema'], 'ars.run-health.v1')
        json.dumps(rep)

    def test_nonfinite_is_invalid_with_first_failure(self):
        rep = grade(rows(50, nonfinite=lambda i: np.array([3 if i == 20 else 0])))
        self.assertEqual(rep['severity'], 'INVALID')
        self.assertEqual(rep['flags'], ['NONFINITE'])
        self.assertEqual(rep['first_failure']['step'], 20)
        self.assertEqual(rep['first_failure']['value'], 3.0)

    def test_penetration_warn_only_after_settle(self):
        th = Thresholds(settle_s=1.0)
        early = grade(rows(50, dt=0.01, max_contact_depth=lambda i: np.array([0.002])), thresholds=th)
        self.assertEqual(early['severity'], 'OK')
        late = grade(rows(150, dt=0.01, max_contact_depth=lambda i: np.array([0.002 if i > 110 else 0.0])), thresholds=th)
        self.assertEqual(late['severity'], 'DEGRADED')
        self.assertEqual(late['flags'], ['PEN_WARN'])
        self.assertAlmostEqual(late['measures']['max_contact_depth_m'], 0.002)

    def test_penetration_fail_needs_dwell_measured_in_time(self):
        # 15 mm for 5 samples at 10 ms = 50 ms: below the 100 ms dwell -> DEGRADED (PEN_WARN) only
        short = grade(rows(200, dt=0.01, max_contact_depth=lambda i: np.array([0.015 if 150 <= i < 155 else 0.0])))
        self.assertEqual(short['severity'], 'DEGRADED')
        # same 5 samples but the stream is sampled every 50 ms -> 250 ms dwell -> INVALID
        sampled = grade(rows(40, dt=0.05, max_contact_depth=lambda i: np.array([0.015 if 30 <= i < 35 else 0.0])))
        self.assertEqual(sampled['severity'], 'INVALID')
        self.assertIn('PEN_FAIL', sampled['flags'])
        # the hard limit fails at once
        hard = grade(rows(10, max_contact_depth=lambda i: np.array([0.03 if i == 5 else .04 if i == 8 else 0.0]),
                          deepest_pair=lambda i: np.array([[i, i + 1]])))
        self.assertEqual(hard['first_failure']['flag'], 'PEN_FAIL')
        self.assertEqual(hard['first_failure']['pair'], [5, 6])

    def test_speed_overflow_joint_bounce(self):
        rep = grade(rows(200, dt=0.01,
                         max_body_speed=lambda i: np.array([12.0 if i == 7 else 0.1]),
                         overflow_events=lambda i: np.array([1 if i == 9 else 0]),
                         joint_limit_excess=lambda i: np.array([0.002 if i == 11 else 0.0]),
                         max_body_up_speed=lambda i: np.array([0.005 if i == 150 else 0.0])))
        self.assertEqual(rep['severity'], 'INVALID')
        self.assertEqual(set(rep['flags']), {'SPEED_FAIL', 'OVERFLOW', 'JOINT_FAIL', 'BOUNCE'})
        self.assertEqual(rep['first_failure']['flag'], 'SPEED_FAIL')
        self.assertEqual(rep['measures']['overflow_samples'], 1)
        # bounce before settle is not judged
        quiet = grade(rows(50, dt=0.01, max_body_up_speed=lambda i: np.array([0.005])))
        self.assertEqual(quiet['severity'], 'OK')

    def test_unconverged_counts_control_steps_between_samples(self):
        hit = grade(rows(30, solver_iterations=lambda i: np.array([100]), solver_iterations_cap=lambda i: np.array([100])))
        self.assertEqual(hit['flags'], ['UNCONVERGED'])
        broken = grade(rows(30, solver_iterations=lambda i: np.array([100 if i % 2 else 5]), solver_iterations_cap=lambda i: np.array([100])))
        self.assertEqual(broken['severity'], 'OK')
        sampled = rows(3, dt=.05, solver_iterations=lambda i: [100], solver_iterations_cap=lambda i: [100])
        for i, row in enumerate(sampled):
            row['step'] = [5 * i]
        self.assertEqual(grade(sampled)['flags'], ['UNCONVERGED'])
        self.assertEqual(grade([sampled[0]] * 20)['severity'], 'OK')

    def test_energy_gain_uses_block_floor(self):
        # a 10 J system that gains 2 J (20 %) over the run without robot contact -> ENERGY_JUMP
        pump = grade(rows(200, dt=0.01, energy_j=lambda i: np.array([10.0 + 0.01 * i])))
        self.assertEqual(pump['flags'], ['ENERGY_JUMP'])
        self.assertGreater(pump['measures']['energy_gain_rel'], 0.10)
        # a bouncing dip and recovery within a block is not a gain; decay never is
        decay = grade(rows(200, dt=0.01, energy_j=lambda i: np.array([10.0 - 0.02 * i])))
        self.assertEqual(decay['severity'], 'OK')
        # robot contact segments are not judged
        robot = grade(rows(200, dt=0.01, energy_j=lambda i: np.array([10.0 + 0.01 * i]), robot_contact=lambda i: np.array([1])))
        self.assertEqual(robot['severity'], 'OK')
        released = grade(rows(200, dt=.01, energy_j=lambda i: [10. + max(0, min(i, 100) - 50) * .1],
                              robot_contact=lambda i: [50 <= i <= 100]))
        self.assertEqual(released['severity'], 'OK')

    def test_cloth_rules(self):
        warn = grade(rows(20, particle_max_edge_stretch=lambda i: np.array([0.6])))
        self.assertEqual(warn['severity'], 'DEGRADED')
        blow = grade(rows(20, particle_max_edge_stretch=lambda i: np.array([6.0 if i == 10 else 0.1])))
        self.assertEqual(blow['severity'], 'INVALID')
        self.assertEqual(blow['first_failure']['flag'], 'CLOTH_BLOWUP')

    def test_notice_does_not_change_grade(self):
        rep = grade(rows(10, det_downgraded=lambda i: np.array([1])))
        self.assertEqual(rep['severity'], 'OK')
        self.assertEqual(rep['notices'], ['DET_DOWNGRADED'])
        self.assertEqual(rep['flags'], [])

    def test_first_failure_upgrades_from_degraded_to_invalid(self):
        rep = grade(rows(300, dt=0.01, max_contact_depth=lambda i: np.array([0.002 if i > 150 else 0.0]),
                         nonfinite=lambda i: np.array([1 if i == 250 else 0])))
        self.assertEqual(rep['first_failure']['flag'], 'NONFINITE')
        self.assertEqual(rep['first_failure']['step'], 250)


class MultiWorld(unittest.TestCase):
    def test_worlds_are_independent_and_resettable(self):
        state = HealthState(3)
        for i in range(120):
            grade_step(dict(step=np.full(3, i), time_s=np.full(3, i * 0.01),
                            nonfinite=np.array([0, 1 if i == 10 else 0, 0]),
                            max_contact_depth=np.array([0.0, 0.0, 0.002 if i > 105 else 0.0])), state)
        rep = report(state)
        self.assertEqual([w['severity'] for w in rep['per_world']], ['OK', 'INVALID', 'DEGRADED'])
        self.assertEqual(rep['severity'], 'INVALID')
        self.assertEqual(rep['first_failure']['world'], 1)
        reset(state, mask=[False, True, False])
        rep2 = report(state)
        self.assertEqual([w['severity'] for w in rep2['per_world']], ['OK', 'OK', 'DEGRADED'])
        self.assertEqual(rep2['first_failure']['world'], 2)

    def test_scalar_rows_broadcast_and_array_likes(self):
        state = HealthState(2)
        grade_step(dict(step=[0, 0], time_s=[0.0, 0.0], max_body_speed=[0.1, 11.0], nonfinite=0), state)
        self.assertEqual(list(state.severity), [health.OK, health.INVALID])
        with self.assertRaises(ValueError):
            grade_step(dict(step=[0, 0, 0], time_s=[0.0, 0.0, 0.0]), state)

    def test_robot_contact_settle_window_and_reset(self):
        state = HealthState(2)
        def sample(t, robot):
            return dict(step=[int(t * 100)] * 2, time_s=[t] * 2,
                        robot_contact=robot, max_contact_depth=[.002] * 2,
                        max_body_up_speed=[.002] * 2)
        grade_step(sample(2., [True, True]), state)
        grade_step(sample(2.9, [False, False]), state)
        self.assertEqual(report(state)['severity'], 'OK')
        reset(state, [True, False])
        grade_step(sample(2.95, [False, False]), state)
        self.assertEqual(list(state.severity), [health.DEGRADED, health.OK])
        grade_step(sample(3., [False, False]), state)
        self.assertEqual(list(state.severity), [health.DEGRADED] * 2)
        self.assertEqual(report(state)['flags'], ['PEN_WARN', 'BOUNCE'])


if __name__ == '__main__':
    unittest.main()
