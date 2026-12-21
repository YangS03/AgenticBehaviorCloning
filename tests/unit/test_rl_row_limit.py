"""init_state.time_limit (RL-SETTINGS 3): a trajectory row gets ceil(1.5 x the expert's policy steps left to success)
+ 100 policy steps, the success time being t_end_s of its trajectory, else t_s / tau; the horizon caps every row. A
stage set (tau from the stage start) counts to its t_end_s; init_state.recordings writes it. A family row counts from
its source trajectory point, else gets the full-expert (bin0) limit; only a set without trajectory rows keeps the
horizon."""
import math
import unittest

import torch

from ars.app.learning.init_state.time_limit import TIME_LIMIT_MARGIN, TIME_LIMIT_SLACK, expert_steps_left, row_limits


def row(trajectory, t_s, tau):
    return dict(provenance=dict(trajectory_id=trajectory, t_s=t_s, tau=tau))


class RowLimit(unittest.TestCase):
    def test_limit_from_the_success_time_of_the_trajectory(self):
        # trajectory a succeeds at 4 s (t_s / tau of every row); b at 10 s although its last kept row is at 6 s;
        # the fifth row is another family without a source point: the bin0 limit (b's earliest row, 8 s to success)
        manifest = dict(index=[row('a', 1., .25), row('a', 3., .75), row('b', 2., .2), row('b', 6., .6),
                               dict(provenance={}), row('a', 4., 1.)])
        decimation, hz = 10, 100.                        # policy period .1 s
        left = expert_steps_left(manifest, decimation / hz)
        for got, want in zip(left, (30., 10., 80., 40., 80., 0.)):
            self.assertAlmostEqual(got, want, places=9)
        limits = row_limits(manifest, decimation=decimation, control_hz=hz, horizon=100000, device='cpu')
        self.assertEqual(limits.dtype, torch.long)
        policy = [math.ceil(TIME_LIMIT_MARGIN * s) + TIME_LIMIT_SLACK for s in (30, 10, 80, 40, 80, 0)]
        self.assertEqual(limits.tolist(), [p * decimation for p in policy])
        self.assertEqual((TIME_LIMIT_MARGIN, TIME_LIMIT_SLACK), (1.5, 100))

    def test_stage_set_counts_to_t_end(self):
        # a stage from 60 s to its event at 96.5 s: tau = (t_s - 60) / 36.5, so t_s / tau would put success at 183.6 s
        rows = [dict(provenance=dict(trajectory_id='s', t_s=t, tau=round((t - 60.) / 36.5, 6), t0_s=60., t_end_s=96.5))
                for t in (60., 80., 96.5)]
        self.assertAlmostEqual(80. / rows[1]['provenance']['tau'], 146., places=2)   # the old reading
        left = expert_steps_left(dict(index=rows), .1)
        for got, want in zip(left, (365., 165., 0.)):
            self.assertAlmostEqual(got, want, places=6)

    def test_family_rows_follow_the_trajectory_rule(self):
        # stage set 60 s -> 96.5 s; held_carry made at 85 s of it counts from there; reach_anywhere / near_object have
        # no source point and get the stage's full-expert (bin0) limit, not the horizon; an unknown source is bin0 too
        stage = [dict(provenance=dict(trajectory_id='s', t_s=t, tau=0., t0_s=60., t_end_s=96.5)) for t in (60., 80.)]
        held = dict(family='held_carry', provenance=dict(source='held_carry', source_trajectory_id='s', source_t_s=85.))
        reach = dict(family='reach_anywhere', provenance=dict(seed=[0, 10, 0]))
        near = dict(family='near_object', provenance=dict(seed=[0, 2, 20], grasp=3))
        other = dict(family='held_carry', provenance=dict(source_trajectory_id='gone', source_t_s=1.))
        left = expert_steps_left(dict(index=stage + [held, reach, near, other]), .1)
        for got, want in zip(left, (365., 165., 115., 365., 365., 365.)):
            self.assertAlmostEqual(got, want, places=6)
        limits = row_limits(dict(index=stage + [held, reach]), decimation=4, control_hz=40., horizon=10 ** 6, device='cpu')
        self.assertEqual(limits.tolist()[2:], [(math.ceil(1.5 * 115) + 100) * 4, (math.ceil(1.5 * 365) + 100) * 4])

    def test_horizon_caps_every_row(self):
        manifest = dict(index=[row('a', 1., .01), dict(provenance={})])   # success at 100 s
        limits = row_limits(manifest, decimation=4, control_hz=100., horizon=600, device='cpu')
        self.assertEqual(limits.tolist(), [600, 600])

    def test_no_trajectory_rows_keep_the_horizon(self):
        limits = row_limits(dict(index=[dict(provenance={})]), decimation=4, control_hz=100., horizon=600, device='cpu')
        self.assertEqual(limits.tolist(), [600])


if __name__ == '__main__':
    unittest.main()
