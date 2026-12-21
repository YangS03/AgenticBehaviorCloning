"""Standard TensorBoard keys of RL runs (ars.app.learning.tb_keys)."""
import unittest

from ars.app.learning import tb_keys as K

STAGES = ['reach_grasp', 'lift_tilt', 'set_down_back_off', 'reach_hub', 'hub_regrasp_lift', 'wrist_turn', 'carry_lower',
          'clear_over', 'push_mesh', 'mesh_hold']


class TbKeysTests(unittest.TestCase):
    def test_bin_labels(self):
        self.assertEqual(K.bin_label(0, STAGES), '00_reach_grasp')
        self.assertEqual(K.bin_label(3, STAGES), '03_lift_tilt')
        self.assertEqual(K.bin_label(19, STAGES), '19_mesh_hold')
        self.assertEqual(K.bin_label(7), '07')
        self.assertEqual(K.bin_label(2, ['only']), '02_only')

    def test_keys(self):
        self.assertEqual(K.outcome_rate('timeout'), 'train/timeout_rate')
        with self.assertRaises(ValueError):
            K.outcome_rate('successes')
        self.assertEqual(K.train_sr_bin(5, STAGES), 'train_sr_bin/05_set_down_back_off')
        self.assertEqual(K.draws_bin(12, STAGES), 'sampler_draws_bin/12_carry_lower')
        self.assertEqual(K.sr_rung(2), 'train/sr_rung2')
        self.assertEqual(K.draws_rung(1), 'sampler/draws_rung1')
        with self.assertRaises(ValueError):
            K.sr_rung(0)
        self.assertEqual(K.diag('kl'), 'diag/kl')
        with self.assertRaises(ValueError):
            K.diag('grad_norm_layer3')
        self.assertLessEqual(len(K.DIAG), 11)
        self.assertEqual(K.eval_sr_bin(9), 'eval_sr_bin/09')
        self.assertEqual(K.eval_sr_bin(9, suffix='_noise'), 'eval_sr_bin_noise/09')
        self.assertEqual(K.task('/teeth_mean'), 'task/teeth_mean')
        self.assertEqual(K.task('Episode/flush_mean'), 'task/flush_mean')
        with self.assertRaises(ValueError):
            K.task('/')

    def test_frontier(self):
        self.assertEqual(K.frontier_bin({0: 0.0, 1: None, 2: 0.5, 3: 1.0}), 2)
        self.assertIsNone(K.frontier_bin({0: 0.1, 1: None}))
        self.assertIsNone(K.frontier_bin({}))

    def test_curve_strata_scalars_use_completed_expert_episodes(self):
        line = {'strata': {
            'trajectory/bin3': dict(episodes=4, success=0.25, draws=10),
            'trajectory/bin3/rung1': dict(episodes=2, success=1.0, draws=2),
            'trajectory/bin4': dict(episodes=0, success=None, draws=3),
            'near_object': dict(episodes=5, success=1.0, draws=5),
        }}
        plain = K.curve_strata_scalars(line)
        self.assertEqual({k: v for k, v in plain.items() if k.startswith('train_sr_bin/')},
                         {'train_sr_bin/03': 0.25})
        self.assertEqual(plain[K.sr_rung(1)], 1.0)
        self.assertEqual(K.curve_strata_scalars(line, STAGES)[K.train_sr_bin(3, STAGES)], 0.25)
        self.assertEqual(K.curve_strata_scalars({}), {})

    def test_strata_scalars(self):
        rows = {(0, 0): (10, 0.2, 30), (1, 0): (0, None, 10), (2, 0): (4, 0.75, 20),
                (0, 1): (10, 0.5, 20), (1, 1): (30, 0.1, 10), (0, 2): (0, None, 10)}
        out = K.strata_scalars(rows)
        self.assertEqual(out['train_sr_bin/00'], 0.2)
        self.assertNotIn('train_sr_bin/01', out)
        self.assertEqual(out['sampler_draws_bin/01'], 10)
        self.assertEqual(out[K.TRAIN_FRONTIER], 2)
        self.assertEqual(out[K.TRAIN_FINISHED], 54)
        self.assertAlmostEqual(out['train/sr_rung1'], (5 + 3) / 40)
        self.assertNotIn('train/sr_rung2', out)
        self.assertAlmostEqual(out['sampler/draws_rung1'], 30 / 100)
        self.assertAlmostEqual(out['sampler/draws_rung2'], 10 / 100)
        self.assertFalse(any('rung' in key.split('/')[0] for key in out))
        self.assertEqual(K.strata_scalars({}), {})

    def test_sampler_scalars(self):
        out = K.sampler_scalars({'entropy_bits': 5.0, 'entropy_max_bits': 10.0})
        self.assertEqual(out, {K.SAMPLER_ENTROPY: 0.5})
        self.assertEqual(K.sampler_scalars(None), {})

    def test_eval_scalars(self):
        out = K.eval_scalars({0: 0.0, 1: 0.75, 2: None}, 0.4)
        self.assertEqual(out, {'eval_sr_bin/00': 0.0, 'eval_sr_bin/01': 0.75, 'eval/sr_overall': 0.4, 'eval/frontier_bin': 1})
        self.assertEqual(K.eval_scalars({0: 0.1}, None), {'eval_sr_bin/00': 0.1})

    def test_budget_of_a_full_run(self):
        """A gear-like run with 5 recovery rungs: <= 12 sections, about 100 tags."""
        rows = {(k, r): (5, 0.5, 7) for k in range(K.GROUPS) for r in range(6)}
        keys = set(K.strata_scalars(rows, STAGES)) | set(K.sampler_scalars({'entropy_bits': 1, 'entropy_max_bits': 2}))
        keys |= set(K.eval_scalars({k: 0.5 for k in range(K.GROUPS)}, 0.5, STAGES))
        keys |= {K.outcome_rate(o) for o in K.OUTCOMES} | {K.diag(d) for d in K.DIAG}
        keys |= {K.TRAIN_EARLIEST, K.EXPLOIT_STEPS, K.BC_LOSS, K.BC_WEIGHT}
        keys |= {'Loss/entropy', 'Loss/learning_rate', 'Loss/surrogate', 'Loss/value_function', 'Perf/collection time',
                 'Perf/learning_time', 'Perf/total_fps', 'Policy/mean_noise_std', 'Train/mean_episode_length',
                 'Train/mean_episode_length/time', 'Train/mean_reward', 'Train/mean_reward/time'}
        sections = {key.split('/')[0] for key in keys}
        self.assertLessEqual(sections, set(K.SECTIONS))
        self.assertLessEqual(len(sections), 12)
        self.assertLessEqual(len(keys), 110)
        for section, limit in (('sampler', 10), ('diag', 11), ('train', 15)):
            self.assertLessEqual(sum(key.split('/')[0] == section for key in keys), limit, section)
        for key in keys:
            self.assertFalse(key.startswith(('/', 'ARS/', 'CT/', 'YS/', 'Episode/')), key)
            self.assertNotIn('//', key)


if __name__ == '__main__':
    unittest.main()
