import unittest

import numpy as np
import torch

if __package__:   # python -m unittest tests.unit.<module> and discover -s tests/unit alike
    from . import test_screw_common as K
else:
    import test_screw_common as K

WHY = K.available()
ROWS = [0, 90, 180, 270]
EXTRA = {'eq_active': 'eq_active', 'logic_f': 'f', 'screw_in': 'screw_in', 't_engage': 't_engage', 'magnet': 'mag',
         'qacc_warmstart': 'qacc_warmstart'}


@unittest.skipIf(WHY, WHY)
class ScrewBackendResetRoundtrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from unittest.mock import patch
        import mujoco_warp as mjw
        put = mjw.put_model

        def deterministic_model(*args, **kwargs):
            model = put(*args, **kwargs)
            model.opt.deterministic = True
            return model

        # The reset forward graph is captured during construction.
        with patch.object(mjw, 'put_model', deterministic_model):
            cls.env, cls.b = K.make_env(len(ROWS))
        K.lineage_rows(K.stage_set())
        rs = cls.env.reset_set
        cls.rows = torch.as_tensor(ROWS, device=cls.env.device)
        cls.initial = {c: v[cls.rows] for c, v in rs.columns.items()}
        cls.initial.update({c: rs.extra[c][cls.rows] for c in cls.b.columns if c in rs.extra})

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def check_written(self, worlds):
        b, row = self.b, self.initial
        view, v = b.view(), b.v
        w = torch.as_tensor(worlds, device=b.device)
        pick = lambda x: x[w].double().cpu().numpy()
        want = lambda c: row[c].double().cpu().numpy()
        for c in ('joint_q', 'joint_qd', 'ctrl'):
            with self.subTest(column=c):
                np.testing.assert_array_equal(pick(view[c]), want(c).astype(np.float32))
        for c, name in EXTRA.items():
            with self.subTest(column=c):
                value = want(c) > .5 if c == 'eq_active' else np.round(want(c)) if c == 'screw_in' else want(c).astype(np.float32)
                np.testing.assert_array_equal(pick(v[name]), np.asarray(value, np.float64))
        with self.subTest(column='time'):
            np.testing.assert_array_equal(pick(v['time']), want('time')[:, 0].astype(np.float32))
        # body poses / velocities: mjw.forward of the written joint state (float32) against the recording's MuJoCo C
        # kinematics (float64); rows store MuJoCo's [x y z qw qx qy qz], the view [x y z qx qy qz qw]
        n = len(w)
        q = pick(view['body_q'])[:, :, [0, 1, 2, 6, 3, 4, 5]].reshape(n, -1)
        np.testing.assert_allclose(q, want('body_q').reshape(n, -1), atol=2e-5)
        np.testing.assert_allclose(pick(view['body_qd']).reshape(n, -1), want('body_qd').reshape(n, -1), atol=2e-3)

    def test_generated_row_transplant(self):
        b = self.b
        b.write_rows(self.initial, worlds=torch.arange(len(ROWS), device=b.device))
        b.step(3)
        row = b.reset_row(2)
        self.assertEqual(set(row), set(b.columns) | {'control_state'})
        self.assertEqual(row['control_state'].shape, (14, 6))
        np.testing.assert_array_equal(row['control_state'], b.stack.state_rows()[2].T)
        tensors = {c: torch.as_tensor(row[c], device=b.device)[None] for c in b.columns}
        b.write_rows(tensors, worlds=torch.tensor([0], device=b.device))
        ramps = b.stack.state_rows()
        ramps[0] = row['control_state'].T
        b.stack.restore_rows(ramps)
        restored = b.reset_row()
        for column in row:
            with self.subTest(column=column):
                np.testing.assert_array_equal(restored[column], row[column])
                self.assertFalse(np.shares_memory(restored[column], row[column]))

    def test_write_rows_by_index_and_by_mask(self):
        b, W = self.b, len(ROWS)
        b.write_rows(self.initial, worlds=torch.arange(W, device=b.device))
        self.check_written(range(W))
        # by mask: worlds 1 and 3 get the rows of worlds 3 and 1, worlds 0 and 2 keep theirs
        swap = torch.tensor([0, 3, 2, 1], device=b.device)
        rows = {c: v[swap] for c, v in self.initial.items()}
        b.write_rows(rows, mask=torch.tensor([False, True, False, True], device=b.device))
        self.initial = rows
        self.check_written(range(W))
        self.assertEqual(int(b.health()['faults'].abs().sum()), 0)

    def test_a_reset_leaves_the_other_worlds_bitwise_alone(self):
        """write_rows runs mjw.forward in every world; the worlds outside the mask keep, bitwise, everything their next
        step reads (joint, control and logic state, warm start, backend.CARRY) and the solver setpoints."""
        import backend as B
        b, W = self.b, len(ROWS)
        b.write_rows(self.initial, worlds=torch.arange(W, device=b.device))
        zero = b.stack.sp.target.clone()
        for _ in range(3):   # a moving state, not the written one
            b.stack.sp.set(zero, steps=40)
            b.step(40)
        names = ('qpos', 'qvel', 'ctrl', 'eq_active', 'f', 'screw_in', 't_engage', 'mag', 'time', 'qacc_warmstart',
                 'qfrc_applied', 'xfrc_applied')
        state = lambda: {**{k: b.v[k].clone() for k in names}, **{k: b._carried(k).clone() for k in B.CARRY},
                         **{k: wp_view(b.stack.sp, k).clone() for k in ('start', 'goal', 'step', 'steps', 'q', 'v')}}
        before = state()
        mask = torch.tensor([True, False, False, False], device=b.device)
        rows = {c: v[torch.tensor([2, 0, 0, 0], device=b.device)] for c, v in self.initial.items()}
        b.write_rows(rows, mask=mask)
        after = state()
        for k in before:
            with self.subTest(key=k):
                self.assertTrue(torch.equal(before[k][1:], after[k][1:]), k)
        self.assertFalse(torch.equal(before['qpos'][:1], after['qpos'][:1]))

    def test_rlenv_reset_and_one_step_match_the_lineage_env(self):
        env, b = self.env, self.b
        K.force_rows(env, ROWS)
        env.reset()
        old = np.load(K.OLD_ENV / 'reset/reset.npz')
        self.assertEqual(old['rows'].tolist(), ROWS)
        v = b.v
        state = lambda: dict(qpos=v['qpos'], qvel=v['qvel'], ctrl=v['ctrl'], eq_active=v['eq_active'], f=v['f'],
                             screw_in=v['screw_in'], t_engage=v['t_engage'], magnet=v['mag'], time=v['time'],
                             qacc_warmstart=v['qacc_warmstart'], xpos=v['xpos'], xquat=v['xquat'])
        sp = env.setpoints
        cs = lambda: torch.stack([sp.target if k == 'goal' else wp_view(sp, k) for k in ('start', 'goal', 'step', 'steps', 'q', 'v')], 1)
        now = {k: x.double().cpu().numpy() for k, x in state().items()}
        for k, x in now.items():
            with self.subTest(when='reset', key=k):
                np.testing.assert_allclose(x, old[f'before_{k}'].astype(np.float64), atol=1e-5, rtol=0)
        np.testing.assert_allclose(cs().double().cpu().numpy(), old['before_control_state'], atol=1e-6)
        env.step(torch.zeros((env.num_envs, env.num_actions), device=env.device))
        torch.cuda.synchronize()
        now = {k: x.double().cpu().numpy() for k, x in state().items()}
        # The lineage fixture used nondeterministic contacts. Keep its tolerances and check replay exactly.
        tol = dict(qpos=1.5e-4, qvel=.1, f=5e-3, xpos=2e-4, xquat=1e-3, t_engage=1e-4, qacc_warmstart=None)
        for k, x in now.items():
            if tol.get(k, 0) is None:
                continue
            with self.subTest(when='after one step', key=k):
                np.testing.assert_allclose(x, old[f'after_{k}'].astype(np.float64), atol=tol.get(k, 1e-6), rtol=0)
        np.testing.assert_allclose(cs().double().cpu().numpy(), old['after_control_state'], atol=1e-5)
        self.assertEqual(b.success().cpu().tolist(), old['after_success'].tolist())

        env.reset()
        env.step(torch.zeros((env.num_envs, env.num_actions), device=env.device))
        for k, x in state().items():
            np.testing.assert_array_equal(x.double().cpu().numpy(), now[k], k)


def wp_view(sp, name):
    import warp as wp
    sp._before_torch()
    return wp.to_torch(getattr(sp, '_' + name)).view(sp.worlds, sp.channels).float()


if __name__ == '__main__':
    unittest.main()
