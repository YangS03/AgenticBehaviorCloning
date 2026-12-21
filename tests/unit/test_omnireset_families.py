"""OmniReset alignment of the reset families (omnireset.py, subsample.py), with stand-in builders (no physics):

- goal_dislodge (Near-Goal): the TCP at a sampled antipodal grasp of the dislodged part within +-1 cm / +-pi/32 in
  the TCP frame, gripper commanded closed, the part within 2.5 cm of its dislodged position and held after the relax;
- held_carry without held states in the trajectory raises instead of yielding no held rows;
- reach_anywhere / grasp_anywhere / near_object place parts in a uniform random orientation by default;
- near_object (Near-Object): the TCP at a grasp of the resting part within +-2 cm / +-pi/16, gripper closed (or open
  for open_fraction of the rows), the part moved at most 1 cm;
- reach_anywhere with grasp_aligned (SGS Reaching): the TCP at a grasp frame of the resting part, random aperture;
- the stratified subset: other families together <= trajectory rows, equal tau-group strata, deterministic in the seed;
- the gear reset spec in examples/playground is accepted by the builder's parameter check."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import omnireset, reset_sets, subsample
from ars.app.learning.init_state.reset_sets import Rejected

ROOT = Path(__file__).resolve().parents[2]
GEAR_SPEC = ROOT / 'examples/playground/sgs-yam/rl/gear/resets-spec.json'


def _identity(n):
    q = np.zeros((n, 7))
    q[:, 6] = 1.
    return q


def _noise_of(target, expected):
    """(offset in the expected TCP frame, roll/pitch/yaw deg) of a solved target relative to the expected TCP."""
    (p, r), (ep, er) = target, expected
    return er.inv().apply(np.asarray(p) - ep), (er.inv() * r).as_euler('xyz', degrees=True)


class GoalDislodgeTests(unittest.TestCase):
    """F1: a near-goal row starts grasped: TCP at a sampled antipodal grasp of the dislodged part (OmniReset's grasp
    dataset), gripper closed, the part held after the relax."""

    def builder(self, held=True):
        body_q = _identity(2)
        body_q[1, :3] = [.3, 0., .05]
        goal = dict(state=dict(body_q=body_q.tolist()), row=np.zeros(3), t_s=1., tcp=[.3, 0., .3, 0., 0., 0., 1.],
                    poses=body_q.copy(), supports={}, provenance={})

        def place(q, body, p, r):
            body_q[body, :3], body_q[body, 3:] = p, r.as_quat()

        builder = SimpleNamespace(
            labels=['robot/base', 'gear'], objects=[1], robot_bodies={0}, board=None, approach=np.array([0., 0., 1.]),
            _omnireset_goals=SimpleNamespace(states=[goal]),
            gripper_facts=lambda: dict(finger_q=[3], open_q=np.array([.04]), closing=np.array([0., 1., 0.])),
            _omnireset_grasps={1: ([(np.array([0., 0., .02]), np.array([0., 1., 0.]), .03)], None)},
            _omnireset_hulls={1: np.array([[0., 0., -.01], [0., 0., .03]])},
            columns=lambda row: dict(joint_q=np.zeros(4), ctrl=np.zeros(3)), place=place, write=Mock(),
            body_q=lambda: body_q, open={'g': .04}, closed={'g': 0.}, gripper=Mock(), arm_q=[0, 1, 2],
            tcp=dict(actuators=['a0', 'a1', 'a2']), solve=Mock(return_value=dict(a0=0., a1=0., a2=0.)), arm=Mock(),
            lower=-np.ones(3), upper=np.ones(3), joint_positions=lambda: [0., 0., 0., 0.],
            held=lambda bodies: list(bodies) if held else [])
        return builder

    def params(self):
        return dict(omnireset.DEFAULTS['goal_dislodge'], lift_m=[.01, .02], spin_deg=[-180., 180.], tilt_deg=[0., 5.])

    def test_tcp_at_a_sampled_grasp_of_the_dislodged_part(self):
        family = omnireset.FAMILIES['goal_dislodge']
        for seed in range(20):
            builder = self.builder()
            q, ctrl, info = family.candidate(builder, self.params(), np.random.default_rng(seed), None)
            part_p, part_r = builder.body_q()[1, :3], Rotation.from_quat(builder.body_q()[1, 3:])
            self.assertGreater(np.linalg.norm(part_p - [.3, 0., .05]), .005)          # the part was dislodged
            (target_p, target_r), kwargs = builder.solve.call_args
            angles = info['perturbation']['tcp_rotation_deg']
            self.assertTrue(np.all(np.abs(angles) <= 5.625 + 1e-3), angles)
            grasp_r = target_r * Rotation.from_euler('xyz', angles, degrees=True).inv()   # the noise-free grasp
            self.assertLessEqual(grasp_r.apply([0., 0., 1.])[2], -np.cos(np.radians(30.)) + 1e-3)   # from above
            self.assertGreater(abs(grasp_r.apply([0., 1., 0.]) @ part_r.apply([0., 1., 0.])), 1 - 1e-6)  # across the part
            offset = grasp_r.inv().apply(np.asarray(target_p) - (part_p + part_r.apply([0., 0., .02])))
            self.assertTrue(np.all(np.abs(offset) <= .01 + 1e-4), offset)
            self.assertEqual(kwargs['previous'], dict(a0=0., a1=0., a2=0.))           # IK from the goal state's arm
            builder.gripper.assert_called_with(ctrl, builder.closed)
            self.assertEqual(q[3], .04)                            # open fingers, closed by the relax
            self.assertEqual((info['body'], info['perturbation']['grasp']), (1, 0))

    def test_retired_parameters(self):
        for name in ('held_fraction', 'retreat_m', 'nearby_xy_m', 'grasp_search_samples'):
            self.assertNotIn(name, omnireset.DEFAULTS['goal_dislodge'])
        self.assertEqual(omnireset.DEFAULTS['goal_dislodge']['grasp_offset_m'], .01)
        self.assertAlmostEqual(np.radians(omnireset.DEFAULTS['goal_dislodge']['grasp_rotation_deg']), np.pi / 32)
        self.assertEqual(omnireset.DEFAULTS['goal_dislodge']['max_object_shift_m'], .025)

    def test_part_shift_after_relax_is_bounded(self):
        family = omnireset.FAMILIES['goal_dislodge']
        builder = self.builder()
        info = dict(body=1, dislodged=builder.body_q()[1, :3].copy())
        builder.body_q()[1, 0] += .02
        self.assertEqual(round(family.check(builder, self.params(), info).get('object_shift_m', -1.), 5), .02)
        builder.body_q()[1, 0] += .01
        with self.assertRaises(Rejected) as caught:
            family.check(builder, self.params(), info)
        self.assertEqual(str(caught.exception), 'object_moved')

    def test_rows_not_holding_the_part_are_rejected(self):
        family = omnireset.FAMILIES['goal_dislodge']
        builder = self.builder(held=False)
        info = dict(body=1, dislodged=builder.body_q()[1, :3].copy())
        with self.assertRaises(Rejected) as caught:
            family.check(builder, self.params(), info)
        self.assertEqual(str(caught.exception), 'dropped')


class HeldSourcesTests(unittest.TestCase):
    """F2: held_carry needs the expert's hold; a trajectory without one raises."""

    def test_held_carry_without_held_states_raises(self):
        builder = SimpleNamespace(labels=['robot/base', 'gear'], objects=[1], layout=None)
        samples = [dict(t_s=i * .1, state=dict(step=i)) for i in range(10)]
        params = dict(omnireset.DEFAULTS['held_carry'], trajectories=['t.json'])
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 't.json').write_text('{}')
            with patch('ars.app.learning.init_state.trajectories.load', return_value=(samples, 'd')), \
                    patch('ars.app.learning.init_state.trajectories.outcome', return_value=dict(state='succeeded', step=9)), \
                    patch('ars.app.learning.init_state.trajectories.held_frames',
                          side_effect=lambda b, s, t, frames, key: {i: [] for i in frames}):
                with self.assertRaisesRegex(ValueError, 'no held object'):
                    omnireset.HeldSources(builder, params, 4, 10, directory)


def _cube_builder():
    body_q = _identity(2)
    body_q[1, :3] = [.3, 0., .05]
    placed = []

    def place(q, body, p, r):
        placed.append(r)
        body_q[body, :3], body_q[body, 3:] = p, r.as_quat()

    cube = np.array([[x, y, z] for x in (-.05, .05) for y in (-.05, .05) for z in (-.05, .05)])
    return SimpleNamespace(labels=['robot/base', 'cube'], objects=[1], robot_bodies={0}, source_poses=body_q.copy(),
                           _omnireset_hulls={1: cube}, place=place, body_q=lambda: body_q), placed


class RandomRestTests(unittest.TestCase):
    """F4: parts at a random rest pose are uniformly oriented by default (OmniReset full SO(3))."""

    def test_defaults(self):
        for family in ('reach_anywhere', 'grasp_anywhere', 'near_object'):
            self.assertEqual(omnireset.DEFAULTS[family]['random_fraction'], 1.)
            self.assertEqual(reset_sets.DEFAULTS[family]['max_tilt_deg'], 180.)
        for family in ('goal_dislodge', 'held_carry'):
            self.assertIsNone(reset_sets.DEFAULTS[family]['max_tilt_deg'])

    def test_default_placement_tumbles_the_part(self):
        builder, placed = _cube_builder()
        params = dict(omnireset.DEFAULTS['reach_anywhere'], region_m=[[-.1, -.1, .1, .1]])
        rng = np.random.default_rng(0)
        for _ in range(50):
            omnireset.place_at_rest(builder, None, params, rng, {})
        tilts = [np.degrees(np.arccos(np.clip(r.apply([0., 0., 1.])[2], -1, 1))) for r in placed]
        self.assertGreater(max(tilts), 90.)
        self.assertGreater(np.mean(np.array(tilts) > 30.), .5)
        self.assertTrue(np.all(builder.body_q()[1, 2] >= .05 + .003 - 1e-9))   # lowest corner drop_m above the floor

    def test_source_xy_fallback(self):
        builder, _ = _cube_builder()
        with self.assertRaisesRegex(ValueError, 'region_m'):
            omnireset.place_at_rest(builder, None, dict(omnireset.DEFAULTS['reach_anywhere']), np.random.default_rng(0), {})
        info = {}
        omnireset.place_at_rest(builder, None, dict(omnireset.DEFAULTS['near_object']), np.random.default_rng(0), info)
        xy = np.array(info['perturbation']['placed']['cube']['xy_m'])
        self.assertTrue(np.all(np.abs(xy - [.3, 0.]) <= .1))


class NearObjectTests(unittest.TestCase):
    """F5: near_object is OmniReset's ObjectRestingEEGrasped."""

    def builder(self):
        builder, _ = _cube_builder()
        steps = []
        builder.__dict__.update(
            approach=np.array([0., 0., 1.]), gripper_facts=lambda: dict(closing=np.array([0., 1., 0.])),
            _omnireset_grasps={1: ([(np.zeros(3), np.array([0., 1., 0.]), .1)], None)},
            step=steps.append, joint_positions=lambda: [0., 0., 0., 0.],
            row=lambda: (np.zeros(3), {}), columns=lambda row: dict(joint_q=np.zeros(4), ctrl=np.zeros(3)),
            solve=Mock(return_value=dict(a0=0.)), arm=Mock(), gripper=Mock(), write=Mock(), penetration=lambda: 0.,
            open={'g': .04}, closed={'g': 0.}, arm_q=[0, 1, 2], lower=-np.ones(3), upper=np.ones(3))
        return builder, steps

    def test_registered_with_omnireset_parameters(self):
        self.assertIn('near_object', omnireset.FAMILIES)
        params = reset_sets.DEFAULTS['near_object']
        self.assertEqual((params['offset_m'], params['moved_m']), (.02, .01))
        self.assertAlmostEqual(np.radians(params['rotation_deg']), np.pi / 16)

    def test_tcp_at_a_noisy_grasp_gripper_closed(self):
        family = omnireset.FAMILIES['near_object']
        params = reset_sets.DEFAULTS['near_object']
        for seed in range(20):
            builder, steps = self.builder()
            info = dict(body=1, rng=np.random.default_rng(seed))
            family.generate(builder, params, info)
            (target_p, target_r), _ = builder.solve.call_args
            angles = info['perturbation']['tcp_rotation_deg']
            self.assertTrue(np.all(np.abs(angles) <= 11.25 + 1e-3), angles)
            grasp_r = target_r * Rotation.from_euler('xyz', angles, degrees=True).inv()   # the noise-free grasp
            self.assertLessEqual(grasp_r.apply([0., 0., 1.])[2], -np.cos(np.radians(30.)) + 1e-3)   # from above
            self.assertGreater(abs(grasp_r.apply([0., 1., 0.])[1]), 1 - 1e-6)           # closing across the cube's y
            offset = grasp_r.inv().apply(np.asarray(target_p) - builder.body_q()[1, :3])
            self.assertTrue(np.all(np.abs(offset) <= .02 + 1e-4), offset)
            self.assertIs(builder.gripper.call_args[0][1], builder.closed)
            self.assertEqual(steps, [params['rest_steps'], params['close_steps']])
            np.testing.assert_allclose(info['grasp_local'], [0., 0., 0.], atol=1e-12)

    def test_open_fraction_starts_that_share_open(self):
        """OmniReset paper section 3.2: gripper randomly open or closed. Default 0: every row closed, no extra draw."""
        family = omnireset.FAMILIES['near_object']
        params = dict(reset_sets.DEFAULTS['near_object'], open_fraction=.5)
        states = []
        for seed in range(40):
            builder, _ = self.builder()
            info = dict(body=1, rng=np.random.default_rng(seed))
            family.generate(builder, params, info)
            states.append(info['perturbation']['gripper'])
            self.assertIs(builder.gripper.call_args[0][1], builder.open if states[-1] == 'open' else builder.closed)
        self.assertTrue(10 <= states.count('open') <= 30, states.count('open'))
        builder, _ = self.builder()
        info = dict(body=1, rng=np.random.default_rng(0))
        family.generate(builder, reset_sets.DEFAULTS['near_object'], info)
        self.assertNotIn('gripper', info['perturbation'])
        with self.assertRaisesRegex(ValueError, 'open_fraction'):
            family.sources(builder, dict(params, open_fraction=1.5), 1, 1, None)

    def test_reach_anywhere_grasp_aligned(self):
        """SGS Reaching: the TCP exactly at a grasp frame of the resting part (no noise), the gripper command uniform
        between closed and open, the part not required to be held."""
        family = omnireset.FAMILIES['reach_anywhere']
        params = dict(reset_sets.DEFAULTS['reach_anywhere'], grasp_aligned=True)
        apertures = []
        for seed in range(20):
            builder, steps = self.builder()
            info = dict(body=1, rng=np.random.default_rng(seed))
            family.generate(builder, params, info)
            (target_p, target_r), _ = builder.solve.call_args
            np.testing.assert_allclose(target_p, builder.body_q()[1, :3], atol=1e-12)   # the grasp centre, no offset
            self.assertLessEqual(target_r.apply([0., 0., 1.])[2], -np.cos(np.radians(30.)) + 1e-3)
            aperture = info['perturbation']['aperture']
            self.assertAlmostEqual(builder.gripper.call_args[0][1]['g'], .04 * aperture, places=5)
            self.assertEqual(steps, [params['rest_steps'], params['relax_steps']])
            apertures.append(aperture)
        self.assertTrue(min(apertures) < .2 and max(apertures) > .8, apertures)

    def test_part_moved_by_the_closing_is_rejected(self):
        family = omnireset.FAMILIES['near_object']
        params = reset_sets.DEFAULTS['near_object']
        builder, _ = self.builder()
        info = dict(body=1, rest_position=builder.body_q()[1, :3].copy())
        builder.body_q()[1, 1] += .005
        self.assertAlmostEqual(family.check(builder, params, info)['object_moved_m'], .005)
        builder.body_q()[1, 1] += .01
        with self.assertRaises(Rejected) as caught:
            family.check(builder, params, info)
        self.assertEqual(str(caught.exception), 'object_moved')

    def test_pose_noise_bounds(self):
        rng = np.random.default_rng(3)
        draws = [omnireset.pose_noise(rng, .02, 11.25) for _ in range(500)]
        offsets = np.array([d[0] for d in draws])
        angles = np.array([d[1].as_euler('xyz', degrees=True) for d in draws])
        self.assertTrue(np.all(np.abs(offsets) <= .02) and np.abs(offsets).max() > .019)
        self.assertTrue(np.all(np.abs(angles) <= 11.25 + 1e-9) and np.abs(angles).max() > 11.)
        p, r = omnireset.noisy_tcp([1., 0., 0.], Rotation.from_euler('z', 90, degrees=True),
                                   (np.array([.01, 0., 0.]), Rotation.identity()))
        np.testing.assert_allclose(p, [1., .01, 0.], atol=1e-12)               # the offset is in the TCP frame


class SubsampleTests(unittest.TestCase):
    """F7: a stratified subset; the other families together are capped at the trajectory rows."""

    def index(self):
        rows = [dict(family='reach_anywhere', provenance={}) for _ in range(1000)]
        rows += [dict(family='goal_dislodge', provenance={}) for _ in range(10)]
        rows += [dict(family='trajectory', provenance=dict(tau=(k % 400) / 400)) for k in range(400)]
        rows += [dict(family='trajectory', provenance=dict(tau=.5, rung=1)) for _ in range(5)]
        return rows

    def counts(self, index, chosen):
        out = {}
        for i in chosen:
            out[index[i]['family']] = out.get(index[i]['family'], 0) + 1
        return out

    def test_families_together_capped_at_the_trajectory_rows(self):
        index = self.index()
        chosen = subsample.stratified_rows(index, None, seed=0)          # every trajectory row
        self.assertEqual(self.counts(index, chosen), dict(trajectory=405, goal_dislodge=10, reach_anywhere=395))
        chosen = subsample.stratified_rows(index, 91, seed=0)            # count caps the trajectory rows at 91 // 2
        self.assertEqual(self.counts(index, chosen), dict(trajectory=45, goal_dislodge=10, reach_anywhere=35))
        self.assertEqual(len(set(chosen)), 90)

    def test_equal_shares_without_a_trajectory_family(self):
        index = [r for r in self.index() if r['family'] != 'trajectory']
        chosen = subsample.stratified_rows(index, 91, seed=0)
        self.assertEqual(self.counts(index, chosen), dict(goal_dislodge=10, reach_anywhere=81))
        with self.assertRaisesRegex(ValueError, 'needs count'):
            subsample.stratified_rows(index, None, 0)
        with self.assertRaisesRegex(ValueError, '2000 rows requested'):
            subsample.stratified_rows(index, 2000, 0)

    def test_short_families_keep_all_their_rows(self):
        index = [r for r in self.index() if r['family'] != 'reach_anywhere']
        self.assertEqual(self.counts(index, subsample.stratified_rows(index, None, 0)), dict(trajectory=405, goal_dislodge=10))
        only = [r for r in index if r['family'] == 'trajectory']
        self.assertEqual(self.counts(only, subsample.stratified_rows(only, None, 0)), dict(trajectory=405))
        self.assertEqual(self.counts(only, subsample.stratified_rows(only, 100, 0)), dict(trajectory=100))

    def test_tau_groups_and_rungs_are_strata(self):
        index = self.index()
        chosen = subsample.stratified_rows(index, 2 * 63, seed=1)        # trajectory 63 = 21 strata x 3
        strata = {}
        for i in chosen:
            if index[i]['family'] == 'trajectory':
                key = subsample.stratum(index[i])
                strata[key] = strata.get(key, 0) + 1
        self.assertEqual(len(strata), 21)                                # 20 tau groups + rung 1
        self.assertEqual(sorted(set(strata.values())), [3])

    def test_deterministic_in_the_seed(self):
        index = self.index()
        self.assertEqual(subsample.stratified_rows(index, 50, 7), subsample.stratified_rows(index, 50, 7))
        self.assertNotEqual(subsample.stratified_rows(index, 50, 7), subsample.stratified_rows(index, 50, 8))

    def test_subset_manifest_and_states(self):
        index = [dict(id=i, family=f, state='rest', provenance={}) for i, f in enumerate(['a'] * 6 + ['b'] * 2)]
        manifest = dict(families=dict(a=dict(count=6, params=dict(x=1)), b=dict(count=2)), index=index,
                        states=dict(path='states.npz', sha256='0', count=8))
        states = dict(body_q=np.arange(8.).reshape(8, 1),
                      control_state=np.arange(8 * 2 * 6).reshape(8, 2, 6),
                      control_channels=np.array(['arm', 'gripper']))
        with patch('ars.base.contracts.learning.reset_set.reset_set_sha256', return_value='s' * 64):
            chosen, arrays = subsample.subset(manifest, states, 4, 0)
        self.assertEqual({f: d['count'] for f, d in chosen['families'].items()}, dict(a=2, b=2))
        self.assertEqual([r['id'] for r in chosen['index']], [0, 1, 2, 3])
        self.assertEqual(chosen['families']['a']['params']['x'], 1)
        self.assertEqual(chosen['families']['b']['params']['subsample']['source_reset_set'], 's' * 64)
        np.testing.assert_array_equal(arrays['body_q'][2:, 0], [6., 7.])
        rows = arrays['body_q'][:, 0].astype(int)
        np.testing.assert_array_equal(arrays['control_state'], states['control_state'][rows])
        np.testing.assert_array_equal(arrays['control_channels'], states['control_channels'])


class GearSpecTests(unittest.TestCase):
    """F3: the gear reset spec (playground) passes the builder's parameter checks."""

    def test_gear_spec(self):
        spec = json.loads(GEAR_SPEC.read_text())
        self.assertEqual(set(spec['subsample']), {'count', 'seed'})
        self.assertIn('near_object', spec['families'])
        for family, request in spec['families'].items():
            request = {k: v for k, v in request.items() if k != 'count'}
            reset_sets.family_params(family, request)
        self.assertEqual(spec['families']['goal_dislodge']['xy_m'], 0.)

    def test_small_board_specs_follow_the_papers(self):
        """Gear and rod small-board specs: accepted by the parameter check, SGS grasp-aligned Reaching, OmniReset
        Near-Object with random open / closed gripper."""
        for task in ('gear', 'rod'):
            spec = json.loads((ROOT / f'examples/playground/sgs-yam/rl/{task}/resets-spec-small-board.json').read_text())
            for family, request in spec['families'].items():
                reset_sets.family_params(family, {k: v for k, v in request.items() if k != 'count'})
            self.assertIs(spec['families']['reach_anywhere']['grasp_aligned'], True, task)
            self.assertEqual(spec['families']['near_object']['open_fraction'], .5, task)


if __name__ == '__main__':
    unittest.main()
