"""Recovery rows (RAP): critical-moment windows, the size ladder and its units, rung rows in the sampler (own buffers,
display strata) and the contract fields (app.learning.init_state.events / perturbations / samplers, base.contracts.learning)."""
import copy
from pathlib import Path
import unittest

import numpy as np
import torch

from ars.app.learning.init_state import events, perturbations
from ars.app.learning.init_state.samplers import ResetSampler
from ars.base.contracts.learning.reset_set import validate_reset_set
from ars.base.contracts.learning.rl_task import DEFAULT_SAMPLER, validate_rl_task

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'
SHA = '0' * 64


class Events(unittest.TestCase):
    def test_ur5e_gear_windows_cover_the_hand_written_ones(self):
        # UR5e sgs-gear expert trial 0 (finger aperture, finger centre, gear position at 100 Hz). The hand-written
        # windows of examples/playground/sgs-gear/rl/profile.json (ring 1.70-1.85 s, lean 3.6-4.1 s) are found
        # from the poses alone, and the windows stay a minority of the trajectory.
        d = np.load(FIXTURES / 'ur5e_gear_events.npz')
        found = events.windows(d['t_s'], d['aperture'], d['fingers'], d['objects'])
        for start, end in ((1.70, 1.85), (3.6, 4.1)):
            self.assertTrue(any(a <= start and end <= b for a, b in found), (start, end, found))
        covered = sum(b - a for a, b in found)
        self.assertLess(covered, .6 * float(d['t_s'][-1]))
        self.assertTrue(all(b < a2 for (_, b), (a2, _) in zip(found, found[1:])))  # merged, in order

    def test_still_trajectory_has_no_moments(self):
        t = np.arange(200) * .01
        still = np.zeros((200, 3))
        self.assertEqual(events.windows(t, np.full(200, .05), still, still[:, None]), [])

    def test_object_carried_by_the_fingers_is_attached(self):
        t = np.arange(300) * .01
        fingers = np.zeros((300, 3))
        fingers[100:, 2] = (t[100:] - 1.) * .05            # lifts at 5 cm/s from t = 1 s
        objects = fingers[:, None] + [0., 0., -.01]
        kinds = [k for _, k in events.moments(t, None, fingers, objects)]
        self.assertIn('attach', kinds)
        self.assertNotIn('free_start', kinds)


class Ladder(unittest.TestCase):
    def test_ladder_and_defaults(self):
        p = perturbations.params(True)
        self.assertEqual(perturbations.ladder(p['eps']), [0., .25, .5, 1., 2., 4.])
        self.assertEqual(p['horizon_s'], .5)
        self.assertEqual(perturbations.params({'eps': [1.]})['eps'], [1.])
        for bad in ({'eps': []}, {'eps': [2., 1.]}, {'eps': [0.]}, {'spaces': ['teleport']}, {'size': 1}):
            with self.assertRaises(ValueError):
                perturbations.params(bad)

    def test_units_follow_the_expert_motion_with_floors(self):
        t = np.arange(0., 2.01, .05)
        tcp = np.zeros((len(t), 3))
        tcp[:, 0] = np.where(t < 1., 0., (t - 1.) * .1)    # still, then 10 cm/s
        objects = np.zeros((len(t), 1, 3))
        unit_tcp, unit_object = perturbations.units(t, tcp, objects, .5, .005, .01)
        self.assertAlmostEqual(unit_tcp[0], .005)            # still: the floor
        self.assertAlmostEqual(unit_tcp[t.searchsorted(1.)], .05)  # 0.5 s at 10 cm/s
        self.assertAlmostEqual(unit_tcp[-1], .05)            # the last frame looks back
        self.assertTrue(np.all(unit_object == .01))

    def test_spaces_apply_by_frame(self):
        p = perturbations.params(True)
        self.assertEqual(perturbations.spaces_at(p, dict(held=[3], free=[])), ['tcp', 'grasp', 'velocity'])
        self.assertEqual(perturbations.spaces_at(p, dict(held=[], free=[3])), ['tcp', 'object', 'velocity'])


def _body_q(tcp_z, body_p, body_turn_deg=0.):
    """body_q of a TCP body (0) at (0, 0, tcp_z) and an object (1) at body_p turned about x."""
    from scipy.spatial.transform import Rotation
    turn = Rotation.from_euler('x', body_turn_deg, degrees=True).as_quat()
    return np.array([[0., 0., tcp_z, 0., 0., 0., 1.], [*body_p, *turn]])


class HoldCheck(unittest.TestCase):
    """perturbations.attached / hold_probe: the grasp-offset hold check needs only the TCP and the held body."""
    def held(self, after, before=_body_q(.30, [0., 0., .25])):
        return perturbations.attached(before, after, 0, 1, np.zeros(3), .03, .005)

    def test_body_that_follows_the_lift_is_held_whatever_holds_it(self):
        # one body under the TCP, no fingers (a suction cup or a hook holds it the same way): it rises with the TCP
        self.assertTrue(self.held(_body_q(.305, [0., 0., .2548])))
        # slipping a little while following is still attached (events.py ATTACHED_FRACTION of the lift)
        self.assertTrue(self.held(_body_q(.305, [0., 0., .2540])))
        # re-seating in the grip by a small turn
        self.assertTrue(self.held(_body_q(.305, [0., 0., .255], 2.)))

    def test_pressing_or_engaged_body_that_keeps_the_tcp_down_is_held(self):
        # a part pressed onto a shaft (or a screwdriver in a screw): the engagement keeps body and TCP from rising
        self.assertTrue(self.held(_body_q(.3004, [0., 0., .2504])))

    def test_resting_dropped_or_turned_body_is_not_held(self):
        self.assertFalse(self.held(_body_q(.305, [0., 0., .25])))          # stays on its support behind the lift
        self.assertFalse(self.held(_body_q(.305, [0., 0., .23])))          # falls
        self.assertFalse(self.held(_body_q(.305, [0., 0., .255], 10.)))   # pivots in the grip

    def test_probe_commands_the_tcp_above_where_it_is_and_keeps_the_gripper_command(self):
        # a one-joint arm whose coordinate is the TCP height (row: q, qd, arm command, gripper command)
        from unittest import mock
        from ars.app.learning.init_state import trajectory_rows

        class Builder:
            arm_q, arm_u, actuators = [0], ['arm'], ['arm', 'grip']
            tcp = dict(actuators=['lift'])
            columns = staticmethod(lambda row: dict(joint_q=row[:1], joint_qd=row[1:2], ctrl=row[2:4]))
            solve = staticmethod(lambda target, rotation, previous, position_only: dict(lift=float(target[2])))

            def tcp_pose(self):
                return np.array([0., 0., self.state[0], 0., 0., 0., 1.])

            def write(self, q, ctrl, qd):
                self.state = np.concatenate([q, qd, ctrl]).astype(np.float32)
        builder = Builder()
        with mock.patch.object(trajectory_rows, 'write_row', lambda b, row: b.write(row[:1], row[2:4], row[1:2])), \
                mock.patch.object(trajectory_rows, 'current_row', lambda b: b.state):
            # pressing down (or sagging): command 10 mm below the TCP; the probe commands 5 mm above it
            pressing = perturbations.hold_probe(builder, np.array([.3, -.1, .29, .8], np.float32), .005)
            # moving up: command 10 mm above; the lift adds to it
            rising = perturbations.hold_probe(builder, np.array([.3, .1, .31, .8], np.float32), .005)
        np.testing.assert_allclose(pressing, [.3, -.1, .305, .8], atol=1e-6)
        np.testing.assert_allclose(rising, [.3, .1, .315, .8], atol=1e-6)


class SourceHeld(unittest.TestCase):
    """trajectories.held_frames: held objects of recorded frames from motion relative to the TCP, else the hold check;
    no gripper facts needed (a suction cup on a bare flange)."""
    def recording(self):
        # 100 Hz, 3 s: TCP (body 1) still at 0.30 m until 1 s, lifts at 5 cm/s to 2 s, still again; a cup (body 0) 2 cm
        # under it rides along; a second object (body 2) stays on the table
        t = np.arange(300) * .01
        z = .30 + np.clip(t - 1., 0., 1.) * .05
        samples = [dict(t_s=float(ti), state=dict(body_q=[[0., 0., zi - .02, 0., 0., 0., 1.], [0., 0., zi, 0., 0., 0., 1.],
                                                         [.2, 0., .02, 0., 0., 0., 1.]]))
                   for ti, zi in zip(t, z)]
        return t, samples

    def builder(self):
        from types import SimpleNamespace
        return SimpleNamespace(tcp=dict(body_index=1, local_pose=[0., 0., 0., 0., 0., 0., 1.]), objects=[0, 2],
                               free={0: dict(com=[0., 0., 0.]), 2: dict(com=[0., 0., 0.])}, layout=None,
                               source_held={}, hold_rows=None)

    def held(self, probe):
        from unittest import mock
        from ars.app.learning.init_state import trajectories
        t, samples = self.recording()
        builder = self.builder()
        frames = [50, 150, 250]       # still before the lift, lifting, still after
        with mock.patch('ars.base.contracts.learning.reset_set.state_row', lambda state, layout: [0.]), \
                mock.patch.object(perturbations, 'static_held', lambda b, rows, bodies, params, run: [probe] * len(rows)):
            return trajectories.held_frames(builder, samples, t, frames, 'trial'), builder

    def test_suction_cup_moving_with_the_tcp_is_held(self):
        held, builder = self.held(probe=[0])
        self.assertEqual(held[150], [0])                 # moving: motion decides, the table object is not held
        self.assertEqual((held[50], held[250]), ([0], [0]))   # still: the hold check decides
        self.assertEqual(set(builder.source_held), {('trial', 50), ('trial', 250)})
        p = perturbations.params(True)
        self.assertIn('grasp', perturbations.spaces_at(p, dict(held=held[150], free=[2])))

    def test_still_frames_follow_the_hold_check(self):
        held, _ = self.held(probe=[])
        self.assertEqual((held[50], held[150], held[250]), ([], [0], []))

    def test_events_without_fingers_use_the_tcp(self):
        from ars.app.learning.init_state import trajectories
        t, samples = self.recording()
        frames = trajectories.event_frames(self.builder(), samples, t, .05)
        self.assertTrue(any(abs(t[k] - 1.) < .3 for k in frames), frames)    # the lift starts at 1 s

    def test_follows(self):
        t, samples = self.recording()
        body_q = np.array([s['state']['body_q'] for s in samples])
        moving, attached = events.follows(t, body_q[:, 1], body_q[:, 0, :3])
        self.assertFalse(moving[50] or moving[250])
        self.assertTrue(moving[150] and attached[150])
        moving, attached = events.follows(t, body_q[:, 1], body_q[:, 2, :3])
        self.assertTrue(moving[150] and not attached[150])   # the TCP moves away from it


    def test_grasp_rows_without_gripper_facts(self):
        # a bare flange (no gripper facts): the cup held from the lift on is a grasp source, and its recorded joints
        # are used as they are (no finger widening)
        import json, tempfile
        from types import SimpleNamespace
        from unittest import mock
        from ars.app.learning.init_state import trajectories
        t, samples = self.recording()
        for s in samples:
            s['state']['joint_q'] = [0.]
        poses = {0: np.zeros(7), 2: np.zeros(7)}
        builder = SimpleNamespace(
            **{**vars(self.builder()), 'tcp': dict(self.builder().tcp, instance=0)},
            binding=SimpleNamespace(coordinates={'j': 0}), arm_q=[0], open=[], labels={},
            e=mock.Mock(**{'snapshot.return_value': dict(joint_q=[0.])}), source=lambda row: None,
            contacts=lambda: ['table'], supports=lambda c, body: True, source_poses=poses,
            allowed_supports={0: ['table'], 2: ['table']}, columns=lambda row: dict(joint_q=[0.], ctrl=[]),
            write=lambda q, ctrl: None, tcp_pose=lambda: np.array([0., 0., .3, 0., 0., 0., 1.]))
        held = {k: ([0] if k >= 100 else []) for k in range(300)}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'trial').write_text(json.dumps({}))
            with mock.patch.object(trajectories, 'load', lambda path, labels: (samples, SHA)), \
                    mock.patch.object(trajectories, 'held_frames', lambda *a, **k: held), \
                    mock.patch.object(trajectories, 'widened_fingers', side_effect=AssertionError('widened')), \
                    mock.patch('ars.base.contracts.learning.reset_set.state_row', lambda state, layout: [0.]):
                sources = trajectories.GraspSources(builder, dict(trajectories=['trial'], require_success=False,
                                                                  finger_margin_m=.005), 1, 1, d)
        self.assertEqual([(m['body'], m['sample']) for m in sources.moments], [(0, 100)])
        self.assertEqual(sources.moments[0]['finger_open_q'], {})

class RungRows(unittest.TestCase):
    def rows(self):
        # two display groups (tau 0.1 and 0.6), rungs 0..3 in each
        provenance = [dict(trajectory_id='a', tau=tau, rung=r, **({'eps': float(r)} if r else {}))
                      for tau in (.1, .6) for r in range(4)]
        return ['trajectory'] * len(provenance), provenance

    def test_rung_rows_keep_their_own_buffers(self):
        families, provenance = self.rows()
        s = ResetSampler(DEFAULT_SAMPLER, families, seed=0, device='cpu', provenance=provenance)
        s.record(torch.full((10,), 0), torch.ones(10, dtype=torch.bool))     # rung 0 at tau 0.1 solved
        p = s.success_rate()
        self.assertEqual((p[0].item(), p[1].item()), (1., 0.))
        self.assertIn('trajectory/bin2/rung3', s.strata)
        self.assertIn('trajectory/bin2', s.strata)


class Contracts(unittest.TestCase):
    def manifest(self, provenance, state='dynamic'):
        return dict(schema='ars.reset-set.v4', scene_sha256=SHA, task_sha256=None, seed=0,
                    layout=dict(bodies=1, coords=1, dofs=1, actuators=0,
                                names=dict(bodies=['b'], joints=[['j', 1, 1]], actuators=[])), families=dict(trajectory=dict(count=1)),
                    validation=dict(max_initial_penetration_m=.001, settle_steps=50, finite=True),
                    states=dict(path='states.npz', sha256=SHA, count=1),
                    index=[dict(id=0, family='trajectory', state=state, provenance=provenance)])

    def test_rung_provenance(self):
        good = dict(trajectory_id='a', tau=.5, rung=2, eps=.5, space='tcp')
        self.assertEqual(validate_reset_set(self.manifest(good))['index'][0]['provenance'], good)
        validate_reset_set(self.manifest(dict(trajectory_id='a', tau=.5, rung=0), state='rest'))
        for bad, state in ((dict(good, rung=-1), 'dynamic'), (dict(good, rung=1.), 'dynamic'),
                           ({k: v for k, v in good.items() if k != 'eps'}, 'dynamic'), (dict(good, eps=0.), 'dynamic'),
                           (good, 'rest'), (dict(rung=1, eps=1.), 'dynamic')):
            with self.assertRaises(ValueError):
                validate_reset_set(self.manifest(bad, state))

    def test_sampler_has_no_rung_cap_or_weight_option(self):
        value = dict(schema='ars.rl-task.v3',
                     task=dict(definition=dict(schema='ars.task.v2', name='lift'), dr_spec=None, horizon_steps=600,
                               decimation=10, action=dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint'),
                               observation=dict(actor=dict(tags=['proprio'], fields=['joints[].q']),
                                                critic=dict(tags=['proprio'], fields=['joints[].q'])),
                               reward=dict(kind='terms', terms=dict(success=10., progress=0.))),
                     init_state=dict(reset_set=SHA, sampler=dict(kind='sgs')),
                     method=dict(kind='ppo', budget=dict(iterations=10, gpu_hours=1, worlds=16)))
        validate_rl_task(value)
        for removed in ({'adr': {'every': 10}}, {'weight': 'frontier'}):
            broken = copy.deepcopy(value)
            broken['init_state']['sampler'].update(removed)
            with self.assertRaisesRegex(ValueError, 'init_state.sampler'):
                validate_rl_task(broken)


if __name__ == '__main__':
    unittest.main()
