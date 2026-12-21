"""Batched reset-set runner and the reset-set journal (app.learning.init_state.batched_rows / journal), CPU only with
stand-ins for the builder and the GPU checks: window and rounds, retry, give-up and limits, streaming in build order,
the serial fallback; journaled parts, PARTIAL assembly, resume identity."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from ars.app.learning.init_state import batched_rows, journal, trajectory_rows
from ars.app.learning.init_state.reset_sets import Rejected
from ars.base.contracts.learning.reset_set import StateLayout, validate_reset_set

LAYOUT = StateLayout(bodies=1, coords=2, dofs=2, actuators=1,
                     names=dict(bodies=['b'], joints=[['j0', 1, 1], ['j1', 1, 1]], actuators=['arm/a']))
WIDTH = LAYOUT.row_width


class Sources:
    """Trajectory sources stand-in: quotas (0, i), one row each, `limit` attempts."""
    def __init__(self, frames, limit):
        self.frames, self.limit = frames, limit

    def quotas(self):
        return [((0, i), 1, self.limit) for i in range(self.frames)]

    def sample(self, key, attempt):
        _, i = key
        return i, dict(seed=[0, 99, 0, i, attempt], t_s=.1 * i, rng=None, quota=key, attempt=attempt,
                       provenance=dict(trajectory_id='t', trajectory_sha256='c' * 64, t_s=.1 * i, tau=i / 10))


def candidate(builder, params, rng, source):
    """dynamic_row stand-in: the row carries (frame, attempt); frame 5 attempt 0 fails before the checks."""
    i, attempt = source['quota'][1], source['attempt']
    if (i, attempt) == (5, 0):
        raise Rejected('fault')
    row = np.zeros(WIDTH, np.float32); row[:2] = i, attempt
    return row, dict(held=[], joint_max_rad=0., object_shift_m=0.)


# check decisions per (frame, attempt): frame 1 passes at its third attempt, frame 2 never, frame 3 at its second,
# frame 4 is always goal_satisfied (given up after 2)
REJECT = {(1, 0): 'penetration', (1, 1): 'exploded', (3, 0): 'penetration'}


class Checks:
    def __init__(self):
        self.batches = []

    def __call__(self, rows, params):
        self.batches.append([tuple(map(int, r[:2])) for r in rows])
        out = []
        for i, attempt in self.batches[-1]:
            reason = 'penetration' if i == 2 else 'goal_satisfied' if i == 4 else REJECT.get((i, attempt))
            out.append((reason, {'penetration_m': .002} if reason == 'penetration' else {}) if reason
                       else (None, dict(penetration_m=0., speed_m_s=0., angular_speed_rad_s=0.)))
        return out

    def close(self):
        pass


class BatchedRunner(unittest.TestCase):
    def runner(self, worlds, frames=6, limit=3, give_up=2):
        runner = batched_rows.Batched(builder=None, batch=dict(device='cpu', worlds=worlds), cache=None)
        runner.checks = Checks()
        params = dict(state='dynamic', goal_satisfied_give_up=give_up)
        runner.family('trajectory', params, Sources(frames, limit), None)
        return runner

    def test_rounds_retry_and_order(self):
        with mock.patch.object(trajectory_rows, 'dynamic_row', candidate):
            runner = self.runner(worlds=2)
            first = list(runner.results((0, 0), 0, 3))
            # streaming: only the window (frames 0 and 1) has run when frame 0 is handed out
            self.assertEqual(runner.checks.batches, [[(0, 0), (1, 0)]])
            self.assertNotIn((0, 2), runner.outcomes)
            got = {(0, 0): first, **{(0, i): list(runner.results((0, i), 0, 3)) for i in range(1, 6)}}
        reasons = {key: [o.get('reason') for o in outcomes] for key, outcomes in got.items()}
        self.assertEqual(reasons, {(0, 0): [None], (0, 1): ['penetration', 'exploded', None],
                                   (0, 2): ['penetration'] * 3, (0, 3): ['penetration', None],
                                   (0, 4): ['goal_satisfied'] * 2, (0, 5): ['fault', None]})
        self.assertTrue(all(len(batch) <= 2 for batch in runner.checks.batches))
        # attempt k of a quota is its k-th (the seeds of a serial build), retried in later rounds
        self.assertEqual([o['seed'][-1] for o in got[(0, 1)]], [0, 1, 2])
        accepted = got[(0, 3)][-1]
        self.assertEqual(accepted['row'][:2].tolist(), [3, 1])
        self.assertEqual(accepted['record'], dict(goal=False, held=[], joint_max_rad=0., object_shift_m=0.))
        self.assertEqual(runner.timing['checked'], sum(map(len, runner.checks.batches)))
        # the fault of frame 5 never reached the checks
        self.assertNotIn((5, 0), [c for batch in runner.checks.batches for c in batch])

    def test_window_size_does_not_change_outcomes(self):
        def outcomes(worlds):
            with mock.patch.object(trajectory_rows, 'dynamic_row', candidate):
                runner = self.runner(worlds)
                return [[(o.get('reason'), o['seed']) for o in runner.results((0, i), 0, 3)] for i in range(6)]
        self.assertEqual(outcomes(1), outcomes(64))

    def test_skip(self):
        with mock.patch.object(trajectory_rows, 'dynamic_row', candidate):
            runner = batched_rows.Batched(None, dict(device='cpu', worlds=4), None)
            runner.checks, runner.skip = Checks(), {(0, 0)}
            runner.family('trajectory', dict(state='dynamic'), Sources(3, 3), None)
            self.assertEqual([o['reason'] for o in runner.results((0, 2), 0, 3)], ['penetration'] * 3)
        self.assertNotIn((0, 0), [c for batch in runner.checks.batches for c in batch])
        with self.assertRaisesRegex(RuntimeError, 'not in the batched plan'):
            list(runner.results((0, 0), 0, 3))

    def test_rung_quotas_and_empty_targets(self):
        """Ladder quotas (j, i, rung) are their own quotas; a target-0 quota never reaches the checks
        (case taken from the RAP branch's BatchedRounds test, wip/reset-rap-gpu-builder)."""
        class Rungs(Sources):
            def quotas(self):
                return [((0, 1), 1, 3), ((0, 1, 1), 1, 2), ((0, 3), 0, 3)]

            def sample(self, key, attempt):
                i, source = super().sample(key[:2], attempt)
                return i, dict(source, quota=key, seed=[0, 99, *key, attempt])

        def rung_candidate(builder, params, rng, source):
            row, record = candidate(builder, params, rng, dict(source, quota=source['quota'][:2]))
            row[2] = source['quota'][2] if len(source['quota']) == 3 else -1
            return row, record
        with mock.patch.object(trajectory_rows, 'dynamic_row', rung_candidate):
            runner = batched_rows.Batched(None, dict(device='cpu', worlds=4), None)
            runner.checks = Checks()
            runner.family('trajectory', dict(state='dynamic', goal_satisfied_give_up=2), Rungs(4, 3), None)
            got = {key: [o.get('reason') for o in runner.results(key, 0, limit)]
                   for key, limit in (((0, 1), 3), ((0, 1, 1), 2), ((0, 3), 0))}
        self.assertEqual(got, {(0, 1): ['penetration', 'exploded', None], (0, 1, 1): ['penetration', 'exploded'],
                               (0, 3): []})
        self.assertEqual(runner.checks.batches[0], [(1, 0), (1, 0)])
        self.assertNotIn((3, 0), [c for batch in runner.checks.batches for c in batch])

    def test_pool_makes_the_same_candidates(self):
        """With a pool (build workers) the candidates of a round are made by pool.map, in window order."""
        class Pool:
            def __init__(self):
                self.calls = []

            def family(self, *args):
                pass

            def map(self, name, calls):
                self.calls.append((name, calls))
                return [getattr(batched_rows, name)(None, runner.current, *call) for call in calls]

            def close(self):
                pass
        with mock.patch.object(trajectory_rows, 'dynamic_row', candidate):
            runner = batched_rows.Batched(None, dict(device='cpu', worlds=2), None, pool=Pool())
            runner.checks = Checks()
            runner.family('trajectory', dict(state='dynamic', goal_satisfied_give_up=2), Sources(6, 3), None)
            pooled = [[(o.get('reason'), o['seed']) for o in runner.results((0, i), 0, 3)] for i in range(6)]
        self.assertEqual(runner.pool.calls[0], ('candidate', [((0, 0), 0), ((0, 1), 0)]))
        with mock.patch.object(trajectory_rows, 'dynamic_row', candidate):
            plain = self.runner(worlds=2)
            self.assertEqual(pooled, [[(o.get('reason'), o['seed']) for o in plain.results((0, i), 0, 3)] for i in range(6)])

    def test_recorded_board_offsets_reach_the_checks(self):
        """Under spec.fixed_body_pose every candidate records its board offset; the checks get them row by row."""
        def with_offset(builder, params, rng, source):
            row, perturbation = candidate(builder, params, rng, source)
            return row, dict(perturbation, fixed_body_offset=[[.001 * source['quota'][1], 0., 0.]])
        seen = []

        class OffsetChecks(Checks):
            def __call__(self, rows, params, offsets=None):
                seen.append(offsets)
                return super().__call__(rows, params)
        with mock.patch.object(trajectory_rows, 'dynamic_row', with_offset):
            runner = self.runner(worlds=2)
            runner.checks = OffsetChecks()
            list(runner.results((0, 0), 0, 3))
        self.assertEqual(seen, [[[[0., 0., 0.]], [[.001, 0., 0.]]]])

    def test_overflowing_batch_is_checked_again(self):
        """RowChecks: a batch that overflows the solver capacities is grown and checked again, never rejected."""
        checks = batched_rows.RowChecks.__new__(batched_rows.RowChecks)
        checks.worlds, grown, seen = 2, [], []

        def chunk(rows, params):
            seen.append(len(rows))
            if len(seen) == 2 and not grown:
                return dict(overflow_bits=[1])
            return [(None, {})] * len(rows), np.zeros((len(rows), 1, 7))
        checks.chunk, checks.grow = chunk, lambda health: grown.append(True)
        results, after = checks(np.zeros((5, WIDTH), np.float32), {}, after=True)
        self.assertEqual((len(results), after.shape[0], grown, seen), (5, 5, [True], [2, 2, 2, 1]))

    def test_other_rows_run_serially(self):
        runner = batched_rows.Batched(None, dict(device='cpu', worlds=4), None)
        runner.checks = Checks()
        calls = []
        with mock.patch('ars.app.learning.init_state.reset_sets._evaluate',
                        lambda b, f, p, s, key, attempt: calls.append((f, key, attempt)) or dict(attempt=attempt)):
            for family, params in (('reaching', {}), ('trajectory', dict(state='rest'))):
                runner.family(family, params, Sources(2, 3), None)
                self.assertEqual([o['attempt'] for o in runner.results(None, 4, 2)], [4, 5])
        self.assertEqual(calls, [('reaching', None, 4), ('reaching', None, 5), ('trajectory', None, 4), ('trajectory', None, 5)])
        self.assertEqual(runner.checks.batches, [])


def accepted(i):
    row = np.full(WIDTH, i, np.float32)
    return dict(attempt=0, seed=[0, 99, 0, i, 0], sample=i, t_s=.1 * i, row=row,
                provenance=dict(trajectory_id='t', trajectory_sha256='c' * 64, t_s=.1 * i, tau=i / 10),
                record=dict(goal=False, held=[], joint_max_rad=.001, object_shift_m=0.), rest=dict(penetration_m=1e-4 * i))


IDENTITY = dict(scene_sha256='a' * 64, task_sha256='b' * 64, seed=0, layout=LAYOUT.to_dict(), spec=dict(seed=0),
                validation=dict(max_initial_penetration_m=.001, settle_steps=50, finite=True))
DECLARED = dict(params=dict(state='dynamic', stride_s=.2, requested=6))


class Journal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def write(self, frames, rows_per_part=2):
        with mock.patch.object(journal, 'FLUSH_ROWS', rows_per_part):
            parts = journal.Journal(self.out, IDENTITY)
            parts.family('trajectory', DECLARED)
            for i in frames:
                stat = journal.stat_of((0, i), 1)
                outcomes = [dict(attempt=0, seed=[0, 99, 0, i, 0], reason='penetration', measure=dict(penetration_m=.002)),
                            dict(accepted(i), attempt=1)] if i % 2 else [accepted(i)]
                parts.quota('trajectory', (0, i), stat, outcomes)
        return parts

    def test_stopped_build_leaves_usable_rows(self):
        self.write(range(5))     # stopped before its last flush: frame 4 is still in memory
        report = journal.assemble(self.out)
        self.assertEqual(report['status'], 'PARTIAL')
        manifest = validate_reset_set(json.loads((self.out / 'reset_set.json').read_text()))
        self.assertEqual(report['counts'], {'trajectory': 4})
        self.assertEqual([r['provenance']['sample'] for r in manifest['index']], [0, 1, 2, 3])
        self.assertEqual(manifest['families']['trajectory']['params']['attempts'], 6)
        self.assertEqual(manifest['families']['trajectory']['params']['requested'], 6)
        self.assertEqual(report['rejections'], {'trajectory': {'penetration': 2}})
        self.assertEqual([q['attempts'] for q in report['quotas']['trajectory']], [1, 2, 1, 2])
        with np.load(self.out / 'states.npz') as states:
            np.testing.assert_array_equal(states['body_q'][:, 0], [0, 1, 2, 3])
        # a part whose json was never written does not count
        journal.write_npz(self.out / 'parts' / '00009.npz', dict(rows=np.ones((1, WIDTH), np.float32)))
        self.assertEqual(journal.assemble(self.out)['counts'], {'trajectory': 4})

    def test_resume_keeps_journaled_quotas(self):
        self.write(range(4))
        with self.assertRaisesRegex(ValueError, 'resume it or use a new output directory'):
            journal.Journal(self.out, IDENTITY)
        with self.assertRaisesRegex(ValueError, 'same task, scene, spec and seed'):
            journal.Journal(self.out, dict(IDENTITY, seed=1), resume=True)
        parts = journal.Journal(self.out, IDENTITY, resume=True)
        self.assertEqual(sorted(parts.done), [('trajectory', (0, i)) for i in range(4)])
        replayed = parts.done[('trajectory', (0, 3))]
        self.assertEqual([o.get('reason') for o in replayed], ['penetration', None])
        np.testing.assert_array_equal(replayed[1]['row'], accepted(3)['row'])
        # replayed quotas are not journaled twice; new ones go to new parts
        parts.family('trajectory', DECLARED)
        parts.quota('trajectory', (0, 3), journal.stat_of((0, 3), 1), replayed)
        parts.quota('trajectory', (0, 4), journal.stat_of((0, 4), 1), [accepted(4)])
        parts.end('trajectory', dict(wall_s=1.))
        report = journal.assemble(self.out, 'COMPLETE')
        self.assertEqual(report['counts'], {'trajectory': 5})
        self.assertEqual(report['timing'], {'trajectory': dict(wall_s=1.)})

    def test_trajectories_resolve_against_the_spec_directory(self):
        """A spec's relative trajectory names are read from the spec's directory (build.json spec_dir), not the cwd:
        `ars resets build` runs from anywhere (sgs-gear's resets-spec.json names trajectories/trial-0/trajectory.json)."""
        global IDENTITY
        spec = dict(seed=0, families=dict(trajectory=dict(trajectories=['trajectories/trial-0/trajectory.json', '/abs/t.json'])))
        saved, IDENTITY = IDENTITY, dict(IDENTITY, spec=spec, spec_dir='/specs/gear')
        try:
            self.write(range(2))
        finally:
            IDENTITY = saved
        loaded = []
        with mock.patch('ars.app.learning.init_state.trajectories.load', lambda path: loaded.append(str(path)) or ([], 'x')):
            journal.assemble(self.out)
        self.assertEqual(loaded, ['/specs/gear/trajectories/trial-0/trajectory.json', '/abs/t.json'])

    def test_assembly_is_the_collector_of_the_build(self):
        """The manifest assembled from the parts equals the one of the live bookkeeping (same rows, index, stats)."""
        self.write(range(6), rows_per_part=4).flush()
        live = journal.Collector()
        live.family('trajectory', DECLARED)
        for i in range(6):
            stat = journal.stat_of((0, i), 1)
            for outcome in ([dict(attempt=0, seed=[0, 99, 0, i, 0], reason='penetration', measure=dict(penetration_m=.002)),
                             dict(accepted(i), attempt=1)] if i % 2 else [accepted(i)]):
                live.outcome('trajectory', stat, outcome)
            live.quota('trajectory', stat)
        report = journal.assemble(self.out)
        manifest = json.loads((self.out / 'reset_set.json').read_text())
        self.assertEqual(manifest['index'], json.loads(json.dumps(live.index)))
        self.assertEqual(report['quotas'], {'trajectory': live.quotas['trajectory']})
        self.assertEqual(report['measures'], live.measures)


if __name__ == '__main__':
    unittest.main()
