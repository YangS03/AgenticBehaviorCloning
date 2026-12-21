"""Boundary checkpoint mode, the segment save/restore client helpers, driver boundary saves, evaluator seeding and the
worker trial resuming from a source trial's samples."""
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.base.contracts.checkpoint import CheckpointMode
from ars.base.contracts.protocol.commands import Command
from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.trial import Trial
from ars.base.tasks.definition import Budgets, Goal
from ars.app.runtime.session import segments


class Client:
    def __init__(self, results):
        self.results = list(results)
        self.sent = []

    def exchange(self, kind, command=None, payload=None, *, timeout=...):
        if kind=='command':self.command_timeout = timeout
        self.sent.append((kind, command))
        return self.results.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def sample(step, speed=0., running=False, generation=0):
    return dict(step=step, generation=generation, joint_qd=[[0., speed]], playback=dict(running=running),
                worker_session_id='w')


class SegmentCheckpointMode(unittest.TestCase):
    def test_parse_barrier_and_argument_round_trip(self):
        for value, enabled, protocol, barrier in ((False, False, 'operations', False), (True, True, 'operations', True),
                                                  ('boundaries', True, 'boundaries', False)):
            mode = CheckpointMode.parse(value)
            self.assertEqual((mode.enabled, mode.protocol, mode.barrier, mode.value), (enabled, protocol, barrier, value))
            self.assertEqual(CheckpointMode.parse(mode.value), mode)
        for value in ('operations', 1, None):
            with self.assertRaises(ValueError):
                CheckpointMode.parse(value)
        with self.assertRaises(ValueError):
            CheckpointMode(True, 'segments')

    def test_checkpoint_save_requires_a_string_label(self):
        command = dict(schema='ars.command.v2', request_id='r', generation=0, name='checkpoint_save')
        self.assertEqual(Command.from_dict(dict(command, payload=dict(label='goal:a'))).payload, dict(label='goal:a'))
        for payload in (dict(label=3), dict()):
            with self.assertRaises(ValueError):
                Command.from_dict(dict(command, payload=payload))


class SegmentClient(unittest.TestCase):
    def test_save_sends_v2_at_the_given_generation_and_raises_on_refusal(self):
        client = Client([dict(status='APPLIED', data=dict(path='p', step=4)), dict(status='REJECTED', error='playing')])
        self.assertEqual(segments.save_segment(client, generation=2, label='a'), dict(path='p', step=4))
        kind, command = client.sent[0]
        self.assertEqual((kind, command['schema'], command['name'], command['generation'], command['payload']),
                         ('command', 'ars.command.v2', 'checkpoint_save', 2, dict(label='a')))
        with self.assertRaisesRegex(ValueError, 'playing'):
            segments.save_segment(client, generation=2, label='a')

    def test_save_waits_past_the_bus_deadline(self):
        from ars.app.runtime.session.bus import SimBus
        from ars.app.runtime.session.commands import request
        bus = SimBus(queue_wait_s=.01, reply_window_s=.01)
        service = SimpleNamespace(execute=lambda command: dict(status='APPLIED', data=command['payload']))
        client = SimpleNamespace(exchange=lambda kind, command, timeout: request(bus,service,command))
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(segments.save_segment,client,generation=0,label='mark',expected_step=12)
            try:
                with bus._queue.not_empty:
                    self.assertTrue(bus._queue.not_empty.wait_for(lambda:bool(bus._queue.queue),timeout=1))
                time.sleep(3*bus.queue_wait_s)
                bus.pump()
                self.assertEqual(future.result(timeout=1), dict(label='mark',expected_step=12))
            finally:
                bus.close()

    def test_restore_uses_the_current_generation_and_reacquires_the_lease(self):
        client = Client([dict(status='READY', data=dict(generation=3)), dict(status='APPLIED', data=dict(generation=4, step=9)),
                         dict(status='ACQUIRED', client_id='c')])
        self.assertEqual(segments.restore_segment(client, 'ck.npz'), dict(generation=4, step=9))
        self.assertEqual([k for k, _ in client.sent], ['display', 'command', 'acquire'])
        self.assertEqual((client.sent[1][1]['generation'], client.sent[1][1]['payload']), (3, dict(path='ck.npz')))
        self.assertIsNone(client.command_timeout)
        refused = Client([dict(status='READY', data=dict(generation=0)), dict(status='REJECTED', error='identity')])
        with self.assertRaisesRegex(ValueError, 'identity'):
            segments.restore_segment(refused, 'ck.npz')


class DriverBoundarySaves(unittest.TestCase):
    def test_new_goal_labels_wait_for_a_settled_paused_sample_and_trial_end_saves(self):
        clients = []

        def connect(access, timeout):
            clients.append(Client([dict(status='APPLIED', data=dict(step=len(clients), path='p'))]))
            return clients[-1]
        with patch.object(segments, 'WorkerClient', connect):
            saves = segments.BoundarySaves('access.json')
            settled = segments.SettledGoals()
            self.assertIsNone(settled.observe(sample(10), {'goal.0': False}))
            self.assertIsNone(settled.observe(sample(12, speed=.3), {'goal.0': True}))
            self.assertIsNone(settled.observe(sample(14, running=True), {'goal.0': True}))
            self.assertEqual(settled.observe(sample(16), {'goal.0': True, 'goal.1': True}), ['goal.0','goal.1'])
            self.assertIsNone(settled.observe(sample(18), {'goal.0': True, 'goal.1': True}))
            row = saves.save_now('mark:grasp', sample(19))
            self.assertEqual(row['label'], 'mark:grasp')
            receipts = saves.finish(sample(20))
        self.assertEqual([(r['label'], r['requested_step']) for r in receipts],
                         [('mark:grasp', 19), ('trial-end', 20)])
        self.assertTrue(all('wall_s' in r and 'error' not in r for r in receipts))


class WorkerCheckpoints(unittest.TestCase):
    def test_boundaries_follow_the_worker_graph_decision(self):
        """Review of 881a94c4e: the boundary check uses the graph mode the worker will run (cuda_graph_supported for
        'auto'), so an eager-only CUDA scene (FBA) keeps its checkpoints."""
        mode = CheckpointMode.parse('boundaries')
        seen = []

        def assess(config, *, device, use_cuda_graph, num_worlds):
            seen.append(use_cuda_graph)
            return dict(issues=['graph capture'] if use_cuda_graph else [])
        with patch('ars.base.project.loading.load_project', return_value=('cfg', {})), \
                patch('ars.world.physics.core.registry.check_combination'), \
                patch('ars.world.physics.core.registry.checkpoint_preflight'), \
                patch('ars.base.contracts.checkpoint.assess_configuration', assess), \
                patch('ars.world.scene.compiler.cuda_graph_supported', return_value=False):
            self.assertEqual(segments.worker_checkpoints(mode, 'def', 'cuda:0', 'auto'), 'boundaries')
            self.assertEqual(segments.worker_checkpoints(mode, 'def', 'cuda:0', True), False)
            self.assertEqual(segments.worker_checkpoints(mode, 'def', 'cuda:0', False), 'boundaries')
        self.assertEqual(seen, [False, True, False])
        self.assertEqual(segments.worker_checkpoints(CheckpointMode.parse(True), 'def', 'cuda:0'), True)

    def test_vbd_history_is_refused_before_the_worker_compiles(self):
        from ars.world.physics.core import registry
        from ars.world.physics.backends.vbd import history_patch
        mode = CheckpointMode.parse('boundaries')
        for coupler, primary in (([registry.solvers.ONE_WAY], registry.solvers.MUJOCO), ([], registry.solvers.VBD)):
            with patch.object(registry.solvers, 'couplers', return_value=coupler), \
                    patch.object(registry.solvers, 'primary', return_value=primary), \
                    patch.object(history_patch, 'dependency_versions_supported', return_value=False):
                with self.assertRaisesRegex(ValueError, 'KG-PHY-009'):
                    registry.checkpoint_preflight('cfg')
                with patch('ars.base.project.loading.load_project', return_value=('cfg', {})), \
                        patch('ars.world.physics.core.registry.check_combination'), \
                        patch('ars.base.contracts.checkpoint.assess_configuration', return_value=dict(issues=[])):
                    self.assertEqual(segments.worker_checkpoints(mode, 'def', 'cuda:0', False), False)
            with patch.object(registry.solvers, 'couplers', return_value=coupler), \
                    patch.object(registry.solvers, 'primary', return_value=primary), \
                    patch.object(history_patch, 'dependency_versions_supported', return_value=True):
                registry.checkpoint_preflight('cfg')
        with patch.object(registry.solvers, 'couplers', return_value=[]), \
                patch.object(registry.solvers, 'primary', return_value=registry.solvers.MUJOCO), \
                patch.object(history_patch, 'dependency_versions_supported', return_value=False):
            registry.checkpoint_preflight('cfg')  # MuJoCo alone has no VBD history

    def test_a_live_checkpoint_failure_starts_the_worker_without_checkpoints(self):
        from ars.app.runtime.session.worker import compile_checkpointed
        calls = []

        def build(value):
            calls.append(value)
            if value:
                raise RuntimeError('MuJoCo checkpoint source mismatch: plasticity')
            return 'execution'
        execution, checkpoints, fallback = compile_checkpointed(build, 'boundaries')
        self.assertEqual((execution, checkpoints, calls), ('execution', False, ['boundaries', False]))
        self.assertIn('source mismatch', fallback['error'])
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, 'source mismatch'):  # operation checkpoints stay strict
            compile_checkpointed(build, True)
        self.assertEqual(calls, [True])


class SaveEviction(unittest.TestCase):
    def test_marks_and_the_newest_saves_are_kept_the_rest_pruned(self):
        # Review of 881a94c4e: every save got a refs row, so retention 'referenced' pruned none and multi-MB saves filled
        # the root's 1 GiB budget. A trial keeps its marks' saves and the KEEP_SAVES newest others.
        from ars.front.editor import episode as editor_episode
        episode = editor_episode.Episode.__new__(editor_episode.Episode)
        mark = 'grasp' * 50
        episode.id, episode.marks = 'e', [dict(label=mark)]
        labels = ['goal:a', ('mark:' + mark)[:200], 'goal:b', 'goal:c', 'goal:d', 'trial-end']
        receipts = [dict(label=l, checkpoint_id=f'c{i}', path=f'/w/checkpoints/blobs/c{i}.npz') for i, l in enumerate(labels)]
        receipts[1]['description'] = 'mark:' + mark
        receipts.insert(2, dict(label='goal:x', error='ValueError: refused'))
        refs, pruned = [], []
        with patch('ars.base.records.checkpoint.store.add_ref', lambda root, cid, holder: refs.append(cid)), \
                patch('ars.base.records.checkpoint.store.prune', lambda root, keep: pruned.append((str(root), keep))):
            rows = episode.boundary_refs(receipts)
        self.assertEqual(editor_episode.KEEP_SAVES, 3)
        self.assertEqual(refs, ['c1', 'c3', 'c4', 'c5'])
        self.assertEqual([r['label'] for r in rows if r.get('evicted')], ['goal:a', 'goal:b'])
        self.assertEqual(pruned, [('/w/checkpoints', 'referenced')])
        self.assertTrue(all('path' not in r for r in rows))
        from ars.agent_workflows_verified.driver import segment
        trial = dict(outcome=dict(checkpoints=[dict(r, step=i, bytes=1, receipt_count=i) for i, r in enumerate(rows)]))
        self.assertEqual([r['label'] for r in segment.saves(trial)], [labels[1], 'goal:c', 'goal:d', 'trial-end'])


class FewSaves(unittest.TestCase):
    def test_fewer_saves_than_keep_saves_are_all_kept(self):
        from ars.front.editor import episode as editor_episode
        for n in range(5):
            episode = editor_episode.Episode.__new__(editor_episode.Episode)
            episode.id, episode.marks = 'e', [dict(label='m')]
            labels = ['mark:m'] + [f'goal:{i}' for i in range(n)]
            receipts = [dict(label=l, checkpoint_id=f'c{i}', path=f'/w/checkpoints/blobs/c{i}.npz') for i, l in enumerate(labels)]
            refs = []
            with patch('ars.base.records.checkpoint.store.add_ref', lambda root, cid, holder: refs.append(cid)), \
                    patch('ars.base.records.checkpoint.store.prune', lambda root, keep: None):
                rows = episode.boundary_refs(receipts)
            kept = min(n, editor_episode.KEEP_SAVES)
            self.assertEqual(refs, ['c0'] + [f'c{i}' for i in range(n + 1 - kept, n + 1)], n)
            self.assertEqual([r['label'] for r in rows if r.get('evicted')], [f'goal:{i}' for i in range(n - kept)], n)


class EvaluatorSeed(unittest.TestCase):
    def test_seeded_latches_continue_on_the_restored_worker(self):
        seen = []

        class Goals:
            def __init__(self, goal):
                pass

            def reset(self):
                seen.clear()

            def __call__(self, state):
                seen.append((state['worker_session_id'], state['step']))
                return SimpleNamespace(metrics={'goal.0': len(seen) > 1}, success=len(seen) > 2)
        with patch('ars.app.evaluation.online.GoalEvaluator', Goals):
            evaluator = OnlineEvaluator(goal=None)
            evaluator.seed([dict(sample(0), worker_session_id='source'), dict(sample(2), worker_session_id='source')])
            self.assertEqual(evaluator.goal_results, {'goal.0': True})
            verdict = evaluator(dict(sample(2, generation=1), worker_session_id='restored'))
        self.assertTrue(verdict['success'])
        self.assertEqual(seen, [('source', 0), ('source', 2), ('restored', 2)])



def pose(step, generation=0, session='w'):
    """The box upright on the table (identity rotations)."""
    return dict(worker_session_id=session, generation=generation, step=step, time_s=step/60, body_names=['box', 'table'],
                body_q=[[0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]], playback=dict(running=False), health=dict(valid=True))


class TrialResume(unittest.TestCase):
    """A worker trial that resumes at step 30 of a source trial is judged and recorded as the replayed one would be."""
    GOAL = dict(kind='hold_for', seconds=1., of=[dict(kind='object_link_axis', subject='box', frame='table', index=2, axis=2,
                                                       lower=.9, upper=1.)])

    def trial(self, root):
        task = SimpleNamespace(goal=Goal.parse(self.GOAL), budgets=Budgets(), max_steps=100000)
        payload = dict(task='task.json', period_s=1/60, agents=False, usage={}, samples=str(root/'s.npz'), plan_goals={},
                       rollout=False, goal_evaluation=False)
        with patch('ars.app.evaluation.trial.load_task', return_value=task):
            return Trial(payload, 60)

    @patch('ars.app.evaluation.trial.time', SimpleNamespace(monotonic=lambda: 0.))
    def test_the_hold_continues_across_the_restore_and_the_record_holds_the_prefix(self):
        from pathlib import Path
        trial = self.trial(Path('.'))
        trial.start(pose(0))
        source = [pose(k, session='source') for k in range(0, 61)]
        with self.assertRaisesRegex(ValueError, 'no sample up to step'):
            trial.resume([pose(5)], 2)
        trial.resume(source, 30)
        self.assertIsNone(trial.verdict)
        for step in range(30, 70):   # the restored worker: a new generation from step 30
            trial.observe(pose(step, generation=1))
            if trial.verdict:break
        self.assertEqual(trial.verdict['state'], 'succeeded')
        end = trial.verdict['coord']['step']
        self.assertIn(end, (60, 61))   # held 1 s from step 0, as in the source
        self.assertEqual([row["step"] for row in trial.columns.samples(("step",))], list(range(0, end + 1)))

    @patch('ars.app.evaluation.trial.time', SimpleNamespace(monotonic=lambda: 0.))
    def test_another_generation_change_drops_the_resume(self):
        from pathlib import Path
        trial = self.trial(Path('.'))
        trial.start(pose(0))
        trial.resume([pose(k) for k in range(31)], 30)
        trial.observe(pose(0, generation=1))          # a reset, not the restore it was prepared for
        self.assertIsNone(trial.resumed)
        self.assertEqual(trial.verdict['state'], 'error')   # as before: a generation change ends the trial

    def test_a_refused_restore_cancels_the_prepared_resume(self):
        # Review of 881a94c4e: Episode.resume prepared the worker trial (Trial.resume) and left trial.resumed set when the
        # restore was refused, so a later generation change at that step would have continued the wrong evaluation.
        import asyncio
        from pathlib import Path
        from ars.front.editor.episode import Episode
        trial = self.trial(Path('.'))
        trial.start(pose(0))
        sent = []

        async def refused(path):
            raise ValueError('checkpoint_restore REJECTED: identity')

        async def run():
            episode = Episode.__new__(Episode)
            episode.active, episode.restore, episode.requests = True, refused, []

            async def worker():   # run()'s trial connection: the worker side of each trial action
                while True:
                    while episode.requests:
                        payload, done = episode.requests.pop(0)
                        sent.append(payload)
                        trial.resume(None if payload['samples'] is None else [pose(k) for k in range(31)], payload['step'])
                        done.set_result(dict(status='READY'))
                    await asyncio.sleep(0)
            loop = asyncio.ensure_future(worker())
            try:
                with self.assertRaisesRegex(ValueError, 'identity'):
                    await episode.resume('ck.npz', 'samples.npz', 30)
            finally:
                loop.cancel()
        asyncio.run(run())
        self.assertEqual([p['samples'] for p in sent], ['samples.npz', None])
        self.assertIsNone(trial.resumed)


if __name__ == '__main__':
    unittest.main()
