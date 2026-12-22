"""Trial-flow and verdict regressions from the evaluation audit."""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ars.agent_workflows_verified.driver import seal, segment
from ars.agent_workflows_verified.driver.editor import Editor
from ars.agent_workflows_verified.driver.stage import BlockedHandoff, FrameworkError, Stage, footprint, read, write
from ars.agent_workflows_verified.flows.teacher_student.rollout import Rollout, recon_rollout
from ars.app.evaluation.online import OnlineEvaluator
from ars.base.tasks.definition import Goal
from ars.front.editor.episode import Episode
import test_segment_trials as fixture


class Replay(unittest.TestCase):
    def test_contact_evidence_unavailable_does_not_abort_prefix(self):
        goal = dict(kind='contact_time', subject='spoon/base', lower=3)
        class ClockBridge(fixture.Bridge):
            async def state(self):
                return dict(await super().state(), time_s=self.step / 60)
        result = fixture.run(ClockBridge(), [fixture.row(0)], held={'stir': 0},
                             step_goals={'stir': goal},
                             evaluator=lambda g: OnlineEvaluator(Goal.parse(g)).evaluator)
        self.assertEqual(result['kept_command'], 0)
        self.assertIn('stir', result['not_held'])
        self.assertIn('needs contact samples', result['diagnostic_errors']['plan.stir'])

        # Contact exists only inside this command, in the worker's judged samples.
        samples = [dict(fixture.sample(i), time_s=i/60, contact_pairs=dict(valid=True,
                        pairs=[['spoon/base', 'pot/base', 1.]] if i in (3, 7) else [])) for i in (0, 3, 7, 10)]
        result = fixture.run(ClockBridge(), [fixture.row(0)], held={'stir': 7},
                             step_goals={'stir': dict(goal, lower=.05)}, judged=AsyncMock(return_value=samples),
                             evaluator=lambda g: OnlineEvaluator(Goal.parse(g)).evaluator)
        self.assertEqual(result['plan_steps'], [dict(id='stir', source=7, replay=7)])
        self.assertFalse(result['diagnostic_errors'])

    def test_display_one_sided_disagreement(self):
        goal = dict(kind='contact_time', subject='spoon/base', lower=3)
        def evaluator(g):
            return lambda s: NS(success='generation' in s, metrics={})
        result = fixture.run(fixture.Bridge(), [fixture.row(i) for i in range(13)],
                             evaluator=evaluator, goal=goal)
        self.assertEqual(result['diverged']['rule'], 'goal band')
        self.assertIn('band >= 3', result['diverged']['detail'])
        goal = dict(kind='contact_time', subject='spoon/base', upper=3)
        result = fixture.run(fixture.Bridge(), [fixture.row(i) for i in range(13)], evaluator=evaluator, goal=goal)
        self.assertIn('band <= 3', result['diverged']['detail'])

    def test_source_and_replay_have_independent_contact_clocks(self):
        goal = dict(kind='contact_time', subject='spoon/base', lower=.1, upper=20)
        def timed(sample):
            pairs = [] if 'generation' in sample else [['spoon/base', 'pot/base', 1.]]
            return dict(sample, time_s=sample['step']/60, contact_pairs=dict(valid=True, pairs=pairs))
        class ContactBridge(fixture.Bridge):
            async def state(self):
                return timed(await super().state())
        rows = [fixture.row(i) for i in range(16)]
        result = asyncio.run(segment.replay(ContactBridge(), dict(commands=rows, held={}, first=0,
            from_trial=1, at_command=15), robots=set(), source_samples=[timed(fixture.sample(i*10)) for i in range(17)],
            step_goals={}, evaluator=lambda g: OnlineEvaluator(Goal.parse(g)).evaluator,
            command_class=lambda n: 'control', goal=goal))
        self.assertIsNotNone(result['diverged'])
        self.assertEqual(result['diverged']['rule'], 'goal band')

    def test_mark_requires_same_step_for_same_receipt_count(self):
        case = fixture.SegmentTrialTests()
        with tempfile.TemporaryDirectory() as d:
            case.root = Path(d)
            trial, _ = case.saved_trial()
            trial['saves'][0]['step'] += 5  # clock advanced before the save
            write(case.root/'trial-0000.json', trial)
            result = segment.prepare(case.root, dict(from_trial=1, at_mark='grasped'),
                                     'G', {'lever': 'g1'}, lambda p: {'lever': 'g1'})
            self.assertIsNone(result['checkpoint'])


class EpisodeEnd(unittest.IsolatedAsyncioTestCase):
    async def test_stop_returns_worker_success_before_teacher_end(self):
        with tempfile.TemporaryDirectory() as d:
            ep = Episode(None, pause=AsyncMock(), broadcast=AsyncMock())
            ep.directory, ep.id, ep.active = Path(d), 'race', True
            ep.sample = {'step': 0}
            won = dict(state='succeeded', reason='success', coord={'step': 1}, usage={'sim_steps': 1})
            ep.watch = Mock()
            ep.watch.exchange.return_value = dict(status='READY', data=dict(
                sample={'step': 1}, verdict=won, goal_evaluation=None, base_tracks=[]))
            await ep.finish('failed', 'episode end: done', {'step': 0}, {'sim_steps': 0})
            self.assertEqual(ep.outcome, won)

    async def test_checkpoint_export_error_keeps_outcome_file(self):
        with tempfile.TemporaryDirectory() as d:
            ep = Episode(None, pause=AsyncMock(), broadcast=AsyncMock())
            ep.directory, ep.id, ep.active = Path(d), 'export', True
            ep.sample = {'step': 1}
            ep.watch = Mock()
            ep.watch.exchange.return_value = dict(status='READY', data=dict(
                sample=ep.sample, goal_evaluation=None, base_tracks=[]))
            ep.boundaries = Mock()
            ep.boundaries.finish.side_effect = OSError('checkpoint disk full')
            try:
                await ep.finish('failed', 'physics fault', {'step': 1}, {})
            except OSError:
                pass
            self.assertIn('physics fault', read(ep.directory/'episode-export-outcome.json')['reason'])


class TeacherRun(unittest.IsolatedAsyncioTestCase):
    async def test_no_action_prompt_after_prefix_already_won(self):
        with tempfile.TemporaryDirectory() as d:
            ep = NS(id='e', active=False, start=AsyncMock(), marks=[], REVISION_REASON_CHARS=1000,
                    runner=asyncio.create_task(asyncio.sleep(0)))
            editor = NS(stage=Stage(d, 'recon', None), directory=Path(d), cwd=Path(d), events=[],
                        startup=NS(episode=ep), send=AsyncMock(), pipeline=NS(ports=Mock()),
                        service=NS(sessions={1: NS(backend=NS(turn=None))}))
            async def replay():
                ep.active = False
                return 'prefix complete'
            write(Path(d)/'episode-e-outcome.json', dict(state='succeeded', reason='success'))
            with patch('ars.base.records.samples.read_samples', return_value=[]):
                await recon_rollout(editor, dict(budgets=dict(tokens=100)), trial_prompt=lambda i: 'act',
                                    session=1, before_prompt=replay)
            editor.send.assert_not_awaited()

    async def test_dead_worker_returns_original_error_without_samples(self):
        with tempfile.TemporaryDirectory() as d:
            ep = NS(id='e', runner=asyncio.create_task(asyncio.sleep(0)))
            editor = NS(stage=Stage(d, 'episodes', None), startup=NS(episode=ep), directory=Path(d),
                        pipeline=NS(ports=None))
            r = Rollout(editor, {}, 'teacher', True)
            r.current = dict(id='e', samples=[], outcome=None)
            write(Path(d)/'episode-e-outcome.json', dict(state='error', reason='worker connection closed'))
            await r.finish_attempt()
            self.assertEqual(r.current['outcome']['reason'], 'worker connection closed')

    async def test_student_gets_terminal_budget_notice(self):
        with tempfile.TemporaryDirectory() as d:
            ep = NS(active=False, id='e', runner=asyncio.create_task(asyncio.sleep(0)))
            stage = Stage(d, 'episodes', None)
            editor = NS(stage=stage, directory=Path(d), events=[], startup=NS(episode=ep),
                        start=AsyncMock(return_value=1), send=AsyncMock(), pipeline=NS(ports=None),
                        service=NS(log=NS(listeners=set()), sessions={}, running=lambda: []))
            r = Rollout(editor, {'text': 'move'}, 'teacher+student', False)
            r.student = 2
            async def begin():
                r.current = dict(id='e', samples=[], outcome=None)
                r.attempts.append(r.current)
            async def send(number, text, **_):
                # The step limit ends the attempt; the episode ends when the teacher, told so, ends its turn without a reset.
                if number == 1 and 'attempt_ended' in text:r.teacher_ended = True
            editor.send.side_effect = send
            r.begin, r.materialize = begin, Mock()
            write(Path(d)/'episode-e-outcome.json', dict(state='budget', reason='budget:sim_steps'))
            with patch('ars.agent_workflows_verified.assemble.flow_session', return_value=NS(text='teach')):
                await r.run()
            messages = [call.args[1] for call in editor.send.await_args_list if call.args[0] == 2]
            self.assertTrue(any('budget:sim_steps' in text for text in messages), messages)
            self.assertTrue(all(call.kwargs.get('terminal') for call in editor.send.await_args_list if call.args[0] == 2))
            from ars.front.agent_terminal.session.events import EventLog
            student = NS(inbox=[], backend=NS(thread='student'))
            channel = NS(service=NS(sessions={2: student}, log=EventLog()))
            await Editor.send(channel, 2, messages[-1], terminal=True)
            self.assertEqual(student.inbox, [('driver', messages[-1])])
            self.assertEqual(channel.service.log.events[-1]['role'], 'user')

    async def run_case(self, *, active):
        with tempfile.TemporaryDirectory() as d:
            ep = NS(active=active, sample={}, id='e', coord=lambda: {}, usage=lambda: {})
            stage = Stage(d, 'episodes', None)
            editor = NS(stage=stage, directory=Path(d), events=[], startup=NS(episode=ep),
                        start=AsyncMock(return_value=1), send=AsyncMock(), pipeline=NS(ports=None),
                        service=NS(log=NS(listeners=set()), sessions={}, running=lambda: []))
            r = Rollout(editor, {'text': 'move'}, 'teacher', False)
            async def finish(state, reason, coord, usage):
                ep.active = False
                r.current['outcome'] = dict(state=state, reason=reason)
            ep.finish = finish
            async def begin():
                r.current = dict(id='e', samples=[], outcome=None if active else dict(state='succeeded'))
                r.attempts.append(r.current)
            r.begin, r.materialize, r.contacts = begin, Mock(), AsyncMock()
            if active:
                r.started -= 7201
            else:
                editor.events = [1]
                editor.recover = AsyncMock(side_effect=FrameworkError('final curation backend died'))
            with patch('ars.agent_workflows_verified.assemble.flow_session', return_value=NS(text='teach')):
                return await r.run()

    async def test_wall_expiry_sets_budget_state(self):
        result = await self.run_case(active=True)
        self.assertEqual(result['outcome']['state'], 'budget')

    async def test_final_curation_crash_propagates(self):
        with self.assertRaisesRegex(FrameworkError, 'curation backend died'):
            await self.run_case(active=False)


class CollectionStall(unittest.TestCase):
    """A quiet teacher ends the episode only when neither the robot nor a Goal moves."""
    def rollout(self, busy=True):
        self.pose, self.clock, self.seq = [0., 0., 0.], 100., 0
        patcher = patch('ars.agent_workflows_verified.flows.teacher_student.rollout.time.monotonic', lambda: self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        bridge = NS(manifest=lambda: {'robots': [dict(body_index=0, local_pose=None)]})
        episode = NS(active=True, sample=dict(body_q=[None], step=0, time_s=0.), id='e', coord=lambda: dict(step=0))
        service = NS(sessions={2: NS(images={})}, busy=lambda session: busy, tools=NS(bridge=bridge))
        editor = NS(stage=Stage('.', 'episodes', None), directory=Path('.'), startup=NS(episode=episode),
                    pipeline=NS(ports=NS(compose_pose=lambda body, local: list(self.pose))), service=service)
        r = Rollout(editor, {'text': 'move'}, 'teacher+student', False)
        r.teacher, r.student = 1, 2
        r.current = dict(id='e', events=[], hints=[], actions=[], images=set(), refused=0, anchor=None, still=0, applied=0)
        r.progress = 1
        self.silent_turn(r)
        return r

    def silent_turn(self, r):
        self.seq += 1
        r.event(dict(session=1, kind='done', status='completed', seq=self.seq))

    def act(self, r, count, *, move=0., seconds=0., failed=False, sim_s=.1):
        for _ in range(count):
            self.pose[0] += move
            self.clock += seconds
            r.episode.sample['time_s'] += sim_s
            r.tool(NS(session=2), 'ars_act', {}, {}, failed, None, dict(step=0))

    def notices(self, r):
        return [r.notices.get_nowait() for _ in range(r.notices.qsize())]

    def test_slow_grasp_with_a_silent_teacher_is_not_stalled(self):
        r = self.rollout()
        self.act(r, 5, move=.05)
        for _ in range(3):
            self.act(r, 13, move=.0001)           # closing on the object, many small calls within a second
            self.assertEqual(self.notices(r), [])
            self.silent_turn(r)
            self.act(r, 20, move=.0001)
            self.assertFalse(r.stuck())
            self.act(r, 3, move=.05, seconds=30.)  # the lift
            self.assertFalse(r.stuck())
            self.silent_turn(r)
            self.assertFalse(r.closed)

    def test_goal_change_in_either_direction_is_progress(self):
        r = self.rollout()
        for value in (True, False, True):
            r.report(dict(kind='goal', step=1, t_s=0., evidence=dict(held=value)))
            self.silent_turn(r)
            self.assertEqual(r.stalled, 0)
        r.report(dict(kind='health', step=1, t_s=0., evidence={}))
        self.silent_turn(r)
        self.assertEqual(r.stalled, 1)

    def test_student_that_keeps_acting_in_place_is_stalled(self):
        for failed in (False, True):
            with self.subTest(refused=failed):
                r = self.rollout()
                self.act(r, 8, failed=failed)
                self.silent_turn(r)
                self.assertFalse(r.stuck())
                self.act(r, 7, seconds=10., failed=failed)
                self.assertFalse(r.stuck())
                self.act(r, 1, failed=failed)
                self.assertTrue(r.stuck())

    def test_idle_student_is_stalled_at_the_second_silent_turn(self):
        r = self.rollout(busy=False)
        r.idle_notified = True
        self.silent_turn(r)
        self.assertFalse(r.closed)
        self.assertFalse(r.idle_notified)         # the idle notice comes again and wakes the teacher
        self.silent_turn(r)
        self.assertTrue(r.closed)
        self.assertTrue(r.close_reason.startswith('stalled'))

    def test_standstill_notice_comes_once_until_the_robot_moves(self):
        r = self.rollout()
        self.act(r, 40, sim_s=.5)
        self.assertEqual([n['fact'] for n in self.notices(r)], ['TCP displacement below threshold'])
        self.act(r, 1, move=.02)
        self.act(r, 6)
        self.assertEqual(self.notices(r), [])
        self.act(r, 30, sim_s=.5)
        self.assertEqual(len(self.notices(r)), 1)


class Accounting(unittest.IsolatedAsyncioTestCase):
    async def test_normal_attempt_refreshes_infrastructure_allowance(self):
        with tempfile.TemporaryDirectory() as d:
            stage = Stage(d, 'episodes', None)
            stage.infra_retries = 2
            ep = NS(id='e', runner=asyncio.create_task(asyncio.sleep(0)))
            editor = NS(stage=stage, directory=Path(d), startup=NS(episode=ep), pipeline=NS(ports=None))
            r = Rollout(editor, {}, 'teacher', False)
            r.current = dict(id='e', outcome=None)
            write(Path(d)/'episode-e-outcome.json', dict(state='succeeded', reason='success'))
            await r.finish_attempt()
            self.assertEqual(stage.infra_retries, 0)

    async def test_other_session_does_not_refresh_transport_retries(self):
        stage = Stage('.', 'episodes', None)
        editor = Editor(NS(), stage, '.', '.')
        backend = NS(emit=Mock(), name='fake', thread='t', resume=AsyncMock(return_value=None))
        editor.service = NS(running=lambda: [], sessions={1: NS(backend=backend)})
        editor.send = AsyncMock()
        stage.max_resumes = 1
        def fail():
            editor.event(dict(session=1, kind='error', code='TURN_FAILED', transport=True))
        with patch('ars.agent_workflows_verified.driver.editor.asyncio.sleep', AsyncMock()):
            fail()
            await editor.recover()
            editor.event(dict(session=2, kind='done', status='completed'))
            fail()
            with self.assertRaises(FrameworkError):
                await editor.recover()


class SealLoop(unittest.IsolatedAsyncioTestCase):
    async def test_driver_plan_write_does_not_count_as_agent_progress(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            gate = dict(reasons=['blocked'], rows=[], cards=[], card='scorecard', commit='same')
            run = NS(profile={'trial': 'agent'}, agent=Mock(), ports=Mock())
            run.agent.event.return_value = 'repair seal'
            run.ports.evidence_identity.return_value = 'same'
            stage = NS(seal_blocked='seal blocked')
            editor = NS(progress=lambda: footprint(root), turn=AsyncMock())
            # A third idle turn must never be sent. Bound the repro on the broken loop.
            editor.turn.side_effect = [None, None, AssertionError('third idle seal turn')]
            with patch.object(seal, 'seal_gate', AsyncMock(return_value=gate)), patch.object(
                    seal.pending_commits, 'settled', AsyncMock()):
                with self.assertRaises(BlockedHandoff):
                    await seal.until_sealable(run, stage, editor, 1, root, root, None, {}, {},
                                              {'binding': {}}, {'plan_id': 'p'}, retrial=AsyncMock())
