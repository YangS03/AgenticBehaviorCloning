"""Segment trials (agent_workflows_verified/driver/segment.py): the start request, boundaries, the prefix, the replay and its report."""
import asyncio
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ars.agent_workflows_verified.driver import segment
from ars.agent_workflows_verified.flows.teacher_student import rollout

BODIES = ['box/body', 'panda/link0']


def row(index, name='step', steps=10, status='APPLIED'):
    return dict(sequence=index, command=dict(name=name, payload=dict(steps=steps)), status=status,
                before=dict(step=10*index, generation=1), after=dict(step=10*index + (steps if status == 'APPLIED' else 0), generation=1))


def sample(step, x=0., angle=0.):
    return dict(step=step, body_names=BODIES, body_q=[[x, 0, 0, 0, 0, math.sin(angle/2), math.cos(angle/2)], [0, 0, 0, 0, 0, 0, 1]])


class Bridge:
    """The worker bridge: each command runs its payload steps unless `outcomes` says otherwise; the box follows `move`."""
    def __init__(self, outcomes=(), move=lambda step: 0.):
        self.step, self.writes, self.outcomes, self.move = 0, [], dict(outcomes), move

    async def state(self):
        return dict(sample(self.step, self.move(self.step)), generation=1)

    async def write(self, command):
        self.writes.append(command)
        before = dict(step=self.step, generation=1)
        steps, status = self.outcomes.get(len(self.writes)-1, (command['payload']['steps'], 'APPLIED'))
        self.step += steps
        return dict(status=status, before=before, after=dict(step=self.step, generation=1),
                    data=dict(reason='measured joint outside limits') if status != 'APPLIED' else {})


def run(bridge, commands, held=None, step_goals=None, evaluator=None, active=lambda: True, **kwargs):
    prepared = dict(from_trial=1, first=0, at_command=len(commands)-1, commands=commands, held=held or {})
    return asyncio.run(segment.replay(bridge, prepared, robots={'panda'}, source_samples=[sample(10*k) for k in range(20)],
        step_goals=step_goals or {}, evaluator=evaluator or (lambda goal: lambda state: SimpleNamespace(success=True)),
        command_class=lambda name: 'query' if name == 'observe_cameras' else 'control', active=active, **kwargs))


class SegmentTrialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='segment-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_start_request(self):
        # No mode: a start at a saved boundary resumes from its checkpoint, otherwise the prefix replays (the driver decides).
        self.assertEqual(segment.parse_start(dict(from_trial=2, at_goal='lever')), dict(from_trial=2, at_goal='lever'))
        self.assertIsNone(segment.parse_start('cold'))  # the documented cold start: nothing to restore or replay
        with self.assertRaisesRegex(ValueError, '"cold" or an object'):
            segment.parse_start('warm')
        for bad, why in ((dict(from_trial=0, at_command=1), 'from_trial'), (dict(from_trial=1), 'exactly one'),
                         (dict(from_trial=1, at_command=1, at_goal='x'), 'exactly one'), (dict(from_trial=1, at_command=-1), 'at_command'),
                         (dict(from_trial=1, at_goal=''), 'at_goal'), (dict(from_trial=1, at_command=1, extra=1), 'unknown'),
                         (dict(from_trial=1, at_command=1, mode='replay'), 'unknown'), ([], 'object')):
            with self.assertRaisesRegex(ValueError, why):
                segment.parse_start(bad)

    def trial(self, goal='G', plan_id='p1'):
        commands = [row(i) for i in range(6)]
        files = dict(task=self.root/'episode-a-task.json', outcome=self.root/'episode-a-outcome.json',
                     candidate=self.root/'candidate-0000.json')
        files['task'].write_text(json.dumps(dict(goal=goal)))
        files['outcome'].write_text('{}')
        files['candidate'].write_text(json.dumps(dict(plan_id=plan_id)))
        (self.root/'episode-a-commands.json').write_text(json.dumps(dict(commands=commands)))
        trial = dict(task_path=str(files['task']), outcome_path=str(files['outcome']), candidate=str(files['candidate']),
                     samples_path='s.npz', plan_steps=[dict(id='lever', step=15), dict(id='slide', step=40), dict(id='clamp', step=None)])
        (self.root/'trial-0000.json').write_text(json.dumps(trial))
        return trial, commands

    def test_boundaries_and_prefix(self):
        trial, commands = self.trial()
        self.assertEqual(segment.boundaries(trial, dict(commands=commands)), [dict(id='lever', step=15, command=2), dict(id='slide', step=40, command=4)])
        source = {'lever': 'g1', 'slide': 'g2'}
        prepared = segment.prepare(self.root, dict(from_trial=1, at_goal='slide'), 'G', source, lambda plan_id: source)
        # Command 3 ends at step 40, where slide first held: both steps hold before the boundary.
        self.assertEqual((prepared['at_command'], len(prepared['commands']), prepared['held']), (3, 4, {'lever': 15, 'slide': 40}))
        prepared = segment.prepare(self.root, dict(from_trial=1, at_command=2), 'G', source, lambda plan_id: source)
        self.assertEqual(prepared['held'], {'lever': 15})  # command 2 ends at step 30
        refusals = ((dict(from_trial=2, at_command=1), 'G', source, 'no record'),
                    (dict(from_trial=1, at_command=1), 'H', source, 'Goal changed'),
                    (dict(from_trial=1, at_command=6), 'G', source, 'commands 0..5'),
                    (dict(from_trial=1, at_goal='clamp'), 'G', source, 'no boundary'),
                    (dict(from_trial=1, at_command=1), 'G', {'lever': 'other'}, 'changed: lever'))
        for start, goal, current, why in refusals:
            with self.assertRaisesRegex(ValueError, why):
                segment.prepare(self.root, start, goal, current, lambda plan_id: source)
        # A trial whose worker died has no samples (policy_agent/rollout.worker_exit): no prefix start from it.
        (self.root/'trial-0000.json').write_text(json.dumps({k: v for k, v in trial.items() if k != 'samples_path'}))
        with self.assertRaisesRegex(ValueError, 'trial 1 has no samples'):
            segment.prepare(self.root, dict(from_trial=1, at_command=1), 'G', source, lambda plan_id: source)

    def test_agent_mark_is_a_start_point(self):
        # ars_trial_mark records the next command index; a start at_mark replays the commands before it.
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools.policy import PolicyTools
        from ars.front.agent_terminal.session.common import ToolError
        from ars.front.agent_terminal.tools.core import TOOLS
        self.assertEqual(TOOLS['ars_trial_mark'].cls, 'trial-mark')
        self.assertIn('trial-mark', tags.access(1).classes)
        self.assertNotIn('trial-mark', tags.access(2, 'teacher').classes)
        episode = SimpleNamespace(id='e1', active=True, preserve_sessions=frozenset({1}), marks=[])

        async def state():
            return dict(step=32, time_s=.064, playback=dict(receipt_count=3))
        tools = SimpleNamespace(bridge=SimpleNamespace(startup=SimpleNamespace(episode=episode), state=state))
        mark = asyncio.run(PolicyTools.ars_trial_mark(tools, 'grasped', 'lid held, arm still'))
        self.assertEqual(tags.untagged(mark, TOOLS['ars_trial_mark'].fields), [])
        self.assertEqual(mark, dict(episode_id='e1', label='grasped', command=3, step=32, time_s=.064, note='lid held, arm still'))
        with self.assertRaisesRegex(ToolError, 'already exists'):
            asyncio.run(PolicyTools.ars_trial_mark(tools, 'grasped'))
        episode.active = False
        with self.assertRaisesRegex(ToolError, 'no recon trial'):
            asyncio.run(PolicyTools.ars_trial_mark(tools, 'later'))
        trial, _ = self.trial()
        trial['marks'] = episode.marks
        (self.root/'trial-0000.json').write_text(json.dumps(trial))
        source = {'lever': 'g1'}
        prepared = segment.prepare(self.root, segment.parse_start(dict(from_trial=1, at_mark='grasped')), 'G', source, lambda plan_id: source)
        self.assertEqual((prepared['at_command'], len(prepared['commands']), prepared['held']), (2, 3, {'lever': 15}))
        with self.assertRaisesRegex(ValueError, r'trial 1 has no mark lifted \(marks: grasped\)'):
            segment.prepare(self.root, dict(from_trial=1, at_mark='lifted'), 'G', source, lambda plan_id: source)
        with self.assertRaisesRegex(ValueError, 'exactly one of at_command, at_goal, at_mark'):
            segment.parse_start(dict(from_trial=1, at_mark='grasped', at_command=2))

    def saved_trial(self):
        """trial-0000 with boundary saves after commands 2 (mark grasped) and 4 (goal lever); the first blob exists."""
        trial, commands = self.trial()
        blobs = self.root/'checkpoints'/'blobs'
        blobs.mkdir(parents=True)
        (blobs/'c1.npz').write_bytes(b'npz')
        trial['outcome'] = dict(checkpoints=[
            dict(label='mark:grasped', checkpoint_id='c1', root=str(self.root/'checkpoints'), receipt_count=3, step=30, bytes=43000),
            dict(label='goal:lever', checkpoint_id='c2', root=str(self.root/'checkpoints'), receipt_count=5, step=50, bytes=43000),
            dict(label='trial-end', error='checkpoint_save REJECTED: playing')])
        trial['marks'] = [dict(label='grasped', command=3, step=30)]
        trial['saves'] = segment.saves(trial)
        (self.root/'trial-0000.json').write_text(json.dumps(trial))
        return trial, commands

    def test_a_start_at_a_saved_boundary_takes_its_checkpoint(self):
        trial, _ = self.saved_trial()
        self.assertEqual([(r['label'], r['command'], r['step']) for r in trial['saves']], [('mark:grasped', 3, 30), ('goal:lever', 5, 50)])
        self.assertEqual(trial['saves'][0]['path'], str(self.root/'checkpoints'/'blobs'/'c1.npz'))
        source = {'lever': 'g1', 'slide': 'g2'}
        prepared = segment.prepare(self.root, segment.parse_start(dict(from_trial=1, at_mark='grasped')), 'G', source, lambda plan_id: source)
        self.assertEqual((prepared['at_command'], prepared['checkpoint']['label']), (2, 'mark:grasped'))
        # No save at the boundary, or its blob is gone (pruned, corrupt store): the prefix replays.
        for start in (dict(from_trial=1, at_command=3), dict(from_trial=1, at_command=1)):
            self.assertIsNone(segment.prepare(self.root, start, 'G', source, lambda plan_id: source)['checkpoint'])
        self.assertEqual(segment.saves(dict(outcome={})), [])

    def test_automatic_checkpoint_inside_a_command_bounds_the_replay(self):
        trial, commands = self.saved_trial()
        saved = trial['saves'][1]
        Path(saved['path']).touch()
        saved['step'] = 43
        (self.root/'trial-0000.json').write_text(json.dumps(trial))
        start = dict(at_checkpoint=saved['label'])
        self.assertIn(start, segment.available_starts(trial, dict(commands=commands)))
        source = {'lever':'g1', 'slide':'g2'}
        prepared = segment.prepare(self.root, segment.parse_start(dict(from_trial=1, **start)), 'G', source, lambda _:source)
        self.assertEqual(prepared['checkpoint']['step'], 43)
        self.assertEqual(prepared['commands'][-1]['replay_steps'], 3)

    def test_a_resumed_trial_records_the_source_chain_and_chains(self):
        # trial 2 resumed at command 3 of trial 1 (journal rows 0..2), then sent two commands of its own after the restore
        # (worker sequences 1 and 2: sequence 0 is the checkpoint_restore) and marked before its second one.
        trial, commands = self.saved_trial()
        own = [dict(row(0, name='checkpoint_restore'), sequence=0), dict(row(1), sequence=1), dict(row(2), sequence=2)]
        files = dict(outcome=self.root/'episode-b-outcome.json')
        files['outcome'].write_text('{}')
        (self.root/'episode-b-commands.json').write_text(json.dumps(dict(start=dict(sequence=0), commands=own)))
        resumed = dict(trial, outcome_path=str(files['outcome']), marks=[dict(label='pushed', command=2, step=60)],
                       segment=dict(from_trial=1, first_command=0, requested_command=2, kept_step=30,
                                    resumed=dict(checkpoint=trial['saves'][0]['path'], label='mark:grasped')),
                       outcome=dict(checkpoints=[dict(label='mark:pushed', checkpoint_id='c3', root=str(self.root/'checkpoints'),
                                                      receipt_count=2, step=60, bytes=43000)]))
        segment.compose(self.root, resumed)
        journal = json.loads((self.root/'episode-b-commands.json').read_text())
        self.assertEqual([r['command']['name'] for r in journal['commands']], ['step']*5)
        self.assertEqual(journal['commands'][:3], commands[:3])
        self.assertEqual((journal['start'], journal['resumed']['at_command']), (dict(sequence=0), 2))
        self.assertEqual(resumed['marks'], [dict(label='pushed', command=4, step=60)])   # one own command before it
        saves = segment.saves(resumed)
        self.assertEqual([(r['label'], r['command']) for r in saves], [('mark:pushed', 4)])
        # Chained: trial 3 starts at trial 2's mark; its prefix is the composed chain, like a replayed trial 2's.
        (self.root/'trial-0001.json').write_text(json.dumps(dict(resumed, saves=saves)))
        (self.root/'checkpoints'/'blobs'/'c3.npz').write_bytes(b'npz')
        source = {'lever': 'g1', 'slide': 'g2'}
        prepared = segment.prepare(self.root, dict(from_trial=2, at_mark='pushed'), 'G', source, lambda plan_id: source)
        self.assertEqual((prepared['at_command'], len(prepared['commands']), prepared['checkpoint']['label']), (3, 4, 'mark:pushed'))

    def test_a_refused_resume_reports_nothing_changed(self):
        class Episode:
            async def resume(self, path, samples, step):
                raise ValueError('checkpoint_restore REJECTED: physics identity differs')
        prepared = dict(from_trial=1, first=0, at_command=2, held={}, samples_path='s.npz',
                        checkpoint=dict(path='c1.npz', label='mark:grasped', bytes=1, step=30))
        with self.assertRaisesRegex(ValueError, 'identity'):
            asyncio.run(segment.resume(Episode(), prepared))

        class Restored:
            async def resume(self, path, samples, step):
                return dict(step=step, generation=2, restore_s=2.21)
        report = asyncio.run(segment.resume(Restored(), prepared))
        self.assertEqual((report['kept_command'], report['kept_step'], report['resumed']['restore_s'], report['not_held']),
                         (2, 30, 2.21, []))

    def test_prefix_replays_only_the_source_trials_own_commands(self):
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.base.tasks.definition import Goal

        def jrow(sequence, name, generation=(1, 1), step=(0, 0)):
            return dict(sequence=sequence, command=dict(name=name, payload=dict(steps=step[1]-step[0])), status='APPLIED',
                        before=dict(step=step[0], generation=generation[0]), after=dict(step=step[1], generation=generation[1]))
        driver = [jrow(0, 'scene_carry', (0, 0)), jrow(1, 'status', (0, 0)), jrow(2, 'reset', (0, 1))]
        first = [jrow(3+i, 'step', step=(10*i, 10*i+10)) for i in range(4)]
        between = [jrow(7, 'pause', step=(40, 40)), jrow(8, 'status', step=(40, 40)), jrow(9, 'reset', (1, 2), (40, 0)),
                   jrow(10, 'status', (2, 2)), jrow(11, 'reset', (2, 3))]
        second = [jrow(12+i, 'step', (3, 3), (10*i, 10*i+10)) for i in range(4)]
        source = {'lever': 'g1'}
        for number, (commands, start) in enumerate(((driver+first, 3), (driver+first+between+second, 12))):
            stem = f'episode-{number}'
            (self.root/f'{stem}-task.json').write_text(json.dumps(dict(goal='G')))
            (self.root/f'{stem}-outcome.json').write_text('{}')
            (self.root/f'{stem}-commands.json').write_text(json.dumps(dict(commands=commands, start=dict(sequence=start))))
            (self.root/f'candidate-{number:04d}.json').write_text(json.dumps(dict(plan_id='p1')))
            trial = dict(task_path=str(self.root/f'{stem}-task.json'), outcome_path=str(self.root/f'{stem}-outcome.json'),
                         candidate=str(self.root/f'candidate-{number:04d}.json'), samples_path=str(self.root/f'{stem}-samples.npz'),
                         plan_steps=[dict(id='lever', step=15)])
            (self.root/f'trial-{number:04d}.json').write_text(json.dumps(trial))
        boundary = segment.boundaries(trial, json.loads((self.root/'episode-1-commands.json').read_text()))
        self.assertEqual(boundary, [dict(id='lever', step=15, command=14)])  # trial 2's own command, not trial 1's 5

        class Worker(Bridge):
            """A worker whose trial evaluator judges every state it publishes; a reset starts a new generation."""
            def __init__(self, generation):
                super().__init__()
                self.generation = generation
                self.judge = OnlineEvaluator(Goal.parse(dict(kind='object_joint', subject='tail/turn', lower=1, upper=2)))
                self.publish()

            def publish(self):
                return self.judge(dict(worker_session_id='w', generation=self.generation, step=self.step, joint_q=[0.],
                                       articulations=dict(entities=[dict(entity_id='tail', bodies=[], joints=[
                                           dict(index=0, label='tail/turn', type='REVOLUTE', q_start=0)])])))

            async def state(self):
                return dict(await super().state(), generation=self.generation)

            async def write(self, command):
                result = await super().write(command)
                if command['name'] == 'reset':
                    self.generation, self.step = self.generation+1, 0
                self.publish()
                return result
        for start, generation, expected in ((dict(from_trial=1, at_command=5), 1, first[:3]),
                                            (dict(from_trial=2, at_goal='lever'), 3, second[:2]),
                                            (dict(from_trial=2, at_command=14), 3, second[:3])):
            prepared = segment.prepare(self.root, start, 'G', source, lambda plan_id: source)
            self.assertEqual(prepared['commands'], expected)
            worker = Worker(generation)
            report = asyncio.run(segment.replay(worker, prepared, robots=set(), source_samples=[sample(0)], step_goals={},
                evaluator=lambda goal: None, command_class=lambda name: 'control'))
            self.assertEqual([c['payload'] for c in worker.writes], [r['command']['payload'] for r in expected])
            self.assertEqual((report['first_command'], report['kept_command']), (expected[0]['sequence'], expected[-1]['sequence']))
        with self.assertRaisesRegex(ValueError, 'trial 2 has commands 12..15'):
            segment.prepare(self.root, dict(from_trial=2, at_command=5), 'G', source, lambda plan_id: source)

    def test_replay_keeps_a_consistent_prefix_and_skips_queries(self):
        commands = [row(0), row(1, name='observe_cameras', steps=0), row(2)]
        commands[2]['before']['step'] = 10
        commands[2]['after']['step'] = 20
        bridge = Bridge()
        report = run(bridge, commands)
        self.assertEqual([c['name'] for c in bridge.writes], ['step', 'step'])
        self.assertTrue(all(c['request_id'].startswith(segment.REQUEST_PREFIX) for c in bridge.writes))
        self.assertEqual((report['kept_command'], report['kept_step'], report['diverged'], report['not_held'], report['skipped_queries']),
                         (2, 20, None, [], 1))

    def test_command_outcome_differences_are_reported_not_stopped_on(self):
        # A command the worker rejects now (applied in the record), or one that runs other steps: every command is sent.
        report = run(bridge := Bridge(outcomes={1: (0, 'REJECTED')}), [row(i) for i in range(4)])
        first = report['diverged']
        self.assertEqual((first['rule'], first['command'], report['kept_command'], len(bridge.writes)), ('command outcome', 1, 3, 4))
        self.assertEqual(first['replayed'], dict(steps=0, status='REJECTED', reason='measured joint outside limits'))
        self.assertEqual((report['mismatched'], report['mismatched_count']), ([first], 1))
        report = run(Bridge(outcomes={1: (4, 'APPLIED'), 2: (4, 'APPLIED')}), [row(i) for i in range(4)])
        self.assertEqual(([m['command'] for m in report['mismatched']], report['mismatched_count']), ([1, 2], 2))

    def test_replay_goes_on_after_a_worker_refusal_without_a_receipt(self):
        class Refusing(Bridge):
            async def write(self, command):
                if len(self.writes) == 2:
                    self.writes.append(command)
                    return dict(status='BUSY', error='another connection controls this worker')
                return await super().write(command)
        report = run(bridge := Refusing(), [row(i) for i in range(4)])
        first = report['diverged']
        self.assertEqual((first['rule'], first['command'], report['kept_command'], len(bridge.writes)), ('command outcome', 2, 3, 4))
        self.assertEqual(first['replayed'], dict(steps=None, status='BUSY', reason='another connection controls this worker'))

    def test_prefix_is_good_when_its_held_plan_steps_hold_again_at_any_step(self):
        never = lambda goal: lambda state: SimpleNamespace(success=False)  # noqa: E731
        commands, held = [row(i) for i in range(15)], dict(held={'lever': 15}, step_goals={'lever': 'g'})
        report = run(bridge := Bridge(), commands, evaluator=never, **held)  # not good: the agent takes over at the end
        self.assertEqual((report['not_held'], report['kept_command'], len(bridge.writes)), (['lever'], 14, 15))
        self.assertEqual((report['diverged']['rule'], report['diverged']['step']), ('plan step', 120))  # 15 + 100 slack
        report = run(Bridge(), commands, **held)  # ahead of the record: held at step 10, the source at 15
        self.assertEqual((report['not_held'], report['diverged'], report['plan_steps']), ([], None, [dict(id='lever', source=15, replay=10)]))
        late = lambda goal: lambda state: SimpleNamespace(success=state['step'] >= 130)  # noqa: E731
        report = run(Bridge(), commands, evaluator=late, **held)  # 115 steps behind the record, held by the boundary
        self.assertEqual((report['not_held'], report['diverged']['rule'], report['plan_steps'][0]['replay']), ([], 'plan step', 130))

    def test_goal_object_drift_is_reported_and_the_episode_end_ends_the_replay(self):
        report = run(bridge := Bridge(move=lambda step: .0015*step), [row(i) for i in range(4)], held={'lever': 15},
                     step_goals={'lever': 'g'})
        self.assertEqual((report['diverged']['rule'], report['diverged']['command'], len(bridge.writes)), ('object deviation', 1, 4))
        self.assertEqual(report['not_held'], [])  # 6 cm off the record, but the plan step held: a good prefix
        self.assertGreater(report['max_object_position_m'], segment.POSITION_M)
        self.assertEqual(report['object_drift'], {'box': dict(position_m=report['max_object_position_m'], rotation_rad=0.)})
        calls = iter([True, True, False])
        report = run(Bridge(), [row(i) for i in range(4)], active=lambda: next(calls))
        self.assertEqual((report['episode_ended'], report['kept_command'], report['diverged']), (True, 1, None))

    def test_replay_does_not_resend_commands_the_record_shows_rejected(self):
        # Trial 7 of wetlab-tree: a robot_motion the record shows REJECTED (no effect) applied on replay and stopped it.
        commands = [row(0), row(1, name='robot_motion', status='REJECTED'), row(2)]
        commands[2]['before']['step'], commands[2]['after']['step'] = 10, 20
        reports = [run(bridge := Bridge(), commands) for _ in range(2)]
        self.assertEqual([c['name'] for c in bridge.writes], ['step', 'step'])
        for report in reports:
            report.pop('replay_s')
        self.assertEqual(reports[0], reports[1])
        self.assertEqual((reports[0]['diverged'], reports[0]['kept_command'], reports[0]['kept_step'], reports[0]['skipped_rejected']),
                         (None, 2, 20, 1))

    def test_plan_steps_out_of_the_source_order_are_reported(self):
        evaluator = lambda goal: lambda state: SimpleNamespace(success=goal == 'gb' or state['step'] >= 50)  # noqa: E731
        report = run(Bridge(), [row(i) for i in range(8)], held={'a': 15, 'b': 40}, step_goals={'a': 'ga', 'b': 'gb'},
                     evaluator=evaluator)
        self.assertEqual((report['diverged']['rule'], report['diverged']['command'], report['not_held']), ('plan step order', 0, []))
        self.assertIn('plan step b held before a; the source held a at step 15, b at 40', report['diverged']['detail'])

    def test_replay_ahead_of_the_record_on_a_goal_band(self):
        leaf = dict(kind='surface_clean', surface='desk', threshold=.18)
        evaluator = lambda goal: lambda state: SimpleNamespace(  # noqa: E731
            success=goal == leaf and state['body_q'][0][0] > .01 or goal == 'g', metrics={})
        report = run(bridge := Bridge(outcomes={1: (0, 'REJECTED')}, move=lambda step: .0015*step), [row(i) for i in range(15)],
                     held={'lever': 15}, step_goals={'lever': 'g'}, evaluator=evaluator, goal=dict(kind='all', of=[leaf]))
        self.assertEqual((report['kept_command'], len(bridge.writes), report['not_held']), (14, 15, []))
        self.assertEqual((report['diverged']['rule'], report['diverged']['command'], report['mismatched_count']), ('command outcome', 1, 1))
        self.assertGreater(report['object_drift']['box']['position_m'], segment.POSITION_M)
        self.assertEqual(report['exceeded']['entity'], 'box')

    def test_jointed_goal_bodies_are_judged_by_the_goal_band(self):
        # lathe-tree T8: the wrench turns the lock nut 0.12 rad differently on a CUDA replay; the Goal band is [0.53, 1.35].
        from ars.app.evaluation.online import OnlineEvaluator
        from ars.base.tasks.definition import Goal
        goal = dict(kind='all', of=[dict(kind='object_joint', subject='tail/clamp_turn', lower=.53, upper=1.35)])
        evaluator = lambda leaf: OnlineEvaluator(Goal.parse(leaf)).evaluator  # noqa: E731
        table = dict(entities=[dict(entity_id='tail', bodies=[dict(label='tail/nut', joint=0)],
                                    joints=[dict(index=0, label='tail/clamp_turn', type='REVOLUTE', q_start=0)])])
        turn = lambda step: min(.8, .02*step)  # noqa: E731

        def nut(step, angle):
            return dict(step=step, time_s=step*.005, body_names=['tail/nut'], articulations=table, joint_q=[angle],
                        body_q=[[0, 0, 0, 0, 0, math.sin(angle/2), math.cos(angle/2)]])

        class Lathe(Bridge):
            async def state(self):
                return dict(nut(self.step, self.move(self.step)), generation=1)

        def replay(offset):
            prepared = dict(from_trial=1, first=0, at_command=29, commands=[row(i) for i in range(30)], held={})
            return asyncio.run(segment.replay(Lathe(move=lambda step: max(0., turn(step) + offset)), prepared, robots=set(),
                source_samples=[nut(2*k, turn(2*k)) for k in range(160)], step_goals={}, evaluator=evaluator,
                command_class=lambda name: 'control', goal=goal))
        report = replay(.12)
        self.assertEqual((report['diverged'], report['kept_command'], report['max_object_rotation_rad']), (None, 29, 0.))
        first = replay(-.4)['diverged']  # the nut stops at 0.4 rad, outside the band the source reached
        self.assertEqual(first['rule'], 'goal band')
        self.assertIn('Goal leaf goal.0 (object_joint tail/clamp_turn, band [0.53, 1.35]) holds in the source and not in the '
                      'replay since step 30: replay value 0.4; source value 0.8', first['detail'])

    def test_deviation_compares_motion_not_absolute_pose(self):
        start, state = sample(0, x=.5), sample(10, x=.52, angle=.3)
        source_start, source = sample(0), sample(10, x=.02, angle=.1)
        position, rotation = segment.deviation(set(), start, state, source_start, source)
        self.assertAlmostEqual(position, 0., places=9)
        self.assertAlmostEqual(rotation, .2, places=6)
        self.assertEqual(segment.deviation({'box'}, start, state, source_start, source), (0., 0.))
        self.assertEqual(list(segment.goal_leaves(dict(kind='all', of=[dict(kind='a'), dict(kind='once', of=[dict(kind='b')])]))),
                         ['goal.0', 'goal.1.0'])


    def test_recon_rollout_runs_the_driver_replay_before_the_prompt(self):
        # before_prompt text ends the agent's prompt; None (the confirmation replay) sends the agent nothing.
        for text in (' REPLAYED', None):
            episode = SimpleNamespace(id='e1', REVISION_REASON_CHARS=200, active=True, start=AsyncMock(), marks=[])
            (self.root/'episode-e1-outcome.json').write_text('{"state": "succeeded"}')

            async def before_prompt():
                self.assertTrue(episode.start.await_count)  # the episode runs before the replay
                episode.runner = asyncio.sleep(0)
                episode.active = text is not None
                if episode.active:
                    async def send(*args):
                        episode.active = False
                    editor.send.side_effect = send
                return text
            editor = SimpleNamespace(startup=SimpleNamespace(episode=episode), cwd=self.root, directory=self.root, events=[],
                                     completed=set(), send=AsyncMock(), stage=SimpleNamespace(check=lambda: None, caps=dict(tokens=9),
                                     usage=lambda: dict(tokens=0), outcomes=[]), pipeline=SimpleNamespace(ports=SimpleNamespace(
                                     grade_records=lambda states: {})), service=SimpleNamespace(sessions={1: SimpleNamespace(
                                     backend=SimpleNamespace(turn=None))}))
            with patch('ars.base.records.samples.read_samples', return_value=[]):
                result = asyncio.run(rollout.recon_rollout(editor, dict(budgets=dict(tokens=5)), trial_prompt=lambda run_id: 'P',
                                                           session=1, before_prompt=before_prompt))
            self.assertEqual(result['outcome'], dict(state='succeeded'))
            if text is None:
                editor.send.assert_not_called()
            else:
                self.assertTrue(editor.send.call_args.args[1].endswith('wait. Only the driver writes the Outcome; do not edit the scene '
                                                                       'until it confirms termination. REPLAYED'))

if __name__ == '__main__':
    unittest.main()
