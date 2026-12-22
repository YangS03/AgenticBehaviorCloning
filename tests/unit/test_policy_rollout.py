"""S1 lifecycle and curation with mock editor ports."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ars.front.agent_terminal.backend import tags, leak
from ars.front.agent_terminal.session.budget import Budget
from ars.front.agent_terminal.session.events import EventLog
from ars.front.agent_terminal.tools.policy import POLICY_TOOLS
from ars.front.agent_terminal.tools.core import TOOLS
from ars.front.cli.main import pipeline_ports
from ars.base.contracts.agent import budgets
from ars.base.records.samples import write_samples
from ars.agent_workflows_verified.flows.teacher_student.curation import Curation, select
from ars.agent_workflows_verified.flows.teacher_student.entry import collect
from ars.agent_workflows_verified.flows.teacher_student.rollout import rollout, Rollout
from ars.agent_workflows_verified.flows.teacher_student.trajectory import write
from ars.app.learning.init_state.trajectories import load


def samples():
    return [dict(schema='ars.robot-state.v6', worker_session_id='worker', generation=0, step=i,
                 time_s=i*.1, body_names=['object'], body_q=[[0,0,0,0,0,0,1]], body_qd=[[0]*6],
                 joint_q=[], joint_qd=[], model_robots=[], health=dict(valid=True)) for i in range(12)]


class PolicyRolloutTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=os.environ['ARS_TEST_TMP']))

    def fixture(self, directory, roles):
        """A mock pipeline editor: episodes record samples(), finish() writes the Outcome; f.editor.send is the test's."""
        f = SimpleNamespace(starts=[], preserved=[], log=EventLog(), reset_first=roles=='teacher+student')
        service = f.service = SimpleNamespace(log=f.log, sessions={}, busy=lambda session: session.backend.turn is not None)
        async def interrupt(number, *, if_running=False):
            # As CodexBackend.interrupt: an idle session has no turn to interrupt.
            if service.sessions[number].backend.turn is None and not if_running:raise RuntimeError('no turn is running')
        service.interrupt = interrupt
        service.running = lambda: list(service.sessions.values())
        async def stop(number):service.sessions.pop(number)
        service.stop = stop
        stage = SimpleNamespace(check=lambda: None, usage=lambda: dict(tokens=0), caps=dict(tokens=8_000_000), outcomes=[],
                                limits=budgets.resolve())
        bridge = SimpleNamespace(control=AsyncMock(return_value=dict(status='APPLIED')),
                                 state=AsyncMock(return_value=dict(generation=0)),
                                 manifest=lambda: dict(control_dt_s=.01, robots=[]))
        service.tools = SimpleNamespace(bridge=bridge, selected_plan=lambda: None)
        episode = f.episode = SimpleNamespace(active=False, sample=None, outcome=None)
        async def begin(task, *, preserve_sessions, record_samples, plan_goals):
            episode.id = str(len(f.preserved)+1)
            f.preserved.append(preserve_sessions)
            # The reset fixture resets attempt 1 before any step: one sample, no trace.
            first = f.reset_first and len(f.preserved)==1
            recorded = samples()[:1] if first else samples()
            # As the worker's trial, which writes the samples when the episode ends.
            if record_samples:write_samples(directory/f'episode-{episode.id}-samples.npz', recorded)
            episode.active = True;episode.outcome=None
            episode.sample = recorded[-1];episode.first_step = 0;episode.evaluated_step = recorded[-1]['step']
            episode.runner = asyncio.get_running_loop().create_future()
            (directory/f'episode-{episode.id}-task.json').write_text(json.dumps(task))
        async def finish(state, reason, coord, usage):
            episode.active = False
            episode.outcome = dict(schema='ars.episode-outcome.v1', episode_id=episode.id,
                                  state=state, reason=reason, coord=coord, usage=usage)
            (directory/f'episode-{episode.id}-outcome.json').write_text(json.dumps(episode.outcome))
            for number in list(service.sessions):
                if number not in f.preserved[-1]:await stop(number)
            episode.runner.set_result(None)
        f.finish = episode.finish = finish
        episode.start = begin
        episode.coord = lambda: dict(step=11, generation=0, worker_session_id='worker')
        episode.usage = lambda: {}
        f.editor = SimpleNamespace(startup=SimpleNamespace(episode=episode), directory=directory,
            stage=stage, service=service, events=[], pipeline=SimpleNamespace(candidate='a'*40, ports=pipeline_ports()))
        async def start(tier):
            f.starts.append(tier);number=len(f.starts)
            service.sessions[number]=SimpleNamespace(number=number, budget=Budget(), backend=SimpleNamespace(model='mock', turn=None),
                                                     policy_pending=None, policy_version=0, queued=[], input_lock=asyncio.Lock())
            return number
        f.editor.start = start
        return f

    def curate(self, f):
        """The teacher's final turn after the successful attempt: one full segment, then the episode end."""
        driver = f.episode.rollout
        driver.current['actions']=[dict(step=0),dict(step=11)]
        result=driver.put(tags.access(2,'teacher')._replace(session=1), segment_id='full',
                          attempt_id=driver.current['id'],step_start=0,step_end=11,reason='goal')
        self.assertTrue(result['accepted'])
        self.assertEqual(tags.untagged(result, TOOLS['ars_segment_put'].fields), [])
        self.assertEqual(tags.untagged(driver.trace(), TOOLS['ars_trace_read'].fields), [])
        self.assertEqual(tags.untagged(driver.end('curated'), TOOLS['ars_episode_end'].fields), [])
        f.log.emit('done',session=1,status='completed')

    async def test_roles_reset_fresh_student_and_success_closes_episode(self):
        for roles, expected in [('teacher+student', [2,3,3]), ('teacher', [2])]:
            directory = self.root/roles;directory.mkdir()
            f = self.fixture(directory, roles)
            async def send(number, text):
                if number != 1:return
                driver = f.episode.rollout
                if text.startswith('Task:'):
                    if roles=='teacher+student':
                        reset=driver.reset('retry')
                        self.assertEqual(tags.untagged(reset, TOOLS['ars_attempt_reset'].fields), [])
                    else:await f.finish('succeeded','success',f.episode.coord(),{})
                elif json.loads(text)['event']=='attempt_started':
                    await f.finish('succeeded','success',f.episode.coord(),{})
                elif json.loads(text)['event']=='attempt_ended' and driver.success:
                    with self.assertRaisesRegex(ValueError,'success ends'):driver.reset('another')
                    self.curate(f)
            f.editor.send=send
            task=dict(text='fixture', instructions=['fixture'], scene_file_id='b'*64, scene_sha256='c'*64, plan_id=None)
            with patch.object(Rollout,'contacts',new=AsyncMock()):
                result=await asyncio.wait_for(rollout(f.editor,task,roles=roles),3)
            self.assertEqual(f.starts,expected)
            self.assertEqual(f.preserved,[(1,2),(1,3)] if roles=='teacher+student' else [(1,)])
            self.assertEqual(result['outcome']['state'],'succeeded')
            self.assertEqual(len(list(directory.glob('episode-*-outcome.json'))),len(f.preserved))
            report=json.loads((directory/'rollout.json').read_bytes())
            self.assertTrue(all(a['student']['fresh'] for a in report['attempts']))
            full=next(r for r in report['trajectories'] if r['header']['segment']['kind']=='full')
            self.assertEqual(len(load(directory/full['file'])[0]),12)
            if roles=='teacher+student':self.assertEqual([a['student']['session'] for a in report['attempts']],[2,3])

    async def test_policy_write_starts_the_idle_student_without_a_hint(self):
        # The student gets the task once, when it has a policy to act with; the teacher only writes a policy. Without the
        # driver's input nothing but a teacher message (a hint) could start the turn the policy applies from.
        directory = self.root/'policy-write';directory.mkdir()
        f = self.fixture(directory, 'teacher+student')
        f.reset_first = False
        student_inputs = []
        async def send(number, text):
            if number == 2:
                student_inputs.append(text)
                student = f.service.sessions[2]
                self.assertIsNotNone(student.policy_pending)
                student.policy_pending = None  # applied from this turn
                await f.finish('succeeded','success',f.episode.coord(),{})
            elif text.startswith('Task:'):
                f.service.sessions[2].policy_pending = dict(version=1)  # ars_student_policy_write; no message
            elif json.loads(text)['event']=='attempt_ended':
                self.curate(f)
        f.editor.send=send
        task=dict(text='fixture', instructions=['fixture'], scene_file_id='b'*64, scene_sha256='c'*64, plan_id=None)
        with patch.object(Rollout,'contacts',new=AsyncMock()):
            result=await asyncio.wait_for(rollout(f.editor,task,roles='teacher+student'),3)
        self.assertEqual(result['outcome']['state'],'succeeded')
        self.assertEqual(student_inputs,['fixture'])
        report=json.loads((directory/'rollout.json').read_bytes())
        full=next(r for r in report['trajectories'] if r['header']['segment']['kind']=='full')
        self.assertEqual(full['header']['segment']['hints'],
                         dict(before_start=0, inside=0, hint_free=True, intervention_ids=[]))

    async def test_a_turn_a_hint_starts_is_not_doubled_and_a_reset_student_has_its_task(self):
        directory = self.root/'hint-first';directory.mkdir()
        f = self.fixture(directory, 'teacher+student')
        f.reset_first = False
        inputs, tasks = [], []
        async def hint(student):
            async with student.input_lock:  # as AgentTerminalService.send: the leak check comes before the turn starts
                await asyncio.sleep(.2)
                student.policy_pending, student.backend.turn = None, 'hint'
        async def send(number, text):
            if number != 1:
                inputs.append((number, text))
                await f.finish('succeeded','success',f.episode.coord(),{})
                return
            event = None if text.startswith('Task:') else json.loads(text)['event']
            if event is None:  # a policy and at once a hint
                student = f.service.sessions[2]
                tasks.append(student.task);student.policy_pending = dict(version=1)
                f.hint = asyncio.create_task(hint(student))
                await asyncio.sleep(0)
                asyncio.get_running_loop().call_later(.5, f.episode.rollout.reset, 'retry')
            elif event=='attempt_started':
                student = f.service.sessions[3]
                tasks.append(student.task);student.policy_pending = dict(version=1)  # a policy alone
            elif event=='attempt_ended' and f.episode.rollout.success:self.curate(f)
        f.editor.send=send
        task=dict(text='fixture', instructions=['fixture'], scene_file_id='b'*64, scene_sha256='c'*64, plan_id=None)
        with patch.object(Rollout,'contacts',new=AsyncMock()):
            await asyncio.wait_for(rollout(f.editor,task,roles='teacher+student'),30)
        again = 'fixture\nThe scene was reset by the teacher.'
        self.assertEqual(tasks,['fixture',again])
        self.assertEqual(inputs,[(3,again)])  # none to the student whose turn the hint started

    async def limited(self, name, reason, on_ended):
        """A teacher-only episode whose first attempt ends with the budget `reason`; the teacher answers with on_ended."""
        directory = self.root/name;directory.mkdir()
        f = self.fixture(directory, 'teacher')
        async def send(number, text):
            if text.startswith('Task:'):
                f.log.emit('done',session=1,status='completed')  # a turn from before the attempt ended closes nothing
                await f.finish('budget',reason,f.episode.coord(),{})
            elif json.loads(text)['event']=='attempt_ended' and f.episode.rollout.success:self.curate(f)
            elif json.loads(text)['event']=='attempt_ended':on_ended(f)
            elif json.loads(text)['event']=='attempt_started':await f.finish('succeeded','success',f.episode.coord(),{})
        f.editor.send=send
        task=dict(text='fixture', instructions=['fixture'], scene_file_id='b'*64, scene_sha256='c'*64, plan_id=None)
        with patch.object(Rollout,'contacts',new=AsyncMock()):
            return await asyncio.wait_for(rollout(f.editor,task,roles='teacher'),3)

    async def test_the_step_limit_ends_the_attempt_and_not_the_episode(self):
        result = await self.limited('again', 'budget:sim_steps', lambda f:f.episode.rollout.reset('try another grasp'))
        self.assertEqual([a['outcome']['state'] for a in result['attempts']],['budget','succeeded'])
        # A teacher that ends its turn without another attempt closes the episode; the other limits close it at once.
        stopped = await self.limited('stop', 'budget:sim_steps', lambda f:f.log.emit('done',session=1,status='completed'))
        spent = await self.limited('spent', 'budget:tokens', lambda f:self.fail('the episode was not closed'))
        for result in (stopped, spent):
            self.assertEqual([a['outcome']['state'] for a in result['attempts']],['budget'])

    async def test_a_long_trace_is_read_in_whole_pages(self):
        from ars.front.agent_terminal.tools.core import RESULT_LIMIT, compact
        from ars.front.agent_terminal.tools.policy import PolicyTools
        rows = [dict(seq=i+1, kind='student_text', text='x'*900) for i in range(150)]
        def trace(since, limit):
            page = [r for r in rows if r['seq'] > since][:limit]
            return dict(episode_id='e', attempts=[], rows=page, next=page[-1]['seq'] if page else since)
        tools = SimpleNamespace(_rollout=lambda: SimpleNamespace(trace=trace))
        since, seen = 0, []
        while True:
            page = await PolicyTools.ars_trace_read(tools, since)
            self.assertLess(len(compact(page, None)), RESULT_LIMIT)
            if not page['rows']:break
            seen += [r['seq'] for r in page['rows']];since = page['next']
        self.assertEqual(seen, [r['seq'] for r in rows])

    async def test_the_task_of_a_student_is_the_one_it_is_sent(self):
        from ars.agent_workflows_verified.driver import editor as module
        started = []
        async def start(service, **options):
            started.append((options['tier'], options['task_text']))
        async def ready():pass
        owner = SimpleNamespace(ready=ready, service=None, port=1, pipeline=SimpleNamespace(agent_proxy=None, task_text='build input'))
        with patch.object(module, 'start_agent', start):
            for tier in (2, 3):await module.Editor.start(owner, tier)
        self.assertEqual(started, [(2, 'build input'), (3, '')])

    async def test_collect_refuses_a_used_out_directory(self):
        out = self.root/'pipeline-out';out.mkdir();(out/'summary.json').write_text('{"schema": "ars.pipeline-summary.v1"}')
        with self.assertRaisesRegex(ValueError, 'new or empty directory'):
            await collect(self.root/'scene.arsscene', self.root/'task.json', roles='teacher', episodes=1, out=out,
                          agent_proxy=None, ports=None)
        self.assertEqual([p.name for p in out.iterdir()], ['summary.json'])
        self.assertIn('pipeline-summary', (out/'summary.json').read_text())

    def test_segment_rules_writer_and_tagged_surface(self):
        states=samples();actions=[dict(step=0),dict(step=11)]
        outcome=dict(state='succeeded',reason='success',coord=dict(step=11))
        self.assertFalse(select(states,outcome,actions,0,11)[1]['errors'])
        self.assertTrue(select(states,outcome,actions,0,10)[1]['errors'])
        states[4]['health']['valid']=False
        self.assertIn('every sample must have valid health',select(states,outcome,actions,0,11)[1]['errors'])
        states[4]['health']['valid']=True
        published=[{k:v for k,v in s.items() if k!='health'} for s in states]
        self.assertFalse(select(published,outcome,actions,0,11)[1]['errors'])
        self.assertTrue(select(states[:4]+states[5:],outcome,actions,0,11)[1]['warnings'])
        for name in POLICY_TOOLS:
            tags.check_spec(name,TOOLS[name])
            self.assertNotIn(TOOLS[name].cls,tags.access(3,'student').classes)
            self.assertIn(TOOLS[name].cls,tags.access(2,'teacher').classes)
        context=dict(robot=dict(names=[],joints=[],actuators=[]),structure_names=[],world_values=[],task_text='',
                     plan_texts=['A sufficiently long privileged plan sentence that must not be copied.'])
        self.assertFalse(leak.check('A sufficiently long privileged\nplan sentence that must not be copied.',context)['ok'])
        self.assertTrue(leak.check('Try approaching from the other side.',context)['ok'])


if __name__=='__main__':unittest.main()
