"""Real editor/worker episodes, including a paced command interrupted at a step boundary."""
import asyncio
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web

from ars.front.editor.server import EditorStartup, create_app
from ars.front.agent_terminal.session.events import EventLog
from ars.base.records.artifacts import RunContext
from ars.base.records.samples import read_samples
from ars.app.evaluation.online import OnlineEvaluator
from ars.base.tasks.definition import Goal
from ars.app.runtime.session.process import current_interpreter
from ars.app.runtime.session.worker_client import WorkerClient

REPO=Path(__file__).resolve().parents[2]


class Episodes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root=Path(tempfile.mkdtemp(dir=os.environ['ARS_TEST_TMP'],prefix='episode-'))
        spec=importlib.util.spec_from_file_location('cabinet',REPO/'examples/dev/articulation-debug/cabinet.py')
        cabinet=importlib.util.module_from_spec(spec);spec.loader.exec_module(cabinet)
        self.scene=cabinet.build(root/'scene')
        raw=json.loads(self.scene.read_text());raw['objects']=raw['objects'][:1]
        self.scene.write_text(json.dumps(raw))
        context=RunContext.create(task_id='episode',candidate_commit='0'*40,root=root/'data',cache=root/'cache')
        self.startup=EditorStartup(self.scene,context,current_interpreter(),'cpu',0,use_cuda_graph=False)
        self.env=patch.dict(os.environ,ARS_STEP_PACING='off' if 'unpaced' in self._testMethodName else 'playback',ARS_RENDER_WARMUP='0',ARS_AGENT_TERMINAL='0')
        self.env.start();self.addCleanup(self.env.stop)
        self.runner=web.AppRunner(create_app(REPO/'src/ars/front/editor/web',self.startup))
        await self.runner.setup();site=web.TCPSite(self.runner,'127.0.0.1',0);await site.start()
        self.url=f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}'
        self.addAsyncCleanup(self.runner.cleanup)
        self.startup.begin();await self.startup.task
        self.assertEqual(self.startup.status,'READY',self.startup.snapshot())
        self.http=aiohttp.ClientSession();self.addAsyncCleanup(self.http.close)
        self.ws=await self.http.ws_connect(self.url+'/ws')
        await self.ws.send_json({'schema':'ars.editor-hello.v2'})
        self.assertEqual((await self.ws.receive_json())['type'],'startup')
        self.hello=await self.ws.receive_json()
        self.assertEqual(self.hello['type'],'hello')
        self.n=0;self.events=[]
        sample=await asyncio.to_thread(self.startup.owner.worker.client.exchange,'display')
        self.joint=next(j['label'] for e in sample['data']['articulations']['entities'] for j in e['joints'] if j['label'].endswith('/drawer_slide'))
        self.body=next(b for b in sample['data']['body_names'] if b.endswith('/drawer'))
        result=await self.request('acquire')
        self.assertEqual(result['status'],'ACQUIRED')
        self.agents=SimpleNamespace(log=EventLog(),sessions={
            n:SimpleNamespace(number=n,backend=SimpleNamespace(thread=f't{n}',turn=None,usage=None)) for n in (1,2)},
            interrupt=AsyncMock(),stop=AsyncMock())
        self.agents.running=lambda:list(self.agents.sessions.values())
        self.startup.episode.agents=self.agents

    def task(self,budgets=None):
        return dict(schema='ars.task.v2',name='open-object',scene=str(self.scene),
                    scene_sha256=hashlib.sha256(self.scene.read_bytes()).hexdigest(),
                    goal=dict(kind='object_joint',subject=self.joint,lower=.05,upper=.31),
                    max_steps=1000,instructions=['Open the drawer.'],text='Open the drawer.',
                    roles=[dict(role='teacher',tier=2),dict(role='student',tier=3)],budgets=budgets or {})

    async def receive(self,kind):
        async with asyncio.timeout(15):
            while True:
                event=await self.ws.receive_json()
                if event['type']=='episode':self.events.append(event)
                if event['type']==kind:return event

    async def request(self,kind,command=None):
        self.n+=1
        value=dict(schema='ars.editor-request.v1',id=str(self.n),session_id=self.hello['session_id'],kind=kind)
        if command is not None:value['command']=dict(schema='ars.command.v1',request_id=str(self.n),generation=0,
                                                   name=command[0],payload=command[1])
        await self.ws.send_json(value)
        return (await self.receive('result'))['result']

    async def check_end(self,state):
        if not self.events:await self.receive('episode')
        await self.startup.episode.runner
        outcome=self.startup.episode.outcome
        self.assertEqual(outcome['state'],state,outcome)
        self.assertEqual(self.events,[dict(type='episode',**outcome)])
        self.assertEqual(outcome['coord']['worker_session_id'],self.hello['session_id'])
        self.assertEqual(outcome['coord']['generation'],0)
        self.assertEqual(self.agents.interrupt.await_count,2)
        self.assertEqual(self.agents.stop.await_count,2)
        sample=await asyncio.to_thread(self.startup.owner.worker.client.exchange,'display')
        self.assertFalse(sample['data']['playback']['running'])
        self.assertIn('joint_q',sample['data'])
        self.assertIn('articulations',sample['data'])
        saved=json.loads(next(self.startup.context.path.glob('episode-*-outcome.json')).read_text())
        self.assertEqual(saved['coord'],outcome['coord'])
        self.assertEqual(saved['state'],state)
        return outcome

    async def test_continuous_recon_revision_preserves_thread_and_delta(self):
        episode=self.startup.episode
        session=self.agents.sessions[1]
        self.agents.sessions={1:session}
        session.backend.usage={'input':10000,'output':2000}
        # With agents the wall time is not a budget: the 1 ms one never ends the trial.
        await episode.start(self.task({'tokens':50,'wall_s':.001}),preserve_sessions=(1,))
        first=episode.id
        self.assertEqual(episode.usage()['tokens'],{'1':0})
        with self.assertRaises(ValueError):episode.request_revision('old-trial','revise')
        receipt=await self.startup.reloader.reload('active',{'carry':'none'},origin='http')
        self.assertEqual(receipt['status'],'REJECTED')
        session.backend.usage={'input':20000,'output':2010}  # only output counts
        session.backend.turn='trial-turn'
        async def interrupt(number,**options):session.backend.turn=None
        self.agents.interrupt.side_effect=interrupt
        episode.request_revision(first,'Candidate requires revision')
        await asyncio.wait_for(episode.runner,15)
        self.assertEqual(episode.outcome['state'],'failed')
        self.assertEqual(episode.outcome['usage']['tokens'],{'1':10})
        self.agents.interrupt.assert_awaited_once_with(1,if_running=True)
        self.agents.stop.assert_not_awaited()
        original=(self.startup.context.path/f'episode-{first}-outcome.json').read_bytes()
        receipt=await self.startup.reloader.reload('next',{'carry':'none'},origin='http')
        self.assertEqual(receipt['status'],'RELOADED',receipt)
        task=self.task()
        task['goal']=dict(kind='object_joint',subject=self.joint,lower=-1,upper=1)
        await episode.start(task,preserve_sessions=(1,))
        second=episode.id
        episode.request_revision(second,'Success must win')
        await asyncio.wait_for(episode.runner,15)
        self.assertEqual(episode.outcome['state'],'succeeded')
        samples=read_samples(self.startup.context.path/f'episode-{second}-samples.npz')
        self.assertEqual(samples[-1]['step'],episode.outcome['coord']['step'])
        self.assertEqual(samples[-1]['usage'],episode.outcome['usage'])
        self.assertEqual(episode.outcome['usage']['tokens'],{'1':0})
        self.assertEqual(session.backend.thread,'t1')
        self.assertNotEqual(first,second)
        self.assertEqual((self.startup.context.path/f'episode-{first}-outcome.json').read_bytes(),original)
        self.agents.stop.assert_not_awaited()

    async def test_continuous_recon_budget_wins_revision_request(self):
        episode=self.startup.episode
        self.agents.sessions={1:self.agents.sessions[1]}
        backend=self.agents.sessions[1].backend
        backend.usage={'input':10000,'output':0}
        await episode.start(self.task({'tokens':1,'wall_s':.001}),preserve_sessions=(1,))
        # The worker's trial clock started inside start(); its wall time is past the .001 s budget before the token
        # budget runs out, so 'budget:tokens' shows wall time is no budget while agents run (no race on how fast).
        await asyncio.sleep(.01)
        backend.usage={'input':10000,'output':1}
        episode.request_revision(episode.id,'Cannot replace budget')
        await asyncio.wait_for(episode.runner,15)
        self.assertEqual(episode.outcome['state'],'budget')
        self.assertEqual(episode.outcome['reason'],'budget:tokens')
        self.assertGreater(episode.outcome['usage']['wall_s'],.001)
        self.assertEqual(episode.outcome['usage']['tokens'],{'1':1})

    async def test_standalone_env_drawer_reset(self):
        from ars.app.evaluation.actions import Action
        from ars.app.evaluation.env import Env
        from ars.base.tasks.definition import load_task
        path = self.scene.with_name('drawer-task.json')
        path.write_text(json.dumps(self.task()))
        env = Env(load_task(path), device='cpu', cache=self.scene.parent/'cache', use_cuda_graph=False)
        self.addCleanup(env.close)
        state, info = env.reset(0)
        self.assertFalse(info['initial_success'])
        self.assertEqual(state['articulations'], (await asyncio.to_thread(self.startup.owner.worker.client.exchange, 'display'))['data']['articulations'])
        self.assertEqual(env.step(Action())[0]['step'], 1)

    async def test_object_joint_succeeds_and_pauses(self):
        response=await self.http.post(self.url+'/episode/start',json={'task':self.task()})
        self.assertEqual(response.status,200,await response.text())
        started=await response.json();self.assertAlmostEqual(started['cadence_s'],1/60)
        result=await self.request('command',('body_drag',dict(body=self.body,position=[.5,.45,.03],quaternion=[0,0,0,1])))
        self.assertEqual(result['status'],'APPLIED',result)
        result=await self.request('command',('play',{'speed':1}))
        self.assertEqual(result['status'],'APPLIED',result)
        outcome=await self.check_end('succeeded')
        self.assertEqual(outcome['reason'],'success')
        self.assertGreater(outcome['coord']['step'],0)

    async def succeed(self):
        task=self.task();task['goal']=dict(kind='object_joint',subject=self.joint,lower=-1,upper=1)
        await self.startup.episode.start(task)
        result=await self.request('command',('play',{'speed':1}))
        self.assertEqual(result['status'],'APPLIED',result)
        return await self.check_end('succeeded')

    async def test_idle_session_is_stopped_without_error(self):
        async def interrupt(number,*,if_running=False):  # AgentService.interrupt on a session without a turn
            if not if_running:raise RuntimeError('no turn is running')
        self.agents.interrupt.side_effect=interrupt
        outcome=await self.succeed()
        self.assertNotIn('finalization_errors',outcome)

    async def test_trial_stop_outlasting_the_connection_timeout(self):
        class SlowStop(WorkerClient):  # the stop's samples write outlasts the 35 s liveness timeout
            def exchange(self,kind,command=None,payload=None,**options):
                if (payload or {}).get('action')=='stop':self._socket.settimeout(1e-6)
                return super().exchange(kind,command,payload,**options)
        with patch('ars.front.editor.episode.WorkerClient',SlowStop):outcome=await self.succeed()
        self.assertNotIn('finalization_errors',outcome)
        self.assertTrue((self.startup.context.path/f'episode-{self.startup.episode.id}-samples.npz').is_file())

    async def test_finalization_error_keeps_a_decided_success(self):
        self.agents.stop.side_effect=RuntimeError('stop failed')
        outcome=await self.succeed()
        self.assertEqual(outcome['finalization_errors'],['stop failed','stop failed'])
        saved=json.loads((self.startup.context.path/f'episode-{self.startup.episode.id}-outcome.json').read_text())
        self.assertEqual(saved['finalization_errors'],outcome['finalization_errors'])

    async def test_sim_step_budget_interrupts_paced_batch(self):
        await self.request('release');await self.ws.close()
        worker=self.startup.owner.worker
        self.assertEqual((await asyncio.to_thread(worker.client.exchange,'acquire'))['status'],'ACQUIRED')
        async def event(value):self.events.append(value)
        self.startup.episode.broadcast=event
        await self.startup.episode.start(self.task({'sim_steps':5}))
        result=await asyncio.to_thread(worker.command,'step',payload={'count':200})
        await self.startup.episode.runner
        self.assertEqual(result['status'],'INTERRUPTED',result)
        self.assertGreaterEqual(result['data']['steps_advanced'],5)
        self.assertLess(result['data']['steps_advanced'],200)
        outcome=await self.check_end('budget')
        self.assertEqual(outcome['reason'],'budget:sim_steps')
        self.assertGreaterEqual(outcome['usage']['sim_steps'],5)

    async def unpaced_batch(self,success):
        await self.request('release');await self.ws.close()
        worker=self.startup.owner.worker
        self.assertEqual((await asyncio.to_thread(worker.client.exchange,'acquire'))['status'],'ACQUIRED')
        async def event(value):self.events.append(value)
        self.startup.episode.broadcast=event
        if success:
            result=await asyncio.to_thread(worker.command,'body_drag',payload=dict(
                body=self.body,position=[.5,.45,.03],quaternion=[0,0,0,1]))
            self.assertEqual(result['status'],'APPLIED',result)
        task=self.task({} if success else {'sim_steps':5})
        await self.startup.episode.start(task)
        episode=self.startup.episode
        result=await asyncio.to_thread(worker.command,'step',payload={'count':200})
        await episode.runner
        self.assertEqual(result['status'],'INTERRUPTED',result)
        outcome=await self.check_end('succeeded' if success else 'budget')
        # The worker's trial judged and recorded every slice sample.
        evaluate=OnlineEvaluator(Goal.parse(task["goal"]))
        observed=[(s['step'],evaluate(s)['success']) for s in read_samples(self.startup.context.path/f'episode-{episode.id}-samples.npz')]
        advanced=result['data']['steps_advanced']
        slice_steps=math.ceil(json.loads(self.scene.read_text())['control_hz']/60)
        self.assertEqual(advanced,outcome['usage']['sim_steps'])
        self.assertLess(advanced,200)
        if success:
            self.assertFalse(observed[-2][1],observed)
            self.assertTrue(observed[-1][1],observed)
            self.assertLessEqual(observed[-1][0]-observed[-2][0],slice_steps)
            self.assertGreater(advanced,slice_steps)
        else:
            self.assertEqual(outcome['reason'],'budget:sim_steps')
            self.assertGreaterEqual(advanced,5)
            self.assertLessEqual(advanced,5+slice_steps)

    async def test_sim_step_budget_interrupts_unpaced_batch(self):
        await self.unpaced_batch(False)

    async def test_object_joint_succeeds_inside_unpaced_batch(self):
        await self.unpaced_batch(True)


if __name__=='__main__':unittest.main()
