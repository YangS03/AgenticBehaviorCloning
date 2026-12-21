import json
from pathlib import Path
import unittest
import threading

from ars.base.contracts.protocol.commands import Command
from ars.app.runtime.control.robot_motion import joint_segments
from ars.front.agent_terminal.backend import tags
from test_agent_tools import make_tools
from ars.app.runtime.session.worker_client import WorkerClient
from ars.base.contracts.protocol.wire import encode,decode

class Contracts(unittest.TestCase):
    def test_client_tracks_motion_for_interrupts(self):
        client=WorkerClient.__new__(WorkerClient)
        client._active_step=None;client._lock=threading.Lock();client.session_id='test'
        class Stream:
            def write(self,message):self.message=decode(message)
            def flush(self):pass
            def readline(stream,limit):
                self.assertEqual(client._active_step,'motion')
                return encode(dict(id=stream.message['id'],session_id='test',result={'status':'STOPPED'}))
        client._stream=Stream()
        result=client.exchange('command',dict(name='robot_motion',request_id='motion'))
        self.assertEqual(result['status'],'STOPPED');self.assertIsNone(client._active_step)

    def test_recorded_jump_is_bounded(self):
        fixture=json.loads((Path(__file__).resolve().parents[1]/'fixtures/guarded_motion_jump.json').read_text())
        start,target=fixture['start'],fixture['targets'];limits={j:.02 for j in target}
        short=joint_segments(start,target,1,limits)
        self.assertEqual(len(short),1)
        for j in target:
            self.assertAlmostEqual(short[0][j],start[j]+max(-.02,min(.02,target[j]-start[j])))
        rows=joint_segments(start,target,200,limits)
        for before,after in zip([start]+rows,rows):
            self.assertTrue(all(abs(after[j]-before[j])<=limits[j] for j in target))
        for j in target:self.assertAlmostEqual(rows[-1][j],target[j])

    def test_contract_rejects_bad_limits_and_guards(self):
        p=dict(instance='arm',tcp='default',targets={'j':.1},steps=10,max_step_delta={'j':.01})
        def parse(payload):return Command.from_dict(dict(schema='ars.command.v1',request_id='m',generation=0,name='robot_motion',payload=payload))
        self.assertEqual(parse(p).payload,p)
        for extra in (dict(steps=0),dict(max_step_delta={'j':-1}),dict(max_step_delta={'x':.1}),dict(stop_if=dict(shape_pair=[0,0],max_force_N=1))):
            with self.assertRaises(ValueError):parse({**p,**extra})

class Tiers(unittest.IsolatedAsyncioTestCase):
    async def test_nonfinite_final_measurement_keeps_partial_motion_json(self):
        for invalid in (float('nan'),float('inf'),-float('inf')):
            with self.subTest(invalid=invalid):
                tools,lease,_=make_tools()
                receipt=dict(status='STOPPED',request_id='fault-motion',identity={'run_id':'test'},
                             after={'generation':3,'step':13},data=dict(completed=False,reason='physics fault',
                             steps_advanced=3,targets_written=3,final_target={'j1':.2},final_q={'j1':invalid}))
                async def write(command):return receipt
                tools.bridge.write=write
                text,failed=await tools.call('ars_robot_motion',dict(instance='arm',targets={'j1':.2},steps=10,max_step_delta={'j1':.02}))
                self.assertTrue(failed)
                got=json.loads(text)
                self.assertEqual(got['status'],'STOPPED');self.assertFalse(got['data']['completed'])
                self.assertEqual(got['data']['reason'],'physics fault')
                self.assertIsNone(got['data']['final_q'])
                self.assertIn('nonfinite',got['data']['final_q_reason'])
                self.assertEqual(got['data']['steps_advanced'],3)
                self.assertEqual(got['data']['final_target'],{'j1':.2})
                self.assertEqual(got['receipt']['request_id'],'fault-motion')

    async def test_build_motion_is_auto_approved_but_requires_lease(self):
        tools,lease,asked=make_tools(answer_with=False)
        p=dict(instance='arm',targets={'j1':.1},steps=10,max_step_delta={'j1':.01})
        text,failed=await tools.call('ars_robot_motion',p,tags.FULL)
        self.assertFalse(failed,text);self.assertEqual(asked,[])
        self.assertEqual(lease.sent[-1]['name'],'robot_motion')
        lease.held=False
        _,failed=await tools.call('ars_robot_motion',p,tags.FULL)
        self.assertTrue(failed);self.assertEqual(len(lease.sent),1);self.assertEqual(asked,[])

    async def test_motion_results_preserve_bounded_parseable_execution_facts(self):
        tools,lease,asked=make_tools(answer_with=False)
        names=['joint_'+str(i)+'x'*400 for i in range(8)]
        data=dict(completed=False,reason='contact force threshold',steps_advanced=3,targets_written=3,
                  final_target={n:.2 for n in names},final_q={n:.15 for n in names},
                  contact={'reason':'sample metadata '+'y'*30000})
        receipt=dict(status='STOPPED',after={'generation':3,'step':13},data=data,request_id='motion',identity={'run_id':'test'})
        async def write(command):
            lease.sent.append(command)
            return receipt
        tools.bridge.write=write
        p=dict(instance='arm',targets={n:.2 for n in names},steps=10,max_step_delta={n:.02 for n in names})
        for status in ('STOPPED','APPLIED'):
            receipt['status']=status;data['completed']=status=='APPLIED'
            text,failed=await tools.call('ars_robot_motion',p,tags.FULL)
            self.assertEqual(failed,status=='STOPPED');self.assertLessEqual(len(text),24000)
            got=json.loads(text);self.assertEqual(got['status'],status)
            self.assertEqual(got['receipt']['request_id'],'motion')
            for key in ('completed','steps_advanced','targets_written','final_target','final_q','reason'):
                self.assertEqual(got['data'][key],data[key])
        self.assertEqual(asked,[]);self.assertEqual(len(lease.sent),2)

    async def test_oversized_motion_rejected_before_worker_access(self):
        tools,lease,asked=make_tools()
        async def inaccessible():raise AssertionError('budget rejection must precede state access')
        tools.bridge.state=inaccessible
        targets={'joint_'+str(i)+'x'*400:.2 for i in range(40)}
        text,failed=await tools.call('ars_robot_motion',dict(instance='arm',targets=targets,steps=10,max_step_delta=targets))
        self.assertTrue(failed);self.assertIn('budget',text)
        self.assertEqual(lease.sent,[]);self.assertEqual(asked,[])

    async def test_motion_rejected_before_write_below_build(self):
        tools,lease,_=make_tools()
        p=dict(instance='arm',targets={'j1':.1},steps=10,max_step_delta={'j1':.01})
        for tier in (2,3):
            _,failed=await tools.call('ars_robot_motion',p,tags.access(tier))
            self.assertTrue(failed)
        self.assertEqual(lease.sent,[])

if __name__=='__main__':unittest.main()
