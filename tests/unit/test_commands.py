from copy import deepcopy
import threading
import time
import unittest
from ars.app.runtime.session.bus import SimBus,QueueExpired,BusClosed
from ars.base.contracts.protocol.commands import Command
from ars.app.runtime.session.commands import CommandService,request


def command(rid,name='step',payload=None,generation=0):
    return dict(schema='ars.command.v1',request_id=rid,name=name,payload={'count':1} if payload is None else payload,generation=generation)


def spawn(fn):
    result=[]
    def target():
        try:result.append(fn())
        except BaseException as exc:result.append(exc)
    thread=threading.Thread(target=target);thread.start()
    return thread,result


def queued(bus):
    deadline=time.monotonic()+2
    while bus._queue.empty():
        if time.monotonic()>deadline:raise AssertionError('request did not enqueue')
        threading.Event().wait(.001)


class BusTests(unittest.TestCase):
    def test_owner_reentry_and_budget(self):
        bus=SimBus();bus.pump()
        self.assertEqual(bus.call(lambda:bus.call(lambda:7)),7)
        th,got=spawn(lambda:bus.pump());th.join(2)
        self.assertIsInstance(got[0],RuntimeError)
        a,ra=spawn(lambda:bus.call(lambda:1));queued(bus)
        b,rb=spawn(lambda:bus.call(lambda:2))
        deadline=time.monotonic()+2
        while bus._queue.qsize()<2 and time.monotonic()<deadline:threading.Event().wait(.001)
        self.assertEqual(bus.pump(budget=1),1)
        self.assertEqual(bus.pump(budget=1),1)
        a.join(2);b.join(2);self.assertEqual((ra,rb),([1],[2]))

    def test_queued_timeout_never_executes(self):
        bus=SimBus(queue_wait_s=.03);side=[]
        th,got=spawn(lambda:bus.call(lambda:side.append(1)));th.join(2)
        self.assertIsInstance(got[0],QueueExpired);self.assertEqual(got[0].outcome,'not_executed')
        self.assertEqual(bus.pump(),0);self.assertEqual(side,[])

    def test_running_reasks_join_one_execution(self):
        bus=SimBus(reply_window_s=.03)
        release=threading.Event()
        calls=[]
        def work():
            calls.append(1)
            release.wait(2)
            return 'finished'
        def ask():return bus.call_as('control',work,request_id='one')
        caller,first=spawn(ask)
        queued(bus)
        owner,_=spawn(bus.pump)
        caller.join(1)
        self.assertEqual(first[0]['status'],'RUNNING')
        self.assertEqual(ask()['request_id'],'one')
        release.set()
        owner.join(1)
        self.assertEqual(ask(),'finished')
        self.assertEqual(calls,[1])

    def test_close_wakes_queued_and_classification(self):
        bus=SimBus(queue_wait_s=2)
        th,got=spawn(lambda:request(bus,type('Service',(),{'execute':lambda self,value:value})(),command('one')));queued(bus);bus.close();th.join(2)
        self.assertEqual(got[0]['status'],'CLOSED');self.assertEqual(got[0]['outcome'],'not_executed')
        with self.assertRaises(BusClosed):bus.call(lambda:0)
        bus.close()

    def test_snapshot_isolation_and_generation_wait(self):
        # publish takes ownership (B1, no defensive copy); readers of snapshot still get copies of their own.
        bus=SimBus();value={'generation':0,'step':5,'items':[1]};bus.publish(value)
        snap=bus.snapshot;snap['items'].append(3)
        self.assertEqual(bus.snapshot['items'],[1])
        th,got=spawn(lambda:bus.wait_for_step(after=5,generation=0,timeout=2))
        bus.publish({'generation':1,'step':0});th.join(2)
        self.assertEqual(got[0],{'generation':1,'step':0})
        bus.close()
        with self.assertRaises(BusClosed):bus.wait_for_step(after=0,generation=1)

    def test_owner_interrupt_releases_caller(self):
        bus=SimBus()
        def interrupt():raise KeyboardInterrupt()
        th,got=spawn(lambda:bus.call(interrupt));queued(bus)
        with self.assertRaises(KeyboardInterrupt):bus.pump()
        th.join(2);self.assertIsInstance(got[0],BusClosed);self.assertTrue(bus.closed)

    def test_stats_count_publishes_reads_and_command_classes(self):
        bus=SimBus(queue_wait_s=2)
        self.assertEqual(bus.stats()['schema'],'ars.bus-stats.v2')
        bus.publish({'generation':0,'step':1});bus.publish({'generation':0,'step':2},readback=False)
        bus.publish({'generation':0,'step':3})
        self.assertEqual(bus.wait_for_publish(after=1,timeout=0)[0],3)  # the reader skipped sequence 2
        self.assertEqual(bus.snapshot['step'],3)
        th,got=spawn(lambda:bus.call_as('control',lambda:5));queued(bus);bus.pump();th.join(2)
        self.assertEqual(got,[5])
        self.assertEqual(bus.call_as('query',lambda:6),6)  # owner thread: inline
        def boom():raise ValueError('expected')
        th,got=spawn(lambda:bus.call_as('edit',boom));queued(bus);bus.pump();th.join(2)
        self.assertIsInstance(got[0],ValueError)
        with self.assertRaises(ValueError):bus.call_as('nope',lambda:0)
        stats=bus.stats();state=stats['channels']['state'];classes=stats['commands']
        self.assertEqual((state['published'],state['readbacks'],state['reads'],state['coalesced']),(3,2,2,1))
        self.assertEqual(sum(state['read_age_us_log2']),2)
        self.assertEqual((classes['control']['queued'],classes['control']['serviced'],classes['control']['errors']),(1,1,0))
        self.assertEqual((sum(classes['control']['queue_us_log2']),sum(classes['control']['service_us_log2'])),(1,1))
        self.assertEqual((classes['query']['inline'],classes['query']['queued']),(1,0))
        self.assertEqual((classes['edit']['serviced'],classes['edit']['errors']),(1,1))
        bus.close()
        with self.assertRaises(BusClosed):bus.call(lambda:0)
        self.assertEqual(bus.stats()['commands']['legacy']['closed'],1)
        self.assertTrue(bus.stats()['closed'])

    def test_publish_takes_ownership_and_encodes_once_per_sequence(self):
        from ars.base.contracts.protocol.wire import encode_value
        bus=SimBus()
        sample={'generation':0,'step':1,'body_q':[[0.,0.,.5,0.,0.,0.,1.]],'name':'caf\u00e9'};bus.publish(sample)
        first=bus.encoded();second=bus.encoded();third=bus.encoded(after=0,timeout=0)
        self.assertEqual(first[0],1);self.assertEqual(first[1],encode_value(sample))
        self.assertIs(second[1],first[1]);self.assertIs(third[1],first[1])  # one encoding, shared by every reader
        bus.publish({'generation':0,'step':2})
        self.assertEqual(bus.encoded(after=1,timeout=0),(2,encode_value({'generation':0,'step':2})))
        self.assertIsNone(bus.encoded(after=2,timeout=0))
        state=bus.stats()['channels']['state']
        self.assertEqual((state['encodes'],state['encode_cache_hits'],state['encoded_bytes']),
                         (2,2,len(first[1])+len(encode_value({'generation':0,'step':2}))))
        bus.close()
        with self.assertRaises(BusClosed):bus.encoded(after=2,timeout=1)

    def test_freeze_check_finds_a_sample_changed_after_publish(self):
        bus=SimBus(freeze_check=True);value={'generation':0,'step':1,'items':[1]};bus.publish(value)
        bus.publish({'generation':0,'step':2})  # unchanged: passes
        changed={'generation':0,'step':3,'items':[1]};bus.publish(changed);changed['items'].append(2)
        with self.assertRaises(RuntimeError):bus.publish({'generation':0,'step':4})
        self.assertFalse(SimBus(freeze_check=False)._freeze_check)

    def test_stats_count_timeouts(self):
        bus=SimBus(queue_wait_s=.03);bus.pump()
        th,got=spawn(lambda:bus.call_as('control',lambda:0));th.join(2)
        self.assertEqual(got[0].outcome,'not_executed')
        self.assertEqual(bus.stats()['commands']['control']['queue_expired'],1)
        bus.close()

    def test_every_command_has_a_class(self):
        import ast
        from pathlib import Path
        import ars.base.contracts.protocol.commands as contract
        from ars.app.runtime.session.commands import COMMAND_CLASS,command_class
        names=set()
        for node in ast.walk(ast.parse(Path(contract.__file__).read_text(encoding='utf-8'))):
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Dict) and any(isinstance(t,ast.Name) and t.id=='fields' for t in node.targets):
                names|={k.value for k in node.value.keys}
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='update' and getattr(node.func.value,'id',None)=='fields':
                names|={k.arg for k in node.keywords}
        self.assertGreaterEqual(len(names),40)
        self.assertEqual(sorted(names-set(COMMAND_CLASS)),[])
        self.assertEqual(set(COMMAND_CLASS.values()),{'control','edit','lifecycle','query'})
        self.assertEqual((command_class('acquire'),command_class('scene'),command_class('command',{'name':'targets'})),
                         ('lifecycle','query','control'))


class CommandTests(unittest.TestCase):
    def test_schema_and_immutable_payload(self):
        raw=command('id');obj=Command.from_dict(raw);raw['payload']['count']=9
        self.assertEqual(obj.payload['count'],1)
        for change in ({'generation':True},{'request_id':'../escape'},{'name':[]},{'payload':{'count':0}},{'name':'SolutionGraph'}):
            with self.assertRaises(ValueError):Command.from_dict({**command('id'),**change})

    def test_partial_failure_is_cached_and_recording_retry_does_not_repeat(self):
        class Execution:
            generation=0;step_count=0
            def step(self,count):
                self.step_count+=1
                raise RuntimeError('partial physics failure')
        class Context:
            fail=True
            def identity(self):return {"run_id":"unit"}
            def write(self,name,value):
                if self.fail:raise OSError('disk unavailable')
        execution=Execution();context=Context();service=CommandService(execution,context)
        with self.assertRaises(OSError):service.execute(command('x'))
        context.fail=False;result=service.execute(command('x'))
        self.assertEqual(execution.step_count,1);self.assertEqual(result['status'],'FAILED_UNKNOWN')
        result['status']='corrupt'
        self.assertEqual(service.execute(command('x'))['status'],'FAILED_UNKNOWN')
        with self.assertRaises(ValueError):service.execute(command('x',payload={'count':2}))

    def test_request_case_distinction_on_windows_filesystems(self):
        class Execution:
            generation=0;step_count=0;sim_time=0.
        class Context:
            names=[]
            def identity(self):return {'run_id':'unit'}
            def write(self,name,value):self.names.append(name.casefold())
        context=Context();service=CommandService(Execution(),context)
        service.execute(command('A',name='status',payload={}))
        service.execute(command('a',name='status',payload={}))
        self.assertEqual(len(set(context.names)),2)


class DurableCheckpointReceipts(unittest.TestCase):
    def context(self):
        import os,tempfile
        from pathlib import Path
        from ars.base.records.artifacts import RunContext
        tmp=tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']);self.addCleanup(tmp.cleanup)
        return RunContext.create(task_id='receipt-test',candidate_commit='0'*40,root=Path(tmp.name),cache=Path(tmp.name)/'cache')

    def service(self,enabled=True):
        from ars.base.contracts.scene.geometry import Box
        from ars.base.contracts.scene.config import SceneConfig
        class Execution:
            generation=0;step_count=0;sim_time=0.
        e=Execution();e.checkpoints_enabled=enabled
        e.config=SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))
        return CommandService(e,self.context())

    def test_durable_retry_query_and_corruption_never_reexecute(self):
        import hashlib
        s=self.service();value=command('first','status',{});original=s.execute(value)
        self.assertIsInstance(s._receipts['first'][1],str)
        self.assertEqual(s.execute(value),original)
        queried=s.execute(command('query','result',{'request_id':'first'}))
        self.assertEqual(queried['data'],original)
        path=s.context.path/('command-'+hashlib.sha256(b'first').hexdigest()+'.json')
        path.write_bytes(path.read_bytes()+b' ');s.running=True
        with self.assertRaisesRegex(OSError,'digest mismatch'):s.execute(value)
        self.assertFalse(s.running);self.assertEqual(len(s._receipts),2)
        path.unlink()
        with self.assertRaises(FileNotFoundError):s.execute(value)
        self.assertEqual(s.recording_failures,[])

    def test_failed_recording_retries_only_persistence(self):
        from unittest.mock import patch
        from ars.base.records.artifacts import RunContext
        from ars.app.runtime.session.commands import CommandRecordingError
        s=self.service();value=command('once','status',{})
        with patch.object(RunContext,'write',side_effect=OSError('disk unavailable')):
            with self.assertRaises(CommandRecordingError):s.execute(value)
        self.assertEqual(len(s.recording_failures),1)
        s.execution.step_count=17
        result=s.execute(value)
        self.assertEqual(result['data']['step'],0)
        self.assertEqual(s.recording_failures,[])
        self.assertEqual(s.execute(value),result)

    def test_history_data_is_authoritative_and_off_cache_unchanged(self):
        for enabled in (False,True):
            s=self.service(enabled);s.history.begin('tx',0,{'kind':'rigid','body':'box'},'rigid_drag')
            value=command('end','interaction_end',{'transaction_id':'tx'});value['schema']='ars.command.v2'
            result=s.execute(value)
            self.assertEqual(result['status'],'APPLIED')
            self.assertEqual(result['data']['schema'],'ars.control-history.v1')
            self.assertEqual('history' in result,not enabled)
            self.assertEqual(isinstance(s._receipts['end'][1],dict),not enabled)
            self.assertEqual(s.execute(value),result)

    def test_compact_json_preserves_values(self):
        import json
        c=self.context();value={'text':'Checkpoints','items':[1,2,3]}
        pretty=c.write('pretty.json',value);compact=c.write('compact.json',value,compact=True)
        self.assertEqual(json.loads(compact.read_text(encoding='utf-8')),value)
        self.assertLess(compact.stat().st_size,pretty.stat().st_size)
        with self.assertRaises(FileExistsError):c.write('compact.json',{},compact=True)


class JointPositionContract(unittest.TestCase):
    def test_joint_positions_schema(self):
        ok=Command.from_dict(command('jp','joint_positions',{'instance':'arm','values':{'finger_joint1':.04}}))
        self.assertEqual(ok.payload['values'],{'finger_joint1':.04})
        for bad in ({'instance':'arm','values':{}},{'instance':'','values':{'j':0}},{'instance':'arm','values':{'j':'x'}},
                    {'instance':'arm','values':{'':0}},{'instance':'arm'},{'instance':'arm','values':{'j':0},'extra':1}):
            with self.assertRaises(ValueError):Command.from_dict(command('jp','joint_positions',bad))
        action=dict(name='joint_positions',payload={'instance':'arm','values':{'j':0.}})
        Command.from_dict(dict(schema='ars.command.v2',request_id='t',generation=0,name='interaction_begin',payload=dict(transaction_id='t',action=action)))

