import os,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
from ars.base.records.artifacts import RunContext
from ars.base.contracts.protocol.commands import Command
from ars.app.runtime.session.commands import CommandService

class Execution:
    generation=0;step_count=0;sim_time=0.
    config=type('Config',(),{'control_hz':50.})()
    def step(self,count):self.step_count+=count;self.sim_time=self.step_count/50.
    def reset(self):self.generation+=1;self.step_count=0;self.sim_time=0.
    def snapshot(self):return {'schema':'ars.rigid-state.v1','world_id':0,'generation':self.generation,'step':self.step_count,'time_s':self.sim_time,'config_sha256':'a'*64,'body_names':['fixture'],'body_q':[[0,0,1,0,0,0,1]],'body_qd':[[0,0,0,0,0,0]]}

def command(name,payload=None,rid=None,generation=0):
    return {'schema':'ars.command.v1','name':name,'payload':payload or {},'request_id':rid or name,'generation':generation}

class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP'])
        self.context=RunContext.create(task_id='ui-02-unit',candidate_commit='a'*40,root=Path(self.temp.name)/'data',cache=Path(self.temp.name)/'cache')
        self.execution=Execution();self.service=CommandService(self.execution,self.context,realtime=True)
    def tearDown(self):self.temp.cleanup()
    def test_rate_pause_reset_and_idempotency(self):
        with patch('ars.app.runtime.session.commands.time.perf_counter',return_value=100.):
            play=self.service.execute(command('play',{'speed':2}))
            self.assertTrue(self.service.tick(100.))
            self.assertFalse(self.service.tick(100.005))
            self.assertEqual(self.service.execute(command('step',{'count':9}))['status'],'REJECTED')
            self.assertEqual(self.execution.step_count,1)
            self.assertEqual(self.service.execute(command('play',{'speed':2})),play)
            self.service.execute(command('pause'));self.assertFalse(self.service.tick(1000.))
            self.service.execute(command('reset'));self.assertEqual(self.execution.generation,1)
            self.assertEqual(self.service.execute(command('play',{'speed':1},rid='stale'))['status'],'REJECTED')
    def test_fixed_schedule_repays_short_backlog_and_drops_long_one(self):
        with patch('ars.app.runtime.session.commands.time.perf_counter',return_value=10.):
            self.service.execute(command('play',{'speed':1}))
        period=1/50.
        self.assertTrue(self.service.tick(10.+2.5*period))     # steps due at 0, 1 and 2 periods
        self.assertEqual(self.execution.step_count,3)
        self.assertAlmostEqual(self.service.next_tick,10.+3*period)
        self.assertFalse(self.service.tick(10.+2.9*period))
        late=self.service.next_tick+(self.service.MAX_STEPS_PER_TICK+.5)*period   # backlog over the bound
        self.assertTrue(self.service.tick(late))
        self.assertEqual(self.execution.step_count,4)          # dropped: re-anchored, one step
        self.assertAlmostEqual(self.service.next_tick,late+period)
        self.service.execute(command('pause'));self.assertIsNone(self.service.next_tick)
    def test_coarse_wakeups_keep_the_step_rate(self):
        # A loop woken only every 15.625 ms (the default Windows timer) still runs 50 steps/s at 50 Hz.
        with patch('ars.app.runtime.session.commands.time.perf_counter',return_value=0.):
            self.service.execute(command('play',{'speed':1}))
        now=0.
        while now<1.:
            self.service.tick(now);now+=.015625
        self.assertEqual(self.execution.step_count,50)
    def test_offline_service_rejects_unpumped_play(self):
        service=CommandService(self.execution,self.context)
        self.assertEqual(service.execute(command('play',{'speed':1}))['status'],'REJECTED')
        self.assertFalse(service.running)
    def test_schema_rejects_bad_speed(self):
        for speed in (0,5,True,float('nan'),'fast'):
            with self.assertRaises(ValueError):Command.from_dict(command('play',{'speed':speed}))
    def test_receipt_reserve_pauses_without_extra_physics(self):
        self.service.capacity=17
        self.service.execute(command('play',{'speed':1}))
        self.assertTrue(self.service.tick(1e12))
        self.assertFalse(self.service.running);self.assertEqual(self.execution.step_count,0)
        self.assertIn('capacity',self.service.pause_reason)
    def test_cross_thread_tick_rejected(self):
        errors=[]
        def other():
            try:self.service.tick()
            except RuntimeError as exc:errors.append(str(exc))
        t=threading.Thread(target=other);t.start();t.join(2)
        self.assertEqual(len(errors),1)
    def test_record_failure_stops_scheduling(self):
        self.service.execute(command('play',{'speed':1}))
        with patch.object(type(self.context),'write',side_effect=OSError('disk unavailable')):
            self.service.tick(1e12)
        self.assertFalse(self.service.running);self.assertEqual(self.execution.step_count,1)
        self.assertTrue(self.service.recording_failures)
