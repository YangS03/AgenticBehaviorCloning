import unittest
from copy import deepcopy
from ars.app.runtime.session.history import ControlHistory
from ars.app.runtime.session.commands import CommandService


class Context:
    def identity(self): return {'run_id':'history-test'}
    def write(self, name, value): pass


class Execution:
    robots=property(lambda self:self)  # Execution.robots (RobotControls): this fake serves the robot commands itself
    generation=0
    step_count=17
    sim_time=.34
    def actuator_effort_limits(self, instance): return {}

    def __init__(self):
        self.values={'arm':.1,'grip':.2,'other':.3}
    def snapshot(self):
        return dict(schema='ars.robot-state.v6', generation=self.generation,step=self.step_count,
                    model_robots=[dict(instance='different-robot',inputs=deepcopy(self.values))])
    def set_actuator_controls(self, instance, values, **kw):
        if any(abs(v)>1 for v in values.values()): raise ValueError('range')
        self.values.update(values)
    def set_joint_positions(self, instance, values, **kw):
        if any(abs(v)>1 for v in values.values()): raise ValueError('joint position outside limits')
        self.joints=dict(values);return dict(values)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.execution=Execution();self.service=CommandService(self.execution,Context());self.n=0
        # Frame serialization is tested by the existing runtime tests; isolate history here.
        import unittest.mock
        patch=unittest.mock.patch('ars.base.records.frames.write_frame',return_value={})
        patch.start();self.addCleanup(patch.stop)
    def send(self,name,payload={},rid=None):
        self.n+=1
        return self.service.execute(dict(schema='ars.command.v1',request_id=rid or str(self.n),generation=0,name=name,payload=payload))
    def action(self, values): return dict(name='actuators',payload=dict(instance='different-robot',values=values))
    def begin(self, id='gesture'): return self.send('interaction_begin',dict(transaction_id=id,action=self.action({'arm':.1})))
    def update(self,seq,value,id='gesture'):return self.send('interaction_update',dict(transaction_id=id,sequence=seq,action=self.action({'arm':value})))
    def travel(self,name,rid=None):return self.send(name,dict(expected_version=self.service.history.version),rid)

    def test_hundred_inputs_single_node_and_exact_redo(self):
        self.begin()
        for n in range(100):self.assertEqual(self.update(n,n/100)['status'],'APPLIED')
        self.send('interaction_end',dict(transaction_id='gesture'))
        self.assertEqual(len(self.service.history.path),1)
        self.service.running=True
        self.assertEqual(self.travel('undo')['status'],'APPLIED')
        self.assertEqual(self.execution.values,dict(arm=.1,grip=.2,other=.3))
        self.assertTrue(self.service.running);self.assertEqual(self.execution.step_count,17)
        self.travel('redo');self.assertEqual(self.execution.values['arm'],.99)

    def test_tcp_side_effect_and_unrelated_channels(self):
        goal={'pose':[1,2,3,0,0,0,1], 'inputs':{'arm':.1}}
        self.service._tcp_goals['different-robot']=deepcopy(goal)
        self.send('actuators',self.action({'grip':.7})['payload'])
        self.assertNotIn('different-robot',self.service._tcp_goals)
        self.execution.values['other']=.9
        self.travel('undo')
        self.assertEqual(self.service._tcp_goals['different-robot'],goal)
        self.assertEqual(self.execution.values['other'],.9)
        self.travel('redo');self.assertNotIn('different-robot',self.service._tcp_goals)

    def test_failed_input_retains_last_success_and_stale_sequence(self):
        self.begin();self.update(2,.4)
        self.assertEqual(self.update(1,.5)['status'],'REJECTED')
        self.assertEqual(self.update(3,9)['status'],'REJECTED')
        self.assertEqual(self.service.history.records[-1]['status'],'INTERRUPTED')
        self.travel('undo');self.assertEqual(self.execution.values['arm'],.1)
        self.travel('redo');self.assertEqual(self.execution.values['arm'],.4)

    def test_interrupted_cleanup_is_idempotent_and_segment_scoped(self):
        self.begin();self.update(1,.4);self.update(2,9)
        previous=self.service.history.snapshot()
        for name in ('interaction_end','interaction_abort'):
            self.assertEqual(self.send(name,dict(transaction_id='gesture'))['status'],'APPLIED')
            self.assertEqual(self.service.history.snapshot(),previous)
        self.assertEqual(self.send('interaction_abort',dict(transaction_id='unknown'))['status'],'REJECTED')
        self.begin('next')
        self.send('interaction_abort',dict(transaction_id='gesture'))
        self.assertEqual(self.service.history.active['id'],'next')
        self.service.history.boundary('reset')
        self.assertEqual(self.send('interaction_abort',dict(transaction_id='gesture'))['status'],'REJECTED')

    def test_reset_keeps_the_history_unless_asked_to_clear_it(self):
        self.execution.reset=lambda:None
        self.send('actuators',self.action({'arm':.5})['payload']);self.send('actuators',self.action({'arm':.7})['payload'])
        self.assertEqual(self.send('reset')['status'],'APPLIED')
        self.assertEqual(len(self.service.history.snapshot()['records']),2)
        version=self.service.history.version
        self.assertEqual(self.send('reset',dict(history='clear'))['status'],'APPLIED')  # the trial reset: a new worker's history
        h=self.service.history.snapshot()
        self.assertEqual((h['records'],h['path'],h['can_undo'],h['can_redo']),([],[],False,False))
        self.assertGreater(self.service.history.version,version)
        with self.assertRaises(ValueError):self.send('reset',dict(history='keep'))

    def test_duplicate_undo_and_new_branch(self):
        self.send('actuators',self.action({'arm':.5})['payload'])
        self.send('actuators',self.action({'arm':.7})['payload'])
        payload=dict(expected_version=self.service.history.version)
        first=self.send('undo',payload,'same-undo');again=self.send('undo',payload,'same-undo')
        self.assertEqual(first,again);self.assertEqual(self.execution.values['arm'],.5)
        self.send('actuators',self.action({'arm':.8})['payload'])
        h=self.service.history.snapshot()
        self.assertFalse(h['can_redo']);self.assertEqual(len(h['records']),3);self.assertEqual(len(h['path']),2)

    def test_noop_interrupt_boundary_and_capacity(self):
        self.begin();self.update(1,.1);self.send('interaction_end',dict(transaction_id='gesture'))
        self.assertEqual(self.service.history.path,[])
        self.service.history.capacity=2
        for n in range(3):self.send('actuators',self.action({'arm':.2+n/10})['payload'])
        self.assertEqual(len(self.service.history.records),2)
        self.begin('disconnect');self.update(1,.9,'disconnect');self.service.history.interrupt()
        self.assertEqual(self.service.history.records[-1]['status'],'INTERRUPTED')
        self.service.history.boundary('release')
        self.assertEqual(self.travel('undo')['status'],'REJECTED')

    def test_restore_failure_keeps_cursor_and_values(self):
        self.send('actuators',self.action({'arm':.5})['payload'])
        version=self.service.history.version;cursor=self.service.history.cursor
        original=self.execution.robots.set_actuator_controls
        def reject_old(instance, values, **kw):
            if values.get('arm')==.1:raise ValueError('restore rejected')
            return original(instance,values,**kw)
        self.execution.robots.set_actuator_controls=reject_old
        self.assertEqual(self.travel('undo')['status'],'REJECTED')
        self.assertEqual((self.service.history.version,self.service.history.cursor),(version,cursor))
        self.assertEqual(self.execution.values['arm'],.5)

    def test_pause_closes_partial_gesture_without_new_segment(self):
        self.begin();self.update(1,.4)
        segment=self.service.history.segment
        self.send('pause')
        self.assertIsNone(self.service.history.active)
        self.assertEqual(self.service.history.segment,segment)
        self.travel('undo');self.assertEqual(self.execution.values['arm'],.1)

    def test_retention_300_and_serializable_fields(self):
        import json
        for index in range(302):
            self.send('actuators',self.action({'arm':.2 if index%2 else .3})['payload'])
        state=json.loads(json.dumps(self.service.history.snapshot()))
        self.assertEqual(len(state['records']),300)
        self.assertEqual(state['cursor'],300)
        self.assertEqual(state['records'][-1]['fields'],['values.arm'])
        for _ in range(300):self.travel('undo')
        self.assertFalse(self.service.history.snapshot()['can_undo'])
        self.assertEqual(self.travel('undo')['status'],'REJECTED')

    def test_target_mismatch_and_stale_generation_do_not_write(self):
        self.begin()
        wrong=dict(transaction_id='gesture',sequence=1,action=dict(name='targets',payload=dict(effector_id='other',values=[1])))
        self.assertEqual(self.send('interaction_update',wrong)['status'],'REJECTED')
        self.execution.generation=1
        self.assertEqual(self.update(2,.4)['status'],'REJECTED')
        self.assertEqual(self.execution.values['arm'],.1)

    def test_joint_positions_are_a_state_write_boundary(self):
        # A physical state write has no control-history inverse: it applies once, ends the undo path and
        # leaves actuator inputs alone; it cannot be wrapped in a transaction without checkpoints.
        self.send('actuators',self.action({'arm':.5})['payload'])
        self.assertTrue(self.service.history.snapshot()['can_undo'])
        result=self.send('joint_positions',dict(instance='different-robot',values={'finger':.04}))
        self.assertEqual(result['status'],'APPLIED');self.assertEqual(result['data'],{'finger':.04})
        self.assertEqual(self.execution.joints,{'finger':.04});self.assertEqual(self.execution.values['arm'],.5)
        self.assertFalse(self.service.history.snapshot()['can_undo'])
        self.assertEqual(self.send('joint_positions',dict(instance='different-robot',values={'finger':3}))['status'],'REJECTED')
        wrapped=self.send('interaction_begin',dict(transaction_id='jp',action=dict(name='joint_positions',payload=dict(instance='different-robot',values={'finger':0}))))
        self.assertEqual(wrapped['status'],'REJECTED');self.assertIn('require checkpoints',wrapped['error'])

if __name__=='__main__': unittest.main()
