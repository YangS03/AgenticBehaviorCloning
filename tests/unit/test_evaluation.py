import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from ars.base.tasks.definition import Goal,load_task
from ars.base.tasks.goals import GoalEvaluator,Verdict,finish
from ars.app.evaluation.actions import make_provider

FIXTURES=Path(__file__).resolve().parents[1]/'fixtures'


class Evaluation(unittest.TestCase):
    def test_explicit_tasks_seed_and_missing_dependencies(self):
        task=load_task(FIXTURES/'reach-task.json')
        self.assertEqual(task.episode(3),dataclasses.replace(task,seed=20).episode(0)|{'episode_id':3})
        with self.assertRaises(ValueError):task.episode(-1)
        raw=json.loads((FIXTURES/'reach-task.json').read_text())
        raw['scene']=str(FIXTURES/'joints.json');raw['scene_sha256']='0'*64
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as d:
            path=Path(d)/'bad.json';path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,'hash'):load_task(path)
            raw['graphs']={'gt':'graphs/gt'};path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,'OUT_OF_SCOPE'):load_task(path)
        self.assertEqual(load_task(FIXTURES/'reach-task.json'),task)

    def test_goals_semantics_and_reset(self):
        leaf={'kind':'body_axis','subject':'x','index':2,'lower':1.,'upper':2.}
        once=GoalEvaluator(Goal.parse({'kind':'once','of':[leaf]}))
        def snap(z,t):return {'time_s':t,'body_names':['x'],'body_q':[[0,0,z,0,0,0,1]]}
        self.assertFalse(once(snap(0,0)).success)
        self.assertTrue(once(snap(1,1)).success)
        result=once(snap(0,2));self.assertTrue(result.success);self.assertEqual(result.reward,0)
        once.reset();self.assertFalse(once(snap(0,0)).success)
        held=GoalEvaluator(Goal.parse({'kind':'hold_for','seconds':.5,'of':[leaf]}))
        self.assertFalse(held(snap(1,0)).success);self.assertTrue(held(snap(1,.5)).success)
        self.assertFalse(held(snap(0,.6)).success);self.assertFalse(held(snap(1,1)).success)
        always=GoalEvaluator(Goal.parse({'kind':'always','of':[leaf]}))
        self.assertTrue(always(snap(1,0)).success);self.assertTrue(always(snap(2,.1)).success)
        result=always(snap(0,.2));self.assertFalse(result.success);self.assertEqual(result.reward,0)
        result=always(snap(1,.3));self.assertFalse(result.success);self.assertTrue(result.metrics['goal.broken'])
        self.assertTrue(result.metrics['goal.holding_now'])
        always.reset();self.assertTrue(always(snap(1,0)).success)
        self.assertEqual(Goal.parse({'kind':'always','of':[leaf]}).to_dict(),{'kind':'always','of':[{**leaf}]})
        with self.assertRaises(ValueError):Goal.parse({'kind':'always','of':[leaf,leaf]})
        both=GoalEvaluator(Goal.parse({'kind':'all','of':[leaf,{**leaf,'lower':3,'upper':4}]}))
        self.assertEqual(both(snap(1,0)).reward,.5)
        for bad in ({'kind':'all','of':[]},{**leaf,'lower':float('nan')},{**leaf,'index':True},{'kind':'graph'}):
            with self.assertRaises(ValueError):Goal.parse(bad)

    def test_provider_must_be_explicit(self):
        task=load_task(FIXTURES/'reach-task.json')
        for spec in ({},{'kind':'SolutionGraph'},{'kind':'constant','targets':{'missing':[0]}},{'kind':'constant','targets':{'tool_blue':[10]}},{'kind':'idle','targets':{'tool_blue':[0]}}):
            with self.assertRaises(ValueError):make_provider(spec,task.scene)
        self.assertEqual(make_provider({'kind':'idle'},task.scene).act({}).commands,())

    def test_termination_success_authority(self):
        for diverged,request,success,expected in ((True,'done',True,'diverged'),(False,'done',False,'policy_request'),(False,'done',True,'policy_request'),(False,'',True,'success'),(False,'',False,'truncated')):
            term,trunc,info=finish(Verdict(success,1.),diverged=diverged,request=request,step=10,limit=10,terminate_on_success=True)
            self.assertEqual(info['close_kind'],expected);self.assertTrue(trunc)
            self.assertEqual(info['success'],success and not diverged)
        self.assertEqual(finish(Verdict(True,1.),diverged=False,request='',step=1,limit=2,terminate_on_success=False)[2].get('close_kind'),None)

    def test_import_and_task_parse_without_physics(self):
        code="import sys; from ars.base.tasks.definition import load_task; from ars.app.evaluation.actions import make_provider; from ars.base.tasks.goals import GoalEvaluator; t=load_task(sys.argv[1]); assert not any(n in sys.modules for n in ('warp','newton','numpy'))"
        result=subprocess.run([sys.executable,'-I','-B','-c',code,str(FIXTURES/'reach-task.json')],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_world_state_format_rejects_wrong_world(self):
        from ars.base.records.state import validate_state
        state={'schema':'ars.world-state.v3','world_id':1,'world_count':2,'generation':1,'step':0,'time_s':0.,'config_sha256':'0'*64,'body_names':['a'],'body_q':[[0,0,1,0,0,0,1]],'body_qd':[[0]*6],'joint_q':[0.], 'joint_qd':[0.], 'effectors':[]}
        validate_state(state)
        for key,value in (('world_id',2),('world_count',True),('world_count',0)):
            with self.assertRaises(ValueError):validate_state({**state,key:value})
