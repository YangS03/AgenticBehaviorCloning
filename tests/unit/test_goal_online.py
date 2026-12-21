import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from ars.base.tasks.definition import Budgets, Goal, load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.app.evaluation.online import OnlineEvaluator

FIXTURES=Path(__file__).resolve().parents[1]/'fixtures'


def recorded():
    return dict(worker_session_id='worker-recorded',generation=7,step=12,time_s=.6,
                body_names=['assembly/assembly/worldbody/base','assembly/assembly/worldbody/base/lid',
                            'assembly/assembly/worldbody/base/drawer','free'],
                body_q=[[1,2,0,0,0,math.sqrt(.5),math.sqrt(.5)],
                        [1,2,1,0,0,0,1],[1,3,0,0,0,0,1],[1,3,1,0,0,math.sqrt(.5),math.sqrt(.5)]],
                joint_q=[.8,.25,1,3,1,0,0,0,1],
                articulations={'schema':'ars.articulation.v1','entities':[
                    {'entity_id':'assembly','joints':[
                        {'label':'assembly/assembly/worldbody/base/lid/twist','type':'REVOLUTE','q_start':0},
                        {'label':'assembly/assembly/worldbody/base/drawer/slide','type':'PRISMATIC','q_start':1}]},
                    {'entity_id':'free','joints':[{'label':'free/base','type':'FREE','q_start':2}]}]})


class GoalOnline(unittest.TestCase):
    def test_new_leaves(self):
        state=recorded()
        leaves=[
            dict(kind='object_joint',subject='assembly/twist',lower=.7,upper=.9),
            dict(kind='object_joint',subject='assembly/slide',lower=.2,upper=.3),
            dict(kind='object_link_axis',subject='assembly/drawer',index=1,lower=2.9,upper=3.1),
            dict(kind='object_link_axis',subject='free',frame='assembly/base',index=0,lower=.9,upper=1.1),
            dict(kind='object_link_axis',subject='free',frame='assembly/base',axis=0,index=0,lower=.99,upper=1.01),
            dict(kind='relative_pose',subject='free',frame='assembly/base',position=[1,0,1],
                 quaternion=[0,0,0,1],position_tolerance=.01,angle_tolerance=.01)]
        scene=SimpleNamespace(bodies=[SimpleNamespace(name='free')],objects=[SimpleNamespace(name='assembly')],model_robots=[SimpleNamespace(name='arm')],robots=[])
        for raw in leaves:
            with self.subTest(kind=raw['kind'],subject=raw['subject'],axis=raw.get('axis')):
                goal=Goal.parse(raw);goal.bind(scene)
                self.assertEqual(Goal.parse(goal.to_dict()),goal)
                self.assertTrue(GoalEvaluator(goal)(state).success)
                bad=copy.deepcopy(state)
                bad['joint_q'][:2]=[0,0]
                bad['body_q'][2][1]=0
                bad['body_q'][3]=[4,5,6,0,0,0,1]
                self.assertFalse(GoalEvaluator(goal)(bad).success)
        # Imported robot links are goal bodies and frames (reach/grasp goals); unknown instances are not.
        for raw in (dict(kind='body_axis',subject='arm/link7',index=2,lower=.1,upper=1.),
                    dict(kind='relative_pose',subject='free',frame='arm/hand',position=[0,0,.1],quaternion=[0,0,0,1],position_tolerance=.01,angle_tolerance=.1)):
            Goal.parse(raw).bind(scene)
        for raw in (dict(kind='body_axis',subject='ghost/link7',index=2,lower=.1,upper=1.),dict(kind='body_axis',subject='arm',index=2,lower=.1,upper=1.)):
            with self.assertRaisesRegex(ValueError,'unknown goal body'):Goal.parse(raw).bind(scene)
        # recon5 g1: object names as subjects and frames. One readable TaskError names every leaf, the rule and the
        # scene's names; load_task raises it and the driver returns it to the agent.
        from ars.base.tasks.definition import GOAL_REFERENCE_FORMS,GoalReferenceError,TaskError
        g1=dict(kind='all',of=[dict(kind='body_axis',subject='assembly',index=2,lower=.1,upper=1.),
            dict(kind='object_link_axis',subject='assembly',frame='free',index=2,lower=.1,upper=1.),
            dict(kind='object_link_axis',subject='free',frame='arm',index=2,lower=.1,upper=1.),
            dict(kind='object_joint',subject='assembly',lower=0,upper=1)])
        with self.assertRaises(GoalReferenceError) as caught:Goal.parse(g1).bind(scene)
        self.assertIsInstance(caught.exception,TaskError)
        message=str(caught.exception)
        for text in ("unknown goal body 'assembly' at goal.of[0].subject, goal.of[1].subject: 'assembly' is an instance, "
                     "not a link; name one of its links as 'assembly/<link>'",
                     "unknown goal body 'arm' at goal.of[2].frame","unknown goal object joint 'assembly' at goal.of[3].subject",
                     GOAL_REFERENCE_FORMS['body'],GOAL_REFERENCE_FORMS['object joint'],
                     "scene bodies ['free'], objects ['assembly'], robots ['arm']"):
            self.assertIn(text,message)
        self.assertEqual(message.count('unknown goal'),3)
        with self.assertRaisesRegex(ValueError,'hinge or slide'):
            GoalEvaluator(Goal.parse(dict(kind='object_joint',subject='free/base',lower=0,upper=2)))(state)
        both=Goal.parse(dict(kind='all',of=[dict(kind='once',of=[leaves[0]]),dict(kind='hold_for',seconds=.2,of=[leaves[1]])]))
        evaluator=GoalEvaluator(both)
        self.assertFalse(evaluator(state).success)
        self.assertTrue(evaluator({**state,'time_s':.9}).success)

    def test_task_v2_round_trip_and_v1(self):
        v1=load_task(FIXTURES/'reach-task.json')
        self.assertEqual(v1.schema,'ars.task.v1')
        raw=v1.to_dict()
        raw.update(schema='ars.task.v2',text='Move both arms to the target.',plan_id='a'*64,scene_file_id='b'*64,
                   roles=[dict(role='teacher',tier=2),dict(role='student',tier=3,policy_sha='c'*64)],
                   budgets=dict(sim_steps=100,wall_s=60,tokens=1000,teacher_messages=50,teacher_characters=5000,policy_writes=10,turns=100))
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as directory:
            path=Path(directory)/'task.json';path.write_text(json.dumps(raw))
            first=load_task(path);path.write_text(json.dumps(first.to_dict()))
            second=load_task(path)
            self.assertEqual(first.to_dict(),second.to_dict())
            self.assertEqual(first.goal,second.goal)
            self.assertEqual(first.episode(0),v1.episode(0))
            raw['budgets']['tokens']=Budgets().tokens+1;path.write_text(json.dumps(raw))
            self.assertEqual(load_task(path).budgets.tokens,Budgets().tokens+1)  # a task sets its limits, up or down

    def test_recorded_online_verdict(self):
        state=json.loads(json.dumps(recorded()))
        goal=Goal.parse(dict(kind='object_joint',subject='assembly/twist',lower=.7,upper=.9))
        evaluator=OnlineEvaluator(goal,articulations=state.pop('articulations'))
        failed={**state,'joint_q':[0]*9}
        self.assertEqual(evaluator(failed),dict(done=False,success=False,reason='',coord=dict(worker_session_id='worker-recorded',generation=7,step=12)))
        verdict=evaluator(state)
        self.assertEqual(verdict,dict(done=True,success=True,reason='success',coord=dict(worker_session_id='worker-recorded',generation=7,step=12)))
        self.assertEqual(evaluator({**state,'step':13}),verdict)
        evaluator.reset()
        self.assertEqual(evaluator(failed,usage={'tokens':{'student-session':Budgets().tokens}})['reason'],'budget:tokens')
        for field in ('sim_steps','wall_s','teacher_messages','teacher_characters','policy_writes','turns'):
            evaluator.reset()
            value=getattr(Budgets(),field)
            usage={field:{'teacher-session':value} if field=='turns' else value}
            self.assertEqual(evaluator(failed,usage=usage)['reason'],'budget:'+field)
