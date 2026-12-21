"""TaskEnv status, action dispatch and headless policy access."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ars.base.contracts.agent import tags
from ars.env import EnvConfig, TaskEnv
from ars.front.agent_terminal.session.headless import TaskTools
from ars.front.agent_terminal.tools.core import ArsTools


class TaskEnvContract(unittest.TestCase):
    def test_action_and_budget(self):
        env = TaskEnv.__new__(TaskEnv)
        env.access = tags.access('privileged')
        env.seed = 0
        env.task = SimpleNamespace(instructions=['reach'],scene=SimpleNamespace(model_robots=[]))
        env._trial = Mock(side_effect=[
            dict(verdict=None,step=2,leaves=[],usage={}),
            dict(verdict=dict(state='budget',reason='budget:sim_steps'),step=3,leaves=[],usage=dict(sim_steps=3))])
        env._sample = Mock(return_value=dict(step=3,time_s=.03,run_health={}))
        env._command = Mock(return_value=dict(status='APPLIED',request_id='move'))
        payload = dict(instance='arm',values={'grip':.02})
        result = env.step(dict(name='actuators',payload=payload))
        env._command.assert_called_once_with('actuators',payload)
        self.assertEqual((result.reward,result.terminated,result.truncated),(0.,False,True))
        self.assertEqual(result.info['step'],result.eval.step)

    def test_headless_policy(self):
        from ars.base.contracts.agent.policy import check
        access=tags.access('policy','student')._replace(policy=check(dict(schema='ars.agent-policy.v1',robot='arm')))
        env=TaskEnv.__new__(TaskEnv)
        env.config=EnvConfig(tier='policy')
        env.access=access
        env._trial=Mock(return_value=dict(verdict=None,step=7,usage={},leaves=[dict(label='goal',value=5)]))
        tools=TaskTools(env,None)
        self.assertEqual(tools.catalogue(access)[:-1],ArsTools.catalogue(access))
        self.assertEqual(env.evaluate().leaves,[])
        text,failed=asyncio.run(tools.call('ars_eval_status',{},access))
        self.assertFalse(failed)
        self.assertNotIn('goal',text)
