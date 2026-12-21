import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from ars.front.agent_terminal.tools.core import ArsTools, CALL_ACCESS, ToolError
from ars.front.agent_terminal.backend.tags import FULL

class BaseStateTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_reads_only_own_planar_odometry(self):
        tools = object.__new__(ArsTools)
        axes = dict(ars_base_x=0, ars_base_y=1, ars_base_yaw=2)
        world = dict(x=51., y=-43., yaw_deg=30.)
        row = dict(instance="pilot", base_mode="dynamic_planar", base_pose=world, base_twist={},
                   coordinates=axes, dofs=axes)
        tools.bridge = SimpleNamespace(state=AsyncMock(return_value=dict(model_robots=[row], joint_q=[.3, .1, 0.],
                                       joint_qd=[.2, 0., 0.])), manifest=lambda:dict(robots=[dict(instance="pilot")]))
        self.assertEqual((await tools.ars_base_state("pilot"))["pose"], world)
        token = CALL_ACCESS.set(FULL._replace(tier=3, policy={"robot":"pilot"}))
        try:
            state = await tools.ars_base_state()
            self.assertEqual(state["pose"], dict(x=.3, y=.1, yaw_deg=0.))
            self.assertEqual(state["twist"]["vx_m_s"], .2)
            with self.assertRaises(ToolError):
                await tools.ars_base_state("other")
        finally:
            CALL_ACCESS.reset(token)

    async def test_policy_move_uses_odometry_and_redacts_scene_contact(self):
        tools = object.__new__(ArsTools)
        odom = dict(x=.2, y=0., yaw_deg=0.)
        row = dict(instance='pilot',base_mode='physics',base_pose=dict(x=90.,y=40.,yaw_deg=0.),
                   base_odometry=odom,odometry_twist={})
        tools.bridge = SimpleNamespace(state=AsyncMock(return_value=dict(model_robots=[row])),
                                       manifest=lambda:dict(robots=[dict(instance='pilot')]))
        tools._send = AsyncMock(return_value=dict(data=dict(status='blocked',pose=row['base_pose'],
                                     error={'pos_m':10.}, path_m=12., duration_s=4., peak={'lin_m_s':3.},
                                     reason='planned sweep', sample_range=[0,40],
                                     contacts=[dict(a='pilot/deck',b='wall',depth_m=.001,t_s=.25)])))
        token = CALL_ACCESS.set(FULL._replace(tier=3,policy={'robot':'pilot'}))
        try:
            for arguments in (dict(frame='world'), dict(frame='base', robot='neighbour')):
                with self.assertRaises(ToolError):
                    await tools.ars_base_move(odom,**arguments)
            result = await tools.ars_base_move(odom,frame='base')
            from ars.front.agent_terminal.backend import tags
            policy_access = tags.access(3)
            self.assertEqual(tools.shaped('ars_base_move', result, policy_access), {'pose': odom, 'status': 'blocked', 'reason': 'planned sweep'})
            self.assertEqual(tools.shaped('ars_base_move', tools._send.return_value['data'], policy_access),
                             {'status': 'blocked', 'reason': 'planned sweep'})
        finally:
            CALL_ACCESS.reset(token)
