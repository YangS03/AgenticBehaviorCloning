import unittest
from ars.base.contracts.protocol.commands import Command

class TcpCommands(unittest.TestCase):
    def command(self,payload):
        return Command.from_dict({'schema':'ars.command.v1','request_id':'tcp','generation':0,'name':'tcp_target','payload':payload})
    def test_full_pose(self):
        value={'instance':'arm','position':[.2,0,.4],'quaternion':[0,0,0,1]}
        self.assertEqual(self.command(value).payload,value)
    def test_invalid_pose(self):
        valid={'instance':'arm','position':[0,0,0],'quaternion':[0,0,0,1]}
        for change in [{'position':[0,0]},{'position':[float('nan'),0,0]},{'quaternion':[0,0,0,0]},{'quaternion':[0,0,0,2]},{'instance':''},{'quaternion':[True,0,0,0]}]:
            with self.subTest(change=change),self.assertRaises(ValueError):self.command({**valid,**change})
    def test_ik_max_residual(self):
        valid={'instance':'arm','position':[0,0,0],'quaternion':[0,0,0,1]}
        self.assertEqual(self.command({**valid,'ik':{'max_residual_m':.005}}).payload['ik'],{'max_residual_m':.005})
        for ik in [{},{'max_residual_m':0},{'max_residual_m':-1},{'max_residual_m':True},{'max_residual_m':'1'},{'tolerance':1}]:
            with self.subTest(ik=ik),self.assertRaises(ValueError):self.command({**valid,'ik':ik})
    def test_no_hidden_fields(self):
        with self.assertRaises(ValueError):self.command({'instance':'arm','position':[0,0,0],'quaternion':[0,0,0,1],'world_id':3})
