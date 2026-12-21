"""Host capability restrictions preserve native configuration and reader contracts."""
import json,unittest
from dataclasses import replace
from pathlib import Path
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.solver import HostConfig, OneWayConfig
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.protocol.commands import Command


class HostTests(unittest.TestCase):
    def config(self):
        path=Path(__file__).parents[1]/'fixtures/cloth.json'
        c=SceneConfig.from_dict(json.loads(path.read_text(encoding='utf-8')))
        return replace(c,solver='mujoco',bodies=(Box('plate',(0,0,1),(.1,.1,.01)),),host=HostConfig())

    def test_supported_and_incompatible(self):
        c=self.config()
        self.assertEqual(c,SceneConfig.from_dict(json.loads(json.dumps(c.to_dict()))))
        for changes in ({'bodies':()},{'solver':'vbd'},{'cloths':()},{'one_way':OneWayConfig()}):
            with self.assertRaises(ValueError):replace(c,**changes)
        native=replace(c,host=None,solver='vbd',bodies=())
        self.assertNotIn('host',native.to_dict())

    def test_invalid_host_options(self):
        for values in ({'substeps':True},{'substeps':0},{'threads':0},{'alpha':1.1},{'dv_max':-1},{'feedback':'on'},{'poisson':.5},{'stress_free':'curved'}):
            with self.assertRaises(ValueError):HostConfig(**values)

    def test_body_local_ride_payload(self):
        command=dict(schema='ars.command.v1',request_id='r',generation=0,name='ride_particles',payload=dict(entity='cloth',set='grip',body='plate',local=[[.01,0,0]]))
        self.assertEqual(Command.from_dict(command).payload,command['payload'])
        command['payload']['local']=[[float('nan'),0,0]]
        with self.assertRaises(ValueError):Command.from_dict(command)
