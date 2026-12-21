"""Combined publication validates both physical domains without importing engines."""
from copy import deepcopy
import unittest
from ars.base.records.state import validate_state
from ars.base.contracts.scene.solver import HostConfig


class RobotParticleState(unittest.TestCase):
    def state(self):
        return dict(schema='ars.robot-particle-state.v1',world_id=0,generation=0,step=0,time_s=0.,
                    config_sha256='a'*64,body_names=['arm'],body_q=[[0,0,0,0,0,0,1]],body_qd=[[0]*6],
                    solver='mujoco',joint_q=[0.],joint_qd=[0.],
                    model_robots=[dict(instance='arm',model_sha256='b'*64,source_revision='c'*40,
                                       coordinates={'joint':0},dofs={'joint':0},actuators={'servo':0},inputs={'servo':0.},
                                       control_semantics={})],
                    particle_q=[[0,0,1]],particle_qd=[[0,0,0]],particle_spans=[dict(name='soft',start=0,end=1)])

    def test_combined_state(self):
        self.assertEqual(validate_state(self.state()),self.state())
        self.assertEqual(validate_state({**self.state(), 'run_health': {'step': 0}})['run_health'], {'step': 0})

    def test_each_domain_is_required(self):
        for key in ('joint_q','joint_qd','model_robots','particle_q','particle_qd','particle_spans'):
            with self.subTest(key=key):
                state=self.state();state.pop(key)
                with self.assertRaises(ValueError):validate_state(state)

    def test_each_domain_is_validated(self):
        mutations=[{'joint_q':[float('nan')]},{'particle_q':[[0,0,float('inf')]]},
                   {'particle_spans':[dict(name='soft',start=1,end=2)]},
                   {'world_id':1},{'world_count':2},{'solver':'vbd'}]
        for change in mutations:
            with self.subTest(change=change),self.assertRaises(ValueError):validate_state({**self.state(),**change})

    def test_legacy_robot_and_particle_still_read(self):
        robot=self.state();robot['schema']='ars.robot-state.v6'
        for key in ('particle_q','particle_qd','particle_spans'):robot.pop(key)
        validate_state(robot)
        particle=self.state();particle['schema']='ars.particle-state.v4'
        for key in ('model_robots','joint_q','joint_qd','solver'):particle.pop(key)
        validate_state(particle)

    def test_optional_friction_parameter(self):
        self.assertIsNone(HostConfig().friction_falloff)
        self.assertEqual(HostConfig(friction_falloff=.001).friction_falloff,.001)
        for value in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):HostConfig(friction_falloff=value)
