"""Joint torque readout (`joint_torques` read, ars.world.physics.probes.joint_torques) on the articulation-debug scene, CPU MuJoCo.

The scene (examples/dev/articulation-debug/cabinet.py) has two cabinets and a Franka Panda. At rest the arm's
joint drives balance gravity (MuJoCo's qfrc_bias). With gravity compensation disabled the position servos carry the load. A TCP goal below the ground presses the hand into the floor: the
servos then sit far from their setpoints and large joints reach their force limit.
"""
import importlib.util
from pathlib import Path
import unittest

import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.robots.tcp import descriptors, pose
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = '0' * 40
spec = importlib.util.spec_from_file_location('articulation_cabinet', ROOT / 'examples/dev/articulation-debug/cabinet.py')
cabinet = importlib.util.module_from_spec(spec); spec.loader.exec_module(cabinet)


class JointTorqueReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='joint-torques', candidate_commit=HEAD, repository=ROOT)
        scene = cabinet.build(ctx.temporary / 'jt', ROOT)
        cls.e = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        cls.s = CommandService(cls.e, RunContext.create(task_id='joint-torques-run', candidate_commit=HEAD, repository=ROOT))
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def send(self, name, payload):
        type(self).n += 1
        result = self.s.execute(dict(schema='ars.command.v1', request_id=f'j{self.n}', generation=self.e.generation, name=name, payload=payload))
        self.assertEqual(result['status'], 'APPLIED', result)
        return result

    def read(self):
        result = self.send('joint_torques', {})
        self.assertEqual((result['recording'], result['sequence']), ('NOT_RECORDED', None))
        return result['data']

    def test_1_rest_carries_gravity(self):
        self.e.reset(); self.e.step(200)
        data = self.read()
        self.assertEqual((data['schema'], data['available'], data['source']), ('ars.joint-torques.v1', True, 'mujoco'))
        self.assertIn('motor_model', data['current'])
        arm = data['robots']['arm']
        self.assertEqual(sorted(n for n in arm['joints'] if n.startswith('joint')), [f'joint{i}' for i in range(1, 8)])
        # Independent reference: MuJoCo's gravity/Coriolis force on the same DOF (static: tau balances it).
        rigid = self.e.solver
        m, d = rigid.mj_model, rigid.mj_data
        dof_map = rigid.mjc_dof_to_newton_dof.numpy()[0]
        newton_to_mj = {int(n): i for i, n in enumerate(dof_map) if int(n) >= 0}
        (binding,) = [b for b in self.e.model_bindings if b.instance == 'arm']
        for name, row in arm['joints'].items():
            if name.startswith('joint'):
                self.assertAlmostEqual(row['tau'], float(d.qfrc_bias[newton_to_mj[int(binding.dofs[name])]]), delta=.05, msg=name)
                self.assertEqual(row['unit'], 'N*m')
        self.assertGreater(abs(arm['joints']['joint2']['tau']), 10.)
        for name, row in arm['actuators'].items():
            if len(row['joints']) == 1 and row['joints'][0].startswith('joint'):
                if abs(row['force']) > 1.:
                    self.assertGreater(row['force'] * row['error'], 0., name)
                self.assertFalse(row['force_saturated'], name)

    def test_uncompensated_servo_force_and_sag(self):
        gravcomp = self.e.solver.mj_model.body_gravcomp
        self.addCleanup(gravcomp.__setitem__, slice(None), gravcomp.copy())
        gravcomp[:] = 0
        self.e.reset(); self.e.step(200)
        arm = self.read()['robots']['arm']
        for name, row in arm['actuators'].items():
            if len(row['joints']) == 1 and row['joints'][0].startswith('joint'):
                self.assertAlmostEqual(row['force'], arm['joints'][row['joints'][0]]['tau'], delta=1e-3, msg=name)
        self.assertGreater(abs(arm['actuators']['actuator2']['error']), 1e-3)

    def test_2_pressing_into_the_floor(self):
        self.e.reset(); self.e.step(20)
        (frame,) = [d for d in descriptors(self.e) if d['instance'] == 'arm']
        now = pose(self.e, frame)
        self.send('tcp_target', dict(instance='arm', position=[float(now[0]), float(now[1]), -.03], quaternion=[float(v) for v in now[3:]]))
        self.e.step(150)
        servos = [row for row in self.read()['robots']['arm']['actuators'].values() if 'error' in row]
        self.assertTrue(any(abs(row['error']) > 1e-2 or row.get('force_saturated') for row in servos))


if __name__ == '__main__':
    unittest.main()
