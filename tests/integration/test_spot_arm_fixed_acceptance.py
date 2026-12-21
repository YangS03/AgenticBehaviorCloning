"""Fixed-body Spot arm loading, hold, jaw sweep and TCP acceptance."""
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager
from ars.world.robots.tcp import TcpSolver
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]


class SpotArmFixedAcceptance(unittest.TestCase):
    def test_hold_gripper_and_ik(self):
        pack = ROOT/'content/robots/arms/boston-dynamics-spot-arm-fixed'
        manifest = pack/'manifest.json'
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            cache = folder/'cache'
            prepared = RobotManager(pack, cache).prepare(manifest)
            model = mujoco.MjModel.from_xml_path(str(prepared.xml))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
            mujoco.mj_forward(model, data)
            self.assertFalse(any(c.dist < -1e-6 for c in data.contact))
            for name in prepared.ir.semantics['channels']['arm']['actuators']:
                np.testing.assert_allclose(model.actuator(name).ctrlrange, model.joint(name).range, atol=1e-8)
            initial = data.xpos.copy(), data.xquat.copy()
            mujoco.mj_step(model, data, nstep=1000)
            rest_m = float(np.linalg.norm(data.xpos-initial[0], axis=1).max())
            rest_deg = float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(data.xquat*initial[1], axis=1)), 0, 1))).max())
            self.assertLess(rest_m, .001)
            self.assertLess(rest_deg, .5)
            curve = []
            for value in np.linspace(-1.57, 0, 9):
                data.ctrl[model.actuator('arm_f1x').id] = value
                mujoco.mj_step(model, data, nstep=1000)
                curve.append([float(value), float(data.joint('arm_f1x').qpos[0])])
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertFalse(any(c.dist < -.003 for c in data.contact))
            self.assertLess(abs(curve[0][1]+1.57), .01)
            self.assertLess(abs(curve[-1][1]), .01)
            self.assertTrue(np.all(np.diff(np.array(curve)[:, 1]) >= -1e-4))
            scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2,
                solver_iterations=100, bodies=[], ground_height=-10,
                robots=[dict(name='arm', pack=str(manifest),
                             source_root=str(pack), position=[0,0,0])])
            path = folder/'scene.json'; path.write_text(json.dumps(scene))
            execution = compile_scene(load_project(path)[0], device='cpu', use_cuda_graph=False, cache=cache)
            self.addCleanup(execution.close)
            solver = TcpSolver(execution, 'arm')
            initial = execution.solver.mj_data.xpos.copy()
            execution.step(200)
            ars_rest = float(np.linalg.norm(execution.solver.mj_data.xpos-initial, axis=1).max())
            self.assertIsNone(execution.fault)
            self.assertLess(ars_rest, .001)
            home = np.array([0, -.7, 1.4, 0, -.7, 0])
            solutions = []
            for delta in [[.05,0,0,0,0,0], [0,.05,-.05,0,0,0], [0,0,0,.05,-.05,.05]]:
                pose = solver.local.read_kinematics('robot_fk', dict(q=(home+delta).tolist()))['pose']
                result = solver.local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=pose))
                self.assertTrue(result['within_tolerance'])
                self.assertTrue(solver.solve(pose)['collision_free'])
                solutions.append(result['residual'])
            print('SPOT_ARM_FIXED_ACCEPTANCE', json.dumps(dict(native_rest_m=rest_m,
                native_rest_deg=rest_deg, ars_rest_m=ars_rest, curve_ctrl_qpos_rad=curve, ik=solutions)))


if __name__ == '__main__':
    unittest.main()
