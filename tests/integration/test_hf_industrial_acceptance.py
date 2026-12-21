"""Industrial arm limits, collision-free rest and reachable TCP acceptance."""
import json
import os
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
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
CASES = ['fanuc-crx5ia', 'ur3e', 'ur7e', 'ufactory-xarm6', 'ur3', 'ufactory-xarm6-pusher']


class IndustrialArmAcceptance(unittest.TestCase):
    def test_limits_rest_and_ik(self):
        metrics = {}
        for name in CASES:
            with self.subTest(robot=name), tempfile.TemporaryDirectory() as folder:
                work = Path(folder); pack = next((ROOT / 'content/robots').rglob(f'{name}/manifest.json')).parent; manifest = pack / 'manifest.json'
                prepared = RobotManager(pack, work / 'cache').prepare(manifest)
                model = mujoco.MjModel.from_xml_path(str(prepared.xml)); data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, data, model.key('home').id); mujoco.mj_forward(model, data)
                if name == 'fanuc-crx5ia':
                    limits = np.radians([[-200, 200], [-179.9, 179.9], [-68, 248], [-190, 190], [-179.9, 179.9], [-225, 225]])
                    efforts = [160] * 3 + [40] * 3
                elif name.startswith('ur'):
                    limits = np.radians([[-360, 360]] * 6); limits[2] = np.radians([-180, 180] if name in ('ur3', 'ur3e') else [-160, 160])
                    efforts = {'ur3': [54, 54, 28, 9, 9, 9], 'ur3e': [54, 54, 28, 9, 9, 9], 'ur7e': [150] * 3 + [28] * 3}[name]
                else:
                    limits = np.array([[-2*np.pi, 2*np.pi], [-2.059, 2.0944], [-3.927, .19198], [-2*np.pi, 2*np.pi], [-1.69297, np.pi], [-2*np.pi, 2*np.pi]])
                    efforts = [163.2, 163.2, 81.6, 81.6, 30.6, 30.6]
                np.testing.assert_allclose(model.actuator_ctrlrange, limits, atol=5e-8, rtol=0)
                finite = model.jnt_limited.astype(bool)
                np.testing.assert_allclose(model.jnt_range[finite], limits[finite], atol=5e-8, rtol=0)
                np.testing.assert_allclose(model.actuator_forcerange, np.column_stack([-np.array(efforts), efforts]), atol=1e-8)
                self.assertFalse([c.dist for c in data.contact if c.dist < -1e-8])
                initial = data.xpos.copy()
                for _ in range(1000):
                    mujoco.mj_step(model, data)
                rest = float(np.linalg.norm(data.xpos - initial, axis=1).max())
                self.assertTrue(np.isfinite(data.qpos).all()); self.assertLess(rest, .001)
                scene = work / 'scene.json'
                scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2,
                    solver_iterations=100, bodies=[], ground_height=-10,
                    robots=[dict(name='arm', pack=str(manifest), source_root=str(pack), position=[0, 0, 0])])))
                execution = compile_scene(load_project(scene)[0], device=DEVICE, use_cuda_graph=False, cache=work / 'cache')
                try:
                    local = TcpSolver(execution, 'arm').local; errors = []
                    for delta in ([.02, .03, -.04, .02, .02, .01], [-.03, -.02, .03, -.02, .04, -.02], [.08, .06, -.08, .04, -.03, .05]):
                        q = model.key('home').qpos + np.array(delta)
                        pose = local.read_kinematics('robot_fk', dict(q=q.tolist()))['pose']
                        result = local.read_kinematics('robot_ik', dict(seed=None, target_pose_in_base=pose))
                        self.assertTrue(result['within_tolerance'], result)
                        for joint, value in result['joints'].items():
                            data.joint(joint).qpos[0] = value
                        mujoco.mj_forward(model, data)
                        self.assertFalse([c.dist for c in data.contact if c.dist < -1e-8]); errors.append(result['residual'])
                    def state():
                        if execution.solver.use_mujoco_cpu:
                            return execution.solver.mj_data
                        import mujoco_warp
                        value = mujoco.MjData(execution.solver.mj_model)
                        mujoco_warp.get_data_into(value, execution.solver.mj_model, execution.solver.mjw_data)
                        return value
                    d = state(); initial, rotation = d.xpos.copy(), d.xquat.copy(); execution.step(200); d = state()
                    ars_rest = float(np.linalg.norm(d.xpos - initial, axis=1).max())
                    dots = abs(np.sum(rotation*d.xquat, axis=1)) / (np.linalg.norm(rotation, axis=1)*np.linalg.norm(d.xquat, axis=1))
                    angle = float(np.degrees(2*np.arccos(np.clip(dots, 0, 1))).max())
                    self.assertLess(ars_rest, .001); self.assertLess(angle, .5); self.assertIsNone(execution.fault)
                    metrics[name] = dict(hold_m=rest, ars_hold_m=ars_rest, ars_hold_deg=angle, ik=errors)
                finally:
                    execution.close()
        print('INDUSTRIAL_ARM_ACCEPTANCE', json.dumps(metrics), flush=True)
        if os.environ.get('ARS_PHYSICS_ACCEPTANCE_OUT'):
            Path(os.environ['ARS_PHYSICS_ACCEPTANCE_OUT']).write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
