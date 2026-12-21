"""HF cobot candidate preparation, rest and reachable-target acceptance."""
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
ARMS = ('realman-rm75b', 'dobot-cr5a', 'fairino-fr5', 'aubo-i5')
GRIPPERS = ('agilex-pika', 'dh-ag95', 'changingtek-ctag2f90d')
COMBOS = ('realman-rm75b-pika', 'dobot-cr5a-dh-ag95', 'aubo-i5-ctag2f90d')


class HFCobotsAcceptance(unittest.TestCase):
    def test_prepare_home_and_rest(self):
        for name in (*ARMS, *GRIPPERS, *COMBOS):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                pack = ROOT/('content/robots/arms' if name in ARMS else 'content/robots/grippers' if name in GRIPPERS else 'content/robots/assemblies')/name
                cache = Path(folder)/'cache'
                prepared = RobotManager(pack, cache).prepare(pack/'manifest.json')
                m = mujoco.MjModel.from_xml_path(str(prepared.xml)); d = mujoco.MjData(m)
                mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
                contacts = [(int(c.geom1), int(c.geom2), float(c.dist)) for c in d.contact if c.dist < -1e-6]
                scene = dict(schema_version=1, solver='mujoco', control_hz=100, substeps=2, solver_iterations=100,
                    bodies=[], ground_height=-10, robots=[dict(name='arm', pack=str(pack/'manifest.json'),
                    source_root=str(pack), position=[0, 0, 0])])
                path = Path(folder)/'scene.json'; path.write_text(json.dumps(scene))
                e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=cache)
                try:
                    md = mujoco.MjData(e.solver.mj_model)
                    def poses():
                        if DEVICE.startswith('cuda'):
                            import mujoco_warp
                            mujoco_warp.get_data_into(md, e.solver.mj_model, e.solver.mjw_data)
                            data = md
                        else:
                            data = e.solver.mj_data
                        return data.xpos.copy(), data.xquat.copy()
                    initial, rotation = poses(); e.step(200); final, final_rotation = poses()
                    drift = float(np.linalg.norm(final-initial, axis=1).max())
                    angle = float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(rotation*final_rotation, axis=1)), 0, 1))).max())
                    print('HF_REST '+json.dumps(dict(name=name, device=DEVICE, drift_m=drift, rotation_deg=angle, home_penetrations=contacts)), flush=True)
                    self.assertIsNone(e.fault)
                    self.assertFalse(contacts)
                    self.assertLess(drift, .001)
                    self.assertLess(angle, .5)
                finally:
                    e.close()

    def test_reachable_tcp_targets(self):
        for name in (*ARMS, *COMBOS):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                pack = ROOT/('content/robots/arms' if name in ARMS else 'content/robots/grippers' if name in GRIPPERS else 'content/robots/assemblies')/name
                scene = dict(schema_version=1, solver='mujoco', bodies=[], ground_height=-10,
                    robots=[dict(name='arm', pack=str(pack/'manifest.json'), source_root=str(pack), position=[0, 0, 0])])
                path = Path(folder)/'scene.json'; path.write_text(json.dumps(scene))
                e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=Path(folder)/'cache')
                try:
                    solver = TcpSolver(e, 'arm')
                    q = np.array(list(solver.local.measured_joints().values()))
                    for i in range(3):
                        target_q = q.copy(); target_q[i] += .06
                        target = solver.local.read_kinematics('robot_fk', {'q': target_q.tolist()})['pose']
                        solved = solver.local.read_kinematics('robot_ik', {'seed': q.tolist(), 'target_pose_in_base': target})
                        print('HF_IK '+json.dumps(dict(name=name, device=DEVICE, target=i, result=solved)), flush=True)
                        self.assertTrue(solved['within_tolerance'])
                        self.assertTrue(solved['diagnostics']['collision_free'])
                finally:
                    e.close()


if __name__ == '__main__':
    unittest.main()
