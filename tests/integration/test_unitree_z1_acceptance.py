"""Fixed Z1 arm hold, limits and reachable TCP targets."""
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


class UnitreeZ1Acceptance(unittest.TestCase):
    def test_hold_limits_and_ik(self):
        manifest = ROOT/'content/robots/arms/unitree-z1/manifest.json'
        source = ROOT/'third_party/mujoco_menagerie'
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            prepared = RobotManager(source, folder/'cache').prepare(manifest)
            m = mujoco.MjModel.from_xml_path(str(prepared.xml))
            upstream = mujoco.MjModel.from_xml_path(str(source/'unitree_z1/z1.xml'))
            np.testing.assert_array_equal(m.jnt_range, upstream.jnt_range)
            np.testing.assert_array_equal(m.actuator_ctrlrange, upstream.actuator_ctrlrange)
            scene = folder/'scene.json'
            scene.write_text(json.dumps(dict(schema_version=1, solver='mujoco', control_hz=100,
                substeps=2, solver_iterations=100, bodies=[], ground_height=-10,
                robots=[dict(name='arm', pack=str(manifest),
                             source_root=str(source), position=[0, 0, 0])])) )
            e = compile_scene(load_project(scene)[0], device='cpu', use_cuda_graph=False, cache=folder/'cache')
            self.addCleanup(e.close)
            d = e.solver.mj_data
            self.assertFalse([c for c in d.contact if c.dist < 0])
            initial, rotation = d.xpos.copy(), d.xquat.copy()
            e.step(200)
            self.assertIsNone(e.fault)
            self.assertTrue(np.isfinite(d.qpos).all())
            drift = float(np.linalg.norm(d.xpos-initial, axis=1).max())
            angle = float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(d.xquat*rotation, axis=1)), 0, 1))).max())
            self.assertLess(drift, .001)
            self.assertLess(angle, .5)
            solver = TcpSolver(e, 'arm')
            home = m.key('home').qpos[:6]
            results = []
            for delta in [[.1, 0, 0, 0, 0, 0], [0, .05, -.05, 0, 0, 0], [0, 0, 0, .05, .05, 0]]:
                target = solver.local.read_kinematics('robot_fk', dict(q=(home+delta).tolist()))['pose']
                solved = solver.local.read_kinematics('robot_ik', dict(seed=home.tolist(), target_pose_in_base=target))
                self.assertTrue(solved['within_tolerance'])
                collision = solver.solve(target, previous={f'motor{i+1}':float(home[i]) for i in range(6)})
                self.assertTrue(collision['collision_free'])
                results.append(solved['residual'])
            print('Z1_ACCEPTANCE', json.dumps(dict(drift_m=drift, drift_deg=angle, ik=results)))


if __name__ == '__main__': unittest.main()
