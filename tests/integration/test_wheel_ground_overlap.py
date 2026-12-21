"""Arm-only waypoints on a wheeled composed robot (AgileX Ranger + Kinova Gen3 + Robotiq 2F-85, the playground
mobile-manipulator-assembly spec): the wheels resting on the ground are support, not a path collision, while the arm
passing through the table is still refused (ars.world.robots.ik.overlap). CPU physics; composes once (a few minutes)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / 'examples/mobile-robots/mobile-manipulator-assembly/run.py'
TABLE_TOP_M = .75


def example():
    spec = importlib.util.spec_from_file_location('mobile_manipulator_assembly', EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WheelGroundOverlap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.base.records.artifacts import RunContext
        from ars.base.project.loading import load_project
        from ars.world.robots.manager import RobotManager
        from ars.world.robots.parts.verification import ground_at_home
        from ars.world.robots.adapters.verified import scene_options
        from ars.world.robots.tcp import TcpSolver
        from ars.app.runtime.session.commands import CommandService
        from ars.world.scene.compiler import compile_scene
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        out = Path(cls.tmp.name)
        run = example()
        pack = out / 'pack'
        run.compose(pack, out / 'cache')
        manifest = pack / 'manifest.json'
        options = json.loads((pack / 'provenance.json').read_bytes())['physics_verification']['options']
        prepared = RobotManager(pack, out / 'cache').prepare(manifest, reference_assets=True)
        # The table edge 5 cm ahead of the deck front: the arm reaches over it without driving.
        edge, half = run.DECK_FRONT_M + .05, [.3, .45, TABLE_TOP_M / 2]
        document = dict(schema_version=1, solver='mujoco', control_hz=run.CONTROL_HZ, contact_gap=0,
                        ground_height=float(ground_at_home(prepared)), bodies=[],
                        statics=[dict(name='table', kind='box', position=[edge + half[0], 0., half[2]], half_extents=half)],
                        robots=[dict(name='robot', pack=str(manifest),
                                     source_root=str(pack), position=[0, 0, 0], quaternion=[0, 0, 0, 1])],
                        **scene_options(options, run.CONTROL_HZ))
        (out / 'scene.json').write_text(json.dumps(document))
        config, _ = load_project(out / 'scene.json')
        ctx = RunContext.create(task_id='wheel-ground-overlap', candidate_commit='0' * 40, root=out / 'runs', cache=out / 'cache')
        cls.e = compile_scene(config, device='cpu', use_cuda_graph=False, cache=ctx.cache)
        cls.service = CommandService(cls.e, ctx)

        def steps(count, before_step=None, after_step=None):
            for i in range(count):
                if before_step and (reason := before_step(i)):
                    return reason
                cls.service.advance_steps(1)
                if after_step and (reason := after_step(i)):
                    return reason
        cls.service.motion_runner = cls.service.step_runner = steps
        cls.service.advance_steps(50)   # settle on the wheels
        cls.solver = TcpSolver(cls.e, 'robot', 'arm')
        cls.edge = edge

    @classmethod
    def tearDownClass(cls):
        cls.service.close()
        cls.e.close()
        cls.tmp.cleanup()

    def motion(self, position, quaternion, status):
        receipt = self.service.execute(dict(schema='ars.command.v1', request_id=uuid4().hex, generation=self.e.generation,
                                            name='robot_motion', payload=dict(instance='robot', tcp='arm', waypoint=dict(
                                                pose=[*map(float, position), *map(float, quaternion)], scene_avoidance=False))))
        self.assertEqual(receipt['status'], status, receipt)
        return receipt['data']

    def test_wheels_on_ground_are_not_a_path_collision(self):
        from ars.world.robots.tcp import pose
        import mujoco
        scene = self.solver.local.scene
        scene.sync(scene.data)
        m = scene.rigid.mj_model
        mujoco.mj_kinematics(m, scene.data)
        planes = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        resting = [g for g in np.flatnonzero(scene.robot) for f in planes
                   if mujoco.mj_geomDistance(m, scene.data, int(f), int(g), .01, None) < 0]
        self.assertTrue(resting, 'the composed chassis must rest on (touch) the ground plane')
        start = pose(self.e, self.solver.description)
        target = np.add(start[:3], [-.05, 0., .05])
        result = self.motion(target, start[3:], 'APPLIED')
        self.assertTrue(result['completed'], result)
        self.assertIsNone(result.get('reason'), result)
        self.assertFalse(result['waypoint']['collisions'], result)

    def test_arm_through_table_is_still_refused(self):
        from ars.world.robots.tcp import pose
        start = pose(self.e, self.solver.description)
        steps = self.e.step_count
        # TCP 5 cm inside the table top, 10 cm in from its edge.
        result = self.motion([self.edge + .1, 0., TABLE_TOP_M - .05], start[3:], 'STOPPED')
        self.assertFalse(result['completed'], result)
        self.assertEqual(result['reason'], 'segment intersects scene geometry', result)
        bodies = {row['body'] for row in result['waypoint']['collisions']}
        self.assertIn('table', bodies, result)
        self.assertEqual(self.e.step_count, steps)


if __name__ == '__main__':
    unittest.main()
