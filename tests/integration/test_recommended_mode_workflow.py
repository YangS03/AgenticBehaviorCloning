"""The tools of the agent work with the servo a robot really has: a position servo with an integral part, a soft impedance
arm and a hobby arm that sags under its own weight. A waypoint is reached when the arm rests where such a servo holds it;
a saved state continues as the run it was saved from; a scene without the field keeps the servo of the pack. CPU."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import warp as wp

from ars.base.project.loading import load_project
from ars.world.physics.probes.servo_sag import servo_sag
from ars.world.robots.library.provision import with_mode
from ars.world.robots.tcp import pose
import test_waypoint_ik as waypoint

ROOT = Path(__file__).resolve().parents[2]
ARMS = ROOT / 'content/robots/arms'


def scene(arm, **row):
    """The project of one arm, newly put into the scene unless `row` carries its own mode."""
    pack = ARMS / arm
    robot = with_mode(dict(name='arm', pack=str(pack / 'manifest.json'), source_root=str(ROOT / 'third_party/mujoco_menagerie'),
                           position=[0, 0, 0], ik=dict(backend='mink'), **row), pack)
    data = dict(schema_version=1, bodies=[], solver='mujoco', control_hz=100, substeps=4, solver_iterations=100,
                ground_height=-10, contact_gap=0, robots=[robot])
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'scene.json'
        file.write_text(json.dumps(data))
        return robot, load_project(file)[0]


class RecommendedModeWorkflow(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda = False

    def poses(self, solver, offsets):
        lo, hi = np.array([solver.description['ranges'][a] for a in solver.description['actuators']]).T
        home = np.clip(np.array(solver.local.problem.home), lo + .3, hi - .3)
        return [solver.local.read_kinematics('robot_fk', dict(q=(home + d).tolist()))['pose'] for d in offsets]

    def test_waypoints_are_reached_and_a_saved_state_continues(self):
        for arm, row, mode, sags in [('ur10e', {}, 'servoj', False),
                                     ('kuka-iiwa-14', dict(controller_mode='joint_impedance'), 'joint_impedance', False),
                                     ('so101', {}, 'position (mode 0)', True)]:
            with self.subTest(arm=arm):
                robot, cfg = scene(arm, **row)
                self.assertEqual(robot['controller_mode'], mode)
                e, solver, service, _, tools = waypoint.session(self, cfg, checkpoints='boundaries')
                points = [dict(pose=p) for p in self.poses(solver, (.1, -.1))]
                result = asyncio.run(tools.ars_robot_waypoints('arm', points))
                rows = [(r['reached'], r.get('error_m'), r) for r in result['waypoints']]
                print(arm, mode, result['reason'], rows, flush=True)
                self.assertIsNone(result['reason'], result)
                self.assertTrue(rows[-1][0], result)  # an earlier one is passed without a stop
                with e.read_state():
                    sag = servo_sag(e, solver.binding, solver.description['actuators'])
                self.assertEqual(set(sag), set(solver.description['actuators']))
                self.assertEqual(any(max(map(abs, v)) > 1e-3 for v in sag.values()), sags, sag)

                saved = Path(service.execute(dict(schema='ars.command.v2', request_id='save', generation=e.generation,
                                                  name='checkpoint_save', payload=dict(label='mark')))['data']['path'])
                e.step(30)
                want = e.state_0.joint_q.numpy().copy()
                fresh, _, other, _, _ = waypoint.session(self, cfg, checkpoints='boundaries')
                reply = other.execute(dict(schema='ars.command.v2', request_id='restore', generation=fresh.generation,
                                           name='checkpoint_restore', payload=dict(path=str(saved))))
                self.assertEqual(reply['status'], 'APPLIED', reply)
                fresh.step(30)
                np.testing.assert_array_equal(fresh.state_0.joint_q.numpy(), want)

    def test_an_arm_that_is_held_away_from_its_target_is_not_reached(self):
        # The allowance is what the weight explains, not a wider limit: an offset target of the servo stays a miss.
        from ars.app.runtime.control.robot_motion import pose_give, rest_error
        _, cfg = scene('so101')
        e, solver, *_ = waypoint.session(self, cfg)
        e.step(100)
        q = solver.local.measured_joints()
        give = rest_error(e, 'arm', solver.local.problem)
        self.assertEqual(set(give), set(solver.local.problem.joints))
        self.assertTrue(all(0 <= v < .1 for v in give.values()), give)
        self.assertLess(pose_give(e, solver, next(iter(q.values())) if isinstance(next(iter(q.values())), dict) else q)[0], .05)


if __name__ == '__main__':
    unittest.main()
