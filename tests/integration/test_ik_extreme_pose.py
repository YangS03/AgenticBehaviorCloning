"""Franka fixture (mount at the origin, so robot-local = world), CPU MuJoCo physics through the common CommandService:
an interaction transaction streams `tcp_target` goals at ~30 Hz while the scene steps at 100 Hz (0.3 m/s); the arm
follows at its speed limits (control stack), then settles for 300 steps. Acceptance (IK_HANDOFF_DECISIONS 4): no joint jump above max_joint_jump between accepted goals;
final IK position error <= 2 mm when a continuous solution exists, otherwise a background warning is reported."""
from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.robots.tcp import descriptors, pose
from ars.world.physics.control.stack import control_stack_of
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


class ExtremePoseDrag(unittest.TestCase):
    # Targets where a continuous collision-free solution reaching <= 2 mm was measured for this backend.
    reach = ('low_close_0.20', 'low_close_0.12')
    @classmethod
    def setUpClass(cls):
        wp.config.enable_cuda = False
        cls.ctx = RunContext.create(task_id='ik-extreme-pose', candidate_commit=HEAD, repository=ROOT)
        cls.config = load_project(ROOT / 'tests/fixtures/franka-panda.json')[0]

    backend = 'local_lm'

    def setUp(self):
        patcher = mock.patch('ars.app.runtime.session.commands.INTERACTIVE_IK_BUDGET_S', 10.)
        patcher.start(); self.addCleanup(patcher.stop)
        config = self.config
        if self.backend != 'local_lm':
            config = replace(config, model_robots=tuple(replace(r, ik={'backend': self.backend}) for r in config.model_robots))
        self.e = compile_scene(config, device=os.environ.get('ARS_TEST_DEVICE', 'cpu'), use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(self.e.close)
        self.s = CommandService(self.e, RunContext.create(task_id='ik-extreme-service', candidate_commit=HEAD, repository=ROOT))
        self.sequence = 0
        self.d = descriptors(self.e)[0]
        self.home = pose(self.e, self.d)

    def call(self, name, payload):
        self.sequence += 1
        result = self.s.execute(dict(schema='ars.command.v1', request_id=f'r{self.sequence}', generation=self.e.generation, name=name, payload=payload))
        self.assertEqual(result['status'], 'APPLIED', result)
        return result.get('data')

    def target(self, position):
        return dict(instance=self.d['instance'], position=[float(v) for v in position], quaternion=list(self.home[3:]))

    def drag(self, *waypoints, transaction='drag'):
        """Stream goals along straight segments at 0.3 m/s / 30 Hz with physics stepping in between."""
        points = [np.array(self.home[:3])]
        for waypoint in waypoints:
            a, b = points[-1], np.array(waypoint)
            n = max(2, int(math.ceil(np.linalg.norm(b - a) / (0.3 / 30))) + 1)
            points += [(1 - t) * a + t * b for t in np.linspace(0, 1, n)[1:]]
        goals = []
        self.call('interaction_begin', dict(transaction_id=transaction, action=dict(name='tcp_target', payload=self.target(points[1]))))
        for i, point in enumerate(points[1:]):
            goals.append(self.call('interaction_update', dict(transaction_id=transaction, sequence=i, action=dict(name='tcp_target', payload=self.target(point)))))
            self.call('step', dict(count=3 if i % 3 else 4))
        self.call('interaction_end', dict(transaction_id=transaction))
        # The control stack moves the joints toward each goal at the pack speed limits (max_speed x speed_fraction), not
        # at once. This drag asks for faster joint motion than that, so the arm arrives after the drag ends: step until
        # the interpolation has arrived (bounded), then let the servo settle as before.
        setpoints = control_stack_of(self.e).joints(self.d['instance'])
        for _ in range(60):
            if not setpoints.moving():
                break
            self.call('step', dict(count=50))
        self.assertFalse(setpoints.moving(), 'the arm did not reach the last goal within 30 s of the drag')
        self.call('step', dict(count=300))
        return goals

    def physical(self):
        solver = self.s._tcp_solvers[self.d['instance']].local
        with self.e.read_state() as state:
            joint_q = state.joint_q.numpy()
        qpos = solver.backend.kin.model.qpos0.copy()
        for local, index in solver.problem.coordinates: qpos[local] = joint_q[index]
        solver.backend.kin.set_base(qpos)
        return solver.backend.kin.contacts(qpos[list(solver.problem.qpos_indices)])

    def check(self, goals, label):
        jumps = [max(abs(b['inputs'][k] - a['inputs'][k]) for k in a['inputs']) for a, b in zip(goals, goals[1:])]
        final = goals[-1]
        actual = pose(self.e, self.d)
        settled = math.dist(actual[:3], final['pose'][:3])
        print(f"{label}: IK {final['position_error_m']:.2e} m / {final['orientation_error_rad']:.3f} rad, settled {settled:.4f} m, "
              f"max jump {max(jumps):.3f} rad, warnings {[w['code'] for w in final['warnings']]}", flush=True)
        # Continuity: no accepted goal leaves the trust region of the previous one (0.5 rad + 4 rad/m x 1 cm step).
        self.assertLessEqual(max(jumps), max(g['trust_radius_rad'] for g in goals[1:]) + 1e-9, label)
        self.assertLessEqual(max(jumps), 0.6, label)
        for goal in goals:
            residual = goal['position_error_m'] > 1e-3 or goal['orientation_error_rad'] > 1e-2
            self.assertEqual(residual, any(w['code'] == 'residual' for w in goal['warnings']))
            self.assertEqual(goal['status'], 'warning' if goal['warnings'] else 'ok')
            self.assertEqual(goal['backend'], self.backend)
        self.assertEqual([g['seed'] for g in goals[1:]], ['previous'] * (len(goals) - 1))
        return final, settled

    def test_low_close_targets_reach_position_without_configuration_switch(self):
        for label, point in (('low_close_0.20', (0.20, 0.0, 0.03)), ('low_close_0.12', (0.12, 0.0, 0.05))):
            with self.subTest(label=label):
                if label != 'low_close_0.20':
                    self.call('reset', {}); self.home = pose(self.e, self.d)
                final, settled = self.check(self.drag(point, transaction=label.replace('.', '_')), label)
                # Position first (orientation tilts and is reported). Where the continuous solution cannot reach the
                # target without a configuration switch, the switch is not taken and the residual is reported instead.
                codes = [w['code'] for w in final['warnings']]
                if label in self.reach or final['position_error_m'] > 2e-3:
                    self.assertLessEqual(final['position_error_m'], 2e-3 if label in self.reach else 1e-2, label)
                if final['position_error_m'] > 1e-3:
                    self.assertIn('residual', codes)
                self.assertLessEqual(settled, 1e-2, label)
                self.assertEqual(self.physical(), 0, label)

    def test_apply_from_behind_the_base_reports_quality(self):
        goals = self.drag((-0.35, 0.15, 0.25), transaction='behind')
        self.check(goals, 'behind')
        applied = self.call('tcp_target', self.target((0.35, 0.0, 0.03)))
        self.assertEqual(applied['seed'], 'previous')
        print(f"apply: IK {applied['position_error_m']:.2e} m / {applied['orientation_error_rad']:.3f} rad, "
              f"jump {applied['joint_jump_rad']:.3f}, warnings {[w['code'] for w in applied['warnings']]}", flush=True)
        if applied['position_error_m'] > 1e-3:
            self.assertTrue(applied['warnings'])
        self.assertIn('time_ms', applied)
        self.assertNotIn('time_ms', self.s._tcp_goals[self.d['instance']])


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ('mink', 'qpsolvers', 'daqp')), 'mink optional dependencies missing')
class ExtremePoseDragMink(ExtremePoseDrag):
    backend = 'mink'
    # Only the 0.20 m target requires <= 2 mm for this backend.
    reach = ('low_close_0.20',)


if __name__ == '__main__':
    unittest.main()
