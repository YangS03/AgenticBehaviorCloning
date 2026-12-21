import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ars.app.runtime.control.base_motion import run_base
from ars.world.robots.drives.limiter import BaseLimits


class BaseMotionProgressTests(unittest.TestCase):
    def move(self, position, *, speed=0., interrupt=None, **options):
        binding = SimpleNamespace(instance='pilot', world_id=0, semantics={'base': {'kind': 'physics'}})
        drive = Mock(motion_limits=BaseLimits(1., 1., 1., 1.), tolerance=dict(pos_m=.01, yaw_deg=1.),
                     substep_limit_s=.5, aligns_modules=False, settle=(.01,.01), hold_band=1.,
                     kinematics='holonomic', reverses=False)
        drive.route.side_effect = lambda start, goals: goals
        drive.response_s.return_value = .5
        drive.apply.return_value = {}
        execution = Mock(model_bindings=[binding], config=SimpleNamespace(control_hz=2, substeps=1),
                         base_drives={(0,'pilot'): drive}, step_count=0)
        def snapshot():
            robot = dict(instance='pilot', base_pose=dict(x=position(execution.step_count), y=0., yaw_deg=0.),
                         base_twist=dict(vx_m_s=speed, vy_m_s=0., wz_deg_s=0.))
            return dict(model_robots=[robot], joint_q=[], joint_qd=[])
        execution.snapshot.side_effect = snapshot
        def runner(count, before_step, after_step):
            for step in (itertools.count() if count is None else range(count)):
                reason = before_step(step)
                if reason or interrupt:
                    return reason or interrupt
                execution.step_count += 1
                reason = after_step(step)
                if reason:
                    return reason
        service = Mock(execution=execution, motion_runner=runner, running=False, checkpoints=False)
        command = SimpleNamespace(payload=dict(instance='pilot', target=dict(x=.2, y=0., yaw_deg=0.), **options))
        with patch('ars.app.runtime.control.base_motion.BaseSweep') as sweep:
            sweep.return_value.at.return_value = sweep.return_value.live.return_value = []
            return run_base(service, command)

    def test_slow_progress_accumulates(self):
        moved = self.move(lambda step: step*.002)
        self.assertEqual(moved['status'], 'reached')
        self.assertGreater(moved['duration_s'], 30.)

    def test_stationary(self):
        moved = self.move(lambda step: 0., stall_window_s=2.)
        self.assertEqual((moved['status'], moved['duration_s']), ('stalled', 2.))
        self.assertEqual(moved['stall'], dict(window_s=2., best_pos_m=.2, best_yaw_deg=0., phase='drive'))

    def test_oscillating_in_tolerance(self):
        moved = self.move(lambda step: .2 + (-1)**step*.003, speed=.1)
        self.assertEqual((moved['status'], moved['stall']['phase']), ('stalled', 'settle'))

    def test_explicit_timeout(self):
        moved = self.move(lambda step: step*.002, timeout_s=4.)
        self.assertEqual((moved['status'], moved['duration_s']), ('timeout', 4.))

    def test_stop(self):
        moved = self.move(lambda step: 0., interrupt='stop')
        self.assertEqual((moved['status'], moved['reason']), ('interrupted', 'stop'))
