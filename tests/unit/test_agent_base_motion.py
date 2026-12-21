import unittest
import numpy as np

from ars.world.robots.drives.limiter import BaseLimiter, BaseLimits
from ars.world.robots.drives.routes import route


class BaseRouteTests(unittest.TestCase):
    def test_nonholonomic_route_turns_before_translation(self):
        start, goal = np.zeros(3), np.array([0., 1., 0.])
        points = route(start, [goal], holonomic=False)
        np.testing.assert_allclose(points, [[0., 0., np.pi/2], [0., 1., np.pi/2], goal])

    def test_nonholonomic_legged_route_reverses_to_a_point_behind(self):
        start, goal = np.zeros(3), np.array([-1., .2, 0.])
        points = route(start, [goal], holonomic=False, reverses=True)
        head = np.arctan2(-.2, 1.)  # faces away from the goal and backs up to it
        np.testing.assert_allclose(points, [[0., 0., head], [-1., .2, head], goal])

    def test_nonholonomic_legged_route_drives_forward_to_a_point_ahead(self):
        start, goal = np.zeros(3), np.array([1., 1., 0.])
        points = route(start, [goal], holonomic=False, reverses=True)
        np.testing.assert_allclose(points, [[0., 0., np.pi/4], [1., 1., np.pi/4], goal])

    def test_nonholonomic_legged_route_faces_the_goal_when_that_turns_least(self):
        start, goal = np.zeros(3), np.array([-.2, .4, np.radians(120.)])
        points = route(start, [goal], holonomic=False, reverses=True)
        head = np.arctan2(.4, -.2)  # backing up would face -63 deg and then turn 183 deg to the goal yaw
        np.testing.assert_allclose(points, [[0., 0., head], [-.2, .4, head], goal])


class BaseLimiterTests(unittest.TestCase):
    limits = BaseLimits(speed_m_s=1., yaw_rad_s=2., accel_m_s2=.5, yaw_accel_rad_s2=1.)

    def test_ramps_planar_change_as_a_vector_and_yaw_per_axis(self):
        limiter = BaseLimiter(self.limits)
        np.testing.assert_allclose(limiter.step((.3, .4, 1.), .1), (.03, .04, .1))
        np.testing.assert_allclose(limiter.step((.3, .4, 1.), 1.), (.3, .4, 1.))

    def test_scales_speed_and_yaw_together_and_drops_sideways_on_a_unicycle(self):
        limiter = BaseLimiter(self.limits, holonomic=False)
        limiter.reset_to_state((0., 0., 0.))
        np.testing.assert_allclose(limiter.step((2., 1., 2.), 10.), (1., 0., 1.))  # curvature 1 kept, vy 0

    def test_reset_to_state_starts_from_the_given_twist(self):
        limiter = BaseLimiter(self.limits)
        limiter.reset_to_state((1., 0., 0.))
        np.testing.assert_allclose(limiter.step((0., 0., 0.), .1), (.95, 0., 0.))
