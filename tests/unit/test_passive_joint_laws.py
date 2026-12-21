"""Restoring wrench and its reaction across a rotated hinge and slider."""
import unittest

import numpy as np
import warp as wp

from ars.world.physics.effects.mujoco.passive_fasteners import _joint


class PassiveJointLaws(unittest.TestCase):
    def test_torsion_and_slide_wrenches(self):
        with wp.ScopedDevice('cpu'):
            rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi/2)
            poses = wp.array([wp.transform_identity(), wp.transform(wp.vec3(), rotation)], dtype=wp.transform)
            com = wp.zeros(2, dtype=wp.vec3)
            q = wp.array([.25], dtype=float)
            for slide, pitch in [(False, 0.), (True, 1.)]:
                loads = wp.zeros(2, dtype=wp.spatial_vector)
                wp.launch(_joint, 1, inputs=[poses, q, com, 0, 1, 0, wp.transform_identity(), wp.vec3(0, 0, 1),
                                             slide, 4., 0., pitch, loads])
                force = [-4., 0., 0., 0., 0., 0.] if slide else [0., 0., 0., -1., 0., 0.]
                np.testing.assert_allclose(loads.numpy(), [-np.array(force), force], atol=1e-6)
