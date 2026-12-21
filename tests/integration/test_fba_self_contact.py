"""A closing fold must stay on its original side of the neighboring face."""
import os
import unittest

import newton
import warp as wp

from ars.world.physics.backends.fba.contact.self_contact import SelfContact


class FoldTruncationTests(unittest.TestCase):
    def test_fold_inside_contact_filter(self):
        device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')
        builder = newton.ModelBuilder()
        for point in ((0, 0, 0), (.01, 0, 0), (0, .01, 0), (.003, .003, .001)):
            builder.add_particle(wp.vec3(*point), wp.vec3(0), .01)
        builder.add_triangle(0, 1, 2)
        builder.add_triangle(1, 0, 3)
        model = builder.finalize(device=device)
        contact = SelfContact(model, 'vertex_face', .002, rings=2, truncation=.85)
        target = model.particle_q.numpy().copy()
        target[3, 2] = -.001
        positions = wp.array(target, dtype=wp.vec3, device=device)
        contact.truncate(model.particle_q, positions)
        z = positions.numpy()[3, 2]
        self.assertGreater(z, 0.)
        self.assertLess(z, .001)
