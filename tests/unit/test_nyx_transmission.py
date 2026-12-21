"""Optical checks with a one-row pinhole film and parallel slab faces."""
import unittest

import numpy as np
import warp as wp

from ars.world.assets.geometry.tessellate import tessellate
from ars.world.render.nyx.transmission import Film, Layer, _transmit, bend


class Transmission(unittest.TestCase):
    def test_thin_film_blends_background_and_restores_vertices(self):
        from types import SimpleNamespace
        import torch
        from ars.world.render.nyx.thin_sheet import draw_layers

        vertices = wp.zeros(2, dtype=wp.vec3, device='cpu')
        def draw():
            return [torch.tensor([100 if vertices.numpy()[0, 0] == 0. else 20], dtype=torch.uint8)]
        session = SimpleNamespace(vertices=vertices, renderer=SimpleNamespace(update=lambda: None),
                                  thin_layers=[(slice(0, 1), .25)], _draw=draw)
        self.assertEqual(draw_layers(session)[0].item(), 80)
        np.testing.assert_array_equal(vertices.numpy(), np.zeros((2, 3)))

    def test_fresnel_and_total_internal_reflection(self):
        n = wp.vec3(0., 0., -1.)
        _, reflection = bend(wp.vec3(0., 0., 1.), n, 1./1.5)
        self.assertAlmostEqual(reflection, .04, places=6)
        ray, reflection = bend(wp.vec3(.8, 0., .6), n, 1.5)
        self.assertEqual(reflection, 1.)
        np.testing.assert_allclose(list(ray), [.8, 0., -.6], atol=1.e-6)

    def test_ray_leaves_after_two_internal_reflections(self):
        with wp.ScopedDevice('cpu'):
            # A right-angle prism seen through its long face: both legs reflect totally and the light comes back out.
            points = np.array([[-1, -5, 0], [1, -5, 0], [0, -5, 1], [-1, 5, 0], [1, 5, 0], [0, 5, 1]], dtype=np.float32)
            faces = np.array([[0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0], [0, 1, 2], [3, 5, 4]],
                             dtype=np.int32)
            mesh = wp.Mesh(wp.array(points, dtype=wp.vec3), wp.array(faces.flatten(), dtype=wp.int32))
            film = Film()
            film.eye = wp.vec3(.3, 0., -1.5)
            film.basis = wp.mat33(1., 0., 0., 0., 1., 0., 0., 0., 1.)
            film.focal = 32.
            film.background = wp.full((1, 1, 3), 200, dtype=wp.uint8)
            film.image = wp.zeros((1, 1, 3), dtype=wp.uint8)
            prism = Layer()
            prism.local = wp.transform_identity()
            prism.mesh, prism.weight, prism.distance = mesh.id, 1., 1.
            prism.ior, prism.tint = 1.5, wp.vec3(1., 1., 1.)
            wp.launch(_transmit, (1, 1, 1), inputs=[wp.array([prism], dtype=Layer), wp.array([film], dtype=Film), 1])
            np.testing.assert_allclose(film.image.numpy()[0, 0], 200*.96**.5, atol=1.5)

    def test_slab_offset_attenuation_and_depth(self):
        with wp.ScopedDevice('cpu'):
            points, faces = tessellate('BOX', (5., 5., .5))
            mesh = wp.Mesh(wp.array(points, dtype=wp.vec3), wp.array(faces.flatten(), dtype=wp.int32))
            film = Film()
            film.eye = wp.vec3(0., 0., -1.5)
            film.basis = wp.mat33(1., 0., 0., 0., 1., 0., 0., 0., 1.)
            film.focal = 32.
            ramp = np.tile(np.arange(65, dtype=np.uint8)[None, :, None]*3, (1, 1, 3))
            film.background = wp.array(ramp, dtype=wp.uint8)
            slab = Layer()
            slab.local = wp.transform_identity()
            slab.mesh, slab.weight, slab.distance = mesh.id, 1., 1.
            slab.ior, slab.tint = 1., wp.vec3(.25, 1., 1.)

            def draw(layers):
                film.image = wp.zeros(ramp.shape, dtype=wp.uint8)
                wp.launch(_transmit, (1, 1, 65), inputs=[wp.array(layers, dtype=Layer), wp.array([film], dtype=Film), 1])
                return film.image.numpy().copy()

            np.testing.assert_allclose(draw([slab])[0, 32], [48, 96, 96], atol=1)
            slab.ior = 1.5
            # A ray to the right of centre bends towards the axis. Remove both interface losses.
            pixel = draw([slab])[0, 48, 1]
            self.assertLess(pixel, .96*ramp[0, 48, 1]-2)
            self.assertGreater(pixel, .96*ramp[0, 42, 1])
            blocker = Layer()
            blocker.mesh = mesh.id
            blocker.local = wp.transform(wp.vec3(0., 0., .6), wp.quat_identity())
            self.assertFalse(draw([slab, blocker]).any())
