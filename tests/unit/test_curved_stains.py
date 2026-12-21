"""One-sided and geodesic stain projection, measured in local metres."""
import math
import unittest

import numpy as np

from ars.world.assets.shapes.primitives import shape
from ars.base.contracts.scene.stains import validate_mask
from ars.world.physics.effects.common.wiping.contamination import texel_atlas
from ars.world.physics.effects.common.wiping.stain_shapes import levels, rasterize, texel_size
from ars.world.assets.geometry.tessellate import tessellate


def disc(radius, center=(0., 0.), **options):
    return dict(shapes=[dict(kind='disc', center=center, radius=radius)], **options)


def primitive(kind, scale, texel):
    return texel_atlas(*tessellate(kind, scale), texel=texel)


class CurvedStains(unittest.TestCase):
    def test_box_top(self):
        mask = disc(.03, (.01, -.02))
        t = texel_size(mask)
        atlas = primitive('BOX', (.1, .1, .02), t)
        surface = rasterize(mask, atlas)
        flat = rasterize(dict(mask, projection='flat'), atlas)
        self.assertLessEqual(abs(surface-flat).max(), 1e-6)
        top = atlas.normal[..., 2] > .5
        for result in (flat, surface):
            self.assertLessEqual(abs(result[top] - levels(mask, atlas.xyz[top, :2], t)).max(), 1e-6)

    def test_box_bottom(self):
        mask = disc(.03, (.01, -.02))
        atlas = primitive('BOX', (.1, .1, .02), texel_size(mask))
        for mode in ('surface', 'flat'):
            for side, sign in [('+', 1), ('-', -1)]:
                result = rasterize(dict(mask, projection=mode, side=side), atlas)
                self.assertEqual(np.count_nonzero(result[sign * atlas.normal[..., 2] < -.5]), 0)

    def test_cylinder(self):
        atlas = primitive('CYLINDER', (.04, .06), .004)
        x, y, z = atlas.xyz.transpose(2, 0, 1)
        for theta in (0., 1.):
            mask = disc(.02, (.04 * math.sin(theta), 0), plane='xz')
            result = rasterize(mask, atlas)
            delta = (np.arctan2(x, y) - theta + np.pi) % (2*np.pi) - np.pi
            geo = np.hypot(.04 * delta, z)
            wall = (atlas.area > 0) & (abs(atlas.normal[..., 2]) < .5)
            self.assertLessEqual(abs((result * atlas.area).sum() / (np.pi*.02**2) - 1), .10)
            np.testing.assert_array_equal(result[wall & (geo <= .02-texel_size(mask))], 1.)
            np.testing.assert_array_equal(result[wall & (geo >= .02+texel_size(mask))], 0.)
            self.assertEqual(np.count_nonzero(result[(abs(delta) > np.pi/2) | ~wall]), 0)

    def test_sphere(self):
        atlas = primitive('SPHERE', (.05,), .004)
        result = rasterize(disc(.02), atlas)
        target = 2*np.pi*.05**2 * (1 - math.cos(.02/.05))
        self.assertLessEqual(abs((result * atlas.area).sum() / target - 1), .10)
        self.assertEqual(np.count_nonzero(result[atlas.xyz[..., 2] < 0]), 0)

    def test_cup(self):
        mesh = shape('cup', dict(radius=.06, height=.05, wall=.004, bottom=.005)).visual
        t = texel_size(disc(.05))
        atlas = texel_atlas(mesh.vertices, mesh.faces, texel=t)
        self.assertLessEqual(abs(atlas.area.sum() / mesh.area - 1), .05)
        z = atlas.xyz[..., 2]
        nz = atlas.normal[..., 2]
        radius = np.linalg.norm(atlas.xyz[..., :2], axis=-1)
        floor = (nz > .5) & np.isclose(z, -.02)
        result = rasterize(disc(.05, projection='flat'), atlas)
        np.testing.assert_array_equal(result[floor & (radius <= .04)], 1.)
        self.assertEqual(np.count_nonzero(result[(nz <= .5) | np.isclose(z, .025)]), 0)
        radial = (atlas.xyz[..., :2] * atlas.normal[..., :2]).sum(-1)
        for r in (.07, .09):
            result = rasterize(disc(r), atlas)
            geo = .056 + z + .02
            np.testing.assert_array_equal(result[(radial < 0) & (geo <= r-t)], 1.)
            np.testing.assert_array_equal(result[(radial < 0) & (geo >= r+t)], 0.)
            self.assertEqual(np.count_nonzero(result[(radial > 0) | (nz < -.5)]), 0)

    def test_overhang(self):
        mask = dict(shapes=[dict(kind='rect', center=[0, 0], size=[.12, .12])], projection='flat')
        t = texel_size(mask)
        lower, lf = tessellate('BOX', (.05, .05, .005))
        upper, uf = tessellate('BOX', (.02, .02, .005))
        atlas = texel_atlas(np.vstack([lower, upper+[0, 0, .03]]), np.vstack([lf, uf+len(lower)]), texel=t)
        result = rasterize(mask, atlas)
        top = atlas.normal[..., 2] > .5
        lower = top & np.isclose(atlas.xyz[..., 2], .005)
        radius = abs(atlas.xyz[..., :2]).max(-1)
        np.testing.assert_array_equal(result[lower & (radius < .02-t)], 0.)
        np.testing.assert_array_equal(result[lower & (radius > .02+t)], 1.)
        np.testing.assert_array_equal(result[top & ~lower], 1.)
        self.assertEqual(np.count_nonzero(result[~top]), 0)

    def test_thin_plate(self):
        atlas = primitive('BOX', (.05, .05, .001), texel_size(disc(.02)))
        for x in (0., .04):
            for mode in ('surface', 'flat'):
                for sign, side in [(1, '+'), (-1, '-')]:
                    result = rasterize(disc(.02, (x, 0), projection=mode, side=side), atlas)
                    self.assertEqual(np.count_nonzero(result[sign * atlas.normal[..., 2] < -.5]), 0)

    def test_validation(self):
        mask = validate_mask(disc(.03, (.01, -.02)))
        self.assertEqual((mask['projection'], mask['side']), ('surface', '+'))
        np.testing.assert_allclose(mask['anchor'], [.01, -.02])
        with self.assertRaisesRegex(ValueError, 'anchor'):
            validate_mask(dict(mask, projection='flat'))
        with self.assertRaisesRegex(ValueError, 'anchor'):
            rasterize(dict(mask, anchor=[1, 1]), primitive('BOX', (.1, .1, .02), .01))
