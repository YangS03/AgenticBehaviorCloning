"""Stains on hidden collision shapes are drawn on the visual shapes of their body (world.render.stains)."""
from types import SimpleNamespace
import unittest

import numpy as np

from ars.base.contracts.render.scene import RenderShape
from ars.world.physics.effects.common.wiping.contamination import SurfaceField
from ars.world.assets.geometry.tessellate import tessellate
from ars.world.render.stains import StainTexture as Stain, carried_stains, drawn_stains

HALF = (.2, .1, .02)  # m: table top half extents
IDENTITY = [0., 0., 0., 0., 0., 0., 1.]


def shape(index, label, *, body=0, visual=True, pose=IDENTITY, scale=HALF):
    return RenderShape(index, 'BOX', body, list(pose), list(scale), [.6, .6, .6], visual, visual, False, not visual, label)


def field(mask=1.):
    vertices, faces = tessellate('BOX', HALF)
    top = [[-HALF[0], -HALF[1], HALF[2] - .001], [HALF[0], HALF[1], HALF[2] + .001]]
    return SurfaceField(dict(name='top', region=top, mask=mask, color=[.2, .1, .05]), vertices, faces)


class CarriedStains(unittest.TestCase):
    def test_visual_shape_shows_the_collider_stain_of_each_frame(self):
        collider = field()
        scene = SimpleNamespace(shapes=(shape(0, 'top/visual'), shape(1, 'top/collider', visual=False)), meshes={})
        carried, lost = carried_stains(scene, {1: collider}, [scene.shapes[0]])
        self.assertEqual((sorted(carried), lost), ([0], []))
        stain = carried[0]
        top = (stain.area > 0) & (stain.xyz[..., 2] > HALF[2] - 1e-6)
        sides = (stain.area > 0) & (stain.xyz[..., 2] < HALF[2] - 1e-3)
        self.assertGreater(top.sum(), 100)
        np.testing.assert_allclose(stain.mask[top], 1., atol=1e-6)
        np.testing.assert_array_equal(stain.mask[sides], 0.)  # the stain is declared on the top face only
        revision = stain.revision
        x = collider.xyz[..., 0]
        collider.restore(np.where(x < 0, collider.initial, 0.).astype(np.float32))  # a recorded frame: left half wiped
        self.assertNotEqual(stain.revision, revision)
        mask, left = stain.mask, stain.xyz[..., 0]
        self.assertGreater(mask[top & (left < -.03)].min(), .99)
        self.assertLess(mask[top & (left > .03)].max(), .01)

    def test_moved_visual_and_other_bodies(self):
        collider = field()
        # the visual top sits 1 cm higher in the body frame than the collider: still carried; another body is not
        raised = shape(0, 'top/visual', pose=[0., 0., .01, 0., 0., 0., 1.])
        scene = SimpleNamespace(shapes=(raised, shape(1, 'top/collider', visual=False), shape(2, 'cup', body=1)), meshes={})
        carried, lost = carried_stains(scene, {1: collider}, [scene.shapes[0], scene.shapes[2]])
        self.assertEqual((sorted(carried), lost), ([0], []))
        top = (carried[0].area > 0) & (carried[0].xyz[..., 2] > HALF[2] - 1e-6)
        self.assertGreater(carried[0].mask[top].mean(), .99)

    def test_stain_without_a_visual_surface_is_reported(self):
        scene = SimpleNamespace(shapes=(shape(0, 'cup', body=1), shape(1, 'top/collider', visual=False)), meshes={})
        carried, lost = carried_stains(scene, {1: field()}, [scene.shapes[0]])
        self.assertEqual((carried, lost), ({}, ['top/collider']))

    def test_drawn_stains_are_own_and_carried_fields_of_drawn_shapes(self):
        own, collider = field(), field()
        scene = SimpleNamespace(shapes=(shape(0, 'top/visual'), shape(1, 'top/collider', visual=False),
                                        shape(2, 'cup', body=1)), meshes={})
        drawn, lost = drawn_stains(scene, {2: own, 1: collider}, [scene.shapes[0], scene.shapes[2]])
        self.assertEqual((sorted(drawn), drawn[2], lost), ([0, 2], own, []))


class StainTexture(unittest.TestCase):
    def test_a_new_mask_rewrites_its_texels_and_an_equal_mask_writes_nothing(self):
        surface = SimpleNamespace(mask=np.ones((4, 6), np.float32), area=np.ones((4, 6)), revision=1,
                                  spec={'color': [.2, .1, .05]})
        albedo = np.random.default_rng(0).random((4, 6, 3))
        stain, fresh = Stain(surface, albedo), Stain(surface, albedo)
        self.assertTrue(stain.bake())
        surface.mask = np.where(np.arange(6) < 3, 1., .25).astype(np.float32) * np.ones((4, 1), np.float32)
        surface.revision = 2
        self.assertTrue(stain.stale)
        self.assertTrue(stain.bake())
        self.assertTrue(fresh.bake())  # one full blend of the same mask
        np.testing.assert_array_equal(stain.image, fresh.image)
        surface.revision = 3  # a revision with the same mask, as a recorded sample that wiped nothing
        self.assertFalse(stain.bake())
        self.assertFalse(stain.stale)


if __name__ == '__main__':
    unittest.main()
