"""Visual meshes face outward: inward-wound faces render black in Nyx, as holes in MuJoCo (ars.world.assets.geometry.winding)."""
import unittest

import numpy as np
import trimesh

from ars.world.assets.geometry.winding import back_share, face_votes, orient_outward


def share(vertices, faces):
    return back_share(*face_votes(vertices, faces))


class VisualWinding(unittest.TestCase):
    def test_flipped_faces_are_measured_and_turned_back(self):
        box = trimesh.creation.box((.4, .2, .1)).subdivide().subdivide()
        faces = np.asarray(box.faces)
        flipped = faces.copy()
        chosen = np.random.default_rng(0).random(len(faces)) < .3
        flipped[chosen] = flipped[chosen][:, ::-1]
        self.assertEqual(share(box.vertices, faces), 0.)
        self.assertGreater(share(box.vertices, flipped), .2)
        oriented, flip = orient_outward(box.vertices, flipped)
        np.testing.assert_array_equal(flip, chosen)
        np.testing.assert_array_equal(oriented, faces)

    def test_open_shell_seen_from_both_sides_is_not_flagged(self):
        sheet = trimesh.creation.box((.4, .2, .1))
        top = np.asarray(sheet.faces)[sheet.face_normals[:, 2] > .5]
        self.assertEqual(share(sheet.vertices, top), 0.)
        self.assertEqual(share(sheet.vertices, top[:, ::-1]), 0.)

    def test_unseen_faces_follow_their_neighbours(self):
        outer = trimesh.creation.box((1., 1., 1.))
        inner = trimesh.creation.box((.5, .5, .5))
        vertices = np.vstack([outer.vertices, inner.vertices])
        faces = np.vstack([outer.faces, np.asarray(inner.faces) + len(outer.vertices)])
        inward = faces.copy()
        inward[:12] = inward[:12, ::-1]  # outer shell inward; the hidden inner box keeps its winding
        oriented, flip = orient_outward(vertices, inward)
        np.testing.assert_array_equal(oriented, faces)
        self.assertEqual(int(flip.sum()), 12)



if __name__ == '__main__':
    unittest.main()
