"""Thin primitive colliders stacked on or overlapping another collider of one body are reported; others are not."""
from types import SimpleNamespace
import unittest
import warnings

from ars.world.robots.colliders import thin_overlaps
from ars.world.robots.manager import ColliderWarning, _check_colliders

I = [1., 0., 0., 0.]  # MuJoCo quaternions are wxyz


def box(name, body, size, pos=(0., 0., 0.), quat=I, collide=1, kind=6):
    return dict(name=name, type=kind, bodyid=body, size=list(size), pos=list(pos), quat=list(quat), contype=collide, conaffinity=collide)


def ir(*geoms):
    return SimpleNamespace(bodies=({'id': 1, 'name': 'book'}, {'id': 2, 'name': 'tray'}), geometries=geoms, source={'pack_id': 'desk'})


class ThinOverlaps(unittest.TestCase):
    # The renderer desk's book as generated: a pages box with 3.3 mm covers stacked flush on top and bottom.
    BOOK = (box('pages', 1, (.08525, .06325, .009625)), box('cover_top', 1, (.09075, .06875, .00165), (0, 0, .011275)),
            box('cover_bottom', 1, (.09075, .06875, .00165), (0, 0, -.011275)))

    def test_book_of_overlapping_thin_boxes_is_reported(self):
        found = thin_overlaps(ir(*self.BOOK))
        self.assertEqual(sorted(f['geoms'] for f in found), [('pages', 'cover_bottom'), ('pages', 'cover_top')])
        self.assertTrue(all(f['body'] == 'book' and abs(f['thin_half_m'] - .00165) < 1e-9 for f in found))

    def test_single_enclosing_box_visual_twins_meshes_and_other_bodies_are_clean(self):
        hull = box('book_hull', 1, (.091, .069, .0129))
        visual = [dict(g, contype=0, conaffinity=0) for g in self.BOOK]
        meshes = [box('piece0', 2, (.05, .05, .001), kind=7), box('piece1', 2, (.05, .05, .001), kind=7)]
        other_body = box('plate', 2, (.05, .05, .001), (0, 0, .0))
        self.assertEqual(thin_overlaps(ir(hull, *visual, *meshes, other_body)), [])

    def test_cup_wall_meeting_bottom_at_rim_is_clean(self):
        bottom = box("bottom", 1, (.04, .04, .0025))
        wall = box("wall", 1, (.0025, .02, .05), (.04, 0, .0525))
        burner = box("burner", 1, (.006, .006, .002), (0, 0, .0045))
        self.assertEqual(thin_overlaps(ir(bottom, wall, burner)), [])

    def test_separated_thin_plates_and_thick_overlaps_are_clean(self):
        apart = (box('a', 1, (.05, .05, .002)), box('b', 1, (.05, .05, .002), (0, 0, .005)))
        touching = (box('a', 1, (.05, .05, .002)), box('b', 1, (.05, .05, .002), (0, 0, .004)))
        thick = (box('c', 1, (.05, .05, .02)), box('d', 1, (.05, .05, .02), (0, 0, .01)))
        self.assertEqual(thin_overlaps(ir(*apart)), [])
        self.assertEqual(len(thin_overlaps(ir(*touching))), 1)
        self.assertEqual(thin_overlaps(ir(*thick)), [])

    def test_rotated_thin_box_uses_its_body_frame_bounds(self):
        turned = [0.7071068, 0.7071068, 0., 0.]  # 90 degrees about x: the thin axis becomes y
        found = thin_overlaps(ir(box('slab', 1, (.05, .05, .002), quat=turned), box('core', 1, (.04, .04, .04))))
        self.assertEqual(len(found), 1)

    def test_object_packs_warn_and_robots_do_not(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _check_colliders(ir(*self.BOOK), passive=False)
            self.assertEqual(caught, [])
            _check_colliders(ir(*self.BOOK), passive=True)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, ColliderWarning)
        self.assertIn('desk', str(caught[0].message)); self.assertIn('cover_top', str(caught[0].message))


if __name__ == '__main__':
    unittest.main()
