"""Asset-library COL-02 limit: max(5 mm, 2% of the object's bounding-box diagonal)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/asset_library'))
from process import COL02_DIAGONAL_FRACTION, COL02_MIN_LIMIT_M, col02_limit
from round_fit import fit


def l_shape(scale):
    """Two bars whose single hull bridges the inner corner by far more than 2% of the diagonal."""
    mesh = trimesh.util.concatenate([trimesh.creation.box((1, .2, .2)),
                                     trimesh.creation.box((.2, .2, 1)).apply_translation((.4, 0, .4))])
    return mesh.apply_scale(scale)


class Col02Limit(unittest.TestCase):
    def test_larger_of_the_floor_and_the_fraction(self):
        # Diagonals of 0.2 m and 0.3 m sit on both sides of the 0.25 m crossover.
        self.assertEqual(col02_limit([[0, 0, 0], [.12, .16, 0]]), COL02_MIN_LIMIT_M)
        self.assertAlmostEqual(col02_limit([[0, 0, 0], [.18, .24, 0]]), COL02_DIAGONAL_FRACTION*.3)
        self.assertAlmostEqual(col02_limit([[-.5, 0, 0], [.5, 2, 0], [0, -.5, 0]]), COL02_DIAGONAL_FRACTION*np.sqrt(7.25))
        self.assertAlmostEqual(COL02_MIN_LIMIT_M/COL02_DIAGONAL_FRACTION, .25)

    def test_same_shape_gets_the_same_verdict_at_any_size(self):
        for scale in (.05, 2.):
            mesh = l_shape(scale)
            _, check = fit(mesh, col02_limit(mesh.bounds))
            self.assertFalse(check['passed'])
            box = trimesh.creation.box((scale, scale/2, scale/4))
            _, check = fit(box, col02_limit(box.bounds))
            self.assertTrue(check['passed'])


if __name__ == '__main__':
    unittest.main()
