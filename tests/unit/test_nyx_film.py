"""The requested off-centre view sampled from the symmetric Nyx film matches the Pillow affine resample (CPU torch)."""
import unittest

import numpy as np
from PIL import Image

from ars.world.render.nyx.film import film, sample_film


class FilmSampling(unittest.TestCase):
    def test_off_centre_view_matches_pillow_affine(self):
        import torch
        view = dict(width=24, height=16, fx=30., fy=28., cx=14.2, cy=6.7)
        focal = film(view)
        self.assertLessEqual(focal, min(view['fx'], view['fy']))
        image = np.random.default_rng(0).integers(0, 256, (16, 24, 3), dtype=np.uint8)
        got = sample_film(torch.from_numpy(image), view, focal)
        sx, sy = focal/view['fx'], focal/view['fy']
        dx, dy = 12 - (view['cx'] + .5)*sx, 8 - (view['cy'] + .5)*sy
        want = np.asarray(Image.fromarray(image).transform((24, 16), Image.AFFINE, (sx, 0., dx, 0., sy, dy), Image.BILINEAR))
        self.assertLessEqual(int(np.abs(got.astype(int) - want.astype(int)).max()), 1)

    def test_centred_view_is_the_film(self):
        import torch
        image = np.arange(4*6*3, dtype=np.uint8).reshape(4, 6, 3)
        view = dict(width=6, height=4, fx=5., fy=5., cx=2.5, cy=1.5)
        np.testing.assert_array_equal(sample_film(torch.from_numpy(image), view, film(view)), image)
