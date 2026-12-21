"""Separation of rendered cubies through the continuous quarter-turn sweep."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.scene.layer_clutch import FACES, SLOTS


class LayerGeometry(unittest.TestCase):
    def test_swept_separation(self):
        root = Path(__file__).resolve().parents[2]
        scene = json.loads((root/'examples/articulated/layer-clutch/scene.json').read_text())
        bodies = scene['bodies'][:26]
        centers = np.asarray([b['position'] for b in bodies])
        centers -= centers.mean(axis=0)
        # Include the facelets, whose outer surfaces are 1.018 cubie half-widths from the center.
        radii = 1.018 * np.asarray([b['half_extents'] for b in bodies])
        for axis,_,_ in FACES:
            axis = np.array(axis)
            moving = np.asarray(SLOTS) @ axis == 1
            for angle in np.linspace(0,np.pi/2,91):
                rotation = Rotation.from_rotvec(axis*angle)
                active = rotation.apply(centers[moving])
                near = active @ axis - radii[moving] @ abs(axis)
                far = centers[~moving] @ axis + radii[~moving] @ abs(axis)
                self.assertGreater(near.min()-far.max(),0)
                # Same-layer boxes stay parallel. Their center gaps are measured in the rotating frame.
                local = rotation.inv().apply(active)
                a,b = np.triu_indices(9,k=1)
                gaps = abs(local[a]-local[b]) - radii[moving][a] - radii[moving][b]
                self.assertTrue(np.all(gaps.max(axis=1) > 0))
