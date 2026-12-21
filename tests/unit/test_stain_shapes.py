"""Stain shapes (ars.base.contracts.scene.stains, ars.world.physics.effects.common.wiping.stain_shapes): every kind rasterises where it should, variants
are seeded and stay inside their bounds, and a contaminated surface takes a shape mask end to end."""
import json
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.scene.stains import KINDS, validate_mask
from ars.world.physics.effects.common.wiping import stain_shapes
from ars.world.physics.effects.common.wiping.contamination import SurfaceField, texel_atlas
from ars.world.assets.geometry.tessellate import tessellate

ROOT = Path(__file__).resolve().parents[2]
BOUNDS = [[-.1, -.1], [.1, .1]]


def level(mask, u, v):
    return float(stain_shapes.levels(mask, [[u, v]])[0])


class StainShapeTests(unittest.TestCase):
    def test_each_kind_inside_and_outside(self):
        cases = {
            'disc': ({'center': [0, 0], 'radius': .02}, (.01, 0), (.03, 0)),
            'ellipse': ({'center': [0, 0], 'radii': [.04, .01], 'angle': 0}, (.03, 0), (0, .02)),
            'rect': ({'center': [0, 0], 'size': [.04, .02], 'angle': np.pi / 2}, (0, .015), (.015, 0)),
            'ring': ({'center': [0, 0], 'radius': .03, 'width': .006}, (.03, 0), (0, 0)),
            'streak': ({'points': [[-.05, 0], [.05, 0]], 'width': .01}, (.04, .004), (0, .01)),
            'polygon': ({'points': [[0, 0], [.04, 0], [0, .04]]}, (.01, .01), (.03, .03)),
            'blob': ({'center': [0, 0], 'radius': .03, 'roughness': .3, 'seed': 3}, (0, 0), (.06, 0)),
            'scatter': ({'bounds': [[0, 0], [.01, .01]], 'count': 1, 'radius': .02, 'seed': 1}, (.005, .005), (.08, .08)),
        }
        self.assertEqual(set(cases), set(KINDS))
        for kind, (fields, inside, outside) in cases.items():
            with self.subTest(kind=kind):
                mask = {'shapes': [dict(fields, kind=kind, level=.8)]}
                self.assertAlmostEqual(level(mask, *inside), .8, places=5)
                self.assertEqual(level(mask, *outside), 0.)

    def test_overlap_keeps_highest_level_and_soft_edge(self):
        mask = {'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': .02, 'level': .4},
                           {'kind': 'disc', 'center': [.01, 0], 'radius': .02, 'level': .9, 'edge': .004}],
                'background': .1}
        self.assertAlmostEqual(level(mask, -.015, 0), .4, places=5)
        self.assertAlmostEqual(level(mask, .01, 0), .9, places=5)
        self.assertAlmostEqual(level(mask, .03, 0), .45, places=5)  # on the soft edge: half
        self.assertAlmostEqual(level(mask, .09, .09), .1, places=5)

    def test_texel_follows_the_finest_feature(self):
        dot = {'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': .003}]}
        patch = {'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': .05}]}
        self.assertAlmostEqual(stain_shapes.texel_size(dot), stain_shapes.TEXEL[0] * 1.5)
        self.assertEqual(stain_shapes.texel_size(patch), stain_shapes.TEXEL[1])
        # a dot between texel centres still leaves dirt on the nearest texel
        self.assertEqual(level(dot, .006, 0), 0.)
        self.assertGreater(float(stain_shapes.levels(dot, [[.006, 0]], texel=.01)[0]), 0.)

    def test_plane_selects_axes(self):
        mask = {'shapes': [{'kind': 'disc', 'center': [0, .5], 'radius': .01}], 'plane': 'xz'}
        atlas = texel_atlas(*tessellate('BOX', (.02, .02, .52)), texel=.005)
        uv, reached = stain_shapes.project(dict(mask, projection='flat'), atlas)
        xyz = atlas.xyz.reshape(-1, 3)[reached]
        np.testing.assert_array_equal(uv[reached], xyz[:, [0, 2]])
        self.assertEqual(stain_shapes.levels(mask, uv[reached]).max(), 1.)

    def test_validation(self):
        for bad in ({'shapes': []}, {'shapes': [{'kind': 'square'}]}, {'shapes': [{'kind': 'disc', 'center': [0, 0]}]},
                    {'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': -1}]}, {'shapes': [], 'plane': 'uv'},
                    {'shapes': [{'kind': 'disc', 'center': [0, 0], 'radius': .1, 'level': 2}]},
                    {'shapes': [{'kind': 'scatter', 'bounds': [[0, 0], [0, 1]], 'count': 3, 'radius': .1}]}):
            with self.subTest(mask=bad), self.assertRaises(ValueError):
                validate_mask(bad)

    def test_variants_are_seeded_and_inside(self):
        variants = [{'kind': 'disc', 'count': [3, 6], 'radius': [.004, .008]},
                    {'kind': 'streak', 'length': [.08, .15], 'bends': [0, 3], 'width': .01},
                    {'kind': 'ring', 'radius': [.02, .04], 'width': [.004, .008]},
                    {'kind': 'blob', 'radius': [.03, .05], 'roughness': [.2, .5]},
                    {'kind': 'polygon', 'radius': .04, 'sides': [3, 7]},
                    {'kind': 'rect', 'size': [[.02, .05], [.02, .05]]},
                    {'kind': 'ellipse', 'radii': [[.02, .05], [.01, .02]]},
                    {'kind': 'scatter', 'count': [8, 15], 'radius': .004, 'spread': .1}]
        atlas = texel_atlas(*tessellate('PLANE', (.3, .3)), texel=.003)
        for variant in variants:
            with self.subTest(kind=variant['kind']):
                a, b = (stain_shapes.sample(variant, BOUNDS, seed=5) for _ in range(2))
                self.assertEqual(a, b)
                self.assertNotEqual(a, stain_shapes.sample(variant, BOUNDS, seed=6))
                self.assertGreater(stain_shapes.coverage(a, atlas), 0.)
                self.assertEqual(stain_shapes.coverage(a, atlas, [[.2, .2, 0], [.3, .3, 0]]), 0.)  # nothing outside the bounds

    def test_surface_field_takes_shape_mask(self):
        ring = {'shapes': [{'kind': 'ring', 'center': [.1, .1], 'radius': .05, 'width': .01}]}
        field = SurfaceField({'mask': ring}, np.array([[0, 0, 0], [.2, 0, 0], [.2, .2, 0], [0, .2, 0]]),
                             np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
        x, y, _ = field.xyz.transpose(2, 0, 1)
        r = np.hypot(x - .1, y - .1)
        selected = field.area > 0
        self.assertLess(np.ptp(field.xyz[..., 0][selected]) / field.initial.shape[0], .006)  # finer than 1 cm
        np.testing.assert_array_equal(field.initial[selected & (abs(r - .05) < .002)], 1.)
        np.testing.assert_array_equal(field.initial[selected & (abs(r - .05) > .008)], 0.)

    def test_tree_test_points_build_on_the_panel(self):
        """Every stain test point (capability 3.1.1.x params) gives a non-empty mask on the panda-wipe panel."""
        from ars.agent_workflows_verified.knowledge import store
        scene = json.loads((ROOT / 'examples/cleaning/panda-wipe/scene.json').read_text(encoding='utf-8'))
        lo, hi = next(s for s in scene['contaminated_surfaces'] if s['name'] == 'panel')['region']
        bounds = [lo[:2], hi[:2]]
        panel = next(s for s in scene['statics'] if s['name'] == 'panel')
        atlas = texel_atlas(*tessellate('BOX', panel['half_extents']), texel=.002)
        points = [n for path in sorted((ROOT / 'content/capabilities/tree').glob('3.1.1.jsonl'))
                  for n in store.read_shard(path) if 'params' in n]
        self.assertGreaterEqual(len(points), 10)
        for node in points:
            for seed in range(3):
                with self.subTest(node=node['id'], seed=seed):
                    mask = stain_shapes.sample(node['params'], bounds, seed=seed)
                    self.assertGreater(stain_shapes.coverage(mask, atlas, (lo, hi)), 0.)


if __name__ == '__main__':
    unittest.main()
