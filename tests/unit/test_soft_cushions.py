"""Cushions, pillows and bolsters (base.contracts.scene.cushions): scene contract, shaped tet volumes, the fill
expansion of the deformables tool, smooth covers and the loft goal statistic. Physics: tests/integration/test_soft_cushions.py."""
import json
import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.scene import cushions
from ars.base.contracts.scene.config import SceneConfig


def scene(**soft):
    row = cushions.expand(dict(dict(kind='cushion', name='cushion', position=[0., 0., .002]), **soft))
    return dict(schema_version=1, bodies=[dict(name='box', position=[0., 0., .3], half_extents=[.08, .08, .08], density=500.)], solver='mujoco', control_hz=60, substeps=4, softs=[row],
                fba=cushions.fba_options([soft], None), fba_coupling=dict(direction='two_way', soft_iterations=15))


class CushionContractTests(unittest.TestCase):
    def test_expansion_round_trips_and_keeps_plain_softs_unchanged(self):
        config = SceneConfig.from_dict(scene())
        soft = config.softs[0]
        self.assertEqual((soft.shape.kind, soft.cells, soft.young), ('cushion', (14, 14, 3), 1150.))
        self.assertEqual(soft.plasticity.max_compaction, .4)
        self.assertEqual(soft.cover.subdivisions, 1)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        plain = scene()
        plain['softs'][0] = {k: v for k, v in plain['softs'][0].items() if k not in ('shape', 'plasticity', 'cover')}
        self.assertFalse({'shape', 'plasticity', 'cover'} & set(json.loads(json.dumps(SceneConfig.from_dict(plain).to_dict()))['softs'][0]))

    def test_fills_and_overrides(self):
        latex = cushions.expand(dict(kind='pillow', name='p', position=[0, 0, 0], fill='latex'))
        self.assertNotIn('plasticity', latex)
        self.assertEqual((latex['young'], latex['cells']), (1800., [10, 14, 3]))
        elastic = cushions.expand(dict(kind='cushion', name='c', position=[0, 0, 0], plasticity=False))
        self.assertNotIn('plasticity', elastic)
        bolster = cushions.expand(dict(kind='bolster', name='b', position=[0, 0, 0], spacing=.03))
        self.assertEqual(bolster['cells'], [17, 6, 6])
        for bad in (dict(fill='feathers'), dict(spacing=.08)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cushions.expand(dict(dict(kind='cushion', name='c', position=[0, 0, 0]), **bad))
        with self.assertRaisesRegex(ValueError, 'scene-wide'):
            cushions.fba_options([dict(fill='cotton'), dict(fill='memory_foam')], None)
        mixed = cushions.fba_options([dict(fill='cotton'), dict(fill='latex')], dict(rayleigh_alpha=1., rayleigh_beta=.01))
        self.assertEqual((mixed['rayleigh_alpha'], mixed['face_contacts']), (1., True))

    def test_fibre_cycle_rate_is_drawn_per_fill(self):
        for fill in ('cotton', 'cotton_lumbar'):
            soft = SceneConfig.from_dict(scene(fill=fill)).softs[0]
            self.assertGreater(soft.plasticity.cycle_rate, 0.)
        for fill in ('memory_foam', 'latex'):
            self.assertIsNone(SceneConfig.from_dict(scene(fill=fill)).softs[0].plasticity)
        for rate in (0., 18., 32.):
            config = SceneConfig.from_dict(scene(plasticity=dict(cycle_rate=rate)))
            self.assertEqual(config.softs[0].plasticity.cycle_rate, rate)
        with self.assertRaisesRegex(ValueError, 'cycle_rate'):
            SceneConfig.from_dict(scene(plasticity=dict(cycle_rate=-1.)))

    def test_invalid_rows_are_refused(self):
        for change, message in ((lambda s: s['softs'][0]['shape'].update(kind='sofa'), 'shape kind'),
                                (lambda s: s['fba'].update(stretching_model='arap'), 'plasticity'),
                                (lambda s: s['softs'][0]['plasticity'].update(densification=1.99), 'densification'),
                                (lambda s: s['softs'][0]['plasticity'].update(max_compaction=.9), 'max_compaction'),
                                (lambda s: s['softs'][0]['cover'].update(subdivisions=3), 'subdivisions')):
            data = scene()
            change(data)
            with self.subTest(message=message), self.assertRaises(ValueError):
                SceneConfig.from_dict(data)


class CushionCycleTests(unittest.TestCase):
    def test_loaded_rebound_and_first_lift_preserve_compaction(self):
        import warp as wp
        from ars.world.physics.effects.fba.plasticity import _cycle

        strain = wp.zeros(1, dtype=wp.int64, device='cpu')
        history = wp.zeros(1, dtype=wp.vec3, device='cpu')
        recovered = wp.zeros(1, dtype=float, device='cpu')

        def recovery(compressions):
            total = 0.
            for value in compressions:
                strain.fill_(int(value * 1.e9))
                wp.launch(_cycle, dim=1, inputs=[strain, 1. / 60, history, recovered], device='cpu')
                total += recovered.numpy()[0]
            return total

        # Whole-fill volume strain on impact, under the resting box, and after lifting.
        self.assertEqual(recovery([.39, .35] + [.32] * 15 + [.356, .338, .28, .20] + [.20] * 15), 0.)
        self.assertGreater(recovery([.26, .25, .20]), .05)


class CushionVolumeTests(unittest.TestCase):
    def test_every_shape_is_a_valid_volume_in_its_box(self):
        from ars.world.assets.shapes.cushion import cushion_volume
        for kind in cushions.KINDS:
            row = cushions.expand(dict(kind=kind, name='a', position=[0, 0, 0]))
            shape = SimpleNamespace(kind=kind, edge_ratio=.14, corner_round=.14, puff=.45)
            vertices, tets = cushion_volume(row['size'], row['cells'], shape)
            q = vertices[tets]
            volume = np.linalg.det(np.stack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]), axis=2))
            with self.subTest(kind=kind):
                self.assertGreater(volume.min(), .02 * volume.mean())
                self.assertAlmostEqual(vertices[:, 2].min(), 0.)
                self.assertAlmostEqual(vertices[:, 2].max(), row['size'][2], delta=.002)
                np.testing.assert_allclose(vertices[:, :2].max(0), np.asarray(row['size'][:2]) / 2, rtol=.03)
                self.assertEqual(len(np.unique(tets)), len(vertices))
        vertices, tets = cushion_volume((.48, .48, .18), (14, 14, 3), SimpleNamespace(kind='cushion', edge_ratio=.14,
                                                                                      corner_round=.14, puff=.45))
        self.assertEqual((len(vertices), len(tets)), (900, 2940))  # the validated prototype lattice


class CoverTests(unittest.TestCase):
    def test_subdivision_weights_faces_and_uvs(self):
        from ars.world.render.deformables.cover import cover_topology, cover_uv
        corners = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        # An unused particle (index 6: a soft's interior) never enters the cover.
        for levels, vertices, triangles in ((0, 6, 8), (1, 18, 32), (2, 66, 128)):
            offsets, columns, weights, refined = cover_topology(faces, 7, levels, .45)
            with self.subTest(levels=levels):
                self.assertEqual((len(offsets) - 1, len(refined)), (vertices, triangles))
                np.testing.assert_allclose(np.add.reduceat(weights, offsets[:-1]), 1.)
                self.assertNotIn(6, columns)
        offsets, columns, weights, refined = cover_topology(faces, 6, 1, 0.)
        uv = cover_uv((offsets, columns, weights, refined), corners[:, :2])
        np.testing.assert_allclose(uv[:6], corners[:, :2])  # smoothing 0: a plain midpoint split
        for a, b, c in refined[:len(faces)]:  # the first child of each face: (corner, edge, edge) midpoints
            self.assertTrue(any(np.allclose(uv[b], (uv[a] + uv[k]) / 2) for k in range(6)))


class LoftGoalTests(unittest.TestCase):
    def test_extent_statistic(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.particle_goals import particle_value
        goal = Goal.parse(dict(kind='particle_set_axis', subject='cushion', index=2, stat='extent', lower=.16, upper=1.))
        snapshot = dict(particle_spans=[dict(name='cushion', start=0, end=3)], particle_sets={},
                        particle_q=[[0, 0, .002], [0, 0, .17], [0, 0, .09]])
        self.assertAlmostEqual(particle_value(goal, snapshot), .168)
        with self.assertRaises(ValueError):
            Goal.parse(dict(kind='particle_set_axis', subject='cushion', index=2, stat='range', lower=0., upper=1.))


if __name__ == '__main__':
    unittest.main()
