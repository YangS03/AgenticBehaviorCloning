"""SceneConfig.fluid and the fluid medium in solver_options: parsing, refusals and the inertia boxes of the liquid stage."""
import json
import re
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig

BOX = {'name': 'cube', 'position': [0., 0., .5], 'half_extents': [.05, .05, .05]}
WATER = {'name': 'water', 'density': 1000., 'region': [[-1., -1., 0.], [1., 1., .3]]}


def scene(**fields):
    return SceneConfig.from_dict({'schema_version': 1, 'solver': 'mujoco', 'bodies': [BOX], **fields})


class FluidConfig(unittest.TestCase):
    def test_round_trip_and_absent_block(self):
        config = scene(solver_options={'density': 1.2, 'viscosity': 1.8e-5, 'wind': [1, 0, 0]},
                       fluid={'ellipsoids': [{'entity': 'cube'}], 'liquids': [WATER]})
        data = config.to_dict()
        medium = {k: data['solver_options'][k] for k in ('density', 'viscosity', 'wind')}
        self.assertEqual(medium, {'density': 1.2, 'viscosity': 1.8e-5, 'wind': (1., 0., 0.)})
        self.assertEqual(data['fluid']['ellipsoids'][0]['coefficients'], (.5, .25, 1.5, 1., 1.))
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(data))).sha256, config.sha256)
        self.assertNotIn('fluid', scene().to_dict())

    def test_refusals(self):
        cases = {
            'fluid.ellipsoids: [\'ghost\'] are not scene bodies or objects': dict(fluid={'ellipsoids': [{'entity': 'ghost'}]}),
            'fluid: declare ellipsoids or liquids': dict(fluid={}),
            'lower corner must be below': dict(fluid={'liquids': [{**WATER, 'region': [[0, 0, 1], [1, 1, 0]]}]}),
            'fluid.liquids.density: invalid sign': dict(fluid={'liquids': [{**WATER, 'density': 0}]}),
            'solver_options.density: invalid sign': dict(solver_options={'density': -1.}),
            'solver_options.wind: expected 3 numbers': dict(solver_options={'wind': [1, 0]}),
            'unknown fields': dict(fluid={'liquids': [{**WATER, 'surface': 1}]}),
        }
        for message, fields in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, re.escape(message)):
                scene(**fields)

    def test_registry_scope(self):
        message = 'fluid .* requires solver mujoco'
        with self.assertRaisesRegex(ValueError, message):
            SceneConfig.from_dict({'schema_version': 1, 'bodies': [BOX], 'fluid': {'liquids': [WATER]}})
        cloth = {'name': 'towel', 'position': [0., 0., .3], 'size': [.1, .1], 'cells': [2, 2], 'areal_density': .3,
                 'particle_radius': .004, 'tri_ke': 25., 'tri_ka': 50., 'tri_kd': 0., 'edge_ke': 1e-3, 'edge_kd': 0.}
        with self.assertRaisesRegex(ValueError, message):
            scene(cloths=[cloth], one_way={}, fluid={'liquids': [WATER]})
        from ars.base.contracts import solvers
        self.assertIn('fluid', solvers.MUJOCO.features)


class InertiaBoxes(unittest.TestCase):
    def test_uniform_boxes_give_their_own_extents(self):
        from ars.world.physics.effects.common.liquid_forces import inertia_boxes
        half = np.array([[.05, .05, .05], [.1, .1, .03], [.2, .05, .01]])
        mass = np.array([1., 2., .5])
        sides = 2 * half
        moments = mass[:, None] / 12 * (sides ** 2).sum(1, keepdims=True) - mass[:, None] / 12 * sides ** 2
        quat, found, principal = inertia_boxes(mass, np.stack([np.diag(m) for m in moments]))
        from scipy.spatial.transform import Rotation
        for q, h, expected in zip(quat, found, half):
            rotated = np.abs(Rotation.from_quat(q).as_matrix()) @ h  # extents in body axes
            np.testing.assert_allclose(rotated, expected, rtol=1e-9)
        np.testing.assert_allclose(np.sort(principal, 1), np.sort(moments, 1), rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
