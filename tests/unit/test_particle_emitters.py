"""Reservoir goals use distinct visits, independent of container occupancy."""
import json
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.base.tasks.definition import Goal, GoalReferenceError
from ars.base.tasks.goals import GoalEvaluator


class EmitterGoals(unittest.TestCase):
    def test_target_is_scoped_to_source(self):
        nozzle = dict(pos=[0, 0, .1], radius_m=.003, flow_ml_s=5)
        box = [[-.02, -.02, 0], [.02, .02, .01]]
        scene = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco', particles=[
            dict(name='jet', material='honey', fill=dict(volume_ml=6, emitter=dict(nozzle, target=box))),
            dict(name='other', material='water', fill=dict(volume_ml=8, emitter=nozzle))]))
        self.assertEqual(scene, SceneConfig.from_dict(json.loads(json.dumps(scene.to_dict()))))
        raw = dict(kind='liquid_volume', subject='jet', container='@target', lower=2, upper=3)
        goal = Goal.parse(raw)
        goal.bind(scene)
        with self.assertRaises(GoalReferenceError):
            Goal.parse(dict(raw, subject='other')).bind(scene)
        snap = dict(particle_regions=dict(jet=dict(emitter=dict(emitted_ml=5., target_ml=2.5))))
        self.assertTrue(GoalEvaluator(goal)(snap).success)
        self.assertFalse(GoalEvaluator(Goal.parse(dict(raw, container='@emitted')))(snap).success)


class WaterOptics(unittest.TestCase):
    def test_refracted_background_through_tinted_slab(self):
        import numpy as np
        import warp as wp
        from ars.world.render.nyx.transmission import Film, Layer, _transmit

        with wp.ScopedDevice('cpu'):
            points = [(x, y, z) for z in (1., 1.2) for x, y in ((-1., -1.), (0., 1.), (1., -1.))]
            mesh = wp.Mesh(wp.array(points, dtype=wp.vec3), wp.array([0, 1, 2, 3, 5, 4], dtype=int))
            normals = wp.array([(.6, 0., -.8)]*6, dtype=wp.vec3)
            pixels = np.full((1, 15, 3), 200, np.uint8)
            pixels[:, :7] = 100
            film = Film()
            film.basis = wp.mat33(*np.eye(3).flatten())
            film.focal, film.near = 100., .01
            film.background = wp.array(pixels, dtype=wp.uint8)
            result = film.image = wp.zeros_like(film.background)
            water = Layer()
            water.mesh, water.normals, water.local = mesh.id, normals, wp.transform_identity()
            water.weight, water.ior, water.tint, water.distance = 1., 1.333, wp.vec3(.4, .8, 1.), .2
            wp.launch(_transmit, (1, 1, 15), [wp.array([water], dtype=Layer), wp.array([film], dtype=Film), 1])
            red, green, blue = result.numpy()[0, 7]
            self.assertLess(red, green)
            self.assertLess(green, blue)
            self.assertTrue(95 < blue <= 100)
