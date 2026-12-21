"""Beanbag authoring, material and shape Goals."""
from pathlib import Path
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.core.particles.seeding import recipe, seed


class Beanbag(unittest.TestCase):
    def test_fill_and_shape(self):
        scene, _ = load_project(Path(__file__).resolve().parents[2] / 'examples/fluids-granular/beanbag/scene.json')
        bag, = scene.particles
        kind, spacing, count = recipe(bag)
        points = seed(bag)
        self.assertEqual(len(points), count)
        self.assertAlmostEqual(count*kind.density*spacing**3, bag.fill.mass)
        self.assertTrue((np.sum(abs((points-points.mean(0))[:, :2] / (np.array(bag.fill.size[:2])/2))**bag.fill.power, axis=1) < 1).all())
        goal = Goal.parse(dict(kind='beanbag_shape', subject='bag', stat='rim', lower=.08, upper=.15))
        goal.check(scene, joint_types={})
        sample = dict(particle_q=points.tolist(), particle_spans=[dict(name='bag', start=0, end=count)])
        evaluate = GoalEvaluator(goal)
        self.assertFalse(evaluate(sample).success)
        points[points[:, 1] > 0, 2] += .1
        sample["particle_q"] = points.tolist()
        self.assertTrue(evaluate(sample).success)

    def test_closed_oriented_shell_and_mass(self):
        from dataclasses import replace
        from ars.world.physics.coupling.filled.coupler import closed_mesh
        root = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/beanbag'
        for filename in ('scene', 'pouch', 'sack'):
            scene, _ = load_project(root / (filename+'.json'))
            entity, = scene.particles
            v, faces = closed_mesh(entity.fill, entity.fill.cells)
            edges = np.column_stack((faces.ravel(), np.roll(faces, 1, axis=1).ravel()))
            self.assertEqual(len(set(map(tuple, edges))), len(edges))
            self.assertEqual(set(map(tuple, edges)), set(map(tuple, edges[:, ::-1])))
            a,b,c = v[faces].transpose(1,0,2)
            self.assertTrue(np.all((np.cross(b-a,c-a)*(a-v.mean(0))).sum(axis=1)>0))
            for contents in ('rice','beans','flour','beads','sand'):
                smaller = replace(entity, fill=replace(entity.fill, contents=contents, fill_fraction=.35))
                material, spacing, n = recipe(smaller)
                self.assertLess(n, len(seed(entity)))
                self.assertAlmostEqual(n*material.density*spacing**3, entity.fill.mass)

    def test_shell_damping_preserves_rigid_motion(self):
        from ars.world.physics.coupling.filled.coupler import deformation_drag
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 3))
        mass = rng.uniform(.1, 1., (len(x), 1))
        rigid = np.cross([.7, -.2, .4], x) + [1., .3, -.5]
        np.testing.assert_allclose(deformation_drag(x, rigid, mass, 1/60), 0., atol=1e-12)
        velocity = rigid + rng.normal(size=x.shape)
        force = deformation_drag(x, velocity, mass, 1/60)
        np.testing.assert_allclose(force.sum(0), 0., atol=1e-12)
        np.testing.assert_allclose(np.cross(x, force).sum(0), 0., atol=1e-12)
        self.assertLess((force*velocity).sum(), 0.)
