"""MuJoCo-Warp constraint-row capacity (njmax) follows the contact capacity (nconmax). Hand-built model descriptions."""
from types import SimpleNamespace
import unittest

import newton
import numpy as np

from ars.world.physics.core.assembly import capacity_rows_per_contact, constraint_rows, mujoco_capacity


class Array:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


def model(worlds, dofs, condim=(3,), equalities=(), tendons=0, shapes=100):
    """`shapes` colliding shapes on one free body in world 0 (the per-world peak counts the busiest world)."""
    attrs = SimpleNamespace(condim=Array(condim), equality_constraint_type=Array(equalities))
    return SimpleNamespace(world_count=worlds, joint_dof_count=dofs, mujoco=attrs, custom_frequency_counts={"mujoco:tendon": tendons},
                           body_count=1, joint_count=1, joint_parent=Array([-1]), joint_child=Array([0]),
                           joint_type=Array([int(newton.JointType.FREE)]), shape_count=shapes, shape_body=Array([0] * shapes),
                           shape_flags=Array([int(newton.ShapeFlags.COLLIDE_SHAPES)] * shapes), shape_world=Array([0] * shapes))


def config(njmax=1024, nconmax=256, cone=None):
    return SimpleNamespace(mujoco_njmax=njmax, mujoco_nconmax=nconmax,
                           solver_options=None if cone is None else SimpleNamespace(
                               cone=cone, impratio=None, tolerance=None, ls_tolerance=None, ls_iterations=None,
                               jacobian=None, constraint_solver=None, density=None, viscosity=None, wind=None))


class ConstraintRows(unittest.TestCase):
    def test_rows_per_contact_follow_the_cone(self):
        self.assertEqual([capacity_rows_per_contact(c) for c in (1, 3, 4, 6)], [1, 3, 4, 6])
        self.assertEqual([capacity_rows_per_contact(c, "pyramidal") for c in (1, 3, 4, 6)], [1, 4, 6, 10])

    def test_contacts_only(self):
        self.assertEqual(constraint_rows(500, 3, "elliptic", 0), 1500)
        self.assertEqual(constraint_rows(500, 6, "pyramidal", 0), 5000)
        self.assertEqual(constraint_rows(64, 6, "elliptic", 0), 1024)  # never below the legacy 1024

    def test_limits_equalities_and_tendons(self):
        # 10 dofs: 30; connect 3 + weld 6 + joint 1 + tendon 1; two tendons: 4
        self.assertEqual(constraint_rows(400, 3, "elliptic", 10, equalities=[0, 1, 2, 3], tendons=2), 1200 + 30 + 11 + 4)

    def test_single_world_rows_for_nconmax(self):
        self.assertEqual(mujoco_capacity(model(1, 20, condim=(6,)), config(nconmax=300))[0], 6 * 300 + 60)

    def test_replicated_worlds_cover_a_world_above_its_share(self):
        # 4 worlds repeat 20 dofs, a weld and a tendon each; condim 6. A declared pool share of 100 contacts: one
        # world gets rows for 4 x 100; a share of 300: capped at the per-world peak of 8 x 100 moving shapes.
        m = model(4, 80, condim=(3, 6), equalities=[1] * 4, tendons=4)
        self.assertEqual(mujoco_capacity(m, config(nconmax=100)),
                         (6 * 400 + 60 + 6 + 2, 100, dict(njmax="auto", nconmax="declared")))
        self.assertEqual(mujoco_capacity(m, config(nconmax=100, cone="pyramidal"))[0], 10 * 400 + 60 + 6 + 2)
        self.assertEqual(mujoco_capacity(m, config(nconmax=300))[0], 6 * 800 + 60 + 6 + 2)

    def test_declared_njmax_wins(self):
        m = model(4, 80, condim=(6,))
        self.assertEqual(mujoco_capacity(m, config(njmax=200, nconmax=300)), (200, 300, dict(njmax="declared", nconmax="declared")))


if __name__ == "__main__":
    unittest.main()
