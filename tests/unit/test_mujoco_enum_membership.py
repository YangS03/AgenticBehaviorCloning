"""Membership predicates without constructing a physics model."""
import ast
from pathlib import Path
import unittest

import mujoco
import numpy as np


class EnumMembershipTests(unittest.TestCase):
    def test_numpy_enum_membership(self):
        root = Path(__file__).resolve().parents[2] / "src/ars"
        cases = [
            ("app/evaluation/robots/playtest.py", "jnt_type", range(4), {2, 3}),
            ("world/robots/parts/checks.py", "jnt_type", range(4), {2, 3}),
            ("world/robots/parts/playtest/self_collision.py", "eq_type", range(5), {0, 1}),
            ("world/robots/parts/playtest/self_collision.py", "geom_type", range(8), set(range(2, 8))),
        ]
        for path, field, values, accepted in cases:
            tree = ast.parse((root / path).read_text(encoding="utf-8"))
            predicate = next(node for node in ast.walk(tree)
                             if isinstance(node, ast.Compare)
                             and isinstance(node.ops[0], (ast.In, ast.NotIn))
                             and field in ast.unparse(node.left))
            predicate.left = ast.Name(id="value", ctx=ast.Load())
            expression = compile(ast.fix_missing_locations(ast.Expression(predicate)), path, "eval")
            for value in values:
                with self.subTest(path=path, field=field, value=value):
                    self.assertEqual(eval(expression, {"mujoco": mujoco, "value": np.int32(value)}),
                                     value in accepted)
