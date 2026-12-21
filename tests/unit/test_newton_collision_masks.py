"""Unit tests for the Newton SolverMuJoCo >32-shape collision-filter mask compiler."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

from ars.world.physics.backends.mujoco import newton_collision_masks as ncm

CUDA_AVAILABLE = os.environ.get("ARS_TEST_DEVICE", "").lower() != "cpu" and wp.is_cuda_available()


class _FakeModel:
    """Minimal Newton Model stub for exercising compile_residual_collision_masks directly."""

    def __init__(self, groups, bodies, filter_pairs):
        self._groups = np.asarray(groups, dtype=np.int32)
        self._bodies = np.asarray(bodies, dtype=np.int32)
        self.shape_count = int(self._groups.shape[0])
        canon = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in filter_pairs if int(a) != int(b)}
        self.shape_collision_filter_pairs = canon
        self._pairs_arr = (
            np.asarray(sorted(canon), dtype=np.int32) if canon else np.empty((0, 2), dtype=np.int32)
        )
        self.shape_collision_group = SimpleNamespace(numpy=lambda: self._groups)
        self.shape_body = SimpleNamespace(numpy=lambda: self._bodies)

    def shape_collision_filter_mask(self, pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        return np.fromiter(
            ((min(int(a), int(b)), max(int(a), int(b))) in self.shape_collision_filter_pairs for a, b in pairs),
            dtype=bool,
            count=pairs.shape[0],
        )

    def shape_collision_filter_pairs_array(self):
        return self._pairs_arr


def _assert_masks_exact(testcase, groups, bodies, filter_pairs, body_filters, result):
    testcase.assertIsNotNone(result)
    testcase.assertTrue(result.exact)
    testcase.assertEqual(result.uncovered_pair_count, 0)
    testcase.assertLessEqual(result.bit_count, 32)
    n = len(groups)
    ct = result.collision_type
    ca = result.collision_affinity
    body_excl = {(min(a, b), max(a, b)) for a, b in body_filters}
    fset = {(min(a, b), max(a, b)) for a, b in filter_pairs}
    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = int(bodies[i]), int(bodies[j])
            if bi == bj or (min(bi, bj), max(bi, bj)) in body_excl:
                continue
            expected = ncm._group_pair_allowed(int(groups[i]), int(groups[j])) and (i, j) not in fset
            actual = bool((int(ct[i]) & int(ca[j])) or (int(ct[j]) & int(ca[i])))
            if actual != expected:
                testcase.fail(
                    f"pair ({i}, {j}) mismatch: expected={expected}, actual={actual} "
                    f"(groups=({groups[i]}, {groups[j]}), ct=({ct[i]}, {ct[j]}), ca=({ca[i]}, {ca[j]}))"
                )


def _build_over32_filter_model(device: str, n_clutter: int = 44):
    """Build a >32 colliding-shape scene with a partial-body shape-pair filter.

    Bodies:
      - ``n_clutter`` single-shape bodies (first two overlap to verify normal collisions remain active)
      - ``target`` with two shapes: ``target/mid`` (filtered against ``tool/blade``) and ``target/side``
      - ``tool`` with two shapes: ``tool/blade`` (overlaps ``target/mid``) and ``tool/handle`` (overlaps ``target/side``)
    """
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0)

    clutter_shapes = []
    for i in range(n_clutter):
        # First two clutter boxes overlap each other; the rest sit apart in a grid.
        if i == 0:
            pos = (2.0, 0.0, 0.5)
        elif i == 1:
            pos = (2.04, 0.0, 0.5)
        else:
            pos = (3.0 + 0.35 * (i % 10), 0.35 * (i // 10), 0.5)
        b = builder.add_body(xform=wp.transform(pos, (0.0, 0.0, 0.0, 1.0)), label=f"clutter_{i}")
        s = builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=cfg, label=f"clutter_{i}/col")
        clutter_shapes.append(s)

    target_body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0)), label="target")
    target_mid = builder.add_shape_box(
        target_body, xform=wp.transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="target/mid",
    )
    target_side = builder.add_shape_box(
        target_body, xform=wp.transform((0.20, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="target/side",
    )

    tool_body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 1.0)), label="tool")
    tool_blade = builder.add_shape_box(
        tool_body, xform=wp.transform((0.02, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="tool/blade",
    )
    tool_handle = builder.add_shape_box(
        tool_body, xform=wp.transform((0.22, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="tool/handle",
    )

    # Partial-body shape-pair filter: only (target/mid, tool/blade) is excluded.
    builder.add_shape_collision_filter_pair(target_mid, tool_blade)

    model = builder.finalize(device=device)
    return model, dict(
        clutter0=clutter_shapes[0],
        clutter1=clutter_shapes[1],
        target_mid=target_mid,
        target_side=target_side,
        tool_blade=tool_blade,
        tool_handle=tool_handle,
    )


def _contact_shape_pairs(solver, model, *, use_cpu: bool) -> set[tuple[int, int]]:
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    solver.step(state_in, state_out, control, None, 1.0 / 240.0)
    geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()[0]
    pairs: set[tuple[int, int]] = set()
    if use_cpu:
        for i in range(int(solver.mj_data.ncon)):
            c = solver.mj_data.contact[i]
            s1, s2 = int(geom_to_shape[c.geom1]), int(geom_to_shape[c.geom2])
            if s1 >= 0 and s2 >= 0:
                pairs.add((min(s1, s2), max(s1, s2)))
    else:
        nacon = int(solver.mjw_data.nacon.numpy()[0])
        if nacon > 0:
            geoms = solver.mjw_data.contact.geom.numpy()[:nacon]
            for g1, g2 in geoms.tolist():
                s1, s2 = int(geom_to_shape[g1]), int(geom_to_shape[g2])
                if s1 >= 0 and s2 >= 0:
                    pairs.add((min(s1, s2), max(s1, s2)))
    return pairs


class NewtonCollisionMasksTests(unittest.TestCase):
    def test_install_and_self_disable_when_newton_changes(self) -> None:
        from newton.solvers import SolverMuJoCo

        self.assertTrue(ncm.install())
        self.assertTrue(ncm.installed())

        # Simulate an upgraded Newton where the source changed: install() must self-disable cleanly.
        orig_patch = getattr(SolverMuJoCo, "_ars_collision_masks_patch", None)
        orig_method = SolverMuJoCo.__dict__["_compile_group_collision_masks"]
        try:
            delattr(SolverMuJoCo, "_ars_collision_masks_patch")
            with patch("inspect.getsource", return_value="def _changed(): return None\n"):
                self.assertFalse(ncm.install())
                self.assertFalse(ncm.installed())
        finally:
            SolverMuJoCo._compile_group_collision_masks = orig_method
            if orig_patch is not None:
                SolverMuJoCo._ars_collision_masks_patch = orig_patch

    def test_compile_residual_masks_over32_and_over256(self) -> None:
        # 82 shapes, single partial-body filter.
        n = 82
        groups = np.ones(n, dtype=np.int32)
        bodies = np.arange(n, dtype=np.int32)
        bodies[80] = 79  # two shapes on radish body (79, 80)
        bodies[81] = 78  # two shapes on knife body (78, 81)
        filter_pairs = [(80, 81)]
        model = _FakeModel(groups, bodies, filter_pairs)
        res = ncm.compile_residual_collision_masks(model, np.arange(n), [])
        _assert_masks_exact(self, groups, bodies, filter_pairs, [], res)
        self.assertLessEqual(res.bit_count, 2)

        # 300 shapes (>256 Newton limit), 1 blade vs 4 cut pieces + 40 whole-body excludes.
        n2 = 300
        groups2 = np.ones(n2, dtype=np.int32)
        bodies2 = np.arange(n2, dtype=np.int32)
        body_filters = [(i, i + 1) for i in range(40)]
        filter_pairs2 = list(body_filters) + [(290, 295), (291, 295), (292, 295), (293, 295)]
        model2 = _FakeModel(groups2, bodies2, filter_pairs2)
        res2 = ncm.compile_residual_collision_masks(model2, np.arange(n2), body_filters)
        _assert_masks_exact(self, groups2, bodies2, filter_pairs2, body_filters, res2)
        self.assertLessEqual(res2.bit_count, 2)

    def test_large_filters_reach_exact_compiler_or_raise(self):
        from newton.solvers import SolverMuJoCo
        ncm.install()
        for n in (300, 1000):
            pairs = [(i, j) for i in range(33) for j in range(33, 66)]
            model = _FakeModel(np.ones(n), np.arange(n), pairs)
            result = SolverMuJoCo._compile_group_collision_masks(model, np.arange(n), [])
            _assert_masks_exact(self, np.ones(n), np.arange(n), pairs, [], result)
            with patch.object(ncm, 'compile_residual_collision_masks', return_value=None):
                with self.assertRaisesRegex(ValueError, '32 MuJoCo bits'):
                    SolverMuJoCo._compile_group_collision_masks(model, np.arange(n), [])

    def test_compile_residual_masks_mixed_groups_and_disjoint_pairs(self) -> None:
        # Mixed positive (+1, +2), negative (-1, -2, -3), and zero (0) groups with partial filters.
        groups = np.array([1] * 20 + [2] * 10 + [-1] * 6 + [-2] * 6 + [-3] * 6 + [0] * 4, dtype=np.int32)
        bodies = np.arange(len(groups), dtype=np.int32)
        filter_pairs = [(0, 1), (0, 30), (20, 36), (31, 42)]
        model = _FakeModel(groups, bodies, filter_pairs)
        res = ncm.compile_residual_collision_masks(model, np.arange(len(groups)), [])
        _assert_masks_exact(self, groups, bodies, filter_pairs, [], res)
        self.assertLess(res.bit_count, 32)

        # 40 disjoint partial-body filtered pairs across 120 shapes: solved via binary-code components.
        n3 = 120
        groups3 = np.ones(n3, dtype=np.int32)
        bodies3 = np.arange(n3, dtype=np.int32)
        filter_pairs3 = [(2 * i, 2 * i + 1) for i in range(40)]
        model3 = _FakeModel(groups3, bodies3, filter_pairs3)
        res3 = ncm.compile_residual_collision_masks(model3, np.arange(n3), [])
        _assert_masks_exact(self, groups3, bodies3, filter_pairs3, [], res3)
        self.assertLess(res3.bit_count, 32)

    def test_over32_shape_pair_filter_holds_cpu(self) -> None:
        self.assertTrue(ncm.install())
        model, ids = _build_over32_filter_model("cpu")
        self.assertGreater(model.shape_count, 32)
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
        pairs = _contact_shape_pairs(solver, model, use_cpu=True)

        filtered = (min(ids["target_mid"], ids["tool_blade"]), max(ids["target_mid"], ids["tool_blade"]))
        sibling = (min(ids["target_side"], ids["tool_handle"]), max(ids["target_side"], ids["tool_handle"]))
        clutter = (min(ids["clutter0"], ids["clutter1"]), max(ids["clutter0"], ids["clutter1"]))

        self.assertNotIn(filtered, pairs, "Shape-pair filter dropped on >32-shape CPU scene")
        self.assertIn(sibling, pairs, "Sibling unfiltered shapes on same bodies must still collide (CPU)")
        self.assertIn(clutter, pairs, "Unrelated overlapping clutter shapes must still collide (CPU)")

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA device required")
    def test_over32_shape_pair_filter_holds_cuda(self) -> None:
        self.assertTrue(ncm.install())
        model, ids = _build_over32_filter_model("cuda:0")
        self.assertGreater(model.shape_count, 32)
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, use_mujoco_contacts=True)
        pairs = _contact_shape_pairs(solver, model, use_cpu=False)

        filtered = (min(ids["target_mid"], ids["tool_blade"]), max(ids["target_mid"], ids["tool_blade"]))
        sibling = (min(ids["target_side"], ids["tool_handle"]), max(ids["target_side"], ids["tool_handle"]))
        clutter = (min(ids["clutter0"], ids["clutter1"]), max(ids["clutter0"], ids["clutter1"]))

        self.assertNotIn(filtered, pairs, "Shape-pair filter dropped on >32-shape CUDA scene")
        self.assertIn(sibling, pairs, "Sibling unfiltered shapes on same bodies must still collide (CUDA)")
        self.assertIn(clutter, pairs, "Unrelated overlapping clutter shapes must still collide (CUDA)")


    def test_compile_scene_installs_collision_mask_fix(self) -> None:
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.records.artifacts import RunContext
        from ars.world.scene.compiler import compile_scene

        ctx = RunContext.create(task_id="collision-masks", candidate_commit="0" * 40)
        scene = SceneConfig.from_dict(dict(
            schema_version=1,
            solver="mujoco",
            bodies=[dict(name="block", position=[0, 0, 0.1], half_extents=[0.05, 0.05, 0.05])],
        ))
        ex = compile_scene(scene, device="cpu", use_cuda_graph=False, cache=ctx.cache)
        try:
            self.assertTrue(ncm.installed())
        finally:
            ex.close()

if __name__ == "__main__":
    unittest.main()
