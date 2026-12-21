"""MuJoCo capacity sizing and the ARS MuJoCo solver defaults.

Capacities left at their SceneConfig defaults are sized from the scene (never below the defaults); any other value
is used as declared. Both backends keep MuJoCo's Newton constraint solver (CG is a declared opt-in) and use the
elliptic friction cone with impratio 10. Geoms still at MuJoCo's default solref/solimp get the ARS contact default
(timeconst from the scene's own substep). Declared values always win. Neutral box scenes only; CUDA cases skip without a GPU.
"""
import json
from pathlib import Path
import unittest

import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.solver import DEFAULT_CAPACITY, FREE_CONTACT_DIM, SolverOptions
from ars.base.contracts.scene.config import SceneConfig
from ars.world.physics.core.execution.execution import _MuJoCoCapacityOverflow
from ars.world.physics.core import assembly as native
from ars.world.physics.core.assembly import (CONTACTS_PER_MOVING_SHAPE, PILE_CONTACTS_PER_SHAPE, _mujoco_options,
                                             mujoco_capacity)
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = "0" * 40
ROWS_PER_BOX_CONTACT = native.capacity_rows_per_contact(FREE_CONTACT_DIM)


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def pile(n, **fields):
    """n free 5 cm boxes in a 6 x 6 lattice, layers 1 mm apart: dense contact once they settle."""
    h, s = .025, .052
    bodies = [dict(name=f"box{i}", position=[s * (i % 6), s * ((i // 6) % 6), h + .001 + s * (i // 36)],
                   half_extents=[h, h, h], density=500.) for i in range(n)]
    return SceneConfig.from_dict({**dict(schema_version=1, solver="mujoco", control_hz=100, substeps=4, solver_iterations=50,
                                         contact_gap=0, bodies=bodies), **fields})


class Capacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id="mujoco-capacity", candidate_commit=HEAD, repository=ROOT)

    def build(self, config, device="cpu"):
        e = compile_scene(config, device=device, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        return e

    def test_rule_counts_moving_collision_shapes(self):
        for n in (1, 10, 100):
            e = self.build(pile(n))
            njmax, nconmax, source = mujoco_capacity(e.model, e.config)
            self.assertEqual(source, dict(njmax="auto", nconmax="auto"))
            self.assertEqual(nconmax, DEFAULT_CAPACITY["mujoco_nconmax"] + PILE_CONTACTS_PER_SHAPE * n)
            touching = DEFAULT_CAPACITY["mujoco_nconmax"] + CONTACTS_PER_MOVING_SHAPE * n  # only these make rows
            self.assertEqual(njmax, max(DEFAULT_CAPACITY["mujoco_njmax"], ROWS_PER_BOX_CONTACT * touching + 3 * 6 * n))

    def test_declared_values_win(self):
        e = self.build(pile(10, mujoco_nconmax=300))
        njmax, nconmax, source = mujoco_capacity(e.model, e.config)
        self.assertEqual((nconmax, source["nconmax"], source["njmax"]), (300, "declared", "auto"))
        self.assertEqual(njmax, max(DEFAULT_CAPACITY["mujoco_njmax"], ROWS_PER_BOX_CONTACT * nconmax + 180))
        e = self.build(pile(10, mujoco_njmax=5000, mujoco_nconmax=40))
        self.assertEqual(mujoco_capacity(e.model, e.config), (5000, 40, dict(njmax="declared", nconmax="declared")))

    def test_sizing_keeps_fingerprint(self):
        # The defaults still stand for "size from the scene", so existing fingerprints and checkpoints stay valid.
        config = pile(3)
        self.assertEqual(config.to_dict()["mujoco_nconmax"], DEFAULT_CAPACITY["mujoco_nconmax"])
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).sha256, config.sha256)

    def test_default_constraint_solver(self):
        import mujoco
        self.assertNotIn("solver", _mujoco_options(None))
        self.assertEqual(_mujoco_options(SolverOptions(constraint_solver="cg"))["solver"], "cg")
        cpu = self.build(pile(2))
        self.assertEqual(int(cpu.solver.mj_model.opt.solver), int(mujoco.mjtSolver.mjSOL_NEWTON))
        cpu = self.build(pile(2, solver_options={"constraint_solver": "cg"}))
        self.assertEqual(int(cpu.solver.mj_model.opt.solver), int(mujoco.mjtSolver.mjSOL_CG))

    def test_default_cone_and_impratio(self):
        import mujoco
        self.assertEqual(_mujoco_options(None), dict(cone="elliptic", impratio=10.))
        self.assertEqual(_mujoco_options(SolverOptions(cone="pyramidal", impratio=1.)), dict(cone="pyramidal", impratio=1.))
        cpu = self.build(pile(2))
        self.assertEqual(int(cpu.solver.mj_model.opt.cone), int(mujoco.mjtCone.mjCONE_ELLIPTIC))
        self.assertEqual(float(cpu.solver.mj_model.opt.impratio), 10.)
        cpu = self.build(pile(2, solver_options={"cone": "pyramidal"}))
        self.assertEqual(int(cpu.solver.mj_model.opt.cone), int(mujoco.mjtCone.mjCONE_PYRAMIDAL))

    def test_contact_defaults_follow_the_substep_and_keep_declared_values(self):
        for hz, substeps in ((100, 4), (50, 2)):
            static = dict(name="slab", kind="box", position=[2., 0., .05], half_extents=[.1, .1, .05], contact_ke=1e4, contact_kd=50.)
            e = self.build(pile(2, control_hz=hz, substeps=substeps, statics=[static]))
            mm, labels = e.solver.mj_model, [str(l) for l in e.model.shape_label]
            g2s = e.solver.mjc_geom_to_newton_shape.numpy().reshape(-1)
            timeconst = native.DEFAULT_CONTACT_TIMECONST_SUBSTEPS / (hz * substeps)
            for g in range(mm.ngeom):
                ref, imp = [round(float(x), 6) for x in mm.geom_solref[g]], [round(float(x), 6) for x in mm.geom_solimp[g][:3]]
                if "slab" in labels[g2s[g]]:  # declared contact_ke/kd keep their own solref
                    self.assertNotAlmostEqual(ref[0], timeconst, places=6)
                else:
                    self.assertAlmostEqual(ref[0], timeconst, places=6)
                    self.assertAlmostEqual(ref[1], native.DEFAULT_CONTACT_DAMPRATIO, places=6)
                    self.assertEqual(imp, [round(x, 6) for x in native.DEFAULT_CONTACT_SOLIMP[:3]])

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_cuda_default_newton_and_declared_cg(self):
        import mujoco
        e = self.build(pile(2), "cuda:0")
        self.assertEqual(int(e.solver.mjw_model.opt.solver), int(mujoco.mjtSolver.mjSOL_NEWTON))
        e = self.build(pile(2, solver_options={"constraint_solver": "cg"}), "cuda:0")
        self.assertEqual(int(e.solver.mjw_model.opt.solver), int(mujoco.mjtSolver.mjSOL_CG))

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_replicated_worlds_share_the_contact_pool(self):
        # Worlds share one MuJoCo-Warp contact pool sized from the mean load; constraint rows keep the per-world peak.
        e = compile_scene(pile(10), device="cuda:0", use_cuda_graph=False, cache=self.ctx.cache, num_worlds=4)
        self.addCleanup(e.close)
        njmax, nconmax, source = mujoco_capacity(e.model, e.config)
        self.assertEqual((nconmax, njmax, source), (native.MEAN_CONTACTS_PER_MOVING_SHAPE * 10, native.constraint_rows(CONTACTS_PER_MOVING_SHAPE * 10, FREE_CONTACT_DIM, "elliptic", 60), dict(njmax="auto", nconmax="auto")))
        self.assertEqual(int(e.solver.mjw_data.naconmax), 4 * nconmax)
        e.step(50)
        self.assertEqual(e.world_faults.tolist(), [0, 0, 0, 0])
        signals = e.health_signals()
        self.assertEqual(signals["contact_capacity"].tolist(), [4 * nconmax] * 4)
        self.assertTrue((signals["contact_count"] > 0).all())
        self.assertEqual((str(signals["robot_contact"].dtype), bool(signals["robot_contact"].any())), ("bool", False))

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_undersized_constraint_pool_report(self):
        from ars.base.sim.health import grade
        box = dict(name="box", position=[0., 0., .04], half_extents=[.025] * 3)
        e = compile_scene(pile(1, bodies=[box], substeps=2, mujoco_njmax=2), device="cuda:0", use_cuda_graph=False,
                          cache=self.ctx.cache, num_worlds=2)
        self.addCleanup(e.close)
        samples = []
        for _ in range(20):
            e.step()
            samples.append(e.health_signals())
            if samples[-1]['overflow_events'].any():
                break
        report = grade(samples, worlds=2)
        self.assertGreater(report['measures']['peak_nacon'], 0)
        for world in report['per_world']:
            self.assertEqual(world['severity'], 'INVALID')
            self.assertIn('NEFC', world['overflow_kinds'])
            self.assertGreater(world['peak_nefc'], world['njmax'])

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_cuda_pile_beyond_old_fixed_capacity(self):
        # 108 boxes settle into ~600 contacts / ~2400 rows: the old fixed 256 / 1024 overflowed from about 50 boxes.
        cg = {"constraint_solver": "cg"}  # capacity does not depend on the solver; CG keeps 108 free boxes fast
        e = self.build(pile(108, solver_options=cg), "cuda:0")
        self.assertEqual(int(e.solver.mjw_data.naconmax), 256 + PILE_CONTACTS_PER_SHAPE * 108)
        e.step(100)
        e.settle()
        self.assertIsNone(e.fault)
        self.assertGreater(int(e.solver.mjw_data.nacon.numpy()[0]), DEFAULT_CAPACITY["mujoco_nconmax"])
        # A declared capacity is still enforced: the same pile overflows with the old fixed values made explicit.
        tight = self.build(pile(108, mujoco_nconmax=255, mujoco_njmax=1023, solver_options=cg), "cuda:0")
        tight.step(100)  # the steps leave their capacity check to the next boundary
        with self.assertRaisesRegex(RuntimeError, r"capacity overflow.*declared mujoco_njmax=1023, declared mujoco_nconmax=255"):
            tight.settle()
        report = tight.fault['health']
        self.assertEqual(report['severity'], 'INVALID')
        self.assertIn('OVERFLOW', report['flags'])
        self.assertTrue(report['per_world'][0]['overflow_kinds'])

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_cuda_pile_with_the_default_gap_settles(self):
        # The default 1 cm contact gap puts every near pair into the pool: 19 contacts per 6 cm box, 37 per 2 cm cube.
        for h, pitch, layer, shift in ((.03, .07, .075, (.012, .009)), (.01, .0215, .0225, (.004, .003))):
            with self.subTest(half_extent=h):
                bodies = [dict(name=f"box{i}", half_extents=[h] * 3,
                               position=[pitch * (i % 4) + shift[0] * (i // 16), pitch * (i // 4 % 4) + shift[1] * (i // 16),
                                         h + .005 + layer * (i // 16)]) for i in range(64)]
                e = self.build(SceneConfig.from_dict(dict(schema_version=1, solver="mujoco", control_hz=100, bodies=bodies)), "cuda:0")
                peak = 0
                for _ in range(10):
                    e.step(10)
                    e.settle()
                    peak = max(peak, int(e.solver.mjw_data.nacon.numpy()[0]))
                self.assertGreater(peak, 256 + CONTACTS_PER_MOVING_SHAPE * 64)  # more than the touching contacts
                self.assertLess(float(abs(e.state_0.body_qd.numpy()[:, :3]).max()), .05)

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_overflow_raises_at_the_first_boundary(self):
        # MuJoCo-Warp's overflow flags are sticky, so a check at each boundary (here the state snapshot) still catches
        # an overflow inside the batch, and no snapshot carries state from after it.
        cg = {"constraint_solver": "cg"}
        tight = self.build(pile(108, mujoco_nconmax=255, mujoco_njmax=1023, solver_options=cg), "cuda:0")
        published = 0
        with self.assertRaises(_MuJoCoCapacityOverflow):
            for _ in range(100):
                tight.step(2)
                tight.snapshot()
                self.assertEqual(int(tight.solver.mjw_data.overflow.numpy()[0]), 0)
                published += 1
        self.assertGreater(published, 0)
        self.assertEqual((tight.fault['stage'], tight.fault['step']), ('capacity', tight.step_count - 1))

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_boundary_checks_keep_states(self):
        # Without an overflow the deferred checks change nothing: the same states as with a check after every step.
        options = {"constraint_solver": "cg", "deterministic": "run_to_run"}
        deferred, each_step = (self.build(pile(40, solver_options=options), "cuda:0") for _ in range(2))
        each_step._step_waits = False  # this execution checks capacity inside every step
        for _ in range(10):
            deferred.step(5);each_step.step(5)
            self.assertEqual(json.dumps(deferred.snapshot()), json.dumps(each_step.snapshot()))
        self.assertIsNone(deferred.fault)


if __name__ == "__main__":
    unittest.main()
