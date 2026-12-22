"""WorldExecution batched API (R0): device observations, per-world initial states, batched clamped controls.

Neutral fixtures (no Panda/task names); multi-world MJCF is CUDA only, so every case skips without a GPU.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.physics.seam import FAULT_CONTROL, FAULT_NONFINITE
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = "0" * 40
BOX = {"name": "crate", "position": [.6, 0., .05], "half_extents": [.05, .05, .05]}
# Closed parallelogram linkage: a servoed crank, a coupler and a rocker joined by an equality connect (no collisions).
LINKAGE = """<mujoco model="neutral_linkage">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <geom name="base_geom" type="box" pos="0.1 0 -0.02" size="0.15 0.02 0.01" mass="1" contype="0" conaffinity="0"/>
      <body name="crank">
        <joint name="crank_hinge" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.2" armature="0.01"/>
        <geom name="crank_geom" type="capsule" fromto="0 0 0 0 0 0.1" size="0.01" mass="0.1" contype="0" conaffinity="0"/>
        <body name="coupler" pos="0 0 0.1">
          <joint name="coupler_hinge" type="hinge" axis="0 1 0" range="-3 3" damping="0.02"/>
          <geom name="coupler_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.01" mass="0.1" contype="0" conaffinity="0"/>
        </body>
      </body>
      <body name="rocker" pos="0.2 0 0">
        <joint name="rocker_hinge" type="hinge" axis="0 1 0" range="-3 3" damping="0.02"/>
        <geom name="rocker_geom" type="capsule" fromto="0 0 0 0 0 0.1" size="0.01" mass="0.1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <connect name="loop" body1="coupler" body2="rocker" anchor="0.2 0 0" solref="0.005 1"/>
  </equality>
  <actuator>
    <position name="drive" joint="crank_hinge" kp="5" ctrlrange="-1 1"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0 0" ctrl="0"/>
  </keyframe>
</mujoco>
"""
LINKAGE_SEMANTICS = {"home": "home", "joint_groups": {"linkage": ["crank_hinge", "coupler_hinge", "rocker_hinge"]},
                     "channels": {"linkage": {"actuators": ["drive"], "meaning": "joint position servo"}}}


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


def inputs(snapshot):
    robot = snapshot["model_robots"][0]
    return [robot["inputs"][name] for name in sorted(robot["actuators"], key=robot["actuators"].get)]


@unittest.skipUnless(cuda(), "CUDA unavailable")
class WorldBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id="world-batch", candidate_commit=HEAD, repository=ROOT)
        cls.fx = fixtures()
        cls.fx.MODELS["neutral_linkage/linkage.xml"] = LINKAGE
        cls.fx.PACKS["neutral-linkage"] = ("neutral_linkage/linkage.xml", LINKAGE_SEMANTICS)
        f = cls.fx.build(cls.ctx.temporary / "fixtures")
        cls.arm = cls.fx.instance(f, "neutral-arm", "arm")
        cls.linkage = cls.fx.instance(f, "neutral-linkage", "linkage", (0., -.5, .3))
        import torch
        cls.torch = torch

    def build(self, worlds=3, **fields):
        config = SceneConfig.from_dict(self.fx.scene(bodies=[BOX], **fields))
        e = compile_scene(config, device="cuda:0", use_cuda_graph=True, cache=self.ctx.cache, num_worlds=worlds)
        self.addCleanup(e.close)
        return e

    def test_observation_views_match_snapshots(self):
        e = self.build(model_robots=[self.arm])
        e.step(5)
        obs, snapshots = e.observe_tensors(), e.snapshots()
        layout = e.layout
        self.assertEqual({k: tuple(v.shape) for k, v in obs.items()},
                         {"body_q": (3, layout.bodies, 7), "body_qd": (3, layout.bodies, 6), "joint_q": (3, layout.coords),
                          "joint_qd": (3, layout.dofs), "ctrl": (3, e.actuators)})
        for world, snapshot in enumerate(snapshots):
            for field in ("body_q", "body_qd", "joint_q", "joint_qd"):
                np.testing.assert_array_equal(obs[field][world].cpu().numpy(), np.array(snapshot[field], np.float32), err_msg=field)
            np.testing.assert_array_equal(obs["ctrl"][world].cpu().numpy(), np.array(inputs(snapshot), np.float32))
            # Each world state carries the effects' self-check rows (rubric EFF items), every declared key present.
            self.assertEqual(set(snapshot["effect_health"]), {f.info.name for f in e.effects})
            for f in e.effects:
                self.assertTrue(set(f.info.invariants) <= set(snapshot["effect_health"][f.info.name]), f.info.name)
        self.assertEqual((e.world_steps, e.world_generations), ([5, 5, 5], [0, 0, 0]))
        # The views alias the live buffers: the next step changes them without another call.
        before = obs["joint_q"].clone()
        e.step(1)
        self.assertFalse(self.torch.equal(before, obs["joint_q"]))

    def test_reset_rows_and_default_reset(self):
        e = self.build(model_robots=[self.arm])
        start = e.snapshots()
        e.step(10)
        obs = e.observe_tensors()
        rows = {k: obs[k][0:1].clone() for k in ("body_q", "body_qd", "joint_q", "joint_qd", "ctrl")}
        model = e.model
        crate = next(i for i, label in enumerate(model.body_label) if label == "crate")
        joint = next(j for j in range(model.joint_count) if int(model.joint_child.numpy()[j]) == crate)
        q = int(model.joint_q_start.numpy()[joint])
        rows["joint_q"][0, q + 2] += .2
        rows["body_q"][0, crate, 2] += .2
        rows["ctrl"][0, 0] = .3
        moved = e.snapshots()
        e.reset([2], initial=rows)
        after = e.snapshots()
        self.assertEqual((e.world_generations, e.world_steps), ([0, 0, 1], [10, 10, 0]))
        self.assertAlmostEqual(after[2]["joint_q"][q + 2], moved[0]["joint_q"][q + 2] + .2, places=6)
        self.assertAlmostEqual(after[2]["body_q"][crate][2], moved[0]["body_q"][crate][2] + .2, places=6)
        self.assertAlmostEqual(inputs(after[2])[0], .3, places=6)
        for world in (0, 1):  # untouched worlds keep their state bitwise
            self.assertEqual({k: after[world][k] for k in ("body_q", "joint_q")}, {k: moved[world][k] for k in ("body_q", "joint_q")})
        e.step(1)
        stepped = e.snapshots()
        self.assertGreater(stepped[2]["body_q"][crate][2], moved[0]["body_q"][crate][2] + .15, "the row is the solver's new initial state")
        # joint_q alone moves a free body: joint coordinates are the MuJoCo solver's authority, body_q follows.
        e.reset([1], initial={"joint_q": rows["joint_q"]})
        e.step(1)
        self.assertGreater(e.snapshots()[1]["body_q"][crate][2], moved[0]["body_q"][crate][2] + .15)
        e.reset()
        for world, snapshot in enumerate(e.snapshots()):  # the no-argument path is the scene's initial state, bitwise
            for field in ("body_q", "body_qd", "joint_q", "joint_qd"):
                self.assertEqual(snapshot[field], start[world][field], field)
            self.assertEqual(inputs(snapshot), inputs(start[world]))
        self.assertEqual(e.world_generations, [1, 2, 2])
        with self.assertRaisesRegex(ValueError, "expected 1 rows"):
            e.reset([1], initial={"joint_q": rows["joint_q"][:, :-1]})
        with self.assertRaisesRegex(ValueError, "unknown reset columns"):
            e.reset([1], initial={"qpos": rows["joint_q"]})

    def test_reset_is_stream_ordered_and_health_view_matches(self):
        # reset() does not wait for the device: caller rows in temporaries that are freed at once still arrive, because
        # their memory stays reserved for the Warp stream until it has read them.
        torch = self.torch
        e = self.build(model_robots=[self.arm])
        e.step(4)
        obs = e.observe_tensors()
        rows = {k: obs[k][0:1].clone() for k in ("body_q", "body_qd", "joint_q", "joint_qd", "ctrl")}
        rows["ctrl"][0, 0] = .25
        e.reset([2], initial={k: v.clone() for k, v in rows.items()})
        scratch = [torch.full_like(v, float("nan")) for v in rows.values() for _ in range(4)]
        after = e.observe_tensors()
        for k, v in rows.items():
            self.assertTrue(torch.equal(after[k][2], v[0]), k)
        self.assertTrue(all(torch.isnan(s).all() for s in scratch))
        # health_tensors(): the health_signals() columns on the device, the fault bits, and the same peak restart.
        e.step(3)
        peak = e._peak.numpy().reshape(3, -1).copy()
        view = {k: v.cpu().numpy() for k, v in e.health_tensors().items()}
        host = e.health_signals()
        np.testing.assert_array_equal(view["max_contact_depth"], peak[:, 3])
        np.testing.assert_array_equal(view["solver_iterations"], peak[:, 7])
        np.testing.assert_array_equal(view["faults"], e.world_faults)
        np.testing.assert_array_equal(view["robot_contact"] > 0, host["robot_contact"])
        np.testing.assert_array_equal(view["contact_count"].astype(np.int32), host["contact_count"])
        self.assertGreater(view["solver_iterations"].min(), 0)
        self.assertEqual(int(host["solver_iterations"].max()), 0, "health_tensors() restarted the peaks")
        self.assertEqual(e.world_steps, [7, 7, 3])

    def test_reset_where_device_mask(self):
        # reset_where(): the worlds are chosen on the device; rows of unselected worlds are ignored; the per-world clocks
        # and generations catch up when read and agree with the list path.
        torch = self.torch
        e = self.build(model_robots=[self.arm])
        start = e.snapshots()
        e.step(6)
        obs = e.observe_tensors()
        rows = {k: obs[k][[0, 0, 0]].clone() for k in ("body_q", "body_qd", "joint_q", "joint_qd", "ctrl")}
        rows["ctrl"][:, 0] = .2
        moved, generation = e.snapshots(), e.generation
        e.reset_where(torch.tensor([False, True, False], device="cuda:0"), initial=rows)
        after = e.snapshots()
        self.assertEqual((e.world_steps, e.world_generations, e.generation), ([6, 0, 6], [0, 1, 0], generation + 1))
        for field in ("body_q", "body_qd", "joint_q", "joint_qd"):
            self.assertEqual(after[1][field], np.asarray(rows[field][0].cpu().numpy(), np.float32).tolist(), field)
            for world in (0, 2):
                self.assertEqual(after[world][field], moved[world][field], field)
        self.assertAlmostEqual(inputs(after[1])[0], .2, places=6)
        e.step(2)
        self.assertEqual(e.world_steps, [8, 2, 8])
        e.reset_where(torch.tensor([True, False, False], device="cuda:0"))  # no rows: the scene's initial state
        e.reset([2])
        self.assertEqual((e.world_steps, e.world_generations), ([0, 2, 0], [1, 1, 1]))
        for field in ("body_q", "joint_q"):
            self.assertEqual(e.snapshots()[0][field], start[0][field], field)
        with self.assertRaisesRegex(ValueError, "expected 3 rows"):
            e.reset_where(torch.ones(3, dtype=torch.bool, device="cuda:0"), initial={"joint_q": rows["joint_q"][:2]})
        # A bad column (after a valid one in column order) writes nothing: state, clocks and generations stay.
        bad = dict(rows, body_q=rows["body_q"].clone(), joint_q=rows["joint_q"][:, :-1])
        bad["body_q"][:, :, 2] += .3
        before, clocks = e.snapshots(), (list(e.world_steps), list(e.world_generations), e.generation)
        with self.assertRaises(ValueError):
            e.reset([1], initial={k: v[:1] for k, v in bad.items()})
        with self.assertRaises(ValueError):
            e.reset_where(torch.tensor([False, True, False], device="cuda:0"), initial=bad)
        self.assertEqual(e.snapshots(), before)
        self.assertEqual((list(e.world_steps), list(e.world_generations), e.generation), clocks)

    def test_reset_recovers_a_nonfinite_world(self):
        # A world that went non-finite is fully recovered by a reset: the solver keeps no per-world value that outlives
        # it. MuJoCo-Warp's equality constraints read the previous step's velocity stage (cvel, cdof_dot) before
        # recomputing it, and Newton's reset leaves those; a NaN there re-poisoned every reset of the world (RL 2h).
        torch = self.torch
        e = self.build(model_robots=[self.linkage])
        columns = ("body_q", "body_qd", "joint_q", "joint_qd", "ctrl")
        d = e.solver.mjw_data
        carry = lambda world: [getattr(d, name).numpy()[world].copy() for name in ("cvel", "cdof_dot")]
        e.set_controls(torch.full((3, e.actuators), .8, device="cuda:0"))
        e.step(5)
        start = {k: v[[0, 0, 0]].clone() for k, v in e.observe_tensors().items() if k in columns}

        def poison(world):
            e.observe_tensors()["joint_qd"][world] = float("nan")
            e.step(1)
            self.assertEqual([bool(f) for f in e.world_faults], [w == world for w in range(3)])

        def recovered(reset, steps=20):
            kept = (e.snapshots()[0], carry(0))
            reset()
            self.assertEqual(e.snapshots()[0], kept[0], "the reset leaves other worlds bitwise")
            for a, b in zip(carry(0), kept[1]):
                np.testing.assert_array_equal(a, b)
            e.step(steps)
            obs = e.observe_tensors()
            for k in ("body_q", "body_qd", "joint_q", "joint_qd"):
                self.assertTrue(torch.isfinite(obs[k]).all(), k)
                self.assertTrue(torch.equal(obs[k][1], obs[k][2]), f"{k}: a reset world does not depend on its history")
            self.assertFalse(e.world_faults.any())
            self.assertGreater(float(obs["joint_qd"][1].abs().max()), 1e-3, "the linkage moves after the reset")

        poison(1)
        recovered(lambda: e.reset([1, 2], initial={k: v[1:] for k, v in start.items()}))
        poison(1)
        recovered(lambda: e.reset_where(torch.tensor([False, True, True], device="cuda:0"), initial=start))

    def test_bad_controls_and_impossible_speeds_flag_only_their_world(self):
        # A bad policy: world 1 gives NaN, world 2 is at a finite speed no simulation step resolves. Both are flagged in
        # the step where it happens, the neighbours are bit for bit those of a run without them, and a reset clears both.
        torch = self.torch
        e = self.build(worlds=4, model_robots=[self.arm], solver_options=dict(deterministic="run_to_run"))
        columns = ("body_q", "body_qd", "joint_q", "joint_qd")
        dof = next(iter(e.model_bindings[0].dofs.values()))

        def run(bad):
            e.reset()
            controls = torch.full((4, e.actuators), .1, device="cuda:0")
            e.set_controls(controls)
            e.step(1)
            held = e.observe_tensors()["ctrl"].clone()
            for step in range(10):
                if bad:
                    controls[1] = float("nan") if step % 2 else float("inf")
                    if step == 5:
                        e.observe_tensors()["joint_qd"][2, dof] = 1e6
                e.set_controls(controls)
                e.step(1)
                if bad and step == 5:
                    self.assertEqual(e.world_faults.tolist(), [0, FAULT_CONTROL, FAULT_NONFINITE, 0])
            obs = e.observe_tensors()
            self.assertTrue(torch.equal(obs["ctrl"][1], held[1]), "a refused input keeps the previous one")
            self.assertTrue(torch.isfinite(obs["joint_q"][1]).all())
            return {k: obs[k].clone() for k in columns}

        clean, dirty = run(False), run(True)
        for k in columns:
            self.assertTrue(torch.equal(clean[k][[0, 3]], dirty[k][[0, 3]]), k)
        e.reset([1, 2])
        e.step(5)
        self.assertFalse(e.world_faults.any())

    def test_batched_controls_clamp_to_declared_ranges(self):
        e = self.build(model_robots=[self.arm])
        binding = e.model_bindings[0]
        names = sorted(binding.actuators, key=binding.actuators.get)
        lower = np.array([binding.ranges[n][0] if binding.ranges[n] else -np.inf for n in names], np.float32)
        upper = np.array([binding.ranges[n][1] if binding.ranges[n] else np.inf for n in names], np.float32)
        self.assertTrue(np.isfinite(upper).any(), "fixture declares a ctrlrange")
        e.set_controls(self.torch.full((3, e.actuators), 1e3, device="cuda:0"))
        ctrl = e.observe_tensors()["ctrl"].cpu().numpy()
        np.testing.assert_array_equal(ctrl, np.broadcast_to(np.minimum(1e3, upper), ctrl.shape))
        e.set_controls(self.torch.full((1, e.actuators), -1e3, device="cuda:0"), world_ids=[1])
        ctrl = e.observe_tensors()["ctrl"].cpu().numpy()
        np.testing.assert_array_equal(ctrl[1], np.maximum(-1e3, lower))
        np.testing.assert_array_equal(ctrl[[0, 2]], np.broadcast_to(np.minimum(1e3, upper), (2, e.actuators)))
        e.step(2)
        self.assertIsNone(e.fault)
        with self.assertRaisesRegex(ValueError, "expected 3 rows"):
            e.set_controls(self.torch.zeros((2, e.actuators), device="cuda:0"))
        plain = self.build(worlds=2)
        with self.assertRaisesRegex(ValueError, "no imported robot actuators"):
            plain.set_controls(self.torch.zeros((2, 1), device="cuda:0"))
        self.assertNotIn("ctrl", plain.observe_tensors())


if __name__ == "__main__":
    unittest.main(verbosity=2)
