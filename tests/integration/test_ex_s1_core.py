"""EX-S1 runtime: per-instance TCP, MJCF objects, solver options, finiteness and generations.

Neutral fixtures only (no Panda/task names). CPU is the reference; CUDA cases skip
without a GPU and are recorded separately.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.commands import CommandService
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40
BOX = {"name": "crate", "position": [.6, 0., .05], "half_extents": [.05, .05, .05]}
TILT = (.7071067811865476, 0., 0., .7071067811865476)


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id="ex-s1-core", candidate_commit=HEAD, repository=ROOT)
        cls.fx = fixtures()
        cls.f = cls.fx.build(cls.ctx.temporary / "fixtures")
        cls.arm = cls.fx.instance(cls.f, "neutral-arm", "arm")

    def item(self, pack, name, position=(0., 0., 0.), quaternion=(0., 0., 0., 1.)):
        return self.fx.instance(self.f, pack, name, position, quaternion)

    def build(self, device="cpu", worlds=None, graph=False, checkpoints=False, **fields):
        config = SceneConfig.from_dict(self.fx.scene(**fields))
        e = compile_scene(config, device=device, use_cuda_graph=graph, cache=self.ctx.cache, num_worlds=worlds, checkpoints=checkpoints)
        self.addCleanup(e.close)
        return e

    @staticmethod
    def arrays(e):
        with e.read_state() as state:
            return {n: getattr(state, n).numpy().copy() for n in ("body_q", "body_qd", "joint_q", "joint_qd")}

    @staticmethod
    def body(e, prefix):
        q = Base.arrays(e)["body_q"]
        return [q[i] for i, label in enumerate(e.model.body_label) if label.startswith(prefix)]

    @staticmethod
    def coordinate(e, prefix, joint):
        index = next(i for i, label in enumerate(e.model.joint_label) if label.startswith(prefix) and label.endswith("/" + joint))
        return int(e.model.joint_q_start.numpy()[index])

    def solve(self, e, instance="arm", world_id=0):
        d = next(x for x in descriptors(e, worlds=True) if x["instance"] == instance and x["world_id"] == world_id)
        start = pose(e, d)
        return TcpSolver(e, instance, world_id=world_id).solve([start[0] - .05, *start[1:]])


class TcpDecoupling(Base):
    def test_static_bias_position_servos_keep_readonly_kinematics(self):
        robots = [self.arm]
        for name, bias0 in (("positive", 4.5), ("negative", -3.25)):
            original = Path(self.arm["pack"])
            manifest = json.loads(original.read_text())
            manifest["overrides"] = [dict(kind="actuator", name="a2", field="biasprm",
                                          value=[bias0, -200., 0.] + [0.] * 7, reason="static feedforward fixture")]
            path = original.with_name(name + ".json")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            robots.append({**self.arm, "name": name, "pack": str(path),
                           "pack_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "position": [0., len(robots), 0.]})
        e = self.build(model_robots=robots)
        self.assertEqual([d["instance"] for d in descriptors(e)], ["arm", "positive", "negative"])
        state, ctrl = self.arrays(e), e.control.mujoco.ctrl.numpy().copy()
        native = e.model.mujoco
        fields = ("gainprm", "biasprm", "gear", "ctrlrange")
        parameters = {n: getattr(native, "actuator_" + n).numpy().copy() for n in fields}
        service = CommandService(e, self.ctx)
        q = [.1, .3, .5]
        for robot, bias0 in zip(robots, (0., 4.5, -3.25)):
            instance = robot["name"]
            binding = next(b for b in e.model_bindings if b.instance == instance)
            self.assertEqual(float(parameters["biasprm"][binding.actuators["a2"]][0]), bias0)
            def read(name, **payload):
                result = service.execute(dict(schema="ars.command.v1", request_id=instance + name,
                                              generation=e.generation, name=name,
                                              payload=dict(instance=instance, tcp="default", **payload)))
                self.assertEqual(result["status"], "APPLIED", result)
                return result["data"]
            fk = read("robot_fk", q=q)
            ik = read("robot_ik", target_pose_in_base=fk["pose"], seed=q)
            self.assertEqual((ik["robot"], ik["tcp"], ik["frame"]), (instance, "default", "base"))
            self.assertTrue(ik["within_tolerance"], ik)
            np.testing.assert_allclose(ik["q"], q, atol=1e-6)
            solver = TcpSolver(e, instance)
            from ars.base.contracts.world_frame import compose_pose
            solved = solver.solve(compose_pose(binding.mount_pose, fk["pose"]), previous=q)
            np.testing.assert_allclose(list(solved["inputs"].values()), q, atol=1e-6)
            self.assertEqual(float(solver.local.backend.kin.model.actuator_biasprm[1, 0]), bias0)
        self.assertEqual(e.step_count, 0)
        for name, value in self.arrays(e).items():
            np.testing.assert_array_equal(value, state[name])
        np.testing.assert_array_equal(e.control.mujoco.ctrl.numpy(), ctrl)
        for name, value in parameters.items():
            np.testing.assert_array_equal(getattr(native, "actuator_" + name).numpy(), value)
        e.robots.set_actuator_controls("negative", solved["inputs"])
        np.testing.assert_allclose(e.control.mujoco.ctrl.numpy()[list(binding.actuators.values())], q, atol=1e-6)

    def test_static_bias_does_not_relax_other_servo_requirements(self):
        e = self.build(model_robots=[self.arm])
        native = e.model.mujoco
        bias = native.actuator_biasprm.numpy().copy()
        bias[0, 0] = 4.5
        native.actuator_biasprm.assign(bias)
        self.assertEqual(len(descriptors(e)), 1)
        cases = [("biasprm", (0, 0), value) for value in (np.nan, np.inf, -np.inf)]
        cases += [("trntype", 0, 2), ("trnid", (0, 0), 1), ("dyntype", 0, 1),
                  ("gaintype", 0, 1), ("biastype", 0, 0), ("gear", (0, 0), 2.),
                  ("gainprm", (0, 0), -200.), ("biasprm", (0, 1), -100.)]
        for field, index, value in cases:
            with self.subTest(field=field, value=value):
                array = getattr(native, "actuator_" + field)
                original = array.numpy().copy()
                changed = original.copy(); changed[index] = value
                array.assign(changed)
                try:
                    self.assertEqual(descriptors(e), [])
                    with self.assertRaisesRegex(ValueError, "TCP is not supported"):
                        TcpSolver(e, "arm")
                finally:
                    array.assign(original)

    def test_free_entities_do_not_change_instance_ik(self):
        alone = self.solve(self.build(model_robots=[self.arm]))
        crowded = self.build(model_robots=[self.arm, self.item("neutral-arm", "arm2", (0., 1., 0.))], bodies=[BOX],
                             objects=[self.item("free-box", "box", (.5, .3, .2)), self.item("mesh-wedge", "wedge", (.5, -.3, .2))])
        self.assertEqual(len(descriptors(crowded)), 2)
        result = self.solve(crowded, "arm")
        self.assertEqual((result["solver"], result["backend"]), ("MuJoCo bounded per-instance kinematics (local_lm v2)", "local_lm"))
        self.assertEqual(result["inputs"], alone["inputs"])
        # The second mount differs only by translation; float32 poses round differently.
        shifted = self.solve(crowded, "arm2")
        for name, value in alone["inputs"].items():
            self.assertAlmostEqual(shifted["inputs"][name], value, places=5)

    def test_free_model_robot_imports_without_tcp(self):
        e = self.build(model_robots=[self.item("free-box-home", "float", (0., 0., .2))])
        self.assertEqual(descriptors(e), [])
        with self.assertRaisesRegex(ValueError, "TCP is not supported"):
            TcpSolver(e, "float")

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_fleet_tcp_per_world_cuda(self):
        e = self.build("cuda:0", 2, model_robots=[self.arm], bodies=[BOX])
        self.assertEqual(descriptors(e), [])
        found = descriptors(e, worlds=True)
        self.assertEqual(sorted(d["world_id"] for d in found), [0, 1])
        first, second = self.solve(e, world_id=0), self.solve(e, world_id=1)
        for name in first["inputs"]:
            self.assertAlmostEqual(first["inputs"][name], second["inputs"][name], places=5)
        # Review BUG-001 for actuators: default world uses the global generation.
        e.reset([1])
        e.robots.set_actuator_controls("arm", first["inputs"], generation=e.generation)
        with self.assertRaisesRegex(ValueError, "stale world generation"):
            e.robots.set_actuator_controls("arm", first["inputs"], world_id=1, generation=0)


class MjcfObjects(Base):
    def test_install_pose_and_free_fall_to_rest(self):
        e = self.build(model_robots=[self.arm], objects=[self.item("free-box", "crate", (.5, .1, .2)),
                                                          self.item("mesh-wedge", "wedge", (.5, -.15, .25))])
        crate = self.body(e, "crate/")[0]
        # MJCF body z=0.05 composed with the instance pose.
        np.testing.assert_allclose(crate[:3], [.5, .1, .25], atol=1e-6)
        e.step(100)
        crate, wedge = self.body(e, "crate/")[0], self.body(e, "wedge/")[0]
        self.assertAlmostEqual(float(crate[2]), .03, delta=2e-3)
        self.assertTrue(.0 < float(wedge[2]) < .05)
        crate_index = next(i for i, label in enumerate(e.model.body_label) if label.startswith("crate/"))
        self.assertLess(float(np.abs(self.arrays(e)["body_qd"][crate_index]).max()), .05)

    def test_passive_hinge_reaches_limit(self):
        e = self.build(objects=[self.item("hinge-door", "door", (0., 0., .5), TILT)])
        q = self.coordinate(e, "door/", "hinge")
        e.step(100)
        angle = float(self.arrays(e)["joint_q"][q])
        self.assertGreater(abs(angle), 1.)
        self.assertLessEqual(abs(angle), 1.5 + .02)

    def test_multi_instance_and_reset(self):
        e = self.build(objects=[self.item("free-box", "a", (0., 0., .3)), self.item("free-box", "b", (.3, 0., .5))])
        initial = self.arrays(e)
        e.step(50)
        self.assertEqual(len(self.body(e, "a/")) + len(self.body(e, "b/")), 2)
        e.reset()
        for name, value in self.arrays(e).items():
            np.testing.assert_array_equal(value, initial[name], err_msg=name)

    def test_home_pose_matches_bodies_without_robots(self):
        # Review BUG-002: initial body transforms follow declared home coordinates.
        objects = [self.item("free-box-keyed", "crate"), self.item("hinge-door-keyed", "door", (-.5, 0., 0.))]
        alone, crowded = self.build(objects=objects), self.build(model_robots=[self.arm], objects=objects)
        for e in (alone, crowded):
            crate, door = self.body(e, "crate/")[0], self.body(e, "door/")[1]
            np.testing.assert_allclose(crate, [.2, .1, .8, 0., 0., .3826834324, .9238795325], atol=1e-6)
            np.testing.assert_allclose(door[3:], [0., 0., np.sin(.35), np.cos(.35)], atol=1e-6)
            self.assertAlmostEqual(float(self.arrays(e)["joint_q"][self.coordinate(e, "door/", "hinge")]), .7, places=6)

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "ball joints .* are not mapped"):
            self.build(objects=[self.item("ball-top", "top")])
        with self.assertRaisesRegex(ValueError, "object semantics: unknown fields"):
            self.build(objects=[self.item("neutral-arm", "arm_as_object")])

    def test_passive_model_robot_without_actuators(self):
        e = self.build(model_robots=[self.item("hinge-door-home", "door", (0., 0., .5), TILT)])
        self.assertEqual(e.model_bindings[0].actuators, {})
        e.step(10)

    def test_checkpoint_roundtrip_cpu(self):
        e = self.build(checkpoints=True, model_robots=[self.arm],
                       objects=[self.item("free-box", "crate", (.5, .1, .2)), self.item("hinge-door", "door", (-.4, 0., .5), TILT)])
        self.assertEqual(e.checkpoint_capabilities()["state"], "CAPTURE_RESTORE_SUPPORTED")
        e.step(10)
        saved = e.capture_checkpoint()
        e.step(30)
        first = self.arrays(e)
        e.restore_checkpoint(saved)
        e.step(30)
        for name, value in self.arrays(e).items():
            np.testing.assert_array_equal(value, first[name], err_msg=name)

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_fleet_objects_cuda_graph(self):
        e = self.build("cuda:0", 2, graph=True, model_robots=[self.arm], objects=[self.item("free-box", "crate", (.5, .1, .2))])
        e.step(100)
        self.assertTrue(e.captured)
        for snapshot in e.snapshots():
            z = [row[2] for label, row in zip(snapshot["body_names"], snapshot["body_q"]) if label.startswith("crate/")]
            self.assertAlmostEqual(z[0], .03, delta=2e-3)


class SolverOptionsAndFiniteness(Base):
    def test_options_reach_mujoco_cpu(self):
        e = self.build(bodies=[BOX], solver_options={"cone": "elliptic", "impratio": 2., "tolerance": 1e-7, "disable": ["warmstart", "midphase"]})
        opt = e.solver.mj_model.opt
        import mujoco
        self.assertEqual(int(opt.cone), int(mujoco.mjtCone.mjCONE_ELLIPTIC))
        self.assertEqual(float(opt.impratio), 2.)
        self.assertAlmostEqual(float(opt.tolerance), 1e-7)
        for flag in (mujoco.mjtDisableBit.mjDSBL_WARMSTART, mujoco.mjtDisableBit.mjDSBL_MIDPHASE):
            self.assertTrue(int(opt.disableflags) & int(flag))

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_options_and_capacity_cuda(self):
        with self.assertRaisesRegex(ValueError, "midphase is not supported by MuJoCo-Warp"):
            self.build("cuda:0", bodies=[BOX], solver_options={"disable": ["midphase"]})
        e = self.build("cuda:0", bodies=[BOX], solver_options={"disable": ["warmstart"]})
        import mujoco_warp
        self.assertTrue(int(e.solver.mjw_model.opt.disableflags) & int(mujoco_warp.DisableBit.WARMSTART))
        stack = [{**BOX, "name": f"stack{i}", "position": [0., 0., .05 + .1 * i]} for i in range(6)]
        # Six boxes exceed both pools with the four face contacts per touching pair.
        with self.assertRaisesRegex(RuntimeError, r"capacity overflow.*overflow=\['NARROWPHASE', 'NEFC'\]; declared mujoco_njmax=2"):
            self.build("cuda:0", bodies=stack, mujoco_njmax=2, mujoco_nconmax=1)

    def test_nonfinite_policy(self):
        legacy = self.build(bodies=[BOX], gravity=-1e300)
        legacy.step(2)
        self.assertIsNone(legacy.fault)
        e = self.build(bodies=[BOX], gravity=-1e300, solver_options={"nonfinite": "fault"})
        with self.assertRaisesRegex(FloatingPointError, r"non-finite body_q\[0\] \(crate\)"):
            e.step(2)
        self.assertEqual(e.fault["stage"], "finite_state")
        self.assertEqual(e.step_count, 0)
        with self.assertRaisesRegex(RuntimeError, "execution faulted"):
            e.step()
        e.reset()
        self.assertIsNone(e.fault)

    def test_finite_scene_unaffected_by_fault_policy(self):
        plain = self.build(model_robots=[self.arm], bodies=[BOX])
        checked = self.build(model_robots=[self.arm], bodies=[BOX], solver_options={"nonfinite": "fault"})
        plain.step(20)
        checked.step(20)
        for name, value in self.arrays(plain).items():
            np.testing.assert_array_equal(value, self.arrays(checked)[name], err_msg=name)


class WorldGenerations(Base):
    def test_partial_reset_advances_global_generation(self):
        e = self.build(worlds=3, solver="xpbd", bodies=[BOX])
        service = CommandService(e, RunContext.create(task_id="ex-s1-generation", candidate_commit=HEAD, repository=ROOT))
        def step(generation, rid):
            return service.execute({"schema": "ars.command.v1", "request_id": rid, "generation": generation, "name": "step", "payload": {"count": 1}})
        old = e.generation
        e.reset([1])
        self.assertEqual((e.generation, e.world_generations), (old + 1, [0, 1, 0]))
        self.assertEqual(step(old, "stale")["status"], "REJECTED")
        self.assertEqual(step(e.generation, "fresh")["status"], "APPLIED")
        e.reset()
        self.assertEqual((e.generation, e.world_generations), (old + 2, [1, 2, 1]))

    def test_default_world_commands_use_global_generation(self):
        # Review BUG-001: commands without world_id address world 0 with the global generation.
        robot = {"name": "slider", "effector_id": "slide", "control": {"kp": [10.], "kd": [1.]}, "position": [0, 0, .5],
                 "definition": {"pack_id": "neutral", "joints": [{"name": "s", "kind": "prismatic", "axis": [1, 0, 0],
                                                                  "half_extents": [.02, .02, .02], "lower": -.1, "upper": .1}]}}
        e = self.build(worlds=3, solver="xpbd", bodies=[BOX], robots=[robot])
        service = CommandService(e, RunContext.create(task_id="ex-s1-default-world", candidate_commit=HEAD, repository=ROOT))
        def targets(rid, **payload):
            return service.execute({"schema": "ars.command.v1", "request_id": rid, "generation": e.generation, "name": "targets",
                                    "payload": {"effector_id": "slide", "values": [.05], **payload}})
        self.assertEqual(targets("before")["status"], "APPLIED")
        e.reset([1])
        self.assertEqual(targets("default")["status"], "APPLIED", "fresh default-world command after another world reset")
        self.assertEqual(targets("explicit", world_id=0)["status"], "APPLIED")
        e.reset()
        self.assertEqual(targets("after_full")["status"], "APPLIED")
        old = e.generation
        e.reset([2])
        with self.assertRaisesRegex(ValueError, "stale generation"):
            e.robots.set_joint_targets("slide", [.05], generation=old)
        with self.assertRaisesRegex(ValueError, "stale world generation"):
            e.robots.set_joint_targets("slide", [.05], world_id=2, generation=e.world_generations[2] - 1)

    def test_fleet_nonfinite_is_isolated_per_world(self):
        # A non-finite state flags its world (world_faults bit 2) and the others keep stepping; that world's reset clears it.
        e = self.build(worlds=2, solver="xpbd", bodies=[BOX], solver_options={"nonfinite": "fault"})
        self.assertTrue(e.caps.per_world_faults)
        q = e.state_0.body_q.numpy()
        q[0, 0] = np.nan
        e.state_0.body_q.assign(q)
        e.step()
        self.assertIsNone(e.fault)
        self.assertEqual(e.world_faults.tolist(), [2, 0])
        signals = e.health_signals()
        self.assertGreater(signals["nonfinite"][0], 0)
        self.assertEqual(signals["nonfinite"][1], 0)
        self.assertTrue(np.isfinite(self.arrays(e)["body_q"][e.layout.bodies:]).all(), "world 1 stays finite")
        old = e.generation
        e.reset([0])
        self.assertEqual((e.world_faults.tolist(), e.generation), ([0, 0], old + 1))
        e.step(2)
        self.assertEqual(e.world_faults.tolist(), [0, 0])
        self.assertTrue(all(np.isfinite(v).all() for v in self.arrays(e).values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
