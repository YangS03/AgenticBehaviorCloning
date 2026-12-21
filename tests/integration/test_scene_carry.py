"""Scene reload carry-over between two compiled revisions: export, classification, state and control
carry, zero velocity, clamping, history boundary and the worker read's lease.

Neutral EX-S1 fixtures only. CPU is the reference; the CUDA case skips without a GPU.
"""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.app.runtime.session.bus import SimBus
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.process import current_interpreter
from ars.app.runtime.session.scene_carry import export, joint_table
from ars.app.runtime.session.worker import _Connection, _Controller
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = "0" * 40
CRATE = {"name": "crate", "position": [-.6, 0., .05], "half_extents": [.05, .05, .05]}
INPUTS = {"a1": .3, "a2": .2, "a3": .1}


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cuda():
    wp.init()
    return wp.get_cuda_device_count() > 0


class SceneCarry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = RunContext.create(task_id="scene-carry", candidate_commit=HEAD, repository=ROOT)
        cls.fx = fixtures()
        cls.f = cls.fx.build(cls.ctx.temporary / "fixtures")

    def item(self, pack, name, position=(0., 0., 0.), quaternion=(0., 0., 0., 1.)):
        return self.fx.instance(self.f, pack, name, position, quaternion)

    def build(self, device="cpu", **fields):
        if device == "cpu":
            wp.config.enable_cuda = False
        config = SceneConfig.from_dict(self.fx.scene(**fields))
        e = compile_scene(config, device=device, use_cuda_graph=False, cache=self.ctx.cache)
        self.addCleanup(e.close)
        s = CommandService(e, RunContext.create(task_id="scene-carry-service", candidate_commit=HEAD, repository=ROOT))
        self.addCleanup(s.close)
        return e, s

    def send(self, s, name, payload):
        self.n = getattr(self, "n", 0) + 1
        return s.execute(dict(schema="ars.command.v1", request_id="r" + str(self.n), generation=s.execution.generation, name=name, payload=payload))

    @staticmethod
    def rows(e, entity):
        return {r["label"]: r for r in joint_table(e.model, [entity]).get(entity, [])}

    @staticmethod
    def q(e):
        with e.read_state() as state:
            return state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()

    def revision_a(self, device):
        e, s = self.build(device, model_robots=[self.item("neutral-arm", "arm")], bodies=[CRATE],
                          objects=[self.item("hinge-door", "door", (.8, 0., 0.)), self.item("free-box", "box", (0., .6, .2))])
        hinge = next(r for label, r in self.rows(e, "door").items() if label.endswith("hinge"))
        e.robots.apply_carry([(hinge["q"][0], [.6])])
        self.assertEqual(self.send(s, "actuators", {"instance": "arm", "values": INPUTS})["status"], "APPLIED")
        e.step(300)  # the arm settles at its servo inputs, the box and crate come to rest
        s._tcp_goals["arm"] = {"pose": [.3, 0., .5, 0., 0., 0., 1.], "generation": e.generation, "request_id": "goal", "inputs": dict(INPUTS)}
        return e, s

    def carry_case(self, device):
        a, sa = self.revision_a(device)
        carry = export(sa, playing=False)
        self.assertEqual(carry["schema"], "ars.scene-carry.v1")
        self.assertEqual([x["name"] for x in carry["entities"]], ["arm", "door", "box", "crate"])
        old = {x["name"]: x for x in carry["entities"]}
        self.assertEqual(old["crate"]["kind"], "body")
        self.assertEqual([j["label"] for j in old["crate"]["joints"]], ["_free_joint"])
        self.assertEqual(old["arm"]["control"]["actuators"], {k: float(np.float32(v)) for k, v in INPUTS.items()})
        self.assertEqual(len(old["arm"]["joints"]), 3)

        b, sb = self.build(device, model_robots=[self.item("neutral-arm", "arm")], bodies=[CRATE],
                           objects=[self.item("hinge-door", "door", (.8, 0., 0.)), self.item("free-box", "box", (0., .9, .2)),
                                    self.item("mesh-wedge", "wedge", (.4, -.5, .2))])
        initial, _ = self.q(b)
        result = self.send(sb, "scene_carry", {"carry": carry})
        self.assertEqual(result["status"], "APPLIED", result)
        report = result["data"]
        self.assertEqual((report["unchanged"], report["moved"], report["changed"], report["new"], report["removed"]),
                         (["arm", "crate", "door"], ["box"], [], ["wedge"], []))
        self.assertEqual(report["joints_carried"], 5)  # arm 3 hinges, door hinge, crate free root
        self.assertEqual([r["entity"] for r in report["free_roots_reset"]], ["box"])
        self.assertEqual((report["actuators_carried"], report["tcp_goals_restored"], report["joints_clamped"], report["qd"]),
                         (3, 1, [], "zeroed"))
        self.assertIn("history", result)  # a history boundary, like joint_positions
        q, qd = self.q(b)
        self.assertEqual(float(np.abs(qd).max()), 0.)
        for name in ("arm", "door", "crate"):
            rows = self.rows(b, name)
            for joint in old[name]["joints"]:
                start, width = rows[joint["label"]]["q"]
                np.testing.assert_array_equal(q[start:start + width], np.float32(joint["q"]))
        start, width = next(iter(self.rows(b, "box").values()))["q"]
        np.testing.assert_array_equal(q[start:start + width], initial[start:start + width])  # moved: new revision pose
        ctrl = b.control.mujoco.ctrl.numpy()
        binding = next(x for x in b.model_bindings if x.instance == "arm")
        self.assertEqual({k: float(ctrl[i]) for k, i in binding.actuators.items()}, old["arm"]["control"]["actuators"])
        self.assertEqual(sb._tcp_goals["arm"]["generation"], b.generation)
        self.assertEqual(sb._tcp_goals["arm"]["inputs"], INPUTS)

        carried, _ = self.q(b)
        b.step(100)
        after, _ = self.q(b)
        self.assertTrue(np.isfinite(after).all())
        for name in ("arm", "door", "crate"):
            for row in self.rows(b, name).values():
                start, width = row["q"]
                delta = float(np.abs(after[start:start + width] - carried[start:start + width]).max())
                self.assertLess(delta, 1e-3, (name, row["label"], delta))
        return a, carry

    def test_carry_cpu(self):
        self.carry_case("cpu")

    @unittest.skipUnless(cuda(), "CUDA unavailable")
    def test_carry_cuda(self):
        self.carry_case("cuda:0")

    def test_changed_removed_and_clamped(self):
        a, sa = self.revision_a("cpu")
        carry = export(sa, playing=True)
        self.assertTrue(carry["playing"])
        door = next(x for x in carry["entities"] if x["name"] == "door")
        hinge = next(j for j in door["joints"] if j["label"].endswith("hinge"))
        hinge["q"] = [2.]  # beyond the 1.5 rad limit: clamped and reported
        b, sb = self.build(objects=[self.item("hinge-door", "door", (.8, 0., 0.)), self.item("hinge-door-keyed", "box", (0., .6, .2))])
        report = self.send(sb, "scene_carry", {"carry": carry})["data"]
        self.assertEqual((report["unchanged"], report["changed"], report["removed"]), (["door"], ["box"], ["arm", "crate"]))
        self.assertEqual(report["joints_clamped"], [{"entity": "door", "label": hinge["label"], "value": 2., "clamped": 1.5}])
        q, _ = self.q(b)
        start, _ = self.rows(b, "door")[hinge["label"]]["q"]
        self.assertAlmostEqual(float(q[start]), 1.5, places=6)
        keyed = next(iter(self.rows(b, "box").values()))
        self.assertAlmostEqual(float(q[keyed["q"][0]]), .7, places=6)  # changed entity keeps its home keyframe

    def test_rejections_leave_state_unchanged(self):
        a, sa = self.revision_a("cpu")
        carry = export(sa, playing=False)
        before, _ = self.q(a)
        with self.assertRaisesRegex(ValueError, "schema"):  # contract errors fail before a receipt, like other commands
            self.send(sa, "scene_carry", {"carry": dict(carry, schema="ars.scene-carry.v0")})
        stale = dict(schema="ars.command.v1", request_id="stale", generation=a.generation + 1, name="scene_carry", payload={"carry": carry})
        self.assertEqual(sa.execute(stale)["status"], "REJECTED")
        np.testing.assert_array_equal(before, self.q(a)[0])

    def test_worker_export_requires_lease_and_pauses(self):
        e, s = self.revision_a("cpu")
        s.realtime = True
        bus = SimBus(queue_wait_s=5);self.addCleanup(bus.close)
        bus.pump()  # this thread is the owner
        controller = _Controller(s, bus, "session")
        holder, other = _Connection(), _Connection()
        self.assertEqual(controller.dispatch(holder, {"kind": "acquire"})["status"], "ACQUIRED")
        self.assertEqual(controller.dispatch(other, {"kind": "carry_export"})["status"], "REJECTED")
        s.running = True; s.pause_reason = None
        result = controller.dispatch(holder, {"kind": "carry_export"})
        self.assertEqual(result["status"], "READY")
        self.assertTrue(result["data"]["playing"])
        self.assertFalse(s.running)
        self.assertEqual(s.pause_reason, "scene carry export")
        self.assertEqual(controller.dispatch(other, {"kind": "command", "command": dict(schema="ars.command.v1", request_id="x",
                         generation=e.generation, name="scene_carry", payload={"carry": result["data"]})})["status"], "REJECTED")


class WorkerWire(unittest.TestCase):
    """The reload hand-off over the worker wire: carry_export on one worker process, scene_carry on the next."""

    def test_export_and_carry_between_worker_processes(self):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess
        ctx = RunContext.create(task_id="scene-carry-wire", candidate_commit=HEAD, repository=ROOT)
        fx = fixtures()
        f = fx.build(ctx.temporary / "fixtures")
        door = fx.instance(f, "hinge-door", "door", (.8, 0., 0.))
        scenes = [fx.scene(model_robots=[fx.instance(f, "neutral-arm", "arm")], objects=[door]),
                  fx.scene(model_robots=[fx.instance(f, "neutral-arm", "arm")],
                           objects=[door, fx.instance(f, "mesh-wedge", "wedge", (.4, -.5, .2))])]
        workers = []
        try:
            for index, scene in enumerate(scenes):
                path = ctx.temporary / f"scene-{index}.json"
                path.write_text(json.dumps(scene), encoding="utf-8")
                workers.append(WorkerProcess(current_interpreter(), prepare_revision(path, ctx, index), ctx,
                                             device="cpu", index=index, use_cuda_graph=False))
            old, new = (w.client for w in workers)

            def command(client, rid, name, payload, generation=0):
                return client.exchange("command", dict(schema="ars.command.v1", request_id=rid, generation=generation, name=name, payload=payload))

            from ars.app.runtime.session.worker_client import WorkerClient
            with WorkerClient(workers[0].ready["access_file"]) as other:
                self.assertEqual(other.exchange("carry_export")["status"], "REJECTED")  # lease required
            self.assertEqual(old.exchange("acquire")["status"], "ACQUIRED")
            self.assertEqual(command(old, "in", "actuators", {"instance": "arm", "values": INPUTS})["status"], "APPLIED")
            self.assertEqual(command(old, "go", "step", {"count": 50})["status"], "APPLIED")
            exported = old.exchange("carry_export")
            self.assertEqual(exported["status"], "READY", exported)
            carry = exported["data"]
            self.assertEqual((carry["step"], carry["playing"]), (50, False))
            self.assertEqual(new.exchange("acquire")["status"], "ACQUIRED")
            applied = command(new, "carry", "scene_carry", {"carry": carry})
            self.assertEqual(applied["status"], "APPLIED", applied)
            self.assertEqual(applied["recording"], "COMPLETE")  # journaled like every command
            report = applied["data"]
            self.assertEqual((report["unchanged"], report["new"], report["joints_carried"], report["actuators_carried"]),
                             (["arm", "door"], ["wedge"], 4, 3))
            state = new.exchange("display")["data"]
            arm = next(r for r in state["model_robots"] if r["instance"] == "arm")
            self.assertEqual(arm["inputs"], carry["entities"][0]["control"]["actuators"])
        finally:
            for worker in reversed(workers):
                worker.close()


if __name__ == "__main__":
    unittest.main()
